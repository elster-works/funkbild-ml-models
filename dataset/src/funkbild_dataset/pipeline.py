"""End-to-end async scraping, hygiene filtering, global deduplication, splitting, and packaging."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import statistics
import time
from collections import Counter, deque
from datetime import UTC, datetime
from pathlib import Path

from tqdm import tqdm

from funkbild_dataset.bundle import pack_dataset_bundle
from funkbild_dataset.catalog import SteamAppInfo, resolve_candidate_catalog
from funkbild_dataset.config import PipelineConfig
from funkbild_dataset.dedup import GlobalDeduplicator
from funkbild_dataset.hygiene import process_raw_image
from funkbild_dataset.models import (
    CatalogClass,
    CatalogOodGame,
    DatasetCatalog,
    GameSpec,
    ManifestRecord,
    ProcessedImage,
    RawCandidate,
)
from funkbild_dataset.reuse import prepare_progress, restore_game_progress, save_game_progress, stage_base_images
from funkbild_dataset.scrapers.http import PoliteHttpClient
from funkbild_dataset.scrapers.medal import collect_medal_candidates
from funkbild_dataset.scrapers.non_steam import collect_non_steam_candidates
from funkbild_dataset.scrapers.steam import collect_steam_candidates
from funkbild_dataset.scrapers.twitch import collect_twitch_candidates
from funkbild_dataset.split import split_class_grouped

logger = logging.getLogger(__name__)


async def _download_and_process_one(
    http: PoliteHttpClient,
    cand: RawCandidate,
    cfg: PipelineConfig,
) -> tuple[ProcessedImage | None, str | None]:
    try:
        raw_bytes = await http.get_bytes(cand.url, extra_headers=cand.extra_headers or None)
    except Exception:
        return None, "download_error"

    outcome = await asyncio.to_thread(process_raw_image, raw_bytes, cand, cfg)
    if not outcome.ok or outcome.image is None:
        return None, outcome.rejection_reason or "corrupt_image"
    return outcome.image, None


async def _collect_candidates_for_spec(
    http: PoliteHttpClient,
    spec: GameSpec,
    steam_info: SteamAppInfo | None,
    cfg: PipelineConfig,
    prior: list[ProcessedImage],
) -> tuple[list[RawCandidate], int]:
    target = cfg.target_per_ood if spec.is_ood else cfg.target_per_class
    needed = target - len(prior)
    if needed <= 0 or (cfg.only_new_games and prior):
        return [], 0
    # Let a new source fill a previous snapshot before querying the old feeds.
    # On a fresh build, reserve space for both player clips and screenshots.
    prior_groups = {item.group_id for item in prior}
    desired = int(needed * 1.25)
    twitch: list[RawCandidate] = []
    skipped = 0
    if spec.twitch_id:
        limit = desired
        if spec.steam_appid or spec.medal_slug:
            limit = min(limit, target // (4 if spec.steam_appid else 2))
        twitch, skipped = await collect_twitch_candidates(
            http, spec, cfg, limit=limit, excluded_groups=prior_groups
        )
        if len(twitch) >= desired:
            return twitch, skipped

    cands: list[RawCandidate] = []
    other_skipped = 0
    if spec.steam_appid is not None:
        cands, other_skipped = await collect_steam_candidates(http, spec, steam_info, cfg)
    elif spec.non_steam_source and not prior:
        cands, other_skipped = await collect_non_steam_candidates(http, spec, cfg)
    elif not (spec.medal_slug or spec.twitch_id or spec.non_steam_source):
        raise ValueError(f"No screenshot source for {spec.slug}")
    # New samples must come from other uploaders, including for old test groups.
    skipped += other_skipped
    cands = [c for c in cands if c.group_id not in prior_groups]
    if spec.medal_slug:
        # Give gameplay clips a guaranteed share and fill gaps for sparse Steam grids.
        limit = min(desired, max(target // 3, desired - len(twitch) - len(cands)))
        clips, clip_skipped = await collect_medal_candidates(
            http, spec, cfg, limit=limit, excluded_groups=prior_groups
        )
        skipped += clip_skipped
        cands = clips + cands
    return twitch + cands, skipped


async def _process_game_candidates(
    http: PoliteHttpClient,
    spec: GameSpec,
    candidates: list[RawCandidate],
    dedup: GlobalDeduplicator,
    staging_dir: Path,
    cfg: PipelineConfig,
    rejections: Counter[str],
    prior: list[ProcessedImage],
) -> list[ProcessedImage]:
    """Download, validate, and globally deduplicate images for a single game."""
    target = cfg.target_per_ood if spec.is_ood else cfg.target_per_class
    accepted = list(prior)
    game_stage = staging_dir / ("ood" if spec.is_ood else "train") / spec.slug
    game_stage.mkdir(parents=True, exist_ok=True)

    # Keep requests in flight when one host is slow. Always register images in
    # catalog order so network timing cannot decide which duplicate survives.
    pending = deque()
    idx = 0
    async with asyncio.TaskGroup() as downloads:
        while len(accepted) < target:
            window = min(3 * cfg.download_concurrency, target - len(accepted) + 3)
            while idx < len(candidates) and len(pending) < window:
                pending.append(downloads.create_task(_download_and_process_one(http, candidates[idx], cfg)))
                idx += 1
            if not pending:
                break
            proc_img, err_reason = await pending.popleft()
            if err_reason is not None or proc_img is None:
                rejections[err_reason or "download_error"] += 1
                continue
            dup_reason = dedup.try_add(proc_img)
            if dup_reason is not None:
                rejections[dup_reason] += 1
                continue

            # Persist JPEG bytes to staging and release RAM immediately
            out_file = game_stage / f"{proc_img.id}.jpg"
            out_file.write_bytes(proc_img.jpeg_bytes)
            proc_img.jpeg_bytes = b""
            accepted.append(proc_img)
        for task in pending:
            task.cancel()

    return accepted


def _write_jsonl(path: Path, records: list[ManifestRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")


async def run_dataset_pipeline(
    cfg: PipelineConfig,
    *,
    pack_bundle: bool = True,
    base_dataset: Path | None = None,
    resume: bool = False,
    limit_train_games: int | None = None,
    limit_ood_games: int | None = None,
) -> dict[str, object]:
    """Execute the full dataset build pipeline and return summary stats."""
    t0 = time.monotonic()
    if cfg.only_new_games and not base_dataset:
        raise ValueError("Collecting only new games requires a base dataset")
    if base_dataset:
        base_dir, output_dir = base_dataset.resolve(), cfg.dataset_dir.resolve()
        if base_dir.is_relative_to(output_dir) or output_dir.is_relative_to(base_dir):
            raise ValueError("Base and output dataset directories must differ and cannot be nested")
    cfg.dataset_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = cfg.dataset_dir / "_staging"
    if staging_dir.exists() and not resume:
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    rejections: Counter[str] = Counter()
    excluded_candidates: list[dict[str, object]] = []
    dedup = GlobalDeduplicator(max_hamming=cfg.phash_max_hamming)

    kept_train: dict[str, tuple[GameSpec, list[ProcessedImage]]] = {}
    kept_ood: dict[str, tuple[GameSpec, list[ProcessedImage]]] = {}

    async with PoliteHttpClient(cfg) as http:
        logger.info("Resolving candidate games and Steam Store metadata...")
        train_specs, ood_specs, steam_info, catalog_excluded = await resolve_candidate_catalog(http, cfg)
        excluded_candidates.extend(catalog_excluded)

        if limit_train_games is not None:
            train_specs = train_specs[:limit_train_games]
        if limit_ood_games is not None:
            ood_specs = ood_specs[:limit_ood_games]

        all_specs = [*train_specs, *ood_specs]
        progress = prepare_progress(staging_dir, cfg, all_specs, base_dataset, resume)
        base = stage_base_images(base_dataset, staging_dir, all_specs, dedup) if base_dataset else {}
        logger.info(
            "Collecting %d classes and %d OOD games, keeping %d images from the previous snapshot",
            len(train_specs),
            len(ood_specs),
            dedup.count,
        )

        # Discover pages ahead of the download loop. Only the ordered consumer registers
        # images so network timing cannot decide which class keeps a near-duplicate.
        # Keep the lookahead bounded. CDN links can expire during a long collection.
        async with asyncio.TaskGroup() as tasks:
            discoveries = {}

            def discover(spec: GameSpec) -> None:
                if not (progress / f"{spec.slug}.json").exists():
                    discoveries[spec.slug] = tasks.create_task(
                        _collect_candidates_for_spec(
                            http,
                            spec,
                            steam_info.get(spec.steam_appid) if spec.steam_appid else None,
                            cfg,
                            base.get(spec.slug, []),
                        )
                    )

            for spec in all_specs[: cfg.html_concurrency]:
                discover(spec)
            for index, spec in enumerate(tqdm(all_specs, desc="Games", unit="game")):
                next_index = index + cfg.html_concurrency
                if next_index < len(all_specs):
                    discover(all_specs[next_index])
                checkpoint = progress / f"{spec.slug}.json"
                prior = base.get(spec.slug, [])
                if checkpoint.exists():
                    fresh, game_rejections = restore_game_progress(checkpoint, spec, dedup)
                    imgs = prior + fresh
                else:
                    cands, skipped = await discoveries.pop(spec.slug)
                    game_rejections = Counter(author_cap=skipped)
                    imgs = await _process_game_candidates(
                        http, spec, cands, dedup, staging_dir, cfg, game_rejections, prior
                    )
                    save_game_progress(checkpoint, imgs[len(prior) :], game_rejections)
                rejections.update(game_rejections)
                minimum = cfg.min_per_ood if spec.is_ood else cfg.min_per_class
                reason = None
                if len(imgs) < minimum:
                    reason = f"Only {len(imgs)} clean deduplicated images (minimum required: {minimum})"
                elif not spec.is_ood and len({x.group_id for x in imgs}) < 3:
                    reason = "Fewer than three distinct groups for train/val/test"
                if reason:
                    logger.warning("Dropping %s: %s", spec.slug, reason)
                    excluded_candidates.append(
                        {"slug": spec.slug, "name": spec.name, "steam_appid": spec.steam_appid, "reason": reason}
                    )
                    continue
                kept = kept_ood if spec.is_ood else kept_train
                kept[spec.slug] = (spec, imgs)
                logger.info("%s: %d images (%s)", spec.slug, len(imgs), dict(Counter(x.source for x in imgs)))

    # Clean final output directories so no stale images survive across runs
    images_root = cfg.dataset_dir / "images"
    ood_root = cfg.dataset_dir / "ood_images"
    splits_root = cfg.dataset_dir / "splits"
    for folder in (images_root, ood_root, splits_root):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)

    created_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    catalog_classes: list[CatalogClass] = []
    catalog_ood: list[CatalogOodGame] = []
    split_records: dict[str, list[ManifestRecord]] = {
        "train": [],
        "val": [],
        "test": [],
        "ood": [],
    }
    per_class_stats: dict[str, dict[str, int]] = {}
    per_ood_stats: dict[str, int] = {}
    source_totals: Counter[str] = Counter()

    # Materialize surviving training classes with contiguous indices 0 .. N-1 (sorted by slug)
    for class_idx, slug in enumerate(sorted(kept_train.keys())):
        spec, imgs = kept_train[slug]
        class_dir = images_root / slug
        class_dir.mkdir(parents=True, exist_ok=True)
        src_counts: Counter[str] = Counter()

        for item in imgs:
            item.class_index = class_idx
            item.rel_path = f"images/{slug}/{item.id}.jpg"
            src_counts[item.source] += 1
            source_totals[item.source] += 1
            staged_path = staging_dir / "train" / slug / f"{item.id}.jpg"
            (class_dir / staged_path.name).hardlink_to(staged_path)

        prior = base.get(slug, [])
        fresh = imgs[len(prior) :]
        if len({item.group_id for item in fresh}) >= 3:
            grouped_splits = split_class_grouped(fresh, slug, cfg)
        else:
            grouped_splits = {"train": fresh, "val": [], "test": []}
        for item in prior:
            grouped_splits[item.split].append(item)
        for split_name in ("train", "val", "test"):
            for item in grouped_splits[split_name]:
                split_records[split_name].append(
                    ManifestRecord(
                        id=item.id,
                        rel_path=item.rel_path,
                        slug=item.slug,
                        name=item.name,
                        class_index=class_idx,
                        steam_appid=item.steam_appid,
                        source=item.source,
                        group_id=item.group_id,
                        width=item.width,
                        height=item.height,
                        phash=item.phash_hex,
                        split=split_name,
                    )
                )

        catalog_classes.append(
            CatalogClass(
                index=class_idx,
                slug=spec.slug,
                name=spec.name,
                steam_appid=spec.steam_appid,
                steamgriddb_id=spec.steamgriddb_id,
                aliases=list(spec.aliases),
                source_counts=dict(sorted(src_counts.items())),
            )
        )
        per_class_stats[slug] = {
            "total": len(imgs),
            "train": len(grouped_splits["train"]),
            "val": len(grouped_splits["val"]),
            "test": len(grouped_splits["test"]),
            "unique_groups": len({x.group_id for x in imgs}),
        }

    # Materialize surviving OOD games
    for slug in sorted(kept_ood.keys()):
        spec, imgs = kept_ood[slug]
        ood_dir = ood_root / slug
        ood_dir.mkdir(parents=True, exist_ok=True)
        for item in imgs:
            item.class_index = -1
            item.split = "ood"
            item.rel_path = f"ood_images/{slug}/{item.id}.jpg"
            source_totals[item.source] += 1
            staged_path = staging_dir / "ood" / slug / f"{item.id}.jpg"
            (ood_dir / staged_path.name).hardlink_to(staged_path)
            split_records["ood"].append(
                ManifestRecord(
                    id=item.id,
                    rel_path=item.rel_path,
                    slug=item.slug,
                    name=item.name,
                    class_index=-1,
                    steam_appid=item.steam_appid,
                    source=item.source,
                    group_id=item.group_id,
                    width=item.width,
                    height=item.height,
                    phash=item.phash_hex,
                    split="ood",
                )
            )
        catalog_ood.append(
            CatalogOodGame(
                slug=spec.slug,
                name=spec.name,
                steam_appid=spec.steam_appid,
                steamgriddb_id=spec.steamgriddb_id,
                count=len(imgs),
            )
        )
        per_ood_stats[slug] = len(imgs)

    # Write catalog.json
    catalog = DatasetCatalog(
        version=1,
        created_at=created_at,
        classes=catalog_classes,
        ood_games=catalog_ood,
    )
    (cfg.dataset_dir / "catalog.json").write_text(catalog.model_dump_json(indent=2) + "\n", encoding="utf-8")

    # Write splits/{train,val,test,ood}.jsonl and full manifest.jsonl
    for split_name in ("train", "val", "test", "ood"):
        _write_jsonl(splits_root / f"{split_name}.jsonl", split_records[split_name])

    all_records = split_records["train"] + split_records["val"] + split_records["test"] + split_records["ood"]
    _write_jsonl(cfg.dataset_dir / "manifest.jsonl", all_records)

    class_totals = [v["total"] for v in per_class_stats.values()]
    ood_totals = list(per_ood_stats.values())
    elapsed_s = round(time.monotonic() - t0, 1)

    rejection_dict = {
        "download_error": rejections.get("download_error", 0),
        "corrupt_image": rejections.get("corrupt_image", 0),
        "too_small_pre_resize": rejections.get("too_small_pre_resize", 0),
        "bad_aspect_ratio": rejections.get("bad_aspect_ratio", 0),
        "too_small_post_resize": rejections.get("too_small_post_resize", 0),
        "low_variance_blank": rejections.get("low_variance_blank", 0),
        "non_game_frame": rejections.get("non_game_frame", 0),
        "duplicate_sha256": rejections.get("duplicate_sha256", 0),
        "duplicate_phash": rejections.get("duplicate_phash", 0),
        "author_cap": rejections.get("author_cap", 0),
    }
    rejection_dict["total_rejected"] = sum(rejection_dict.values())

    stats: dict[str, object] = {
        "version": 1,
        "created_at": created_at,
        "elapsed_seconds": elapsed_s,
        "num_classes": len(catalog_classes),
        "num_ood_games": len(catalog_ood),
        "splits": {
            "train": len(split_records["train"]),
            "val": len(split_records["val"]),
            "test": len(split_records["test"]),
            "ood": len(split_records["ood"]),
            "total": len(all_records),
        },
        "class_image_counts": {
            "min": min(class_totals) if class_totals else 0,
            "median": statistics.median(class_totals) if class_totals else 0,
            "mean": round(statistics.mean(class_totals), 2) if class_totals else 0.0,
            "max": max(class_totals) if class_totals else 0,
            "per_class": per_class_stats,
        },
        "ood_image_counts": {
            "min": min(ood_totals) if ood_totals else 0,
            "median": statistics.median(ood_totals) if ood_totals else 0,
            "max": max(ood_totals) if ood_totals else 0,
            "total": sum(ood_totals),
            "per_game": per_ood_stats,
        },
        "sources": dict(sorted(source_totals.items())),
        "rejections": rejection_dict,
        "excluded_candidates": excluded_candidates,
        "config": {
            "steam_top": cfg.steam_top,
            "base_images": sum(len(items) for items in base.values()),
            "only_new_games": cfg.only_new_games,
            "target_per_class": cfg.target_per_class,
            "min_per_class": cfg.min_per_class,
            "max_per_class": cfg.max_per_class,
            "target_per_ood": cfg.target_per_ood,
            "min_per_ood": cfg.min_per_ood,
            "max_post_long_side": cfg.max_post_long_side,
            "min_post_short_side": cfg.min_post_short_side,
            "min_pre_width": cfg.min_pre_width,
            "min_pre_height": cfg.min_pre_height,
            "aspect_ratio_range": [cfg.min_aspect_ratio, cfg.max_aspect_ratio],
            "jpeg_quality": cfg.jpeg_quality,
            "phash_max_hamming": cfg.phash_max_hamming,
            "split_ratios": [cfg.train_ratio, cfg.val_ratio, cfg.test_ratio],
            "random_seed": cfg.random_seed,
        },
    }
    (cfg.dataset_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    if pack_bundle:
        file_count, bundle_bytes = pack_dataset_bundle(cfg.dataset_dir, cfg.bundle_path)
        stats["bundle"] = {
            "path": str(cfg.bundle_path),
            "file_count": file_count,
            "size_bytes": bundle_bytes,
            "size_mb": round(bundle_bytes / (1024 * 1024), 2),
        }
        (cfg.dataset_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    shutil.rmtree(staging_dir)
    return stats
