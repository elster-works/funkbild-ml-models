"""End-to-end async scraping, hygiene filtering, global deduplication, splitting, and packaging."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import statistics
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from tqdm import tqdm

from alloy_dataset.bundle import pack_dataset_bundle
from alloy_dataset.catalog import SteamAppInfo, resolve_candidate_catalog
from alloy_dataset.config import DOCUMENTED_EXCLUDED_NON_STEAM, PipelineConfig
from alloy_dataset.dedup import GlobalDeduplicator
from alloy_dataset.hygiene import process_raw_image
from alloy_dataset.models import (
    CatalogClass,
    CatalogOodGame,
    DatasetCatalog,
    GameSpec,
    ManifestRecord,
    ProcessedImage,
    RawCandidate,
)
from alloy_dataset.scrapers.http import PoliteHttpClient
from alloy_dataset.scrapers.non_steam import collect_non_steam_candidates
from alloy_dataset.scrapers.steam import collect_steam_candidates
from alloy_dataset.split import split_class_grouped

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
    sem: asyncio.Semaphore,
) -> tuple[str, list[RawCandidate], int]:
    async with sem:
        if spec.steam_appid is not None:
            cands, skipped = await collect_steam_candidates(http, spec, steam_info, cfg)
        else:
            cands, skipped = await collect_non_steam_candidates(http, spec, cfg)
    return spec.slug, cands, skipped


async def _process_game_candidates(
    http: PoliteHttpClient,
    spec: GameSpec,
    candidates: list[RawCandidate],
    dedup: GlobalDeduplicator,
    staging_dir: Path,
    cfg: PipelineConfig,
    rejections: Counter[str],
) -> list[ProcessedImage]:
    """Download, validate, and globally deduplicate images for a single game."""
    target = cfg.target_per_ood if spec.is_ood else cfg.target_per_class
    accepted: list[ProcessedImage] = []
    game_stage = staging_dir / ("ood" if spec.is_ood else "train") / spec.slug
    game_stage.mkdir(parents=True, exist_ok=True)

    # Process candidates in bounded waves so we stop promptly once target clean images are reached
    batch_size = max(cfg.download_concurrency * 2, 32)
    idx = 0
    while idx < len(candidates) and len(accepted) < target:
        remaining_needed = target - len(accepted)
        wave_len = min(len(candidates) - idx, max(batch_size, int(remaining_needed * 1.25) + 4))
        wave = candidates[idx : idx + wave_len]
        idx += wave_len

        results = await asyncio.gather(*(_download_and_process_one(http, c, cfg) for c in wave))
        for proc_img, err_reason in results:
            if len(accepted) >= target:
                break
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
    limit_train_games: int | None = None,
    limit_ood_games: int | None = None,
) -> dict[str, object]:
    """Execute the full dataset build pipeline and return summary stats."""
    t0 = time.monotonic()
    cfg.dataset_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = cfg.dataset_dir / "_staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    rejections: Counter[str] = Counter()
    excluded_candidates: list[dict[str, object]] = list(DOCUMENTED_EXCLUDED_NON_STEAM)
    dedup = GlobalDeduplicator(max_hamming=cfg.phash_max_hamming)

    kept_train: dict[str, tuple[GameSpec, list[ProcessedImage]]] = {}
    kept_ood: dict[str, tuple[GameSpec, list[ProcessedImage]]] = {}

    async with PoliteHttpClient(cfg) as http:
        logger.info("Resolving catalog via live Steam Charts + Steam Store appdetails...")
        train_specs, ood_specs, steam_info, catalog_excluded = await resolve_candidate_catalog(http, cfg)
        excluded_candidates.extend(catalog_excluded)

        if limit_train_games is not None:
            train_specs = train_specs[:limit_train_games]
        if limit_ood_games is not None:
            ood_specs = ood_specs[:limit_ood_games]

        logger.info(
            "Phase 1: discovering candidate URLs for %d training classes and %d OOD games...",
            len(train_specs),
            len(ood_specs),
        )
        all_specs = [*train_specs, *ood_specs]
        disc_sem = asyncio.Semaphore(cfg.html_concurrency)
        disc_results = await asyncio.gather(
            *(
                _collect_candidates_for_spec(
                    http,
                    spec,
                    steam_info.get(spec.steam_appid) if spec.steam_appid is not None else None,
                    cfg,
                    disc_sem,
                )
                for spec in all_specs
            )
        )
        candidates_by_slug: dict[str, list[RawCandidate]] = {}
        total_cands = 0
        for slug, cands, cap_skipped in disc_results:
            candidates_by_slug[slug] = cands
            total_cands += len(cands)
            if cap_skipped:
                rejections["author_cap"] += cap_skipped
        logger.info(
            "Phase 1 complete in %.1fs: %d candidate URLs across %d games",
            time.monotonic() - t0,
            total_cands,
            len(all_specs),
        )

        # Phase 2: download, hygiene filter, and globally deduplicate in deterministic game order
        logger.info(
            "Phase 2: downloading & cleaning (target=%d/class, min=%d/class, target=%d/ood)...",
            cfg.target_per_class,
            cfg.min_per_class,
            cfg.target_per_ood,
        )
        train_bar = tqdm(train_specs, desc="Training classes", unit="game")
        for idx_g, spec in enumerate(train_bar, start=1):
            train_bar.set_postfix_str(spec.slug)
            imgs = await _process_game_candidates(
                http, spec, candidates_by_slug.get(spec.slug, []), dedup, staging_dir, cfg, rejections
            )
            if idx_g % 10 == 0 or idx_g == len(train_specs):
                logger.info(
                    "Train progress %d/%d (%s: %d kept, global unique=%d)",
                    idx_g,
                    len(train_specs),
                    spec.slug,
                    len(imgs),
                    dedup.count,
                )
            if len(imgs) < cfg.min_per_class:
                reason = (
                    f"Only {len(imgs)} clean deduplicated gameplay images collected "
                    f"(minimum required: {cfg.min_per_class})"
                )
                logger.warning("Dropping training class '%s': %s", spec.slug, reason)
                excluded_candidates.append(
                    {
                        "slug": spec.slug,
                        "name": spec.name,
                        "steam_appid": spec.steam_appid,
                        "reason": reason,
                    }
                )
                continue
            unique_groups = {x.group_id for x in imgs}
            if len(unique_groups) < 3:
                reason = f"Only {len(unique_groups)} distinct group_ids (need >= 3 for grouped split)"
                logger.warning("Dropping training class '%s': %s", spec.slug, reason)
                excluded_candidates.append(
                    {
                        "slug": spec.slug,
                        "name": spec.name,
                        "steam_appid": spec.steam_appid,
                        "reason": reason,
                    }
                )
                continue
            kept_train[spec.slug] = (spec, imgs[: cfg.max_per_class])

        # 2b. Process all OOD games (deduplicated against all training images AND each other)
        ood_bar = tqdm(ood_specs, desc="OOD games", unit="game")
        for idx_o, spec in enumerate(ood_bar, start=1):
            ood_bar.set_postfix_str(spec.slug)
            imgs = await _process_game_candidates(
                http, spec, candidates_by_slug.get(spec.slug, []), dedup, staging_dir, cfg, rejections
            )
            if idx_o % 5 == 0 or idx_o == len(ood_specs):
                logger.info(
                    "OOD progress %d/%d (%s: %d kept, global unique=%d)",
                    idx_o,
                    len(ood_specs),
                    spec.slug,
                    len(imgs),
                    dedup.count,
                )
            if len(imgs) < cfg.min_per_ood:
                reason = (
                    f"Only {len(imgs)} clean deduplicated OOD images collected "
                    f"(minimum required: {cfg.min_per_ood})"
                )
                logger.warning("Dropping OOD game '%s': %s", spec.slug, reason)
                excluded_candidates.append(
                    {
                        "slug": spec.slug,
                        "name": spec.name,
                        "steam_appid": spec.steam_appid,
                        "reason": reason,
                    }
                )
                continue
            kept_ood[spec.slug] = (spec, imgs[: cfg.max_per_ood])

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
            shutil.move(str(staged_path), str(class_dir / f"{item.id}.jpg"))

        grouped_splits = split_class_grouped(imgs, slug, cfg)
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
            shutil.move(str(staged_path), str(ood_dir / f"{item.id}.jpg"))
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
                count=len(imgs),
            )
        )
        per_ood_stats[slug] = len(imgs)

    # Remove staging directory completely
    shutil.rmtree(staging_dir, ignore_errors=True)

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

    return stats
