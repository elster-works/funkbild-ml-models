"""Strict dataset verification asserting schema conformance, image integrity, and zero leakage."""

from __future__ import annotations

import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from funkbild_dataset import config
from funkbild_dataset.catalog import exclusion_reason
from funkbild_dataset.config import PipelineConfig
from funkbild_dataset.dedup import _popcount_uint64
from funkbild_dataset.hygiene import compute_phash
from funkbild_dataset.models import DatasetCatalog, GameSpec, ManifestRecord


@dataclass
class VerificationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: dict[str, object] = field(default_factory=dict)


def _read_jsonl(path: Path) -> list[ManifestRecord]:
    records: list[ManifestRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                records.append(ManifestRecord.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"{path}:{line_no}: invalid ManifestRecord: {exc}") from exc
    return records


def _candidate_groups(hashes: np.ndarray, max_hamming: int) -> Iterator[np.ndarray]:
    """Every pair within d bits shares at least one of d+1 disjoint bands."""
    # Sorting pays off on large datasets. Very narrow bands have too many collisions.
    if len(hashes) < 8192 or not 3 <= max_hamming <= 8:
        yield np.arange(len(hashes))
        return
    bands = max_hamming + 1
    for band in range(bands):
        start = 64 * band // bands
        end = 64 * (band + 1) // bands
        keys = (hashes >> start) & ((1 << (end - start)) - 1)
        order = np.argsort(keys, kind="stable")
        ordered = keys[order]
        boundaries = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
        for group in np.split(order, boundaries):
            if len(group) > 1:
                yield group


def _check_global_phash_leakage(
    hashes: np.ndarray,
    rel_paths: list[str],
    max_hamming: int,
    block_size: int = 1024,
) -> list[tuple[str, str, int]]:
    """Check exact 64-bit distances in bounded blocks. Report up to 20 distinct pairs."""
    violations: list[tuple[str, str, int]] = []
    seen: set[tuple[int, int]] = set()
    for indices in _candidate_groups(hashes, max_hamming):
        group = hashes[indices]
        for i in range(0, len(group), block_size):
            hi = group[i : i + block_size]
            for j in range(i, len(group), block_size):
                hj = group[j : j + block_size]
                dist = _popcount_uint64(hi[:, None] ^ hj[None, :])
                if i == j:
                    np.fill_diagonal(dist, 65)
                if int(dist.min()) > max_hamming:
                    continue
                matches = dist <= max_hamming
                if i == j:
                    matches = np.triu(matches, k=1)
                rows, cols = np.nonzero(matches)
                for r, c in zip(rows[:20], cols[:20], strict=True):
                    a, b = int(indices[i + r]), int(indices[j + c])
                    if (a, b) in seen:
                        continue
                    seen.add((a, b))
                    violations.append((rel_paths[a], rel_paths[b], int(dist[r, c])))
                    if len(violations) == 20:
                        return violations
    return violations


def verify_dataset(
    dataset_dir: Path,
    bundle_path: Path | None = None,
    cfg: PipelineConfig | None = None,
    *,
    enforce_scale_bounds: bool = True,
    base_dataset: Path | None = None,
) -> VerificationReport:
    """Verify every schema, image, leakage, balance, and tar bundle invariant."""
    cfg = cfg or PipelineConfig.default()
    errors: list[str] = []
    warnings: list[str] = []

    catalog_path = dataset_dir / "catalog.json"
    manifest_path = dataset_dir / "manifest.jsonl"
    stats_path = dataset_dir / "stats.json"
    splits_dir = dataset_dir / "splits"

    for req in (
        catalog_path,
        manifest_path,
        stats_path,
        splits_dir / "train.jsonl",
        splits_dir / "val.jsonl",
        splits_dir / "test.jsonl",
        splits_dir / "ood.jsonl",
    ):
        if not req.is_file():
            errors.append(f"Missing required file: {req}")

    if errors:
        return VerificationReport(ok=False, errors=errors)

    # 1. Validate catalog.json
    try:
        catalog = DatasetCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return VerificationReport(ok=False, errors=[f"Invalid catalog.json: {exc}"])

    if catalog.version != 1:
        errors.append(f"Expected catalog.version == 1, got {catalog.version}")

    # Contiguous indices 0..N-1
    expected_indices = list(range(len(catalog.classes)))
    actual_indices = [c.index for c in catalog.classes]
    if actual_indices != expected_indices:
        errors.append(f"Class indices are not contiguous 0..{len(catalog.classes) - 1}: {actual_indices[:10]}")

    class_by_slug = {c.slug: c for c in catalog.classes}
    ood_by_slug = {g.slug: g for g in catalog.ood_games}
    grid_ids: set[int] = set()
    for game in (*catalog.classes, *catalog.ood_games):
        spec = GameSpec(game.slug, game.name, game.steam_appid, tuple(getattr(game, "aliases", ())))
        if reason := exclusion_reason(spec):
            errors.append(f"Excluded catalog entry '{game.slug}': {reason}")
        if game.steamgriddb_id is not None:
            if game.steamgriddb_id in grid_ids:
                errors.append(f"Duplicate SteamGridDB ID: {game.steamgriddb_id}")
            grid_ids.add(game.steamgriddb_id)
    if len(class_by_slug) != len(catalog.classes):
        errors.append("Duplicate slugs found in catalog.classes")
    if len(ood_by_slug) != len(catalog.ood_games):
        errors.append("Duplicate slugs found in catalog.ood_games")
    overlap_slugs = set(class_by_slug) & set(ood_by_slug)
    if overlap_slugs:
        errors.append(f"Slugs appear in both classes and ood_games: {sorted(overlap_slugs)}")

    # Validate stats.json parses cleanly
    try:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return VerificationReport(ok=False, errors=[f"Invalid stats.json: {exc}"])

    # 2. Load manifest and splits
    try:
        manifest_records = _read_jsonl(manifest_path)
        split_map: dict[str, list[ManifestRecord]] = {
            name: _read_jsonl(splits_dir / f"{name}.jsonl") for name in ("train", "val", "test", "ood")
        }
    except ValueError as exc:
        return VerificationReport(ok=False, errors=[str(exc)])

    # Check manifest == exact union of splits
    split_union = split_map["train"] + split_map["val"] + split_map["test"] + split_map["ood"]
    if len(manifest_records) != len(split_union):
        errors.append(f"manifest.jsonl has {len(manifest_records)} records, splits sum to {len(split_union)}")
    else:
        manifest_by_id = {r.id: r for r in manifest_records}
        union_by_id = {r.id: r for r in split_union}
        if len(manifest_by_id) != len(manifest_records):
            errors.append("Duplicate record IDs found in manifest.jsonl")
        if manifest_by_id != union_by_id:
            errors.append("manifest.jsonl records do not match exact union of splits/*.jsonl")

    # Check split labels inside each split file
    for split_name, recs in split_map.items():
        for rec in recs:
            if rec.split != split_name:
                errors.append(f"Record {rec.id} in splits/{split_name}.jsonl has split='{rec.split}'")

    # Class indices can move as new titles are inserted. Every previously known
    # image, uploader and split assignment must survive an expansion unchanged.
    retained: Counter[str] = Counter()
    if base_dataset is not None:
        by_id = {r.id: r for r in manifest_records}
        try:
            for previous in _read_jsonl(base_dataset / "manifest.jsonl"):
                if previous.split == "ood":
                    continue  # Previously unknown games can now be supported.
                current = by_id.get(previous.id)
                if current is None or current != previous.model_copy(
                    update={"class_index": current.class_index, "name": current.name}
                ):
                    errors.append(f"Missing or reassigned base {previous.split} image: {previous.rel_path}")
                else:
                    retained[previous.split] += 1
        except (OSError, ValueError) as exc:
            errors.append(f"Cannot check base dataset: {exc}")

    # 3. Validate every image on disk + collect hashes and group IDs
    seen_rel_paths: set[str] = set()
    seen_sha256: dict[str, str] = {}
    phash_ints: list[int] = []
    phash_paths: list[str] = []

    class_split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    class_source_counts: dict[str, Counter[str]] = defaultdict(Counter)
    class_split_groups: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"train": set(), "val": set(), "test": set()}
    )
    ood_counts: Counter[str] = Counter()
    uploader_counts: Counter[tuple[str, str]] = Counter()

    for rec in manifest_records:
        if rec.id in config.NON_GAME_FRAME_IDS:
            errors.append(f"Excluded non-game frame in {rec.split}: {rec.id}")
        root = "ood_images" if rec.split == "ood" else "images"
        if rec.rel_path != f"{root}/{rec.slug}/{rec.id}.jpg":
            errors.append(f"Image path does not match slug and ID: {rec.rel_path}")
            continue
        if rec.rel_path in seen_rel_paths:
            errors.append(f"Duplicate rel_path in manifest: {rec.rel_path}")
            continue
        seen_rel_paths.add(rec.rel_path)

        if rec.source in {"steam_community", "twitch", "medal"}:
            cap = cfg.max_per_author_ood if rec.split == "ood" else cfg.max_per_author_train
            group = (rec.slug, rec.group_id)
            uploader_counts[group] += 1
            if uploader_counts[group] == cap + 1:
                errors.append(f"Uploader cap exceeded for {group}: maximum {cap}")
        if rec.source == "steam_store" and rec.split != "train":
            errors.append(f"Store screenshot in {rec.split}: {rec.rel_path}")

        if rec.split == "ood":
            if rec.class_index != -1:
                errors.append(f"OOD record {rec.id} has class_index={rec.class_index}, expected -1")
            if rec.slug not in ood_by_slug:
                errors.append(f"OOD record {rec.id} references unknown slug '{rec.slug}'")
            else:
                ood_counts[rec.slug] += 1
                game = ood_by_slug[rec.slug]
                if rec.name != game.name or rec.steam_appid != game.steam_appid:
                    errors.append(f"OOD record {rec.id} title or Steam AppID differs from catalog")
        else:
            if rec.slug not in class_by_slug:
                errors.append(f"Record {rec.id} references unknown class slug '{rec.slug}'")
            else:
                c = class_by_slug[rec.slug]
                if rec.class_index != c.index:
                    errors.append(f"Record {rec.id} class_index={rec.class_index} != catalog index={c.index}")
                if rec.name != c.name:
                    errors.append(f"Record {rec.id} name='{rec.name}' != catalog name='{c.name}'")
                if rec.steam_appid != c.steam_appid:
                    errors.append(f"Record {rec.id} Steam AppID differs from catalog")
                class_split_counts[rec.slug][rec.split] += 1
                class_source_counts[rec.slug][rec.source] += 1
                class_split_groups[rec.slug][rec.split].add(rec.group_id)

        img_path = dataset_dir / rec.rel_path
        if not img_path.is_file():
            errors.append(f"Missing image file on disk: {img_path}")
            continue

        raw = img_path.read_bytes()
        sha256 = hashlib.sha256(raw).hexdigest()
        if rec.id != sha256[:16]:
            errors.append(f"Image ID differs from saved JPEG SHA-256: {rec.rel_path}")
        if sha256 in seen_sha256:
            errors.append(f"Duplicate SHA-256 on disk: {rec.rel_path} == {seen_sha256[sha256]}")
        else:
            seen_sha256[sha256] = rec.rel_path

        try:
            with Image.open(img_path) as im:
                im.load()
                if im.format != "JPEG":
                    errors.append(f"{rec.rel_path}: expected JPEG format, got {im.format}")
                if im.mode != "RGB":
                    errors.append(f"{rec.rel_path}: expected RGB mode, got {im.mode}")
                w, h = im.size
                if w != rec.width or h != rec.height:
                    errors.append(f"{rec.rel_path}: disk size {w}x{h} != manifest {rec.width}x{rec.height}")
                if max(w, h) > cfg.max_post_long_side or min(w, h) < cfg.min_post_short_side:
                    errors.append(
                        f"{rec.rel_path}: dimensions {w}x{h} violate "
                        f"[{cfg.min_post_short_side}, {cfg.max_post_long_side}]"
                    )
                ratio = w / h
                if ratio < cfg.min_aspect_ratio or ratio > cfg.max_aspect_ratio:
                    errors.append(
                        f"{rec.rel_path}: aspect ratio {ratio:.3f} outside "
                        f"[{cfg.min_aspect_ratio}, {cfg.max_aspect_ratio}]"
                    )
                actual_phash_hex, actual_phash_int = compute_phash(im)
                if actual_phash_hex != rec.phash:
                    errors.append(f"{rec.rel_path}: disk phash {actual_phash_hex} != manifest {rec.phash}")
                phash_ints.append(actual_phash_int)
                phash_paths.append(rec.rel_path)
        except Exception as exc:
            errors.append(f"Failed to decode {rec.rel_path}: {exc}")

    # 4. Check for orphan image files on disk
    disk_images: set[str] = set()
    for folder in ("images", "ood_images"):
        root = dataset_dir / folder
        if root.is_dir():
            for p in root.rglob("*"):
                if p.is_file():
                    disk_images.add(p.relative_to(dataset_dir).as_posix())
    orphans = disk_images - seen_rel_paths
    if orphans:
        errors.append(f"Found {len(orphans)} orphan files on disk not in manifest (e.g. {sorted(orphans)[:3]})")

    # 5. Global perceptual hash leakage check (exact all-pairs Hamming <= phash_max_hamming)
    phash_violations = _check_global_phash_leakage(
        np.array(phash_ints, dtype=np.uint64),
        phash_paths,
        max_hamming=cfg.phash_max_hamming,
    )
    for a, b, dist in phash_violations:
        errors.append(f"pHash near-duplicate leakage (Hamming={dist} <= {cfg.phash_max_hamming}): {a} <-> {b}")

    # 6. Check group_id leakage across splits + catalog count consistency + class balance
    per_class_totals: list[int] = []
    for c in catalog.classes:
        sc = class_split_counts[c.slug]
        total = sc["train"] + sc["val"] + sc["test"]
        per_class_totals.append(total)

        if dict(class_source_counts[c.slug]) != c.source_counts:
            errors.append(
                f"catalog.json source_counts mismatch for '{c.slug}': "
                f"catalog={c.source_counts} vs manifest={dict(class_source_counts[c.slug])}"
            )
        if sc["train"] == 0 or sc["val"] == 0 or sc["test"] == 0:
            errors.append(
                f"Class '{c.slug}' has empty split: train={sc['train']} val={sc['val']} test={sc['test']}"
            )
        if enforce_scale_bounds and total < cfg.min_per_class:
            errors.append(f"Class '{c.slug}' has only {total} images (minimum: {cfg.min_per_class})")
        if enforce_scale_bounds and total > cfg.max_per_class:
            errors.append(f"Class '{c.slug}' has {total} images (maximum: {cfg.max_per_class})")

        g_train = class_split_groups[c.slug]["train"]
        g_val = class_split_groups[c.slug]["val"]
        g_test = class_split_groups[c.slug]["test"]
        if g_train & g_val:
            errors.append(f"group_id leakage train<->val in '{c.slug}': {sorted(g_train & g_val)[:3]}")
        if g_train & g_test:
            errors.append(f"group_id leakage train<->test in '{c.slug}': {sorted(g_train & g_test)[:3]}")
        if g_val & g_test:
            errors.append(f"group_id leakage val<->test in '{c.slug}': {sorted(g_val & g_test)[:3]}")

    for g in catalog.ood_games:
        cnt = ood_counts[g.slug]
        if cnt != g.count:
            errors.append(f"catalog.json OOD count mismatch for '{g.slug}': catalog={g.count} vs manifest={cnt}")
        if enforce_scale_bounds and cnt < cfg.min_per_ood:
            errors.append(f"OOD game '{g.slug}' has only {cnt} images (minimum: {cfg.min_per_ood})")
        if enforce_scale_bounds and cnt > cfg.max_per_ood:
            errors.append(f"OOD game '{g.slug}' has {cnt} images (maximum: {cfg.max_per_ood})")

    if enforce_scale_bounds:
        if not (cfg.min_classes <= len(catalog.classes) <= cfg.max_classes):
            errors.append(
                f"Training class count {len(catalog.classes)} outside target [{cfg.min_classes}, {cfg.max_classes}]"
            )
        if not (cfg.min_ood_games <= len(catalog.ood_games) <= cfg.max_ood_games):
            errors.append(
                f"OOD game count {len(catalog.ood_games)} outside target [{cfg.min_ood_games}, {cfg.max_ood_games}]"
            )

    # 7. Validate dataset_bundle.tar archive if provided
    bundle_info: dict[str, object] = {}
    if bundle_path is not None:
        if not bundle_path.is_file():
            errors.append(f"Missing dataset bundle tar archive: {bundle_path}")
        else:
            try:
                metadata = {
                    "catalog.json",
                    "manifest.jsonl",
                    "stats.json",
                    "splits/train.jsonl",
                    "splits/val.jsonl",
                    "splits/test.jsonl",
                    "splits/ood.jsonl",
                }
                expected_members = metadata | seen_rel_paths
                members: set[str] = set()
                with tarfile.open(bundle_path, mode="r") as tf:
                    for member in tf:
                        name = member.name
                        if not member.isfile() or name in members:
                            errors.append(f"Duplicate or non-file tar member: {name}")
                            continue
                        members.add(name)
                        if name not in expected_members:
                            continue
                        with tf.extractfile(member) as content:
                            if name == "stats.json":
                                # The final archive size is recorded on disk after packing.
                                packed = json.load(content)
                                packed.pop("bundle", None)
                                same = packed == {k: v for k, v in stats.items() if k != "bundle"}
                            elif name in metadata:
                                with (dataset_dir / name).open("rb") as source:
                                    same = (
                                        hashlib.file_digest(content, "sha256").digest()
                                        == hashlib.file_digest(source, "sha256").digest()
                                    )
                            else:
                                digest = hashlib.file_digest(content, "sha256").hexdigest()
                                same = seen_sha256.get(digest) == name
                        if not same:
                            errors.append(f"Archive content differs from verified dataset: {name}")
                missing = expected_members - members
                extra = members - expected_members
                if missing:
                    errors.append(
                        f"dataset_bundle.tar missing {len(missing)} expected files (e.g. {sorted(missing)[:3]})"
                    )
                if extra:
                    errors.append(
                        f"dataset_bundle.tar has {len(extra)} unexpected extra files (e.g. {sorted(extra)[:3]})"
                    )
                bundle_info = {
                    "path": str(bundle_path),
                    "members": len(members),
                    "size_bytes": bundle_path.stat().st_size,
                    "size_mb": round(bundle_path.stat().st_size / (1024 * 1024), 2),
                }
            except Exception as exc:
                errors.append(f"Failed to read tar bundle {bundle_path}: {exc}")

    summary = {
        "num_classes": len(catalog.classes),
        "num_ood_games": len(catalog.ood_games),
        "splits": {k: len(v) for k, v in split_map.items()},
        "total_images": len(manifest_records),
        "min_per_class": min(per_class_totals) if per_class_totals else 0,
        "median_per_class": float(np.median(per_class_totals)) if per_class_totals else 0.0,
        "max_per_class": max(per_class_totals) if per_class_totals else 0,
        "unique_sha256": len(seen_sha256),
        "phash_violations": len(phash_violations),
        "bundle": bundle_info,
    }
    if base_dataset is not None:
        summary["retained_base_splits"] = dict(retained)
    return VerificationReport(ok=len(errors) == 0, errors=errors, warnings=warnings, summary=summary)
