"""Strict dataset verification asserting schema conformance, image integrity, and zero leakage."""

from __future__ import annotations

import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from alloy_dataset.config import PipelineConfig
from alloy_dataset.dedup import _popcount_uint64
from alloy_dataset.hygiene import compute_phash
from alloy_dataset.models import DatasetCatalog, ManifestRecord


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


def _check_global_phash_leakage(
    hashes: np.ndarray,
    rel_paths: list[str],
    max_hamming: int,
    block_size: int = 1024,
) -> list[tuple[str, str, int]]:
    """Exact all-pairs Hamming distance check over uint64 pHashes in memory-bounded blocks."""
    n = len(hashes)
    violations: list[tuple[str, str, int]] = []
    for i in range(0, n, block_size):
        hi = hashes[i : i + block_size]
        # Compare block i against all blocks j >= i
        for j in range(i, n, block_size):
            hj = hashes[j : j + block_size]
            xor_mat = hi[:, None] ^ hj[None, :]
            dist_mat = _popcount_uint64(xor_mat)
            if i == j:
                # Ignore diagonal and lower triangle
                tri_i, tri_j = np.triu_indices(len(hi), k=1)
                hits = np.where(dist_mat[tri_i, tri_j] <= max_hamming)[0]
                for idx in hits[:20]:
                    a = i + int(tri_i[idx])
                    b = j + int(tri_j[idx])
                    violations.append((rel_paths[a], rel_paths[b], int(dist_mat[tri_i[idx], tri_j[idx]])))
            else:
                rows, cols = np.where(dist_mat <= max_hamming)
                for r, c in zip(rows[:20], cols[:20], strict=True):
                    a = i + int(r)
                    b = j + int(c)
                    violations.append((rel_paths[a], rel_paths[b], int(dist_mat[r, c])))
            if len(violations) >= 20:
                return violations
    return violations


def verify_dataset(
    dataset_dir: Path,
    bundle_path: Path | None = None,
    cfg: PipelineConfig | None = None,
    *,
    enforce_scale_bounds: bool = True,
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
    if len(class_by_slug) != len(catalog.classes):
        errors.append("Duplicate slugs found in catalog.classes")
    if len(ood_by_slug) != len(catalog.ood_games):
        errors.append("Duplicate slugs found in catalog.ood_games")
    overlap_slugs = set(class_by_slug) & set(ood_by_slug)
    if overlap_slugs:
        errors.append(f"Slugs appear in both classes and ood_games: {sorted(overlap_slugs)}")

    # Validate stats.json parses cleanly
    try:
        json.loads(stats_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"Invalid stats.json: {exc}")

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

    for rec in manifest_records:
        if rec.rel_path in seen_rel_paths:
            errors.append(f"Duplicate rel_path in manifest: {rec.rel_path}")
            continue
        seen_rel_paths.add(rec.rel_path)

        if rec.split == "ood":
            if rec.class_index != -1:
                errors.append(f"OOD record {rec.id} has class_index={rec.class_index}, expected -1")
            if not rec.rel_path.startswith("ood_images/"):
                errors.append(f"OOD record {rec.id} rel_path must start with ood_images/: {rec.rel_path}")
            if rec.slug not in ood_by_slug:
                errors.append(f"OOD record {rec.id} references unknown slug '{rec.slug}'")
            else:
                ood_counts[rec.slug] += 1
        else:
            if not rec.rel_path.startswith("images/"):
                errors.append(f"Train/eval record {rec.id} rel_path must start with images/: {rec.rel_path}")
            if rec.slug not in class_by_slug:
                errors.append(f"Record {rec.id} references unknown class slug '{rec.slug}'")
            else:
                c = class_by_slug[rec.slug]
                if rec.class_index != c.index:
                    errors.append(f"Record {rec.id} class_index={rec.class_index} != catalog index={c.index}")
                if rec.name != c.name:
                    errors.append(f"Record {rec.id} name='{rec.name}' != catalog name='{c.name}'")
                class_split_counts[rec.slug][rec.split] += 1
                class_source_counts[rec.slug][rec.source] += 1
                class_split_groups[rec.slug][rec.split].add(rec.group_id)

        img_path = dataset_dir / rec.rel_path
        if not img_path.is_file():
            errors.append(f"Missing image file on disk: {img_path}")
            continue

        raw = img_path.read_bytes()
        sha256 = hashlib.sha256(raw).hexdigest()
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
                with tarfile.open(bundle_path, mode="r") as tf:
                    members = {m.name for m in tf.getmembers() if m.isfile()}
                expected_members = {
                    "catalog.json",
                    "manifest.jsonl",
                    "stats.json",
                    "splits/train.jsonl",
                    "splits/val.jsonl",
                    "splits/test.jsonl",
                    "splits/ood.jsonl",
                    *seen_rel_paths,
                }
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
    return VerificationReport(ok=len(errors) == 0, errors=errors, warnings=warnings, summary=summary)
