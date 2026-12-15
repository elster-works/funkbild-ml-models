"""Deterministic tar bundle packaging for Google Colab upload."""

from __future__ import annotations

import tarfile
from pathlib import Path

REQUIRED_TOP_LEVEL_FILES = (
    "catalog.json",
    "manifest.jsonl",
    "stats.json",
)
REQUIRED_SPLIT_FILES = (
    "splits/train.jsonl",
    "splits/val.jsonl",
    "splits/test.jsonl",
    "splits/ood.jsonl",
)


def pack_dataset_bundle(dataset_dir: Path, bundle_path: Path) -> tuple[int, int]:
    """Create dataset_bundle.tar containing all files relative to dataset_dir.

    Returns (file_count, bundle_size_bytes).
    """
    dataset_dir = dataset_dir.resolve()
    bundle_path = bundle_path.resolve()
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    for rel in (*REQUIRED_TOP_LEVEL_FILES, *REQUIRED_SPLIT_FILES):
        p = dataset_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Required dataset artifact missing before bundling: {p}")

    # Collect files deterministically: metadata first, then splits, then images, then ood_images
    files_to_pack: list[Path] = []
    for rel in (*REQUIRED_TOP_LEVEL_FILES, *REQUIRED_SPLIT_FILES):
        files_to_pack.append(dataset_dir / rel)

    for subdir_name in ("images", "ood_images"):
        subdir = dataset_dir / subdir_name
        if subdir.is_dir():
            files_to_pack.extend(sorted(p for p in subdir.rglob("*.jpg") if p.is_file()))

    tmp_bundle = bundle_path.with_suffix(".tar.tmp")
    with tarfile.open(tmp_bundle, mode="w") as tf:
        for file_path in files_to_pack:
            arcname = file_path.relative_to(dataset_dir).as_posix()
            # Only ship the dataset bytes. Host ownership and fractional mtimes
            # otherwise add a PAX header per image and change the archive hash.
            entry = tarfile.TarInfo(arcname)
            entry.size = file_path.stat().st_size
            with file_path.open("rb") as src:
                tf.addfile(entry, src)
    tmp_bundle.replace(bundle_path)

    return len(files_to_pack), bundle_path.stat().st_size
