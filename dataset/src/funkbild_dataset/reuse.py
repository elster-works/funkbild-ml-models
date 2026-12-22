"""Extend a previous snapshot without reassigning held-out images or uploaders."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from funkbild_dataset.config import PipelineConfig
from funkbild_dataset.dedup import GlobalDeduplicator
from funkbild_dataset.models import GameSpec, ManifestRecord, ProcessedImage


def stage_base_images(
    base_dir: Path,
    staging_dir: Path,
    specs: list[GameSpec],
    dedup: GlobalDeduplicator,
) -> dict[str, list[ProcessedImage]]:
    """Copy matching classes and register every retained image before collecting any new ones."""
    by_slug = {s.slug: s for s in specs}
    staged: dict[str, list[ProcessedImage]] = defaultdict(list)
    group_splits: dict[tuple[str, str], str] = {}
    with (base_dir / "manifest.jsonl").open(encoding="utf-8") as manifest:
        for line in manifest:
            rec = ManifestRecord.model_validate_json(line)
            spec = by_slug.get(rec.slug)
            if spec is None or spec.is_ood != (rec.split == "ood"):
                continue
            if rec.steam_appid != spec.steam_appid:
                raise ValueError(f"Base dataset Steam AppID changed for {rec.slug}")
            if group_splits.setdefault((rec.slug, rec.group_id), rec.split) != rec.split:
                raise ValueError(f"Base dataset group crosses splits for {rec.slug}: {rec.group_id}")
            root = "ood_images" if spec.is_ood else "images"
            if rec.rel_path != f"{root}/{spec.slug}/{rec.id}.jpg":
                raise ValueError(f"Unexpected base image path: {rec.rel_path}")
            src = base_dir / rec.rel_path
            sha256 = hashlib.sha256(src.read_bytes()).hexdigest()
            if sha256[:16] != rec.id:
                raise ValueError(f"Base image hash mismatch: {src}")
            image = ProcessedImage(
                id=rec.id,
                sha256=sha256,
                phash_hex=rec.phash,
                phash_int=int(rec.phash, 16),
                width=rec.width,
                height=rec.height,
                jpeg_bytes=b"",
                slug=spec.slug,
                name=spec.name,
                steam_appid=spec.steam_appid,
                is_ood=spec.is_ood,
                source=rec.source,
                group_id=rec.group_id,
                split=rec.split,
            )
            if reason := dedup.try_add(image):
                raise ValueError(f"Rejected image in base dataset ({reason}): {src}")
            dest = staging_dir / ("ood" if spec.is_ood else "train") / spec.slug / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            staged[rec.slug].append(image)
    return dict(staged)


def prepare_progress(
    staging_dir: Path, cfg: PipelineConfig, specs: list[GameSpec], base_dir: Path | None, resume: bool
) -> Path:
    """Bind the saved games to the exact collection order, filters and original splits."""
    progress = staging_dir / "progress"
    settings = progress / "_settings.json"
    base_hash = None
    if base_dir is not None:
        base_hash = hashlib.sha256((base_dir / "manifest.jsonl").read_bytes()).hexdigest()
    signature = json.dumps(
        {"config": asdict(cfg), "games": [asdict(spec) for spec in specs], "base": base_hash},
        sort_keys=True,
        default=str,
    )
    if resume:
        if not settings.is_file() or settings.read_text() != signature:
            raise ValueError("No matching collection to resume. Check the original catalog, base and settings.")
    else:
        progress.mkdir(parents=True, exist_ok=True)
        settings.write_text(signature)
    return progress


def save_game_progress(path: Path, images: list[ProcessedImage], rejections: Counter[str]) -> None:
    """Commit a complete game atomically, retaining group IDs but no signed URLs."""
    rows = []
    for image in images:
        row = asdict(image)
        del row["jpeg_bytes"]
        rows.append(row)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({"images": rows, "rejections": rejections}))
    temp.replace(path)


def restore_game_progress(
    path: Path, spec: GameSpec, dedup: GlobalDeduplicator
) -> tuple[list[ProcessedImage], Counter[str]]:
    """Replay new images in collection order to restore the global duplicate index."""
    saved = json.loads(path.read_text())
    folder = path.parent.parent / ("ood" if spec.is_ood else "train") / spec.slug
    images = []
    for row in saved["images"]:
        image = ProcessedImage(**row, jpeg_bytes=b"")
        if image.slug != spec.slug or image.id != image.sha256[:16] or not re.fullmatch("[0-9a-f]{16}", image.id):
            raise ValueError(f"Invalid staged image in {path}")
        src = folder / f"{image.id}.jpg"
        if hashlib.sha256(src.read_bytes()).hexdigest() != image.sha256:
            raise ValueError(f"Staged image hash mismatch: {src}")
        if reason := dedup.try_add(image):
            raise ValueError(f"Rejected image in saved progress ({reason}): {src}")
        images.append(image)
    return images, Counter(saved["rejections"])
