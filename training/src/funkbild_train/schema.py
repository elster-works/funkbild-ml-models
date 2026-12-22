"""Shared dataset and model-bundle contracts matching SPEC.md."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

ResizeMode = Literal["direct", "letterbox"]
InterpolationMode = Literal["bicubic", "bilinear"]

SCHEMA_VERSION = 1
DEFAULT_MODEL_NAME = "funkbild-game-v1"


@dataclass(frozen=True)
class GameClass:
    index: int
    slug: str
    name: str
    steam_appid: int | None = None
    aliases: list[str] = field(default_factory=list)
    source_counts: dict[str, int] = field(default_factory=dict)
    steamgriddb_id: int | None = None

    def to_label_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "index": self.index,
            "slug": self.slug,
            "name": self.name,
            "steam_appid": self.steam_appid,
            "aliases": list(self.aliases),
        }
        if self.steamgriddb_id is not None:
            entry["steamgriddb_id"] = self.steamgriddb_id
        return entry


@dataclass(frozen=True)
class OodGame:
    slug: str
    name: str
    steam_appid: int | None = None
    count: int = 0
    steamgriddb_id: int | None = None


@dataclass(frozen=True)
class DatasetCatalog:
    version: int
    created_at: str
    classes: list[GameClass]
    ood_games: list[OodGame] = field(default_factory=list)

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    def class_by_index(self, index: int) -> GameClass:
        return self.classes[index]

    @property
    def class_slugs(self) -> list[str]:
        return [c.slug for c in self.classes]

    def validate_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """A different class order silently changes the meaning of every output logit."""
        if int(checkpoint["num_classes"]) != self.num_classes:
            raise ValueError("Checkpoint and dataset have different class counts")
        # Older checkpoints predate the ordered label list and can only be checked by size.
        if "class_slugs" in checkpoint and checkpoint["class_slugs"] != self.class_slugs:
            raise ValueError("Checkpoint class slugs or order do not match catalog.json")

    def to_labels_payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "labels": [c.to_label_entry() for c in self.classes],
        }


@dataclass(frozen=True)
class SplitRecord:
    id: str
    rel_path: str
    slug: str
    name: str
    class_index: int
    steam_appid: int | None = None
    source: str = "unknown"
    group_id: str = ""
    width: int | None = None
    height: int | None = None
    phash: str | None = None
    split: str = ""


@dataclass(frozen=True)
class ModelMetricsSummary:
    val_top1: float
    test_top1: float
    test_top5: float
    test_macro_f1: float
    ood_auroc: float | None = None

    def to_dict(self) -> dict[str, float]:
        data: dict[str, float] = {
            "val_top1": round(float(self.val_top1), 6),
            "test_top1": round(float(self.test_top1), 6),
            "test_top5": round(float(self.test_top5), 6),
            "test_macro_f1": round(float(self.test_macro_f1), 6),
        }
        if self.ood_auroc is not None:
            data["ood_auroc"] = round(float(self.ood_auroc), 6)
        return data


@dataclass(frozen=True)
class ModelBundleConfig:
    schema_version: int
    model_name: str
    architecture: str
    input_size: tuple[int, int]  # (width, height)
    resize_mode: ResizeMode
    interpolation: InterpolationMode
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    temperature: float
    confidence_threshold: float
    ood_energy_threshold: float
    num_classes: int
    embedding_dim: int
    trained_at: str
    metrics: ModelMetricsSummary

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # Store [height, width] to match ONNX [batch, 3, H, W] and funkbild-ml's input_size unpacking.
        data["input_size"] = [int(self.input_size[1]), int(self.input_size[0])]
        data["mean"] = [round(float(x), 6) for x in self.mean]
        data["std"] = [round(float(x), 6) for x in self.std]
        data["temperature"] = round(float(self.temperature), 6)
        data["confidence_threshold"] = round(float(self.confidence_threshold), 6)
        data["ood_energy_threshold"] = round(float(self.ood_energy_threshold), 6)
        data["metrics"] = self.metrics.to_dict()
        return data


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_catalog(path: str | Path) -> DatasetCatalog:
    catalog_path = Path(path)
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))

    raw_classes = raw.get("classes")
    if not isinstance(raw_classes, list) or not raw_classes:
        raise ValueError(f"catalog.json at {catalog_path} must define a non-empty 'classes' list")

    seen_grid_ids: set[int] = set()

    def grid_id(entry: dict[str, Any]) -> int | None:
        value = entry.get("steamgriddb_id")
        if value is None:
            return None
        if type(value) is not int or not 0 < value < 2**31:
            raise ValueError(f"Invalid SteamGridDB ID for {entry['slug']}: {value!r}")
        if value in seen_grid_ids:
            raise ValueError(f"Duplicate SteamGridDB ID in catalog.json: {value}")
        seen_grid_ids.add(value)
        return value

    classes: list[GameClass] = []
    for entry in raw_classes:
        classes.append(
            GameClass(
                index=int(entry["index"]),
                slug=str(entry["slug"]),
                name=str(entry["name"]),
                steam_appid=None if entry.get("steam_appid") is None else int(entry["steam_appid"]),
                aliases=[str(a) for a in entry.get("aliases", [])],
                steamgriddb_id=grid_id(entry),
                source_counts={str(k): int(v) for k, v in entry.get("source_counts", {}).items()},
            )
        )

    classes.sort(key=lambda c: c.index)
    expected_indices = list(range(len(classes)))
    actual_indices = [c.index for c in classes]
    if actual_indices != expected_indices:
        raise ValueError(
            f"catalog.json class indices must be contiguous 0..{len(classes) - 1}, got {actual_indices}"
        )

    seen_slugs: set[str] = set()
    for c in classes:
        if not c.slug or c.slug in seen_slugs:
            raise ValueError(f"Duplicate or empty class slug in catalog.json: {c.slug!r}")
        seen_slugs.add(c.slug)

    ood_games: list[OodGame] = []
    for entry in raw.get("ood_games", []):
        slug = str(entry["slug"])
        if slug in seen_slugs:
            raise ValueError(f"OOD game slug collides with ID class slug: {slug!r}")
        seen_slugs.add(slug)
        ood_games.append(
            OodGame(
                slug=slug,
                name=str(entry["name"]),
                steam_appid=None if entry.get("steam_appid") is None else int(entry["steam_appid"]),
                count=int(entry.get("count", 0)),
                steamgriddb_id=grid_id(entry),
            )
        )

    return DatasetCatalog(
        version=int(raw.get("version", 1)),
        created_at=str(raw.get("created_at", "")),
        classes=classes,
        ood_games=ood_games,
    )


def load_split_records(
    path: str | Path,
    *,
    num_classes: int | None = None,
    allow_ood: bool = False,
) -> list[SplitRecord]:
    split_path = Path(path)
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    records: list[SplitRecord] = []
    with split_path.open("r", encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            class_index = int(raw["class_index"])
            if allow_ood:
                if class_index != -1 and (num_classes is not None and not (0 <= class_index < num_classes)):
                    raise ValueError(
                        f"Invalid class_index={class_index} at {split_path}:{line_num}"
                    )
            else:
                if num_classes is not None and not (0 <= class_index < num_classes):
                    raise ValueError(
                        f"Invalid class_index={class_index} (expected 0..{num_classes - 1}) "
                        f"at {split_path}:{line_num}"
                    )
            records.append(
                SplitRecord(
                    id=str(raw["id"]),
                    rel_path=str(raw["rel_path"]),
                    slug=str(raw["slug"]),
                    name=str(raw["name"]),
                    class_index=class_index,
                    steam_appid=None if raw.get("steam_appid") is None else int(raw["steam_appid"]),
                    source=str(raw.get("source", "unknown")),
                    group_id=str(raw.get("group_id") or raw["id"]),
                    width=None if raw.get("width") is None else int(raw["width"]),
                    height=None if raw.get("height") is None else int(raw["height"]),
                    phash=None if raw.get("phash") is None else str(raw["phash"]),
                    split=str(raw.get("split", split_path.stem)),
                )
            )
    return records


def write_json(path: str | Path, payload: Any) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return out_path
