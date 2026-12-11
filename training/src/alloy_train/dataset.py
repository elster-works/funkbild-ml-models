"""Dataset loader for Alloy gameplay screenshot splits conforming to SPEC.md."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset, WeightedRandomSampler

from alloy_train.schema import DatasetCatalog, SplitRecord, load_catalog, load_split_records

# Guard against occasional truncated scraped JPEGs during training.
ImageFile.LOAD_TRUNCATED_IMAGES = True


class GameplayDataset(Dataset[tuple[torch.Tensor, int]]):
    """PyTorch Dataset backed by `catalog.json` and `splits/{train,val,test,ood}.jsonl`."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        *,
        transform: Callable[[Image.Image], Any] | None = None,
        catalog: DatasetCatalog | None = None,
        allow_ood: bool | None = None,
        verify_files: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = str(split)
        self.transform = transform
        self.catalog = catalog if catalog is not None else load_catalog(self.data_dir / "catalog.json")

        is_ood = (self.split == "ood") if allow_ood is None else bool(allow_ood)
        split_path = self.data_dir / "splits" / f"{self.split}.jsonl"
        self.records: list[SplitRecord] = load_split_records(
            split_path,
            num_classes=self.catalog.num_classes,
            allow_ood=is_ood,
        )

        if verify_files:
            missing = [
                rec.rel_path for rec in self.records if not (self.data_dir / rec.rel_path).is_file()
            ]
            if missing:
                preview = ", ".join(missing[:5])
                raise FileNotFoundError(
                    f"Split '{self.split}' references {len(missing)} missing image(s) under {self.data_dir}: {preview}"
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        rec = self.records[index]
        img_path = self.data_dir / rec.rel_path
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        tensor = self.transform(rgb) if self.transform is not None else rgb
        return tensor, rec.class_index

    def class_counts(self) -> dict[int, int]:
        counts = Counter(rec.class_index for rec in self.records)
        return dict(sorted(counts.items()))

    def make_weighted_sampler(self, power: float = 0.5) -> WeightedRandomSampler:
        """Inverse-power class-frequency sampler (power=0.5 gives gentle sqrt re-balancing)."""
        counts = self.class_counts()
        weights = [1.0 / (max(counts[rec.class_index], 1) ** power) for rec in self.records]
        return WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(weights),
            replacement=True,
        )
