"""Data models matching SPEC.md Section 2."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

SplitName = Literal["train", "val", "test", "ood"]


class CatalogClass(BaseModel):
    index: int = Field(ge=0)
    slug: str = Field(pattern=r"^[a-z0-9-]+$")
    name: str
    steam_appid: int | None
    steamgriddb_id: int | None = Field(default=None, strict=True, ge=1, le=2**31 - 1)
    aliases: list[str] = Field(default_factory=list)
    source_counts: dict[str, int] = Field(default_factory=dict)


class CatalogOodGame(BaseModel):
    slug: str = Field(pattern=r"^[a-z0-9-]+$")
    name: str
    steam_appid: int | None
    steamgriddb_id: int | None = Field(default=None, strict=True, ge=1, le=2**31 - 1)
    count: int = Field(ge=0)


class DatasetCatalog(BaseModel):
    version: int = 1
    created_at: str
    classes: list[CatalogClass]
    ood_games: list[CatalogOodGame]


class ManifestRecord(BaseModel):
    id: str = Field(pattern=r"^[a-f0-9]{16}$")
    rel_path: str
    slug: str = Field(pattern=r"^[a-z0-9-]+$")
    name: str
    class_index: int = Field(ge=-1)
    steam_appid: int | None
    source: str
    group_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    phash: str = Field(pattern=r"^[a-f0-9]{16}$")
    split: SplitName


@dataclass(frozen=True)
class GameSpec:
    slug: str
    name: str
    steam_appid: int | None
    aliases: tuple[str, ...] = ()
    is_ood: bool = False
    non_steam_source: str | None = None
    medal_slug: str | None = None
    twitch_id: int | None = None
    steamgriddb_id: int | None = None


@dataclass
class RawCandidate:
    slug: str
    name: str
    steam_appid: int | None
    is_ood: bool
    source: str
    group_id: str
    url: str
    # Optional aspect ratio override for datasets whose cached images were pre-squished
    # (e.g., 16:9 gameplay frames stored at 416x416 for object detection).
    restore_aspect_ratio: tuple[int, int] | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)


@dataclass
class ProcessedImage:
    id: str
    sha256: str
    phash_hex: str
    phash_int: int
    width: int
    height: int
    jpeg_bytes: bytes
    slug: str
    name: str
    steam_appid: int | None
    is_ood: bool
    source: str
    group_id: str
    rel_path: str = ""
    class_index: int = -1
    split: SplitName = "train"
