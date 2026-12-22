"""Catalog definitions, non-game denylist, and dataset hygiene constants."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from funkbild_dataset.models import GameSpec


@dataclass(frozen=True)
class PipelineConfig:
    repo_root: Path
    dataset_dir: Path
    bundle_path: Path
    # Target counts
    target_per_class: int = 560
    min_per_class: int = 120
    max_per_class: int = 600
    target_per_ood: int = 96
    min_per_ood: int = 35
    max_per_ood: int = 100
    min_classes: int = 60
    max_classes: int = 768
    min_ood_games: int = 12
    max_ood_games: int = 64
    steam_top: int = 0
    only_new_games: bool = False
    # Candidate diversity caps
    max_per_author_train: int = 6
    max_per_author_ood: int = 3
    max_store_screenshots: int = 20
    # Image hygiene thresholds (must satisfy SPEC.md Section 2)
    min_pre_width: int = 320
    min_pre_height: int = 180
    min_post_short_side: int = 160
    max_post_long_side: int = 512
    min_aspect_ratio: float = 0.4  # Include portrait phone captures, including 9:20.
    max_aspect_ratio: float = 3.2
    min_pixel_std: float = 12.0
    min_non_black_ratio: float = 0.15
    jpeg_quality: int = 90
    # Deduplication
    phash_max_hamming: int = 6
    # Splitting
    train_ratio: float = 0.80
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    random_seed: int = 42
    # Networking
    html_concurrency: int = 6
    download_concurrency: int = 12
    request_timeout_s: float = 20.0
    max_retries: int = 4
    user_agent: str = (
        "Mozilla/5.0 (X11; Linux x86_64) FunkbildDatasetCollector/0.1 (https://github.com/elster-works/funkbild-ml-models)"
    )

    @classmethod
    def default(cls, repo_root: Path | None = None) -> PipelineConfig:
        root = repo_root or Path(__file__).resolve().parents[3]
        return cls(
            repo_root=root,
            dataset_dir=root / "data" / "ml" / "dataset",
            bundle_path=root / "data" / "ml" / "dataset_bundle.tar",
        )


# Explicit Steam AppID denylist: non-game tools, utilities, VR overlays, idle clickers,
# and duplicate editions of games already represented by a canonical AppID.
STEAM_APPID_DENYLIST: dict[int, str] = {
    431960: "Wallpaper Engine (desktop utility, not a game)",
    993090: "Lossless Scaling (upscaling utility)",
    629520: "Soundpad (audio utility)",
    714010: "Aimlabs (aim trainer utility)",
    365670: "Blender (3D creation software)",
    431730: "Aseprite (pixel art editor)",
    1366800: "Crosshair X (HUD overlay utility)",
    250820: "SteamVR (VR runtime)",
    1009850: "OVR Advanced Settings (VR utility)",
    1494460: "Desktop+ (VR desktop utility)",
    1068820: "OVR Toolkit (VR utility)",
    1178490: "XSOverlay (VR utility)",
    388080: "Borderless Gaming (window utility)",
    228980: "Steamworks Common Redistributables",
    1391110: "Steam Linux Runtime",
    1628350: "Steam Linux Runtime 3.0 (sniper)",
    1070560: "Steam Linux Runtime 1.0 (scout)",
    2923300: "Banana (idle clicker app)",
    1905180: "OBS Studio (recording software)",
    3419430: "Bongo Cat (desktop overlay)",
    1920960: "VPet-Simulator (desktop pet)",
    3678970: "TBH: Task Bar Hero (idle desktop game)",
    3065170: "Monster Hunter Wilds: Ascendance Beta test",
    # Duplicate editions of canonical training classes
    1938090: "Call of Duty launcher (mixed Warzone, Black Ops and Modern Warfare screenshots)",
    3240220: "Grand Theft Auto V Enhanced (duplicate visual class of 271590)",
    72850: "The Elder Scrolls V: Skyrim Legacy (duplicate of 489830)",
    2399830: "ARK: Survival Ascended (overlapping edition of 346110)",
    10: "Counter-Strike (legacy edition of 730)",
    240: "Counter-Strike: Source (legacy edition of 730)",
    1281930: "tModLoader (Terraria mod loader, overlaps 105600)",
}

# Twitch uses the same ID space for individual games, general activities,
# events and groups of games. Only individual games can supply clip labels.
TWITCH_CATEGORY_DENYLIST: dict[int, str] = {
    509658: "Just Chatting",
    509672: "IRL",
    509660: "Art",
    509659: "ASMR",
    509663: "Special Events",
    509673: "Makers & Crafting",
    509667: "Food & Drink",
    1879354110: "The Game Awards",
    499973: "Always On",
    1669431183: "DJs",
    27284: "Retro",
    26936: "Music",
    498566: "Slots",
    498592: "I'm Only Sleeping",
    1599346425: "Co-working & Studying",
    272263131: "Animals, Aquariums, and Zoos",
    488190: "Poker",
    518203: "Sports",
    66082: "Games + Demos",
    29452: "Virtual Casino",
    417752: "Talk Shows & Podcasts",
    499634: "Crypto",
    1469308723: "Software and Game Development",
    617198044: "Fast53",
    743: "Chess",
    2748: "Magic: The Gathering",
    116747788: "Pools, Hot Tubs, and Beaches",
    1832161062: "Movie Night",
    1422023940: "QSMP",
    1863222988: "Kings League",
}

NON_GAME_NAME_SUBSTRINGS: tuple[str, ...] = (
    "dedicated server",
    "soundtrack",
    "wallpaper",
    "benchmark",
    "playtest",
    "beta test",
    "mod tools",
    "overlay",
    "crosshair",
    "scaling",
    "soundpad",
)


def _read_games() -> tuple[tuple[GameSpec, ...], tuple[GameSpec, ...]]:
    """Read the ordered source list. Collection order breaks ties between near-duplicates."""
    train: list[GameSpec] = []
    ood: list[GameSpec] = []
    with files("funkbild_dataset").joinpath("games.csv").open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            if row["role"] not in ("train", "ood") or None in row or None in row.values():
                raise ValueError(f"Invalid games.csv entry on line {reader.line_num}")
            game = GameSpec(
                slug=row["slug"],
                name=row["name"],
                steam_appid=int(row["steam_appid"]) if row["steam_appid"] else None,
                aliases=tuple(row["aliases"].split("|")) if row["aliases"] else (),
                is_ood=row["role"] == "ood",
                non_steam_source=row["non_steam_source"] or None,
                medal_slug=row["medal_slug"] or None,
                twitch_id=int(row["twitch_id"]) if row["twitch_id"] else None,
                steamgriddb_id=int(row["steamgriddb_id"]) if row.get("steamgriddb_id") else None,
            )
            (ood if game.is_ood else train).append(game)
    return tuple(train), tuple(ood)


CURATED_TRAIN_GAMES, CURATED_OOD_GAMES = _read_games()


def _read_non_game_frames() -> frozenset[str]:
    """IDs of reviewed off-topic frames, independent of title or uploader."""
    ids = files("funkbild_dataset").joinpath("non_game_frames.txt").read_text(encoding="ascii").split()
    if len(set(ids)) != len(ids) or any(not re.fullmatch("[0-9a-f]{16}", key) for key in ids):
        raise ValueError("Expected distinct 16-digit lowercase hex image IDs in non_game_frames.txt")
    return frozenset(ids)


NON_GAME_FRAME_IDS = _read_non_game_frames()
