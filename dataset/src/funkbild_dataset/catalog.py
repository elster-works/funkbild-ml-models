"""Catalog resolution: Steam Charts discovery + appdetails validation + denylist filtering."""

from __future__ import annotations

import asyncio
import logging
import re
import unicodedata
from dataclasses import dataclass

from funkbild_dataset.config import (
    CURATED_OOD_GAMES,
    CURATED_TRAIN_GAMES,
    NON_GAME_NAME_SUBSTRINGS,
    STEAM_APPID_DENYLIST,
    TWITCH_CATEGORY_DENYLIST,
    PipelineConfig,
)
from funkbild_dataset.models import GameSpec
from funkbild_dataset.scrapers.http import PoliteHttpClient

logger = logging.getLogger(__name__)

STEAM_CHARTS_URL = "https://api.steampowered.com/ISteamChartsService/GetMostPlayedGames/v1/"
STEAM_APPDETAILS_URL = "https://store.steampowered.com/api/appdetails"


@dataclass
class SteamAppInfo:
    name: str
    app_type: str
    store_screenshots: list[str]


def is_denylisted_steam_app(appid: int | None, name: str | None = None, app_type: str | None = None) -> str | None:
    """Return a human-readable rejection reason if a Steam app is not a valid game class."""
    if appid is not None and appid in STEAM_APPID_DENYLIST:
        return STEAM_APPID_DENYLIST[appid]
    if app_type is not None and app_type.lower() != "game":
        return f"Steam appdetails type is '{app_type}', not 'game'"
    if name:
        if _title_slug(name).replace("-", "") in _NON_GAME_TITLES:
            return f"Non-game category or utility: {name}"
        lower = name.lower()
        # Match standalone edition markers, including "(Demo)" and "Game-SDK".
        # A substring match would also discard titles like "The Demon Slayer".
        if marker := re.search(r"\b(?:demo|sdk)\b", lower):
            return f"Title '{name}' matched non-game filter '{marker.group()}'"
        for substr in NON_GAME_NAME_SUBSTRINGS:
            if substr in lower:
                return f"Title '{name}' matched non-game filter '{substr}'"
    return None


async def fetch_steam_charts(http: PoliteHttpClient) -> dict[int, tuple[int, int]]:
    """Fetch live Steam Most Played Games ranks: {appid: (rank, peak_in_game)}."""
    try:
        data = await http.get_json(STEAM_CHARTS_URL)
        ranks = data.get("response", {}).get("ranks", [])
        result: dict[int, tuple[int, int]] = {}
        for item in ranks:
            appid = int(item["appid"])
            result[appid] = (int(item.get("rank", 0)), int(item.get("peak_in_game", 0)))
        logger.info("Fetched %d live Steam Charts top-played entries", len(result))
        return result
    except Exception as exc:
        logger.warning("Failed to fetch live Steam Charts (%s); continuing with curated list", exc)
        return {}


async def fetch_steam_appdetails(http: PoliteHttpClient, appid: int) -> SteamAppInfo | None:
    """Fetch Steam Store appdetails (type, canonical name, official gameplay screenshots)."""
    try:
        data = await http.get_json(f"{STEAM_APPDETAILS_URL}?appids={appid}&l=english")
    except Exception as exc:
        logger.warning("appdetails failed for appid=%d: %s", appid, exc)
        return None
    entry = data.get(str(appid))
    if not isinstance(entry, dict) or not entry.get("success"):
        return None
    payload = entry.get("data")
    if not isinstance(payload, dict):
        return None
    raw_name = str(payload.get("name", "")).strip()
    app_type = str(payload.get("type", "")).strip()
    screenshots: list[str] = []
    for ss in payload.get("screenshots", []) or []:
        # The 600x338 thumbnail is large enough for the 512px dataset.
        url = ss.get("path_thumbnail") or ss.get("path_full")
        if isinstance(url, str) and url.startswith("http"):
            screenshots.append(url)
    return SteamAppInfo(
        name=raw_name,
        app_type=app_type,
        store_screenshots=screenshots,
    )


def _title_slug(title: str) -> str:
    normalized = unicodedata.normalize("NFKD", title.replace("™", "").replace("®", ""))
    ascii_name = normalized.encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", ascii_name).strip("-")


_NON_GAME_TITLES = {
    _title_slug(title).replace("-", "")
    for title in (
        *TWITCH_CATEGORY_DENYLIST.values(),
        "Wallpaper Engine",
        "OBS Studio",
        "Aimlabs",
        "Blender",
        "Aseprite",
        "SteamVR",
        "OVR Advanced Settings",
        "OVR Toolkit",
        "XSOverlay",
        "Borderless Gaming",
        "Lossless Scaling",
        "Soundpad",
        "tModLoader",
        "Bongo Cat",
        "VPet-Simulator",
        "Crosshair X",
        "Crosshair V2",
        "Hone",
    )
}


def exclusion_reason(spec: GameSpec) -> str | None:
    """Apply the same game-only policy to curated, held-out and live sources."""
    if spec.twitch_id is not None and spec.twitch_id in TWITCH_CATEGORY_DENYLIST:
        return f"Excluded Twitch category: {TWITCH_CATEGORY_DENYLIST[spec.twitch_id]}"
    for title in (spec.slug, spec.medal_slug, *spec.aliases):
        if title and _title_slug(title).replace("-", "") in _NON_GAME_TITLES:
            return f"Non-game category or utility: {title}"
    return is_denylisted_steam_app(spec.steam_appid, spec.name)


async def resolve_candidate_catalog(
    http: PoliteHttpClient,
    cfg: PipelineConfig,
) -> tuple[list[GameSpec], list[GameSpec], dict[int, SteamAppInfo], list[dict[str, object]]]:
    """Keep the curated set stable and optionally extend it with verified Steam chart games."""
    curated = (*CURATED_TRAIN_GAMES, *CURATED_OOD_GAMES)
    slugs = {s.slug for s in curated}
    if any(not re.fullmatch(r"[a-z0-9-]+", slug) for slug in slugs):
        raise ValueError("Invalid game slug in the catalog")
    if len(slugs) != len(curated):
        raise ValueError("Duplicate slug across training and OOD games")
    # A renamed category must not supply images to both a known and an unknown game.
    for field in ("steam_appid", "medal_slug", "twitch_id"):
        ids = [value for spec in curated if (value := getattr(spec, field)) is not None]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate {field} across training and OOD games")
    appids = {s.steam_appid for s in curated if s.steam_appid is not None}
    grid_ids = [s.steamgriddb_id for s in curated if s.steamgriddb_id is not None]
    if any(type(gid) is not int or not 0 < gid < 2**31 for gid in grid_ids) or len(grid_ids) != len(set(grid_ids)):
        raise ValueError("Invalid or duplicate SteamGridDB ID across training and OOD games")
    reserved = slugs | {_title_slug(name) for s in curated for name in (s.name, *s.aliases)}
    charts = await fetch_steam_charts(http) if cfg.steam_top else {}
    new_appids = [
        appid
        for appid, (rank, _) in sorted(charts.items(), key=lambda item: item[1][0])
        if 0 < rank <= cfg.steam_top and appid not in appids
    ]
    # Verify live additions before assigning them a label. Curated games have
    # stable IDs and only need store data when collecting their Steam images.
    to_fetch = [a for a in new_appids if a not in STEAM_APPID_DENYLIST]
    results = await asyncio.gather(*(fetch_steam_appdetails(http, a) for a in to_fetch))
    details = dict(zip(to_fetch, results, strict=True))
    steam_info: dict[int, SteamAppInfo] = {}
    excluded: list[dict[str, object]] = []
    train: list[GameSpec] = []
    ood: list[GameSpec] = []

    def exclude(spec: GameSpec, reason: str) -> None:
        excluded.append(
            {
                "slug": spec.slug,
                "name": spec.name,
                "steam_appid": spec.steam_appid,
                "reason": reason,
            }
        )

    for spec in curated:
        if reason := exclusion_reason(spec):
            exclude(spec, reason)
            continue
        (ood if spec.is_ood else train).append(spec)

    for appid in new_appids:
        info = details.get(appid)
        name = info.name if info else ""
        slug = _title_slug(name)
        spec = GameSpec(slug or f"steam-{appid}", name, appid)
        reason = is_denylisted_steam_app(appid, name, info.app_type if info else None)
        if not info or not name:
            reason = reason or "No verified Steam Store game metadata"
        elif slug in reserved:
            reason = "Title collides with an existing class, alias or held-out game"
        elif len(train) >= cfg.max_classes:
            reason = "Class limit reached"
        if reason or not info:
            exclude(spec, f"Steam Charts #{charts[appid][0]}: {reason}")
            continue
        train.append(spec)
        reserved.add(spec.slug)
        steam_info[appid] = info

    return train[: cfg.max_classes], ood[: cfg.max_ood_games], steam_info, excluded
