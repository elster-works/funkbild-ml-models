"""Catalog resolution: Steam Charts discovery + appdetails validation + denylist filtering."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass

from alloy_dataset.config import (
    CURATED_OOD_GAMES,
    CURATED_TRAIN_GAMES,
    NON_GAME_NAME_SUBSTRINGS,
    STEAM_APPID_DENYLIST,
    PipelineConfig,
)
from alloy_dataset.models import GameSpec
from alloy_dataset.scrapers.http import PoliteHttpClient

logger = logging.getLogger(__name__)

STEAM_CHARTS_URL = "https://api.steampowered.com/ISteamChartsService/GetMostPlayedGames/v1/"
STEAM_APPDETAILS_URL = "https://store.steampowered.com/api/appdetails"


@dataclass
class SteamAppInfo:
    appid: int
    name: str
    app_type: str
    store_screenshots: list[str]
    charts_rank: int | None = None
    peak_in_game: int | None = None


def slugify_game_name(name: str) -> str:
    """Convert a game title to a lowercase ASCII [a-z0-9-]+ slug."""
    cleaned = name.replace("™", "").replace("®", "").replace("'", "").replace("’", "")
    slug = re.sub(r"[^a-z0-9]+", "-", cleaned.lower()).strip("-")
    return re.sub(r"-{2,}", "-", slug)


def clean_canonical_name(name: str) -> str:
    """Strip Steam trademark glyphs while preserving canonical casing."""
    return re.sub(r"\s+", " ", name.replace("™", "").replace("®", "")).strip()


def is_denylisted_steam_app(appid: int, name: str | None = None, app_type: str | None = None) -> str | None:
    """Return a human-readable rejection reason if a Steam app is not a valid game class."""
    if appid in STEAM_APPID_DENYLIST:
        return STEAM_APPID_DENYLIST[appid]
    if app_type is not None and app_type.lower() != "game":
        return f"Steam appdetails type is '{app_type}', not 'game'"
    if name:
        lower = name.lower()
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
        # Prefer path_thumbnail (600x338) when present for speed, else path_full.
        # Wait: 600x338 is >= 320x180 and scales cleanly to 512x288!
        url = ss.get("path_thumbnail") or ss.get("path_full")
        if isinstance(url, str) and url.startswith("http"):
            screenshots.append(url)
    return SteamAppInfo(
        appid=appid,
        name=raw_name,
        app_type=app_type,
        store_screenshots=screenshots,
    )


async def resolve_candidate_catalog(
    http: PoliteHttpClient,
    cfg: PipelineConfig,
) -> tuple[list[GameSpec], list[GameSpec], dict[int, SteamAppInfo], list[dict[str, object]]]:
    """Validate curated Steam & non-Steam train/OOD games and merge live Steam Charts metadata.

    Returns (train_specs, ood_specs, steam_info_by_appid, excluded_log).
    """
    charts = await fetch_steam_charts(http)
    excluded: list[dict[str, object]] = []
    steam_info: dict[int, SteamAppInfo] = {}

    # Log denylisted Steam Charts apps so filtering is explicit and auditable.
    for appid, (rank, peak) in sorted(charts.items(), key=lambda kv: kv[1][0]):
        reason = is_denylisted_steam_app(appid)
        if reason is not None and rank <= 50:
            excluded.append(
                {
                    "slug": f"steam-{appid}",
                    "name": reason.split(" (")[0],
                    "steam_appid": appid,
                    "reason": f"Steam Charts #{rank} (peak {peak}): {reason}",
                }
            )

    # Fetch Steam Store appdetails concurrently (bounded politely by http._store_sem = 3)
    all_steam_appids = sorted(
        {
            s.steam_appid
            for s in (*CURATED_TRAIN_GAMES, *CURATED_OOD_GAMES)
            if s.steam_appid is not None and is_denylisted_steam_app(s.steam_appid, s.name) is None
        }
    )
    fetched_infos = await asyncio.gather(*(fetch_steam_appdetails(http, aid) for aid in all_steam_appids))
    raw_info_by_appid: dict[int, SteamAppInfo | None] = dict(zip(all_steam_appids, fetched_infos, strict=True))

    def validate_list(specs: tuple[GameSpec, ...]) -> list[GameSpec]:
        validated: list[GameSpec] = []
        seen_slugs: set[str] = set()
        seen_appids: set[int] = set()
        for spec in specs:
            if spec.slug in seen_slugs:
                raise ValueError(f"Duplicate slug in config: {spec.slug}")
            if spec.steam_appid is None:
                seen_slugs.add(spec.slug)
                validated.append(spec)
                continue
            if spec.steam_appid in seen_appids:
                raise ValueError(f"Duplicate Steam appid in config: {spec.steam_appid}")
            deny_reason = is_denylisted_steam_app(spec.steam_appid, spec.name)
            if deny_reason is not None:
                excluded.append(
                    {
                        "slug": spec.slug,
                        "name": spec.name,
                        "steam_appid": spec.steam_appid,
                        "reason": deny_reason,
                    }
                )
                continue
            info = raw_info_by_appid.get(spec.steam_appid)
            if info is not None:
                type_reason = is_denylisted_steam_app(spec.steam_appid, info.name, info.app_type)
                if type_reason is not None:
                    excluded.append(
                        {
                            "slug": spec.slug,
                            "name": info.name or spec.name,
                            "steam_appid": spec.steam_appid,
                            "reason": type_reason,
                        }
                    )
                    continue
                if spec.steam_appid in charts:
                    info.charts_rank, info.peak_in_game = charts[spec.steam_appid]
                steam_info[spec.steam_appid] = info
            else:
                logger.info(
                    "Store appdetails unavailable for %s (%d); will still scrape Steam Community",
                    spec.name,
                    spec.steam_appid,
                )
                info = SteamAppInfo(
                    appid=spec.steam_appid,
                    name=spec.name,
                    app_type="game",
                    store_screenshots=[],
                )
                if spec.steam_appid in charts:
                    info.charts_rank, info.peak_in_game = charts[spec.steam_appid]
                steam_info[spec.steam_appid] = info

            seen_slugs.add(spec.slug)
            seen_appids.add(spec.steam_appid)
            validated.append(spec)
        return validated

    train_specs = validate_list(CURATED_TRAIN_GAMES)
    ood_specs = validate_list(CURATED_OOD_GAMES)

    # Assert strict disjointness between training classes and OOD games
    train_slugs = {s.slug for s in train_specs}
    ood_slugs = {s.slug for s in ood_specs}
    overlap_slugs = train_slugs & ood_slugs
    if overlap_slugs:
        raise ValueError(f"Train/OOD slug overlap: {overlap_slugs}")
    train_appids = {s.steam_appid for s in train_specs if s.steam_appid is not None}
    ood_appids = {s.steam_appid for s in ood_specs if s.steam_appid is not None}
    overlap_appids = train_appids & ood_appids
    if overlap_appids:
        raise ValueError(f"Train/OOD appid overlap: {overlap_appids}")

    # Enforce configured upper bounds
    train_specs = train_specs[: cfg.max_classes]
    ood_specs = ood_specs[: cfg.max_ood_games]
    return train_specs, ood_specs, steam_info, excluded
