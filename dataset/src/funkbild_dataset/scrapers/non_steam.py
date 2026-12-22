"""Un-gated public API scrapers for major non-Steam PC staples.

Only uses open, non-CAPTCHA, no-auth public APIs:
- Minecraft: minecraft.wiki MediaWiki API + Modrinth v2 gallery API
- World of Warcraft: warcraft.wiki.gg MediaWiki API (Category:Zone screenshots)
- VALORANT: HuggingFace datasets-server API (keremberke/valorant-object-detection)
"""

from __future__ import annotations

import logging
import re
import urllib.parse

from funkbild_dataset.config import PipelineConfig
from funkbild_dataset.models import GameSpec, RawCandidate
from funkbild_dataset.scrapers.http import PoliteHttpClient

logger = logging.getLogger(__name__)

# Filename patterns that typically indicate non-gameplay images on game wikis
WIKI_EXCLUDE_RE = re.compile(
    r"(icon|logo|banner|map|minimap|tooltip|loading|discord|battle\.net|concept|"
    r"artwork|poster|cover|diagram|chart|layout|grid|sprite|portrait|avatar|model|"
    r"render|skin|cape|recipe|craft|enchant|potion|item|block_texture|gui_only)",
    re.IGNORECASE,
)


async def _fetch_mediawiki_category_images(
    http: PoliteHttpClient,
    api_url: str,
    category: str,
    spec: GameSpec,
    source_name: str,
    group_prefix: str,
    cfg: PipelineConfig,
    max_items: int,
    max_per_user: int,
    min_width: int = 640,
    min_height: int = 360,
    min_aspect: float = 1.15,
    max_aspect: float = 2.6,
) -> tuple[list[RawCandidate], int]:
    """Fetch landscape gameplay screenshot candidates from a public MediaWiki category."""
    candidates: list[RawCandidate] = []
    seen_urls: set[str] = set()
    user_counts: dict[str, int] = {}
    author_cap_skipped = 0
    gcmcontinue: str | None = None

    while len(candidates) < max_items:
        params: dict[str, str] = {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": category,
            "gcmtype": "file",
            "gcmlimit": "50",
            "prop": "imageinfo",
            "iiprop": "size|url|user|mime",
            "iiurlwidth": "640",
            "format": "json",
        }
        if gcmcontinue:
            params["gcmcontinue"] = gcmcontinue
        url = f"{api_url}?{urllib.parse.urlencode(params)}"
        try:
            data = await http.get_json(url)
        except Exception as exc:
            logger.warning("MediaWiki query failed (%s %s): %s", api_url, category, exc)
            break

        pages = data.get("query", {}).get("pages", {})
        if not pages:
            break

        for page in pages.values():
            title = str(page.get("title", ""))
            if WIKI_EXCLUDE_RE.search(title):
                continue
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            ii = infos[0]
            mime = str(ii.get("mime", "")).lower()
            if mime not in {"image/jpeg", "image/png", "image/webp"}:
                continue
            w = int(ii.get("width") or 0)
            h = int(ii.get("height") or 0)
            if w < min_width or h < min_height:
                continue
            ratio = w / h
            if ratio < min_aspect or ratio > max_aspect:
                continue

            img_url = str(ii.get("thumburl") or ii.get("url") or "")
            if not img_url.startswith("http") or img_url in seen_urls:
                continue
            seen_urls.add(img_url)

            raw_user = str(ii.get("user") or "unknown")
            clean_user = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_user)[:40] or "unknown"
            group_id = f"{group_prefix}_{clean_user}"
            if user_counts.get(group_id, 0) >= max_per_user:
                author_cap_skipped += 1
                continue
            user_counts[group_id] = user_counts.get(group_id, 0) + 1

            candidates.append(
                RawCandidate(
                    slug=spec.slug,
                    name=spec.name,
                    steam_appid=None,
                    is_ood=spec.is_ood,
                    source=source_name,
                    group_id=group_id,
                    url=img_url,
                )
            )
            if len(candidates) >= max_items:
                break

        cont = data.get("continue", {})
        gcmcontinue = cont.get("gcmcontinue")
        if not gcmcontinue:
            break

    return candidates, author_cap_skipped


async def collect_minecraft_candidates(
    http: PoliteHttpClient,
    spec: GameSpec,
    cfg: PipelineConfig,
) -> tuple[list[RawCandidate], int]:
    """Collect real Minecraft gameplay screenshots from minecraft.wiki + Modrinth galleries."""
    all_candidates: list[RawCandidate] = []
    seen_urls: set[str] = set()
    total_cap_skipped = 0

    # 1. Vanilla Minecraft screenshots with HUD / biomes / general gameplay from minecraft.wiki
    wiki_categories = [
        ("Category:Screenshots with GUI", 110, 4),
        ("Category:Biome screenshots", 90, 4),
        ("Category:Screenshots", 80, 4),
    ]
    for cat, limit, max_per_user in wiki_categories:
        cands, skipped = await _fetch_mediawiki_category_images(
            http=http,
            api_url="https://minecraft.wiki/api.php",
            category=cat,
            spec=spec,
            source_name="minecraft_wiki",
            group_prefix="mcwiki_user",
            cfg=cfg,
            max_items=limit,
            max_per_user=max_per_user,
        )
        total_cap_skipped += skipped
        for c in cands:
            if c.url not in seen_urls:
                seen_urls.add(c.url)
                all_candidates.append(c)

    # 2. Modrinth modpack / shader / resourcepack galleries (diverse real Minecraft gameplay)
    for project_type, target_n in [("modpack", 85), ("shader", 75)]:
        added_type = 0
        for offset in range(0, 200, 40):
            if added_type >= target_n:
                break
            facets = urllib.parse.quote(f'[["project_type:{project_type}"]]')
            url = f"https://api.modrinth.com/v2/search?limit=40&offset={offset}&facets={facets}"
            try:
                data = await http.get_json(url)
            except Exception as exc:
                logger.warning("Modrinth search failed (%s offset=%d): %s", project_type, offset, exc)
                break
            hits = data.get("hits", [])
            if not hits:
                break
            for hit in hits:
                gallery = hit.get("gallery") or []
                if not gallery:
                    continue
                proj_id = str(hit.get("project_id") or hit.get("slug") or "unknown")
                author = str(hit.get("author") or proj_id)
                clean_author = re.sub(r"[^a-zA-Z0-9_-]+", "_", author)[:40]
                group_id = f"modrinth_author_{clean_author}"
                # Take at most 2 screenshots per project so diversity across worlds/biomes stays high
                taken_from_proj = 0
                for img_url in gallery:
                    if not isinstance(img_url, str) or not img_url.startswith("http"):
                        continue
                    if img_url in seen_urls:
                        continue
                    seen_urls.add(img_url)
                    all_candidates.append(
                        RawCandidate(
                            slug=spec.slug,
                            name=spec.name,
                            steam_appid=None,
                            is_ood=spec.is_ood,
                            source="modrinth",
                            group_id=group_id,
                            url=img_url,
                        )
                    )
                    taken_from_proj += 1
                    added_type += 1
                    if taken_from_proj >= 2 or added_type >= target_n:
                        break
                if added_type >= target_n:
                    break

    return all_candidates, total_cap_skipped


async def collect_wow_candidates(
    http: PoliteHttpClient,
    spec: GameSpec,
    cfg: PipelineConfig,
) -> tuple[list[RawCandidate], int]:
    """Collect real World of Warcraft in-game screenshots from warcraft.wiki.gg."""
    # warcraft.wiki.gg Category:Zone screenshots has thousands of 1280x720 / 1920x1080 in-game shots.
    # Allow up to 15 per uploader because prolific wiki editors document dozens of distinct zones,
    # while still keeping each uploader grouped in a single split.
    candidates, cap_skipped = await _fetch_mediawiki_category_images(
        http=http,
        api_url="https://warcraft.wiki.gg/api.php",
        category="Category:Zone screenshots",
        spec=spec,
        source_name="warcraft_wiki",
        group_prefix="wowwiki_user",
        cfg=cfg,
        max_items=360,
        max_per_user=15,
        min_width=640,
        min_height=360,
        min_aspect=1.2,
        max_aspect=2.6,
    )
    return candidates, cap_skipped


async def collect_valorant_candidates(
    http: PoliteHttpClient,
    spec: GameSpec,
    cfg: PipelineConfig,
) -> tuple[list[RawCandidate], int]:
    """Collect diverse multi-map VALORANT gameplay frames from HuggingFace datasets-server.

    Source: keremberke/valorant-object-detection (un-annotated full-HUD gameplay frames across
    multiple maps/agents/rounds). Because the cached images were pre-squished from 16:9 to 416x416,
    we restore their native 16:9 aspect ratio (512x288) during hygiene processing so there is no
    1:1 aspect-ratio domain shift.
    """
    candidates: list[RawCandidate] = []
    seen_ids: set[int] = set()

    # Sample broadly across all three dataset splits using large strides to maximize map/match
    # diversity and avoid consecutive frames. Group by split + image_id bucket (bucket size 80)
    # so temporally nearby captures cannot cross our train/val/test splits.
    split_plans = [
        ("train", 6900, 100, 260),  # sample across offsets 0..6900
        ("validation", 1900, 100, 75),  # sample across offsets 0..1900
        ("test", 950, 100, 45),  # sample across offsets 0..950
    ]

    for hf_split, max_offset, page_len, take_limit in split_plans:
        taken = 0
        # Step through the split in evenly spaced windows of length 40
        step = max(100, max_offset // max(1, (take_limit // 20)))
        for offset in range(0, max_offset, step):
            if taken >= take_limit:
                break
            batch_len = min(page_len, max_offset - offset)
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=keremberke%2Fvalorant-object-detection"
                f"&config=full&split={hf_split}&offset={offset}&length={batch_len}"
            )
            try:
                data = await http.get_json(url)
            except Exception as exc:
                logger.warning("HF Valorant fetch failed (%s offset=%d): %s", hf_split, offset, exc)
                continue
            rows = data.get("rows") or []
            # Take every 3rd row in the fetched page to avoid bursts
            for row_wrap in rows[::3]:
                row = row_wrap.get("row") or {}
                image_id = int(row.get("image_id", -1))
                if image_id < 0 or image_id in seen_ids:
                    continue
                img_info = row.get("image") or {}
                src = str(img_info.get("src") or "")
                if not src.startswith("http"):
                    continue
                seen_ids.add(image_id)
                bucket = image_id // 100
                candidates.append(
                    RawCandidate(
                        slug=spec.slug,
                        name=spec.name,
                        steam_appid=None,
                        is_ood=spec.is_ood,
                        source="hf_valorant",
                        group_id=f"hf_val_{hf_split}_b{bucket}",
                        url=src,
                        restore_aspect_ratio=(512, 288),
                    )
                )
                taken += 1
                if taken >= take_limit:
                    break

    return candidates, 0


async def collect_non_steam_candidates(
    http: PoliteHttpClient,
    spec: GameSpec,
    cfg: PipelineConfig,
) -> tuple[list[RawCandidate], int]:
    """Dispatch non-Steam candidate collection by source key."""
    if spec.non_steam_source == "minecraft":
        return await collect_minecraft_candidates(http, spec, cfg)
    if spec.non_steam_source == "world_of_warcraft":
        return await collect_wow_candidates(http, spec, cfg)
    if spec.non_steam_source == "valorant":
        return await collect_valorant_candidates(http, spec, cfg)
    raise ValueError(f"Unknown non-Steam source '{spec.non_steam_source}' for {spec.slug}")
