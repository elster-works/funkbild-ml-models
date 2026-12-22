"""Steam Community Screenshots + Steam Store official gameplay screenshot scraper."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass

from bs4 import BeautifulSoup

from funkbild_dataset.catalog import SteamAppInfo, fetch_steam_appdetails, is_denylisted_steam_app
from funkbild_dataset.config import PipelineConfig
from funkbild_dataset.models import GameSpec, RawCandidate
from funkbild_dataset.scrapers.http import PoliteHttpClient

logger = logging.getLogger(__name__)

UGC_BASE_RE = re.compile(
    r"https://(?:steamuserimages-a\.akamaihd\.net|images\.steamusercontent\.com)/ugc/\d+/[A-Za-z0-9]+/"
)


@dataclass(frozen=True)
class ParsedSteamCard:
    published_file_id: str
    ugc_base_url: str
    image_url: str
    author_id: str | None
    width_hint: int | None
    height_hint: int | None


def normalize_steam_ugc_url(raw_url: str, target_width: int = 640) -> tuple[str, str] | None:
    """Return (ugc_base_url, resized_cdn_url) using Steam's non-letterboxed CDN resizer."""
    m = UGC_BASE_RE.search(raw_url)
    if not m:
        return None
    base = m.group(0)
    resized = f"{base}?imw={target_width}&ima=fit&impolicy=Letterbox&imcolor=%23000000&letterbox=false"
    return base, resized


def parse_steam_homecontent_cards(html: str, target_width: int = 640) -> list[ParsedSteamCard]:
    """Parse Steam Community apphub screenshot cards from homecontent or screenshots HTML."""
    soup = BeautifulSoup(html, "lxml")
    cards: list[ParsedSteamCard] = []

    for card in soup.select("div.apphub_Card"):
        # Confirm this card is a Screenshot (skip Artwork, Videos, Guides if ever mixed)
        type_el = card.select_one(".apphub_CardContentType")
        if type_el is not None:
            card_type = type_el.get_text(strip=True).lower()
            if card_type and card_type != "screenshot":
                continue

        pub_id = card.get("data-publishedfileid")
        if not pub_id:
            modal_url = card.get("data-modal-content-url", "")
            m_id = re.search(r"id=(\d+)", str(modal_url))
            pub_id = m_id.group(1) if m_id else ""
        if not pub_id:
            continue

        img = card.select_one("img.apphub_CardContentPreviewImage")
        if img is None:
            continue
        raw_src = str(img.get("src") or "")
        normalized = normalize_steam_ugc_url(raw_src, target_width=target_width)
        if normalized is None:
            continue
        ugc_base, resized_url = normalized

        # Optional pre-filter using width/height HTML attributes when provided
        w_hint: int | None = None
        h_hint: int | None = None
        try:
            if img.get("width"):
                w_hint = int(str(img["width"]))
            if img.get("height"):
                h_hint = int(str(img["height"]))
        except ValueError:
            w_hint, h_hint = None, None

        # Extract numeric Steam account ID (data-miniprofile) or fallback to author profile href
        author_id: str | None = None
        friend_block = card.select_one("[data-miniprofile]")
        if friend_block is not None and friend_block.get("data-miniprofile"):
            author_id = f"mp_{friend_block['data-miniprofile']}"
        else:
            author_link = card.select_one(".apphub_CardContentAuthorName a[href]")
            if author_link is not None:
                href = str(author_link.get("href", "")).rstrip("/")
                slug = href.rsplit("/", 1)[-1]
                if slug:
                    author_id = f"slug_{slug}"

        cards.append(
            ParsedSteamCard(
                published_file_id=str(pub_id),
                ugc_base_url=ugc_base,
                image_url=resized_url,
                author_id=author_id,
                width_hint=w_hint,
                height_hint=h_hint,
            )
        )
    return cards


def _homecontent_url(appid: int, page: int, browsefilter: str, numperpage: int = 30) -> str:
    return (
        f"https://steamcommunity.com/app/{appid}/homecontent/"
        f"?p={page}&screenshotspage={page}&numperpage={numperpage}"
        f"&browsefilter={browsefilter}&appid={appid}&appHubSubSection=2"
        f"&l=english&filterLanguage=default&forceanon=1"
    )


async def collect_steam_candidates(
    http: PoliteHttpClient,
    spec: GameSpec,
    steam_info: SteamAppInfo | None,
    cfg: PipelineConfig,
) -> tuple[list[RawCandidate], int]:
    """Collect candidate gameplay screenshot URLs for one Steam game.

    Returns (candidates, author_cap_skipped_count).
    """
    assert spec.steam_appid is not None
    appid = spec.steam_appid
    if steam_info is None:
        steam_info = await fetch_steam_appdetails(http, appid)
    if steam_info is not None:
        reason = is_denylisted_steam_app(appid, steam_info.name, steam_info.app_type)
        if reason:
            logger.warning("Skipping Steam source for %s: %s", spec.slug, reason)
            return [], 0

    target = cfg.target_per_ood if spec.is_ood else cfg.target_per_class
    max_per_author = cfg.max_per_author_ood if spec.is_ood else cfg.max_per_author_train
    desired_candidates = math.ceil(target * 1.6)
    # Each grid yields at most 30 images before deduplication and uploader caps.
    pages = math.ceil(desired_candidates / 30)
    filter_plan = [
        ("mostrecent", math.ceil(pages * 0.60)),
        ("trend", math.ceil(pages * 0.45)),
        ("toprated", math.ceil(pages * 0.35)),
    ]

    candidates: list[RawCandidate] = []
    seen_pub_ids: set[str] = set()
    seen_ugc_bases: set[str] = set()
    author_counts: dict[str, int] = {}
    author_cap_skipped = 0

    # 1. Steam Community Screenshots (majority of dataset — real player gameplay)
    for browsefilter, max_pages in filter_plan:
        if len(candidates) >= desired_candidates:
            break
        for page in range(1, max_pages + 1):
            if len(candidates) >= desired_candidates:
                break
            url = _homecontent_url(appid, page, browsefilter)
            try:
                html = await http.get_text(url)
            except Exception as exc:
                logger.warning(
                    "Steam homecontent failed for %s (appid=%d, %s p=%d): %s",
                    spec.slug,
                    appid,
                    browsefilter,
                    page,
                    exc,
                )
                break
            cards = parse_steam_homecontent_cards(html, target_width=640)
            if not cards:
                break

            new_on_page = 0
            for card in cards:
                if card.published_file_id in seen_pub_ids or card.ugc_base_url in seen_ugc_bases:
                    continue
                seen_pub_ids.add(card.published_file_id)
                seen_ugc_bases.add(card.ugc_base_url)

                # Skip obvious vertical/extreme aspect ratio cards early using HTML hints
                if card.width_hint and card.height_hint and card.height_hint > 0:
                    ratio = card.width_hint / card.height_hint
                    if ratio < cfg.min_aspect_ratio or ratio > cfg.max_aspect_ratio:
                        continue

                group_id = (
                    f"steam_author_{card.author_id}" if card.author_id else f"steam_item_{card.published_file_id}"
                )
                if author_counts.get(group_id, 0) >= max_per_author:
                    author_cap_skipped += 1
                    continue
                author_counts[group_id] = author_counts.get(group_id, 0) + 1
                new_on_page += 1

                candidates.append(
                    RawCandidate(
                        slug=spec.slug,
                        name=spec.name,
                        steam_appid=appid,
                        is_ood=spec.is_ood,
                        source="steam_community",
                        group_id=group_id,
                        url=card.image_url,
                    )
                )
                if len(candidates) >= desired_candidates:
                    break

            if new_on_page == 0:
                # Reached end or repeating pages for this filter
                break

    # 2. Supplement with Steam Store official gameplay screenshots (kept under one group_id
    # so they stay together in a single split, primarily train).
    if steam_info is not None and steam_info.store_screenshots and not spec.is_ood:
        for ss_url in steam_info.store_screenshots[: cfg.max_store_screenshots]:
            candidates.append(
                RawCandidate(
                    slug=spec.slug,
                    name=spec.name,
                    steam_appid=appid,
                    is_ood=False,
                    source="steam_store",
                    group_id=f"steam_store_{appid}",
                    url=ss_url,
                )
            )

    return candidates, author_cap_skipped
