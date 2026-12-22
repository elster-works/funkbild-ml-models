"""Public, game-specific Medal clip preview images. No video or account access."""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter
from urllib.parse import urlsplit

from bs4 import BeautifulSoup

from funkbild_dataset.catalog import exclusion_reason
from funkbild_dataset.config import PipelineConfig
from funkbild_dataset.models import GameSpec, RawCandidate
from funkbild_dataset.scrapers.http import PoliteHttpClient

logger = logging.getLogger(__name__)


def parse_medal_cards(html: str, spec: GameSpec) -> list[tuple[str, RawCandidate]]:
    """Read only clip cards filed under the requested game, skipping avatars and ads."""
    if not spec.medal_slug or exclusion_reason(spec):
        return []
    soup = BeautifulSoup(html, "lxml")
    path = re.compile(rf"/games/{re.escape(str(spec.medal_slug))}/clips/([\w-]+)")
    cards = []
    for link in soup.select('a[href*="/clips/"]'):
        match = path.fullmatch(str(link["href"]))
        image = link.select_one("img[src]")
        # The card shows the clip title, uploader, view count, separator and date.
        fields = link.select("span")
        if not match or not image or len(fields) != 5:
            continue
        url = str(image["src"])
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc != "cdn.medal.tv":
            continue
        if not parsed.path.startswith(("/ugcc/content-thumbnail/", "/ugcp/", "/source/")):
            continue
        author = fields[1].get_text(strip=True).casefold()
        if not author:
            continue
        # Keep the split key stable without storing display names or temporary CDN URLs.
        group = hashlib.sha256(author.encode()).hexdigest()[:20]
        cards.append(
            (
                match[1],
                RawCandidate(
                    slug=spec.slug,
                    name=spec.name,
                    steam_appid=spec.steam_appid,
                    is_ood=spec.is_ood,
                    source="medal",
                    group_id=f"medal_author_{group}",
                    url=url,
                ),
            )
        )
    return cards


async def collect_medal_candidates(
    http: PoliteHttpClient,
    spec: GameSpec,
    cfg: PipelineConfig,
    *,
    limit: int,
    excluded_groups: set[str] | None = None,
) -> tuple[list[RawCandidate], int]:
    """Mix current and all-time player clips, capping each uploader across both feeds."""
    if not spec.medal_slug or limit <= 0 or exclusion_reason(spec):
        return [], 0
    base = f"https://medal.tv/games/{spec.medal_slug}"
    candidates = []
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    skipped = 0
    max_per_author = cfg.max_per_author_ood if spec.is_ood else cfg.max_per_author_train
    # All-time results can be dominated by a handful of prolific creators.
    # Alternate the galleries and stop each independently on its last page.
    previous: dict[str, set[str]] = {"trending": set(), "topAllTime": set()}
    for page in range(1, 18):
        for feed in list(previous):
            # Without an explicit page, even sort=topAllTime returns the trending gallery.
            url = f"{base}?sort={feed}"
            if page != 1 or feed != "trending":
                url += f"&page={page}"
            try:
                html = await http.get_text(url)
            except Exception as exc:
                logger.info("Medal %s unavailable for %s (page %d): %s", feed, spec.slug, page, exc)
                del previous[feed]
                continue
            cards = parse_medal_cards(html, spec)
            current = {clip_id for clip_id, _ in cards}
            if not current or current == previous[feed]:
                del previous[feed]
                continue
            previous[feed] = current
            for clip_id, candidate in cards:
                if clip_id in seen:
                    continue
                seen.add(clip_id)
                if excluded_groups and candidate.group_id in excluded_groups:
                    continue
                if counts[candidate.group_id] >= max_per_author:
                    skipped += 1
                    continue
                counts[candidate.group_id] += 1
                candidates.append(candidate)
                if len(candidates) >= limit:
                    return candidates, skipped
    return candidates, skipped
