"""Public Twitch clip stills indexed by TwitchMetrics, grouped by the broadcaster."""

from __future__ import annotations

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


def parse_twitch_cards(html: str, spec: GameSpec) -> tuple[list[RawCandidate], bool]:
    """Require a Twitch thumbnail, a channel and the exact game ID on the same card."""
    if not spec.twitch_id or exclusion_reason(spec):
        return [], False
    soup = BeautifulSoup(html, "lxml")
    cards = []
    for link in soup.select('a[href^="https://clips.twitch.tv/"]'):
        card = link.parent.parent
        image = link.select_one("img[src]")
        channel = card.select_one('a[href^="/c/"]')
        game = card.select_one('a[href^="/g/"]')
        if not image or not channel or not game:
            continue
        broadcaster = re.fullmatch(r"/c/(\d+)-[^/]+", str(channel["href"]))
        if not broadcaster or not re.fullmatch(rf"/g/{spec.twitch_id}-[^/]+", str(game["href"])):
            continue
        url = str(image["src"])
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc != "static-cdn.jtvnw.net":
            continue
        if not parsed.path.startswith("/twitch-video-assets/") or "/thumb/" not in parsed.path:
            continue
        cards.append(
            RawCandidate(
                slug=spec.slug,
                name=spec.name,
                steam_appid=spec.steam_appid,
                is_ood=spec.is_ood,
                source="twitch",
                group_id=f"twitch_channel_{broadcaster[1]}",
                url=url,
            )
        )
    return cards, soup.select_one('a[rel="next"]') is not None


async def collect_twitch_candidates(
    http: PoliteHttpClient,
    spec: GameSpec,
    cfg: PipelineConfig,
    *,
    limit: int,
    excluded_groups: set[str] | None = None,
) -> tuple[list[RawCandidate], int]:
    if not spec.twitch_id or limit <= 0 or exclusion_reason(spec):
        return [], 0
    base = f"https://www.twitchmetrics.net/g/{spec.twitch_id}/clips"
    cap = cfg.max_per_author_ood if spec.is_ood else cfg.max_per_author_train
    candidates = []
    skipped = 0
    counts: Counter[str] = Counter()
    seen: set[str] = set()
    # Recent broadcasts first. Older and weekly charts can fill sparse titles.
    for period in ("&period=month", "", "&period=week"):
        for page in range(1, 11):
            try:
                html = await http.get_text(f"{base}?page={page}{period}")
            except Exception as exc:
                logger.info("Twitch grid unavailable for %s (page %d): %s", spec.slug, page, exc)
                break
            cards, has_more = parse_twitch_cards(html, spec)
            for candidate in cards:
                if candidate.url in seen:
                    continue
                seen.add(candidate.url)
                if excluded_groups and candidate.group_id in excluded_groups:
                    continue
                if counts[candidate.group_id] >= cap:
                    skipped += 1
                    continue
                counts[candidate.group_id] += 1
                candidates.append(candidate)
                if len(candidates) >= limit:
                    return candidates, skipped
            if not has_more or not cards:
                break
    return candidates, skipped
