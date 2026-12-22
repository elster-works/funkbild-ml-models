"""Offline regression tests for the expanded catalog and player clip source."""

from __future__ import annotations

import asyncio
import re
import unicodedata
from dataclasses import replace

import pytest

from funkbild_dataset import catalog
from funkbild_dataset.config import CURATED_OOD_GAMES, CURATED_TRAIN_GAMES, PipelineConfig
from funkbild_dataset.models import GameSpec
from funkbild_dataset.scrapers.medal import collect_medal_candidates, parse_medal_cards
from funkbild_dataset.scrapers.steam import collect_steam_candidates
from funkbild_dataset.scrapers.twitch import collect_twitch_candidates, parse_twitch_cards


def test_catalog_is_disjoint_and_each_game_has_a_source() -> None:
    specs = (*CURATED_TRAIN_GAMES, *CURATED_OOD_GAMES)
    slugs = {s.slug for s in CURATED_TRAIN_GAMES}
    grid_ids = {s.slug: s.steamgriddb_id for s in specs}
    assert grid_ids["counter-strike-2"] == 5363838
    assert grid_ids["league-of-legends"] == 1865
    assert grid_ids["teamfight-tactics"] == 5249735
    assert grid_ids["starcraft-ii"] == 34795
    assert grid_ids["pokemon-red-blue"] is None
    assert {
        "league-of-legends",
        "fortnite",
        "genshin-impact",
        "teamfight-tactics",
        "hearthstone",
        "starcraft-ii",
        "diablo-iv",
        "arc-raiders",
        "escape-from-tarkov",
        "call-of-duty-warzone",
        "world-of-warcraft",
        "beat-saber",
        "clash-royale",
    } <= slugs
    assert len(CURATED_TRAIN_GAMES) <= PipelineConfig.max_classes
    assert len(CURATED_OOD_GAMES) <= PipelineConfig.max_ood_games
    assert all(not s.is_ood for s in CURATED_TRAIN_GAMES)
    assert all(s.is_ood for s in CURATED_OOD_GAMES)
    assert all(re.fullmatch(r"[a-z0-9-]+", s.slug) for s in specs)
    assert all(s.steam_appid or s.non_steam_source or s.medal_slug or s.twitch_id for s in specs)
    for attr in ("slug", "steam_appid", "steamgriddb_id", "medal_slug", "twitch_id"):
        values = [getattr(s, attr) for s in specs if getattr(s, attr) is not None]
        assert len(values) == len(set(values))
    titles: dict[str, str] = {}
    for spec in specs:
        assert catalog.exclusion_reason(spec) is None
        for title in (spec.name, spec.slug, *spec.aliases):
            assert title and title == title.strip()
            if normalized := catalog._title_slug(title):
                assert titles.setdefault(normalized, spec.slug) == spec.slug
        if spec.medal_slug is not None:
            assert re.fullmatch(r"[a-z0-9-]+", spec.medal_slug)
        if spec.steam_appid is not None:
            assert catalog.is_denylisted_steam_app(spec.steam_appid, spec.name) is None


def test_titles_are_unambiguous_for_funkbild_name_matching() -> None:
    # Funkbild's normalizedNameKey preserves non-Latin text, unlike ASCII slugs.
    names: dict[str, str] = {}
    strip_marks = str.maketrans("", "", "™®©")
    for spec in CURATED_TRAIN_GAMES:
        for title in (spec.name, *spec.aliases):
            text = unicodedata.normalize("NFKC", title.translate(strip_marks))
            key = re.sub(r"[\W_]+", " ", text).strip().lower()
            assert key and names.setdefault(key, spec.slug) == spec.slug
    assert names["mahjong soul 雀魂麻将"] == "mahjong-soul"
    assert names["东方夜雀食堂 touhou mystia s izakaya"] == "touhou-mystias-izakaya"
    assert names["project munot"] == "transport-fever-3"


def test_non_game_filters_apply_to_all_clip_sources_and_held_out_games(monkeypatch) -> None:
    game = GameSpec("vrchat", "VRChat", 438100, twitch_id=499003)
    unknown = GameSpec("magic-the-gathering-arena", "Magic: The Gathering Arena", None, is_ood=True)
    excluded = (
        GameSpec("talk", "Different title", None, twitch_id=509658),
        GameSpec("just-chatting", "Chat", None),
        GameSpec("desktop", "Wallpaper Engine", None),
        GameSpec("stream", "Stream", None, medal_slug="justchatting"),
        GameSpec("not-a-game", "Renamed", 431960, is_ood=True),
        GameSpec("chat", "Just Chatting™", None, is_ood=True),
    )
    monkeypatch.setattr(catalog, "CURATED_TRAIN_GAMES", (game, *excluded[:4]))
    monkeypatch.setattr(catalog, "CURATED_OOD_GAMES", (unknown, *excluded[4:]))
    train, ood, _, rejections = asyncio.run(catalog.resolve_candidate_catalog(None, PipelineConfig.default()))
    assert train == [game] and ood == [unknown]
    assert {e["slug"] for e in rejections} == {s.slug for s in excluded}


def test_edition_filters_distinguish_free_samples_from_game_names() -> None:
    for name in ("Game Demo", "Game (Demo)", "Game-SDK"):
        assert catalog.is_denylisted_steam_app(None, name, "game")
    for name in ("The Demon Slayer", "Derby Demolition", "A Democracy"):
        assert catalog.is_denylisted_steam_app(None, name, "game") is None


@pytest.mark.parametrize("invalid", [0, -1, 2**31, 5363838, True, 123.5])
def test_reject_invalid_or_shared_grid_ids_before_collection(monkeypatch, invalid) -> None:
    game = GameSpec("cs2", "Counter-Strike 2", 730, steamgriddb_id=5363838)
    held = GameSpec("other", "Other", None, is_ood=True, steamgriddb_id=invalid)
    monkeypatch.setattr(catalog, "CURATED_TRAIN_GAMES", (game,))
    monkeypatch.setattr(catalog, "CURATED_OOD_GAMES", (held,))
    with pytest.raises(ValueError, match="SteamGridDB ID"):
        asyncio.run(catalog.resolve_candidate_catalog(None, PipelineConfig.default()))


@pytest.mark.parametrize("field", ["twitch_id", "medal_slug"])
def test_same_clip_feed_cannot_be_held_out_under_another_title(monkeypatch, field) -> None:
    game = GameSpec("cs2", "Counter-Strike 2", 730, medal_slug="counter-strike-2", twitch_id=32399)
    held = replace(GameSpec("other", "Other", None, is_ood=True), **{field: getattr(game, field)})
    monkeypatch.setattr(catalog, "CURATED_TRAIN_GAMES", (game,))
    monkeypatch.setattr(catalog, "CURATED_OOD_GAMES", (held,))
    with pytest.raises(ValueError, match=f"Duplicate {field}"):
        asyncio.run(catalog.resolve_candidate_catalog(None, PipelineConfig.default()))


def test_invalid_game_slug_rejected_before_staging(monkeypatch) -> None:
    monkeypatch.setattr(catalog, "CURATED_TRAIN_GAMES", (GameSpec("bad/slug", "Title", 730),))
    with pytest.raises(ValueError, match="Invalid game slug"):
        asyncio.run(catalog.resolve_candidate_catalog(None, PipelineConfig.default()))


def test_live_games_require_metadata_and_cannot_reintroduce_reserved_titles(monkeypatch) -> None:
    original = GameSpec("base", "Base", 10_000, ("Remastered",))
    held = GameSpec("test-only", "Test Only", 20_000, is_ood=True)
    monkeypatch.setattr(catalog, "CURATED_TRAIN_GAMES", (original,))
    monkeypatch.setattr(catalog, "CURATED_OOD_GAMES", (held,))

    async def charts(_http):
        return {
            20_000: (1, 200),
            431960: (2, 100),
            5: (6, 10),
            6: (3, 10),
            7: (4, 10),
            8: (5, 10),
            9: (7, 10),
            100: (101, 2),
        }

    async def details(_http, appid):
        assert appid not in (431960, 100, 10_000, 20_000)
        if appid == 8:
            return None
        name = {5: "New Édition™", 6: "New Game!", 7: "Remastered", 9: "Other"}[appid]
        return catalog.SteamAppInfo(name, "dlc" if appid == 9 else "game", [])

    monkeypatch.setattr(catalog, "fetch_steam_charts", charts)
    monkeypatch.setattr(catalog, "fetch_steam_appdetails", details)
    cfg = replace(PipelineConfig.default(), steam_top=100)
    train, ood, info, exclusions = asyncio.run(catalog.resolve_candidate_catalog(None, cfg))
    assert [s.slug for s in train] == ["base", "new-game", "new-edition"]
    assert ood == [held]
    assert set(info) == {5, 6}
    assert {item["steam_appid"] for item in exclusions} == {431960, 7, 8, 9}
    monkeypatch.setattr(catalog, "CURATED_OOD_GAMES", (replace(held, steam_appid=10_000),))
    with pytest.raises(ValueError, match="Duplicate"):
        asyncio.run(catalog.resolve_candidate_catalog(None, cfg))


def test_curated_steam_metadata_is_lazy_and_checked_before_use() -> None:
    calls = []

    class FakeHttp:
        async def get_json(self, url: str) -> dict:
            calls.append(url)
            assert "appids=10000&" in url
            data = {"name": "Base", "type": "game", "screenshots": [{"path_thumbnail": "https://foo/1.jpg"}]}
            return {"10000": {"success": True, "data": data}}

        async def get_text(self, url: str) -> str:
            calls.append(url)
            return ""

    spec = GameSpec("base", "Base", 10_000)
    cfg = PipelineConfig.default()
    candidates, _ = asyncio.run(collect_steam_candidates(FakeHttp(), spec, None, cfg))
    assert [c.url for c in candidates] == ["https://foo/1.jpg"]
    assert sum("appdetails" in url for url in calls) == 1
    calls.clear()
    invalid = catalog.SteamAppInfo("Base", "dlc", ["https://foo/2.jpg"])
    assert asyncio.run(collect_steam_candidates(FakeHttp(), spec, invalid, cfg)) == ([], 0)
    assert not calls


def _card(clip_id: str, user: str, game: str = "starcraft-2") -> str:
    return f"""
        <a href="/games/{game}/clips/{clip_id}">
          <img src="https://cdn.medal.tv/ugcc/content-thumbnail/{clip_id}.jpg?auth=temporary">
          <img alt="user-thumbnail" src="https://cdn.medal.tv/avatars/a.jpg">
          <span>Title</span><span>{user}</span><span>17 views</span><span>•</span><span>Yesterday</span>
        </a>
    """


def test_medal_cards_match_game_cdn_and_author() -> None:
    spec = GameSpec("starcraft-ii", "StarCraft II", None, medal_slug="starcraft-2")
    html = (
        _card("1", "Player A")
        + _card("2", "PLAYER A")
        + _card("3", "Player B")
        + _card("4", "Other", "fortnite")
        + _card("5", "  ")
        + _card("6", "Other").replace("cdn.medal.tv", "example.invalid")
        + _card("7", "Other").replace("ugcc/content-thumbnail", "avatars")
    )
    cards = parse_medal_cards(html, spec)
    assert [clip for clip, _ in cards] == ["1", "2", "3"]
    a, b, c = [candidate for _, candidate in cards]
    assert a.slug == spec.slug and a.source == "medal"
    assert a.url.endswith("1.jpg?auth=temporary")
    assert a.group_id == b.group_id != c.group_id
    assert "player" not in a.group_id


def test_medal_deduplicates_clips_and_caps_uploaders_across_feeds() -> None:
    class FakeHttp:
        async def get_text(self, url: str) -> str:
            if "trending" in url:
                return _card("1", "player")
            if "page=2" in url:
                return _card("3", "other")
            return _card("1", "player") + _card("2", "player")

    spec = GameSpec("starcraft-ii", "StarCraft II", None, medal_slug="starcraft-2")
    cfg = replace(PipelineConfig.default(), max_per_author_train=1)
    candidates, skipped = asyncio.run(collect_medal_candidates(FakeHttp(), spec, cfg, limit=5))
    assert len(candidates) == 2 and skipped == 1
    assert len({c.group_id for c in candidates}) == 2


def test_medal_first_all_time_page_requires_an_explicit_page_number() -> None:
    pages = []

    class FakeHttp:
        async def get_text(self, url: str) -> str:
            query = url.split("?")[1]
            pages.append(query)
            if query == "sort=topAllTime&page=1":
                return _card("2", "other")
            return _card("1", "player")

    spec = GameSpec("starcraft-ii", "StarCraft II", None, medal_slug="starcraft-2")
    candidates, _ = asyncio.run(collect_medal_candidates(FakeHttp(), spec, PipelineConfig.default(), limit=2))
    assert len(candidates) == 2
    assert pages == ["sort=trending", "sort=topAllTime&page=1"]


def test_medal_continues_trending_when_all_time_runs_out_and_skips_prior_uploaders() -> None:
    pages = []

    class FakeHttp:
        async def get_text(self, url: str) -> str:
            query = url.split("?")[1]
            pages.append(query)
            if "topAllTime" in query:
                return ""
            if query.endswith("page=2"):
                return _card("2", "returning") + _card("3", "new")
            return _card("1", "returning")

    spec = GameSpec("starcraft-ii", "StarCraft II", None, medal_slug="starcraft-2")
    prior = parse_medal_cards(_card("0", "RETURNING"), spec)[0][1].group_id
    candidates, _ = asyncio.run(
        collect_medal_candidates(FakeHttp(), spec, PipelineConfig.default(), limit=1, excluded_groups={prior})
    )
    assert len(candidates) == 1 and "/3.jpg" in candidates[0].url
    assert pages == ["sort=trending", "sort=topAllTime&page=1", "sort=trending&page=2"]


def _twitch_card(clip: str, channel: str, game: int = 33214) -> str:
    return f"""
        <div>
          <div><a href="https://clips.twitch.tv/{clip}">
            <img src="https://static-cdn.jtvnw.net/twitch-video-assets/{clip}/thumb/preview.jpg">
          </a></div>
          <div><a href="/c/{channel}">Host</a><a href="/g/{game}-fortnite">Game</a></div>
        </div>
    """


def test_clip_parsers_skip_non_games_even_with_matching_source_ids() -> None:
    chat = GameSpec("chat", "Talk", None, twitch_id=509658)
    desktop = GameSpec("desktop", "Desktop", 431960, medal_slug="wallpaper-engine")
    assert parse_twitch_cards(_twitch_card("one", "42-host", 509658), chat) == ([], False)
    assert not parse_medal_cards(_card("one", "artist").replace("starcraft-2", "wallpaper-engine"), desktop)


def test_twitch_requires_matching_category_and_channel_on_the_clip_card() -> None:
    spec = GameSpec("fortnite", "Fortnite", None, twitch_id=33214)
    html = (
        _twitch_card("one", "42-host")
        + _twitch_card("two", "42-rename")
        + _twitch_card("three", "7-other", game=332140)
        + _twitch_card("four", "missing-id")
        + _twitch_card("five", "8-bad").replace("static-cdn.jtvnw.net", "other.invalid")
        + _twitch_card("six", "9-user").replace("/thumb/", "/avatar/")
        + '<a href="?page=2" rel="next">Next</a>'
    )
    cards, more = parse_twitch_cards(html, spec)
    assert more and len(cards) == 2
    assert all(c.source == "twitch" and c.group_id == "twitch_channel_42" for c in cards)
    assert cards[0].slug == spec.slug


def test_twitch_counts_broadcasters_across_pages_and_periods() -> None:
    class FakeHttp:
        async def get_text(self, url: str) -> str:
            if "page=1&period=month" in url:
                return _twitch_card("one", "42-host") + '<a rel="next">Next</a>'
            if "page=2" in url:
                return _twitch_card("two", "42-rename")
            return _twitch_card("one", "42-host") + _twitch_card("three", "7-other")

    spec = GameSpec("fortnite", "Fortnite", None, twitch_id=33214)
    cfg = replace(PipelineConfig.default(), max_per_author_train=1)
    cards, skipped = asyncio.run(collect_twitch_candidates(FakeHttp(), spec, cfg, limit=8))
    assert [c.group_id for c in cards] == ["twitch_channel_42", "twitch_channel_7"]
    assert skipped == 1
    fresh, _ = asyncio.run(
        collect_twitch_candidates(FakeHttp(), spec, cfg, limit=1, excluded_groups={"twitch_channel_42"})
    )
    assert [c.group_id for c in fresh] == ["twitch_channel_7"]
