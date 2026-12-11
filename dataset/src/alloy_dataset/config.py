"""Catalog definitions, non-game denylist, and dataset hygiene constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from alloy_dataset.models import GameSpec


@dataclass(frozen=True)
class PipelineConfig:
    repo_root: Path
    dataset_dir: Path
    bundle_path: Path
    # Target counts
    target_per_class: int = 220
    min_per_class: int = 120
    max_per_class: int = 260
    target_per_ood: int = 42
    min_per_ood: int = 35
    max_per_ood: int = 50
    min_classes: int = 60
    max_classes: int = 75
    min_ood_games: int = 12
    max_ood_games: int = 15
    # Candidate diversity caps
    max_per_author_train: int = 6
    max_per_author_ood: int = 3
    max_store_screenshots: int = 20
    # Image hygiene thresholds (must satisfy machine-learning/SPEC.md Section 2)
    min_pre_width: int = 320
    min_pre_height: int = 180
    min_post_short_side: int = 160
    max_post_long_side: int = 512
    min_aspect_ratio: float = 0.8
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
    download_concurrency: int = 18
    request_timeout_s: float = 20.0
    max_retries: int = 4
    user_agent: str = (
        "Mozilla/5.0 (X11; Linux x86_64) AlloyDatasetCollector/0.1 (https://github.com/alloy-app/alloy)"
    )

    @classmethod
    def default(cls, repo_root: Path | None = None) -> PipelineConfig:
        root = repo_root or Path(__file__).resolve().parents[4]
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
    4262460: "ROB RUN (botted/idle chart anomaly)",
    4150720: "Drunken Goddess Reflux (chart anomaly)",
    # Duplicate editions of canonical training classes
    3240220: "Grand Theft Auto V Enhanced (duplicate visual class of 271590)",
    72850: "The Elder Scrolls V: Skyrim Legacy (duplicate of 489830)",
    2399830: "ARK: Survival Ascended (overlapping edition of 346110)",
    10: "Counter-Strike (legacy edition of 730)",
    240: "Counter-Strike: Source (legacy edition of 730)",
    2868840: "Slay the Spire 2 (sequel to training class 646570)",
    1030300: "Hollow Knight: Silksong (sequel to training class 367520)",
    848450: "Subnautica: Below Zero (spin-off of training class 264710)",
    1145350: "Hades II (sequel to OOD game 1145360)",
    1281930: "tModLoader (Terraria mod loader, overlaps 105600)",
}

NON_GAME_NAME_SUBSTRINGS: tuple[str, ...] = (
    "dedicated server",
    "soundtrack",
    "wallpaper",
    "benchmark",
    "playtest",
    "demo",
    " sdk",
    "mod tools",
    "overlay",
    "crosshair",
    "scaling",
    "soundpad",
)

# Documented non-Steam PC staples that could not be included via un-gated, non-CAPTCHA public APIs
# with >= 120 clean, diverse, full-frame gameplay screenshots.
DOCUMENTED_EXCLUDED_NON_STEAM: list[dict[str, object]] = [
    {
        "slug": "league-of-legends",
        "name": "League of Legends",
        "steam_appid": None,
        "reason": (
            "No un-gated public API with >= 120 clean full-frame gameplay screenshots: "
            "Reddit JSON returned HTTP 403 Blocked, wiki.leagueoflegends.com Category:Screenshots "
            "mostly holds small cropped tooltips/UI popups and Category:Skin screenshots holds "
            "multi-panel SkinSpotlights collages rather than natural full-screen gameplay."
        ),
    },
    {
        "slug": "fortnite",
        "name": "Fortnite",
        "steam_appid": None,
        "reason": (
            "No un-gated public API with >= 120 clean full-frame gameplay screenshots: "
            "Reddit JSON returned HTTP 403 Blocked, fortnite.wiki.gg returned HTTP 401, "
            "Wikimedia Commons had 0 gameplay hits, and public HuggingFace datasets only "
            "contained text or isolated character assets."
        ),
    },
    {
        "slug": "genshin-impact",
        "name": "Genshin Impact",
        "steam_appid": None,
        "reason": (
            "No un-gated public API with >= 120 clean full-frame gameplay screenshots: "
            "Reddit JSON returned HTTP 403 Blocked, Wikimedia Commons had only 7 screenshot hits, "
            "and public HuggingFace datasets were audio/portrait datasets rather than gameplay."
        ),
    },
]

# 70 curated Steam PC clip/screenshot staples + 3 non-Steam staples (73 total target classes).
CURATED_TRAIN_GAMES: tuple[GameSpec, ...] = (
    # --- Tactical / Arena / Hero / BR Shooters ---
    GameSpec("counter-strike-2", "Counter-Strike 2", 730, ("CS2", "CS:GO", "Counter-Strike: Global Offensive")),
    GameSpec("pubg-battlegrounds", "PUBG: BATTLEGROUNDS", 578080, ("PUBG", "PlayerUnknown's Battlegrounds")),
    GameSpec("apex-legends", "Apex Legends", 1172470, ("Apex",)),
    GameSpec("rainbow-six-siege", "Tom Clancy's Rainbow Six Siege", 359550, ("R6", "R6S", "Rainbow Six Siege")),
    GameSpec("overwatch-2", "Overwatch 2", 2357570, ("Overwatch", "OW2")),
    GameSpec("marvel-rivals", "Marvel Rivals", 2767030, ()),
    GameSpec("deadlock", "Deadlock", 1422450, ()),
    GameSpec("team-fortress-2", "Team Fortress 2", 440, ("TF2",)),
    GameSpec("helldivers-2", "HELLDIVERS 2", 553850, ("Helldivers 2",)),
    GameSpec("destiny-2", "Destiny 2", 1085660, ("D2",)),
    GameSpec("warframe", "Warframe", 230410, ()),
    GameSpec("battlefield-1", "Battlefield 1", 1238840, ("BF1",)),
    GameSpec("battlefield-2042", "Battlefield 2042", 1517290, ("BF2042",)),
    GameSpec("halo-infinite", "Halo Infinite", 1240440, ()),
    GameSpec("squad", "Squad", 393380, ()),
    GameSpec("hell-let-loose", "Hell Let Loose", 686810, ("HLL",)),
    GameSpec("arma-3", "Arma 3", 107410, ()),
    # --- MOBA / Competitive / Sports / Fighting / Racing / Sim ---
    GameSpec("dota-2", "Dota 2", 570, ("DOTA 2",)),
    GameSpec("rocket-league", "Rocket League", 252950, ("RL",)),
    GameSpec("war-thunder", "War Thunder", 236390, ()),
    GameSpec("forza-horizon-5", "Forza Horizon 5", 1551360, ("FH5",)),
    GameSpec("beamng-drive", "BeamNG.drive", 284160, ("BeamNG",)),
    GameSpec("euro-truck-simulator-2", "Euro Truck Simulator 2", 227300, ("ETS2",)),
    GameSpec("street-fighter-6", "Street Fighter 6", 1364780, ("SF6",)),
    GameSpec("tekken-8", "TEKKEN 8", 1778820, ("Tekken 8",)),
    GameSpec("chivalry-2", "Chivalry 2", 1824220, ()),
    GameSpec("mordhau", "MORDHAU", 629760, ("Mordhau",)),
    # --- Survival / Sandbox / Co-op / Horror ---
    GameSpec("rust", "Rust", 252490, ()),
    GameSpec("dayz", "DayZ", 221100, ()),
    GameSpec("dead-by-daylight", "Dead by Daylight", 381210, ("DBD",)),
    GameSpec("left-4-dead-2", "Left 4 Dead 2", 550, ("L4D2",)),
    GameSpec("garrys-mod", "Garry's Mod", 4000, ("GMod",)),
    GameSpec("phasmophobia", "Phasmophobia", 739630, ("Phasmo",)),
    GameSpec("lethal-company", "Lethal Company", 1966720, ()),
    GameSpec("repo", "R.E.P.O.", 3241660, ("REPO",)),
    GameSpec("content-warning", "Content Warning", 2881650, ()),
    GameSpec("escape-the-backrooms", "Escape the Backrooms", 1943950, ()),
    GameSpec("schedule-i", "Schedule I", 3164500, ("Schedule 1",)),
    GameSpec("deep-rock-galactic", "Deep Rock Galactic", 548430, ("DRG",)),
    GameSpec("sea-of-thieves", "Sea of Thieves", 1172620, ("SoT", "Sea of Thieves: 2026 Edition")),
    GameSpec("valheim", "Valheim", 892970, ()),
    GameSpec("palworld", "Palworld", 1623730, ()),
    GameSpec("project-zomboid", "Project Zomboid", 108600, ("PZ",)),
    GameSpec("ark-survival-evolved", "ARK: Survival Evolved", 346110, ("ARK",)),
    GameSpec("unturned", "Unturned", 304930, ()),
    GameSpec("vrchat", "VRChat", 438100, ("VRC",)),
    # --- Action RPG / Open World / Singleplayer ---
    GameSpec(
        "grand-theft-auto-v",
        "Grand Theft Auto V",
        271590,
        ("GTA V", "GTAV", "Grand Theft Auto V Legacy", "Grand Theft Auto V Enhanced"),
    ),
    GameSpec("red-dead-redemption-2", "Red Dead Redemption 2", 1174180, ("RDR2",)),
    GameSpec("cyberpunk-2077", "Cyberpunk 2077", 1091500, ("CP2077",)),
    GameSpec("elden-ring", "ELDEN RING", 1245620, ("Elden Ring",)),
    GameSpec("baldurs-gate-3", "Baldur's Gate 3", 1086940, ("BG3",)),
    GameSpec("the-witcher-3-wild-hunt", "The Witcher 3: Wild Hunt", 292030, ("Witcher 3", "TW3")),
    GameSpec(
        "skyrim-special-edition",
        "The Elder Scrolls V: Skyrim Special Edition",
        489830,
        ("Skyrim", "Skyrim SE"),
    ),
    GameSpec("fallout-4", "Fallout 4", 377160, ("FO4",)),
    GameSpec("monster-hunter-world", "Monster Hunter: World", 582010, ("MHW",)),
    GameSpec("monster-hunter-wilds", "Monster Hunter Wilds", 2246340, ("MHWilds",)),
    GameSpec("path-of-exile", "Path of Exile", 238960, ("PoE",)),
    GameSpec("path-of-exile-2", "Path of Exile 2", 2694490, ("PoE 2", "PoE2")),
    GameSpec("no-mans-sky", "No Man's Sky", 275850, ("NMS",)),
    GameSpec("subnautica", "Subnautica", 264710, ()),
    # --- Indie / 2D / Factory / Roguelike / Strategy ---
    GameSpec("terraria", "Terraria", 105600, ()),
    GameSpec("stardew-valley", "Stardew Valley", 413150, ()),
    GameSpec("hollow-knight", "Hollow Knight", 367520, ()),
    GameSpec("risk-of-rain-2", "Risk of Rain 2", 632360, ("RoR2",)),
    GameSpec(
        "the-binding-of-isaac-rebirth", "The Binding of Isaac: Rebirth", 250900, ("Binding of Isaac", "TBOI")
    ),
    GameSpec("slay-the-spire", "Slay the Spire", 646570, ("StS",)),
    GameSpec("geometry-dash", "Geometry Dash", 322170, ("GD",)),
    GameSpec("satisfactory", "Satisfactory", 526870, ()),
    GameSpec("factorio", "Factorio", 427520, ()),
    GameSpec("rimworld", "RimWorld", 294100, ()),
    # --- Non-Steam PC staples from un-gated public APIs ---
    GameSpec(
        "minecraft",
        "Minecraft",
        None,
        ("Minecraft: Java Edition", "MC"),
        non_steam_source="minecraft",
    ),
    GameSpec(
        "valorant",
        "VALORANT",
        None,
        ("Valorant",),
        non_steam_source="valorant",
    ),
    GameSpec(
        "world-of-warcraft",
        "World of Warcraft",
        None,
        ("WoW", "World of Warcraft Classic"),
        non_steam_source="world_of_warcraft",
    ),
)

# 15 held-out OOD Steam games: zero franchise/IP overlap with CURATED_TRAIN_GAMES,
# spanning hard-negative FPS/action/survival plus strategy, puzzle, card, and indie genres.
CURATED_OOD_GAMES: tuple[GameSpec, ...] = (
    GameSpec("hades", "Hades", 1145360, (), is_ood=True),
    GameSpec("balatro", "Balatro", 2379780, (), is_ood=True),
    GameSpec("portal-2", "Portal 2", 620, (), is_ood=True),
    GameSpec("celeste", "Celeste", 504230, (), is_ood=True),
    GameSpec("civilization-vi", "Sid Meier's Civilization VI", 289070, ("Civ 6", "Civilization VI"), is_ood=True),
    GameSpec("cities-skylines", "Cities: Skylines", 255710, (), is_ood=True),
    GameSpec("god-of-war", "God of War", 1593500, (), is_ood=True),
    GameSpec("doom-eternal", "DOOM Eternal", 782330, (), is_ood=True),
    GameSpec("ultrakill", "ULTRAKILL", 1229490, (), is_ood=True),
    GameSpec("vampire-survivors", "Vampire Survivors", 1794680, (), is_ood=True),
    GameSpec("dont-starve-together", "Don't Starve Together", 322330, ("DST",), is_ood=True),
    GameSpec("hearts-of-iron-iv", "Hearts of Iron IV", 394360, ("HOI4",), is_ood=True),
    GameSpec("human-fall-flat", "Human Fall Flat", 477160, (), is_ood=True),
    GameSpec("cuphead", "Cuphead", 268910, (), is_ood=True),
    GameSpec("among-us", "Among Us", 945360, (), is_ood=True),
)
