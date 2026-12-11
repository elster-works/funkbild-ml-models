# Alloy gameplay screenshot dataset

Scrapes, filters, deduplicates, splits, and packages gameplay screenshots for Alloy's upload-time game classifier (`machine-learning/SPEC.md`, Sections 1 and 2).

## What this package builds

Running the pipeline writes outputs under gitignored `data/ml/`:

- `data/ml/dataset/catalog.json` with contiguous class indices `0..N-1` and held-out OOD games
- `data/ml/dataset/manifest.jsonl` containing every accepted image across `train`, `val`, `test`, and `ood`
- `data/ml/dataset/splits/{train,val,test,ood}.jsonl`
- `data/ml/dataset/stats.json` with split counts, per-class counts, rejection tallies, and excluded candidates
- `data/ml/dataset/images/<slug>/<id>.jpg` and `data/ml/dataset/ood_images/<slug>/<id>.jpg`
- `data/ml/dataset_bundle.tar` archiving `data/ml/dataset/` relative to its root for Colab upload

## Data sources and filtering

**Steam training and OOD games.** The catalog fetches live top-played titles from Steam's `ISteamChartsService/GetMostPlayedGames/v1/`, merges them with 70 curated PC clip staples and 15 disjoint OOD games, and validates each Steam AppID through `store.steampowered.com/api/appdetails` (`type == "game"`). An explicit denylist excludes utilities and non-games such as Wallpaper Engine (`431960`), Lossless Scaling, Soundpad, Aimlabs, Blender, Aseprite, Crosshair X, VR tools, dedicated servers, idle clickers, and duplicate game editions (for example GTA V Enhanced `3240220` alongside Legacy `271590`).

Gameplay images come from Steam Community `homecontent` screenshot grids (`mostrecent`, `trend`, and `toprated` at `imw=640`, `letterbox=false`) supplemented with official Steam Store gameplay screenshots. Each card's Steam account ID (`data-miniprofile`) becomes `group_id`, capped at 6 images per uploader for training classes and 3 per uploader for OOD games.

**Non-Steam PC staples.** Only un-gated, non-CAPTCHA public APIs are used:

- `minecraft`: `minecraft.wiki` MediaWiki API (`Category:Screenshots with GUI`, `Category:Biome screenshots`, `Category:Screenshots`) plus Modrinth modpack/shader galleries.
- `valorant`: `keremberke/valorant-object-detection` via HuggingFace `datasets-server` (un-annotated full-HUD frames across multiple maps, restored from `416x416` to native 16:9 `512x288`).
- `world-of-warcraft`: `warcraft.wiki.gg` MediaWiki API (`Category:Zone screenshots`).

League of Legends, Fortnite, and Genshin Impact were probed across Wikimedia Commons, public game wikis, HuggingFace, and Reddit JSON. None exposed an un-gated API with at least 120 clean full-frame gameplay screenshots (Reddit returned HTTP 403, gated wikis returned HTTP 401, and open LoL screenshot categories consisted largely of cropped tooltips or multi-panel skin collages), so they are excluded and recorded in `stats.json`.

## Hygiene, deduplication, and splitting

1. Decode with Pillow, apply EXIF orientation, and convert to RGB.
2. Reject corrupt files, pre-resize dimensions below `320x180`, aspect ratios outside `[0.8, 3.2]`, and blank/black frames (pixel std dev `< 12.0` or non-black pixel ratio `< 0.15`).
3. Resize longest side to at most `512 px` with LANCZOS, enforce post-resize shortest side `>= 160 px`, and save RGB JPEG at quality 90.
4. Compute exact SHA-256 and 64-bit DCT `phash` from the saved JPEG bytes and deduplicate globally across all classes and OOD games (exact SHA-256 match or `phash` Hamming distance `<= 6`).
5. Drop any training class below 120 images (or OOD game below 35) and split each surviving class 80/10/10 into `train`/`val`/`test` grouped by `group_id` so bursts from one uploader never cross splits.

## Usage

On NixOS (`uv` via nixpkgs):

```bash
cd machine-learning/dataset

# Install environment and run unit tests
nix run nixpkgs#uv -- sync
nix run nixpkgs#uv -- run pytest

# Run full scraping, deduplication, splitting, and tar bundling
nix run nixpkgs#uv -- run alloy-build-dataset

# Verify zero leakage, JPEG integrity, schema conformance, and tar bundle
nix run nixpkgs#uv -- run python verify_dataset.py
```

If `uv` is already on `PATH`, replace `nix run nixpkgs#uv --` with `uv`.
