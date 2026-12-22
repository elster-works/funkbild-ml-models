# Gameplay screenshots

The [catalog](src/funkbild_dataset/games.csv) lists the games to collect and a separate set of games to keep unknown. The final labels come from the games that pass the image and uploader checks. See [the data format](../SPEC.md) for the files written under `data/ml/`.

## Build and verify

Run these commands from `dataset/` with Python 3.12. On NixOS you can use `nix run nixpkgs#uv --` in place of `uv`.

```sh
uv run --locked funkbild-build-dataset
uv run --locked funkbild-verify-dataset
```

The builder writes `../data/ml/dataset/` and `../data/ml/dataset_bundle.tar`. Rebuilding replaces both. Use `--dataset-dir` and `--bundle-path` together to keep another snapshot. The verifier checks labels, split assignments, uploader groups and near-duplicates. It also checks the archived images and split files against the verified dataset.

### Extend a previous release

To compare models on the same screenshots, keep the old dataset in a separate directory. For example, with the 73-game prototype dataset under `../data/ml/baseline/dataset/` run

```sh
uv run --locked funkbild-build-dataset --base-dataset ../data/ml/baseline/dataset
uv run --locked funkbild-verify-dataset --base-dataset ../data/ml/baseline/dataset
```

The builder registers the original images before collecting new ones, preserves their splits and skips existing uploader groups within each game. A game moving from unknown to supported gets a fresh collection. Verification checks that every previously supported image kept its split and group, even when class indices changed.

Add `--only-new-games` to the build command to freeze the existing samples and fetch just the games missing from the base dataset. By default, the builder also fills gaps in older games up to the sample target.

If collection stops, repeat the build command with `--resume`. Each completed game has a checkpoint. The builder checks the catalog, settings, base manifest and saved image hashes before reusing progress.

## Coverage and sources

Each row in the catalog identifies one game. Use `train` for a classifier label or `ood` to reserve a game for unknown-game evaluation. Leave unused sources blank and separate aliases with `|`. Keep slugs and source IDs unique. Collection order decides which title keeps a near-duplicate.

Use `steamgriddb_id` to link a title across stores. For Steam games, follow the [SteamGridDB redirect](https://www.steamgriddb.com/steam/730) for the AppID and check the title and edition on the resulting game page. For other platforms, verify the game page directly. Leave the field blank for uncertain matches and labels that combine distinct games. The collector reads these IDs offline.

Funkbild currently looks up games by title and alias. If SteamGridDB uses a different name, add it as an alias. Include the full spelling of multilingual names such as `Mahjong Soul (雀魂麻将)`. Funkbild preserves non-Latin characters when matching titles.

- The default catalog includes games from Steam, Battle.net, Riot, Epic, consoles and mobile. Add `--steam-top 100` to consider additional [Steam chart](https://store.steampowered.com/charts/mostplayed) entries. New entries need Store game metadata and must pass the utility, duplicate and reserved-title filters.
- Steam Community supplies player screenshots. Steam Store screenshots only supplement training.
- [TwitchMetrics](https://www.twitchmetrics.net/games/viewership) indexes public Twitch clip previews. The collector checks the numeric game ID on each card and groups by broadcaster ID. Category and title filters exclude general streams such as Just Chatting and utilities such as Wallpaper Engine, including from the unknown-game set. An individual clip can still be mislabeled by its uploader.
- [Medal](https://medal.tv/) supplies previews from each game's trending and all-time galleries. The collector alternates between them and groups by a hash of the uploader name. Neither clip source requires storing videos.
- Minecraft, Valorant and World of Warcraft also have [game-specific sources](src/funkbild_dataset/scrapers/non_steam.py). Source labels can include menus, edited thumbnails and mislabeled clips. Author keys are specific to their source and may change with display names.

The default targets are 560 images per supported title and 96 per unknown title. Steam Community, Twitch and Medal each contribute at most six frames per uploader per game, or three for unknown games. Games need at least 120 usable images and three distinct groups for training, or 35 images to serve as unknowns. The filter keeps dark playfields with bright detail spread across the frame.

For individual off-topic clips, add the reviewed frame’s `id` from the training manifest to [non_game_frames.txt](src/funkbild_dataset/non_game_frames.txt), one per line. The IDs identify the saved JPEGs. They contain no URLs or uploader names. Collection skips an exact match under any game. Verification, resume and base imports report a conflict if an excluded frame is already present. Keep evaluation splits fixed when comparing releases.

Check `stats.json` for actual counts, rejected images and excluded games. Public feeds change over time, so keep the verified snapshot for comparisons.
