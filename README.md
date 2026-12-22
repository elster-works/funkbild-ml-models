# Funkbild ML models

[Funkbild](https://github.com/elster-works/funkbild) uses these models to suggest a game when someone uploads a clip. The [Hugging Face collection](https://huggingface.co/collections/elster-works/funkbild-game-classifiers-6b2a9f85add8bd4fbfcaf0d4) includes Nano, Tiny and Full. All three cover **723 games**, including the 73 from the original prototype. Search the [game list](models/funkbild-game-v1/evaluation/games.csv) by title, slug, Steam AppID or SteamGridDB ID.

| Model on Hugging Face | ONNX file | CPU, 4 frames | Games | Clips of prototype games | All clips | All screenshots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [v1 Nano](https://huggingface.co/elster-works/funkbild-game-classifier-v1-nano) | 16.7 MiB | 526 ms | 723 | 218 / 228 | 994 / 1,048 | 89.25% |
| [v1 Tiny](https://huggingface.co/elster-works/funkbild-game-classifier-v1) | 30.0 MiB | 1110 ms | 723 | 215 / 228 | 993 / 1,048 | 90.31% |
| [v1 Full](https://huggingface.co/elster-works/funkbild-game-classifier-v1-full) | 51.3 MiB | 2307 ms | 723 | 221 / 228 | 999 / 1,048 | 90.99% |
| [PoC](https://huggingface.co/elster-works/funkbild-game-classifier-poc) | 190.2 MiB | 1669 ms | 73 | 203 / 228 | — | — |

[Nano](models/funkbild-game-v1-nano/README.md) has the smallest download and is a good starting point for clip uploads. [Standard v1](models/funkbild-game-v1/README.md) uses ConvNeXt Tiny. [Full](models/funkbild-game-v1-full/README.md#choosing-a-v1-model) uses the same ConvNeXt Small backbone as the prototype and had the highest screenshot accuracy. It also rejected 62.35% of 2,688 screenshots from unsupported games, compared with 54.54% for Tiny, 54.09% for Nano and 40.10% for the prototype.

Scores count first guesses before rejection. We used four frames per clip and 35,479 individual screenshots. The 228 clips of the original games cover 68 of the original 73 labels. On all 1,048 clips, Full got the most first guesses right. After Funkbild applied each model’s thresholds, Tiny showed 961 correct suggestions and 20 wrong ones, Full showed 959 correct and 24 wrong, and Nano showed 957 correct and 20 wrong.

CPU times are medians over 60 warm ONNX Runtime calls on the same Colab host with two CPU threads. They exclude decoding and preprocessing. The [four-model comparison](models/funkbild-game-v1-full/evaluation/benchmarks.json) also includes end-to-end Funkbild timings and memory use. Earlier Tiny and Nano cards report measurements from a separate host.

## Try a model in Funkbild

Tiny uses the model ID `elster-works/funkbild-game-classifier-v1`. On a fresh install, [funkbild-ml](https://github.com/elster-works/funkbild/tree/main/machine-learning) downloads the 723-game bundle on first use. To change models, open **Settings → Administration** and set the game suggestion model to one of these IDs.

- **Tiny** · `elster-works/funkbild-game-classifier-v1@v1.0`
- **Nano** · `elster-works/funkbild-game-classifier-v1-nano@v1.0`
- **Full** · `elster-works/funkbild-game-classifier-v1-full@v1.0`

**Upgrading from 73 games** — Funkbild reuses the cached prototype when you select its old ID. The `@v1.0` suffix downloads the release into a separate cache folder, so you can keep both. The [archived PoC](https://huggingface.co/elster-works/funkbild-game-classifier-poc) keeps the original weights. Use `elster-works/funkbild-game-classifier-v1@poc` for the exact original bundle. Former `zekurio/alloy-game-classifier-*` and v2 repository links redirect to their current counterparts.

To make Nano the [Funkbild server default](https://github.com/elster-works/funkbild#game-suggestions), set the following environment variable. A saved admin setting takes precedence.

```sh
FUNKBILD_ML_MODEL=elster-works/funkbild-game-classifier-v1-nano
```

If you call `funkbild-ml` directly, set `MACHINE_LEARNING_DEFAULT_MODEL=elster-works/funkbild-game-classifier-v1-nano` on that service. It applies only when the request omits the model name.

For a local export, put `model.onnx`, `model_config.json` and `labels.json` together under `data/ml/model-cache/game-classification/funkbild-game-v1/`. Set `MACHINE_LEARNING_CACHE_FOLDER` in `funkbild-ml` to the absolute path of this checkout’s `data/ml/model-cache` and select `funkbild-game-v1` in Funkbild.

Always use the labels and thresholds that came with the model. Compare predictions across releases by slug, since class indices and embeddings can differ.

## Game coverage

The December 2026 snapshots below count games with a matching label. They exclude general streaming categories such as Just Chatting and utilities such as Wallpaper Engine. The [coverage report](models/funkbild-game-v1/README.md#game-coverage) also covers Epic, Xbox, PlayStation and Nintendo.

| List | PoC | v1 | Gaps in v1 |
| --- | ---: | ---: | --- |
| [Steam most played](https://store.steampowered.com/charts/mostplayed) | 42/91 | 90/91 | Grand Theft Auto V Enhanced shares the GTA V label. Its separate AppID does not count as a direct match. |
| [Twitch viewer hours](https://www.twitchmetrics.net/games/viewership) | 28/100 | 99/100 | R2 Online |
| [Twitch live channels](https://www.twitchmetrics.net/games/played) | 35/100 | 97/100 | R2 Online, ARK: Survival Ascended and Perfect World |
| [Blizzard games](https://www.blizzard.com/en-us/site-map) | 2/12 | 11/12 | Warcraft Rumble |
| [Activision games](https://www.blizzard.com/en-us/site-map) | 0/8 | 7/8 | Call of Duty: Modern Warfare 2 Campaign Remastered |

Coverage counts labels. Accuracy varies by game. For example, Full recognized 54 of 56 Hearthstone screenshots and 12 of 28 Call of Duty: Warzone screenshots. Check the [per-game results](models/funkbild-game-v1-full/evaluation/games.csv) for the titles you care about. Keep suggestions editable, especially for similar sequels and unsupported games.

Use the slug to compare labels across releases. The catalog includes a verified `steamgriddb_id` for 700 games, including all 73 from the prototype. The other 23 have no confirmed one-to-one match. Steam AppIDs are separate. Funkbild currently looks up games by title and alias.

## Build a model

1. Follow the [dataset guide](dataset/README.md) to collect gameplay images, split by uploader and verify the archive.
2. Follow the [training guide](training/README.md) to train locally or on Google Colab, evaluate the classifier and export the three files.

[The specification](SPEC.md) describes the dataset and links to Funkbild’s model bundle contract. Screenshots, checkpoints and exports stay under the ignored `data/` directory.

## Tests

Each project uses Python 3.12 and its own uv lockfile. From the repository root run

```sh
(cd dataset && uv run --locked pytest)
(cd training && uv run --locked pytest)
```
