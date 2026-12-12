# Alloy ML models

Build the game classifier that [Alloy](https://github.com/zekurio/alloy) uses to suggest games when someone uploads a clip.

1. Follow the [dataset guide](dataset/README.md) to collect screenshots, split them by uploader and create `data/ml/dataset_bundle.tar`.
2. Follow the [training guide](training/README.md) to train locally or on Google Colab, evaluate the classifier and export an ONNX bundle.
3. To try the export in [alloy-ml](https://github.com/zekurio/alloy/tree/dev/machine-learning), set `MACHINE_LEARNING_CACHE_FOLDER` to the absolute path of this checkout's `data/ml/model-cache` and select `alloy-game-v1` in Alloy's game suggestion settings.

See [SPEC.md](SPEC.md) for the dataset layout and the link to Alloy's model bundle contract. Screenshots, checkpoints and exports stay under the ignored `data/` directory.

## Tests

Each project uses Python 3.12 and its own uv lockfile. From the repository root run

```sh
(cd dataset && uv run --locked pytest)
(cd training && uv run --locked pytest)
```
