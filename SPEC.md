# Funkbild game classifier dataset and export

## 1. Directory Layout

`dataset/` collects and packages gameplay screenshots. `training/` trains, calibrates, evaluates and exports the classifier. Both projects use the same ignored `data/ml/` directory at the repository root.

```text
data/ml/                       # Gitignored local working artifacts
  dataset/
    catalog.json
    manifest.jsonl
    stats.json
    images/<slug>/<id>.jpg
    ood_images/<slug>/<id>.jpg
    splits/
      train.jsonl
      val.jsonl
      test.jsonl
      ood.jsonl
  dataset_bundle.tar           # Archive of the dataset for Google Colab
  artifacts/                   # Training logs, checkpoints, evaluation reports
  model-cache/game-classification/funkbild-game-v1/
    model.onnx
    model_config.json
    labels.json
    model.onnx.data            # Only for external tensors
```

---

## 2. Dataset Contract

### `catalog.json`

```json
{
  "version": 1,
  "created_at": "2026-12-10T17:00:00Z",
  "classes": [
    {
      "index": 0,
      "slug": "counter-strike-2",
      "name": "Counter-Strike 2",
      "steam_appid": 730,
      "steamgriddb_id": 5363838,
      "aliases": ["CS2", "Counter-Strike: Global Offensive"],
      "source_counts": {
        "steam_community": 240,
        "steam_store": 19
      }
    }
  ],
  "ood_games": [
    {
      "slug": "outer-wilds",
      "name": "Outer Wilds",
      "steam_appid": 753640,
      "count": 40
    }
  ]
}
```

- `index` is contiguous `0 .. num_classes - 1`.
- `slug` is lowercase ASCII `[a-z0-9-]+`, unique across `classes` and `ood_games`.
- `name` is the display title. `aliases` lists alternate names that Funkbild can match.
- `steam_appid` records the selected Steam source. It is `null` when the game was collected entirely from other sources.
- `steamgriddb_id` is an optional positive integer below 2³¹. Each verified ID must be unique across classes and held-out games. Omit it or use `null` when the mapping is ambiguous or unknown. A SteamGridDB ID and a Steam AppID identify entries in different catalogs.

### `manifest.jsonl` and `splits/{train,val,test,ood}.jsonl`

Each line holds one record.

```json
{
  "id": "a1b2c3d4e5f67890",
  "rel_path": "images/counter-strike-2/a1b2c3d4e5f67890.jpg",
  "slug": "counter-strike-2",
  "name": "Counter-Strike 2",
  "class_index": 0,
  "steam_appid": 730,
  "source": "steam_community",
  "group_id": "steam_author_76561198000000000",
  "width": 512,
  "height": 288,
  "phash": "0123456789abcdef",
  "split": "train"
}
```

- For `ood.jsonl`, `class_index` is `-1`, `split` is `"ood"`, and `rel_path` starts with `ood_images/`.
- All saved images are RGB JPEGs (quality ~90, longest side <= 512 px, shortest side >= 160 px, width-to-height ratio within `[0.4, 3.2]` to include portrait captures).
- `id` is the first 16 hex digits of the saved JPEG’s SHA-256 hash. The collector rejects exact duplicates and near-duplicates (64-bit DCT pHash Hamming distance <= 6) across all titles and splits.
- Train/val/test is approximately 80/10/10 per class. Each `(slug, group_id)` stays in one split. When extending a snapshot, prior split assignments stay fixed and the new uploader groups are split separately.
- Unknown games have no classifier output. Evaluation reserves half of the unknown titles for testing and uses the rest for calibration. A single unknown title is used only for calibration.
- `data/ml/dataset_bundle.tar` archives the contents of `data/ml/dataset/` relative to `data/ml/dataset/` (i.e. `catalog.json`, `manifest.jsonl`, `stats.json`, `splits/*.jsonl`, `images/...`, `ood_images/...`) so extracting it into `/content/dataset/` on Colab yields the exact same layout.

---

## 3. Model Bundle Contract

The exporter targets [Funkbild's model bundle contract](https://github.com/elster-works/funkbild/blob/main/machine-learning/SPEC.md#model-names). It defines the files, preprocessing, outputs and thresholds that the inference service expects.

The model version is independent of the file schema. The 73-game prototype and the three v1 releases all use schema version 1. In `model_config.json`, `input_size` is `[height, width]`. The CLI accepts `WIDTHxHEIGHT`. The two outputs are float32 logits in `labels.json` index order and a unit-length float32 embedding. Compare labels across releases by slug, since indices and embeddings depend on the trained model.

Each entry in `labels.json` carries the class index, slug, display name, Steam AppID and aliases. The exporter includes `steamgriddb_id` when verified. Readers can use it to link to a game, for example [Counter-Strike 2](https://www.steamgriddb.com/game/5363838). Older readers can ignore the extra field. The IDs are metadata and never go into the image tensor.
