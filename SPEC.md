# Alloy game classifier dataset and export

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
  dataset_bundle.tar           # Compact tar archive uploaded to Google Colab
  artifacts/                   # Training logs, checkpoints, evaluation reports
  model-cache/game-classification/alloy-game-v1/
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
      "aliases": ["CS2", "Counter-Strike: Global Offensive"],
      "source_counts": {
        "steam_community": 240,
        "steam_store": 19
      }
    }
  ],
  "ood_games": [
    {
      "slug": "hades",
      "name": "Hades",
      "steam_appid": 1145360,
      "count": 40
    }
  ]
}
```

- `index` is contiguous `0 .. num_classes - 1`.
- `slug` is lowercase ASCII `[a-z0-9-]+`, unique across `classes` and `ood_games`.
- `name` is the canonical game title (matching SteamGridDB / Steam canonical naming so Alloy's catalogue name lookup and SteamGridDB search resolve it cleanly).
- `steam_appid` is an integer or `null` for non-Steam titles.

### `manifest.jsonl` and `splits/{train,val,test,ood}.jsonl`

Each line is a JSON object:

```json
{
  "id": "a1b2c3d4e5f67890",
  "rel_path": "images/counter-strike-2/a1b2c3d4e5f67890.jpg",
  "slug": "counter-strike-2",
  "name": "Counter-Strike 2",
  "class_index": 0,
  "steam_appid": 730,
  "source": "steam_community",
  "group_id": "author_76561198000000000",
  "width": 512,
  "height": 288,
  "phash": "0123456789abcdef",
  "split": "train"
}
```

- For `ood.jsonl`, `class_index` is `-1`, `split` is `"ood"`, and `rel_path` starts with `ood_images/`.
- All saved images are RGB JPEGs (quality ~90, longest side <= 512 px, shortest side >= 160 px, aspect ratio within `[0.8, 3.2]`).
- Exact SHA-256 and perceptual-hash near-duplicates (dHash/pHash Hamming distance <= 6) are removed globally across all splits before splitting.
- Train/val/test split is stratified per class (approx 80/10/10) and grouped by `group_id` so bursts from the same author/upload do not cross splits.
- `data/ml/dataset_bundle.tar` archives the contents of `data/ml/dataset/` relative to `data/ml/dataset/` (i.e. `catalog.json`, `manifest.jsonl`, `stats.json`, `splits/*.jsonl`, `images/...`, `ood_images/...`) so extracting it into `/content/dataset/` on Colab yields the exact same layout.

---

## 3. Model Bundle Contract

The exporter targets [Alloy's model bundle contract](https://github.com/zekurio/alloy/blob/dev/machine-learning/SPEC.md#model-names). It defines the files, preprocessing, outputs and thresholds that the inference service expects.
