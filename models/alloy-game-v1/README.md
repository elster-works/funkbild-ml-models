---
license: apache-2.0
pipeline_tag: image-classification
library_name: onnx
base_model: timm/convnext_tiny.in12k_ft_in1k
tags:
  - onnx
  - onnxruntime
  - convnext
  - video-games
  - gameplay
  - funkbild
metrics:
  - accuracy
  - f1
model-index:
  - name: funkbild-game-classifier-v1
    results:
      - task:
          type: image-classification
          name: Gameplay classification
        dataset:
          name: Funkbild v1 held-out screenshots (723 games)
          type: custom
        metrics:
          - type: accuracy
            name: Single-frame top-1
            value: 0.903069
          - type: accuracy
            name: Single-frame top-5
            value: 0.95045
          - type: f1
            name: Macro F1
            value: 0.895442
      - task:
          type: image-classification
          name: Gameplay classification
        dataset:
          name: Funkbild v1 held-out clips (1048 clips, four frames each)
          type: custom
        metrics:
          - type: accuracy
            name: Four-frame top-1
            value: 0.947519
---

# Funkbild Game Classifier v1 Tiny

[Funkbild](https://github.com/elster-works/funkbild) uses this model to suggest a game for an uploaded clip. The 30.0 MiB ONNX file recognizes **723 games**, including all 73 from [the original prototype](https://huggingface.co/elster-works/funkbild-game-classifier-poc/tree/d3e1d674dc0a7bffe07274c63bd7aaa06519d93f) and 650 additions. It can decline a suggestion when the evidence is weak.

On real clips of the original games, v1 Tiny identified **215 of 228** on its first guess, compared with 203 for the prototype. The prototype outscored Tiny on its original screenshot test. All three v1 models cover the same games. [v1 Full](https://huggingface.co/elster-works/funkbild-game-classifier-v1-full#choosing-a-v1-model) uses the same ConvNeXt Small backbone as the prototype. [v1 Nano](https://huggingface.co/elster-works/funkbild-game-classifier-v1-nano) has a smaller download and ran faster on our CPU.

[All three models](https://huggingface.co/collections/elster-works/funkbild-game-classifiers-6b2a9f85add8bd4fbfcaf0d4) · [All games and per-game scores](evaluation/games.csv) · [Benchmark results](evaluation/benchmarks.json) · [Training recipe](evaluation/recipe.json)

## Use it in Funkbild

In **Settings → Administration**, set the game suggestion model to `elster-works/funkbild-game-classifier-v1`. Funkbild downloads the three model files on first use. To change the server default, set `FUNKBILD_ML_MODEL=elster-works/funkbild-game-classifier-v1`. A saved admin setting takes precedence.

Keep `model.onnx`, `labels.json` and `model_config.json` from the same revision. Match labels across versions by slug. Class indices and embeddings are specific to each model.

If Funkbild has cached the original 73-game prototype under this repository ID, select `elster-works/funkbild-game-classifier-v1@v1.0` to download the 723-game release into a separate cache folder.

## Game coverage

New labels include League of Legends, Fortnite, Teamfight Tactics, Hearthstone, Diablo IV, StarCraft II, ARC Raiders, Escape from Tarkov and Call of Duty: Warzone.

| Catalog snapshot in 2026 | Prototype labels | v1 labels | v1 Tiny screenshot accuracy |
| --- | ---: | ---: | ---: |
| [Steam most played, Dec 12](https://store.steampowered.com/charts/mostplayed) | 42/91 | 90/91 | 89.5% of 5,067 |
| [Steam 250 most reviewed, Dec 13](https://steam250.com/reviews) | 63/247 | 241/247 | 90.2% of 13,077 |
| [Steam 250 top rated, Dec 13](https://steam250.com/top250) | 34/248 | 232/248 | 91.9% of 11,717 |
| [Twitch by viewer hours, 30 days to Dec 13](https://www.twitchmetrics.net/games/viewership) | 28/100 | 99/100 | 89.6% of 5,239 |
| [Twitch by live channels, 30 days to Dec 13](https://www.twitchmetrics.net/games/played) | 35/100 | 97/100 | 89.6% of 5,299 |
| [Blizzard games, US site map](https://www.blizzard.com/en-us/site-map) | 2/12 | 11/12 | 91.5% of 543 |
| [Activision games, US site map](https://www.blizzard.com/en-us/site-map) | 0/8 | 7/8 | 84.9% of 357 |
| [Epic most played, early December](https://store.epicgames.com/collection/most-played?lang=en-US) | 19/97 | 92/97 | 88.9% of 4,850 |
| [Xbox most played, US](https://www.xbox.com/en-US/games/browse/Popular) | 9/24 | 22/24 | 87.3% of 1,193 |
| [PS5 downloads, US and Canada, November](https://blog.playstation.com/2026/12/07/playstation-store-november-2026s-top-downloads/) | 4/20 | 18/20 | 84.7% of 978 |
| [PS5 downloads, Europe, November](https://blog.playstation.com/2026/12/07/playstation-store-november-2026s-top-downloads/) | 5/20 | 19/20 | 85.4% of 1,073 |
| [Switch lifetime sales through September](https://www.nintendo.co.jp/ir/en/finance/software/switch.html) | 0/10 | 8/10 | 75.5% of 310 |
| [Switch 2 lifetime sales through September](https://www.nintendo.co.jp/ir/en/finance/software/index.html) | 0/9 | 6/9 | 73.7% of 179 |

The prototype and v1 columns count games matched to each list. Accuracy is the share of held-out screenshots of those v1 games that the model identified on its first guess, before rejection. A game can appear in several lists. Both Twitch lists take the first 100 individual games after skipping general categories and events. Store lists omit utilities, desktop overlays, launchers, trainers and beta tests. Unmatched games remain in the totals. Steam matches require the exact AppID. See the [benchmark data](evaluation/benchmarks.json) for the dates and matching rules.

V1 lacks separate labels for three games on the Twitch lists (R2 Online, ARK: Survival Ascended and Perfect World) and two on the Blizzard site map (Warcraft Rumble and Call of Duty: Modern Warfare 2 Campaign Remastered). Grand Theft Auto V Enhanced shares the GTA V label, so its AppID counts as unmatched on Steam.

### Matching games across stores

[Per-game results](evaluation/games.csv) and `labels.json` include `steamgriddb_id` for **700 of 723 games**. That includes all 73 original games and 88 titles without a Steam AppID in this catalog. For example, [League of Legends](https://www.steamgriddb.com/game/1865) has SteamGridDB ID `1865`. We leave the ID blank for uncertain matches and classes that combine games, such as Pokémon Red and Blue.

[Funkbild’s current matcher](https://github.com/elster-works/funkbild/blob/8c2b44624fa5d7d1ffa0b209833afa0a3a5fc8a1/server/internal/games/match.go) uses titles and aliases and ignores the new ID field. Every verified SteamGridDB title matches a name or alias under Funkbild’s normalization rules. Availability in a user’s catalog and SteamGridDB search results can still affect which game Funkbild suggests.

## Accuracy

We scored each pair of exports on identical inputs with ONNX Runtime 1.32.0 on an NVIDIA A100-SXM4-40GB (CUDA, TF32 disabled). All 723 v1 labels competed on every example, including the original test. Percentages show the fraction of correct first choices before rejection. The fresh screenshots cover the original 73 games with new images from separate uploader groups.

| Test inputs | Count | Prototype | v1 Tiny | Change in points (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Prototype screenshots | 1,596 | 89.47% | 87.78% | -1.69 (-3.39 to -0.13) |
| Fresh screenshots of original games | 2,519 | 84.68% | 91.82% | +7.15 (+4.32 to +10.58) |
| Screenshots of added games | 31,364 | — | 90.31% | — |
| All v1 screenshots | 35,479 | — | 90.31% | — |
| Clips of original games | 228 | 89.04% | 94.30% | +5.26 (+0.00 to +11.16) |
| Clips of added games | 820 | — | 94.88% | — |
| All real clips | 1,048 | — | 94.75% | — |

The last column shows v1 minus the prototype in percentage points. To estimate how much the mix of games affects the difference, we resampled whole games with replacement 5,000 times and kept each pair of predictions together.

Across the full screenshot test, v1 Tiny achieved 95.05% top-5 accuracy and 0.8954 macro F1. After applying the confidence and energy thresholds, v1 suggested a game for 33,744 screenshots and got 31,634 right (93.75%). On all 1,048 real clips, v1 made 981 suggestions and got 961 right (97.96%).

The [game list](evaluation/games.csv) gives counts for each game on the original test, the fresh images and the video sample. Empty cells mean that the game or sample was unavailable for that comparison. Scores for games with few examples are less precise.

**Image sources.** A title’s chart position and the source of a screenshot are separate. On the test split, the compressed checkpoint recognized 80.14% of 4,184 Twitch previews, 94.23% of 11,877 Medal previews and 90.11% of 19,346 Steam Community screenshots. The most frequent confusion was predicting World of Tanks for Mir Tankov (15 images).

**Real clips.** On the 228 clips covering 68 of the 73 original games, v1 Tiny made 207 suggestions with 4 mistakes. The prototype made 196 suggestions with 7 mistakes.

On the same 1,048 clips across both groups, Nano identified 994 and Tiny identified 993 before rejection. The difference of +0.10 percentage points for Nano has a 95% interval of -0.74 to +0.88 points. On this sample, the difference in clip accuracy between Nano and Tiny is too small to call.

We matched playable Medal videos to held-out thumbnails by game, uploader and image content, then sampled frames at 15%, 40%, 65% and 85% of each video. We excluded clips with frames matching training, validation or unknown images. The sample covers 537 games and favors available short clips. The [evaluation report](https://huggingface.co/elster-works/funkbild-game-classifier-v1/blob/main/evaluation/evaluation_report.json) also contains a separate simulation using unrelated screenshots of each game.

**Unknown games.** V1 supports all 15 games that the prototype used to measure or tune rejection, including Hades and Among Us. The new collection contains 130 images identical to those from that older unknown set. They count only toward the added games. We used a new set of unknown games for v1 and kept the titles used for tuning separate from those used for testing.

We calibrated temperature on validation screenshots and chose both thresholds to retain at least 95% of validation inputs. V1 rejected 1,466 of 2,688 images from 30 held-out games (54.54%). On the same 2,688 images, the prototype rejected 40.10%.

## Size and speed

The ONNX file is 84.2% smaller than the prototype. A four-frame request to Funkbild ran 1.31× as fast in this test.

| Metric | Prototype | v1 Tiny |
| --- | ---: | ---: |
| ONNX file | 190.2 MiB | 30.0 MiB |
| Inference, one frame | 110.6 ms | 87.3 ms |
| Inference, four frames | 442.4 ms | 330.5 ms |
| Funkbild /predict, four frames | 468.1 ms | 357.7 ms |
| Session initialization | 478.5 ms | 109.1 ms |
| Warm session memory | 489.2 MiB | 253.5 MiB |

We ran the [prototype weights](https://huggingface.co/elster-works/funkbild-game-classifier-poc/tree/d3e1d674dc0a7bffe07274c63bd7aaa06519d93f) and v1 on a Google Colab VM (Intel(R) Xeon(R) CPU @ 2.20GHz) with ONNX Runtime 1.32.0 and two CPU threads. Inference times are medians over 60 warm runs and exclude image decoding. The Funkbild row reports the median of 228 requests per model to the [inference service](https://github.com/elster-works/funkbild/tree/8c2b44624fa5d7d1ffa0b209833afa0a3a5fc8a1/machine-learning) in process on the same clips of original games, including decoding and preprocessing. We rotated the model order on each clip. Memory is the median increase in resident memory after four batches of four frames in seven fresh processes. Hardware and runtime versions affect these numbers.

On all 35,479 test images, the ONNX export and compressed PyTorch checkpoint agreed on both the top game and whether to show the suggestion. We ran this check on CUDA.

## Training and limitations

The [release recipe](evaluation/recipe.json) preserves the original training arguments. The public release names changed after training. The ONNX weights, label order and calibration are unchanged.

We fine-tuned [Ross Wightman’s convnext_tiny.in12k_ft_in1k](https://huggingface.co/timm/convnext_tiny.in12k_ft_in1k/tree/aa096f03029c7f0ec052013f64c819b34f8ad790) for 18 epochs on a Google Colab NVIDIA A100-SXM4-40GB. We trained at 320×192 and chose 352×192 for inference using the validation set. Training used 277,666 screenshots and validation used 35,433. We preserved all original train, validation and test assignments. New uploader groups stayed in one split per game. We rejected duplicate JPEGs and images within six bits of another image’s 64-bit perceptual hash across splits.

The catalog excludes general streams like Just Chatting and desktop utilities like Wallpaper Engine. We used [CLIP](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) to flag possible non-game content in 278,724 new training images. We visually checked 16,191 candidates and removed 3,611 off-topic images. The validation, test and unknown splits kept their original checksums. Funkbild runs the classifier alone.

We separately checked 283 of the excluded Twitch stills with the strongest webcam or desktop signals. Neither model trained on these frames. The table counts how often a model declined to suggest a game. This targeted check does not measure rejection on ordinary uploads.

| Excluded Twitch stills | Count | Prototype declined | v1 Tiny declined |
| --- | ---: | ---: | ---: |
| Talking or webcam | 192 | 94 | 137 |
| Desktop or software | 91 | 74 | 54 |
| Total | 283 | 168 | 191 |

Steam Community, Steam Store, Twitch clips indexed by TwitchMetrics, Medal and game-specific galleries supplied the images. Labels come from the source pages. They can be wrong. People can also use different names or accounts across services. Menus, overlays, edited clips, mods, similar sequels and games with few examples are harder to distinguish. Unsupported games can still get a confident match. Keep suggestions editable.

This release contains a single ONNX opset 18 graph. Large projections use 8-bit storage with per-channel scales, and inference uses float32. Input `pixel_values` is a batch of RGB frames shaped `[N, 3, 192, 352]`. The model returns `logits` and a unit-length 768-value `embedding` per frame. Use a full-frame bicubic resize to preserve the corners of the HUD.

## Standalone inference

Download the bundle and put a screenshot named `frame.jpg` in the working directory.

```sh
python -m pip install huggingface_hub onnxruntime numpy pillow
hf download elster-works/funkbild-game-classifier-v1 --revision v1.0 model.onnx model_config.json labels.json --local-dir funkbild-game-v1
```

Pass one to eight frames from the same clip to `predict`. It averages logits, applies temperature scaling and returns the winning label with its confidence. Either rejection threshold can produce `None`. When `steamgriddb_id` is missing, use the slug to look up the label.

```python
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

root = Path("funkbild-game-v1")
config = json.loads((root / "model_config.json").read_text())
labels = json.loads((root / "labels.json").read_text())["labels"]
options = ort.SessionOptions()
options.intra_op_num_threads = 2
options.inter_op_num_threads = 1
model = ort.InferenceSession(str(root / "model.onnx"), options, providers=["CPUExecutionProvider"])
height, width = config["input_size"]
method = Image.Resampling[config["interpolation"].upper()]
mean = np.array(config["mean"], dtype=np.float32)
std = np.array(config["std"], dtype=np.float32)


def frame(path):
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        pixels = np.asarray(rgb.resize((width, height), method), dtype=np.float32)
    return ((pixels / 255.0 - mean) / std).transpose(2, 0, 1)


def predict(paths):
    if not 1 <= len(paths) <= 8:
        raise ValueError("Supply 1 to 8 frames from one clip")
    batch = np.stack([frame(path) for path in paths])
    logits = model.run(["logits"], {"pixel_values": batch})[0]
    scores = logits.mean(axis=0, dtype=np.float64) / config["temperature"]
    log_z = np.logaddexp.reduce(scores)
    best = int(scores.argmax())
    probability = float(np.exp(scores[best] - log_z))
    energy = -config["temperature"] * log_z
    if probability < config["confidence_threshold"] or energy > config["ood_energy_threshold"]:
        return None
    return {**labels[best], "confidence": probability}


match = predict(["frame.jpg"])
if match is not None:
    print(match["name"], match.get("steamgriddb_id"), match["confidence"])
```

## Credits

The adapted model uses the [Apache 2.0 license](LICENSE). See [NOTICE](NOTICE) for attribution and [Funkbild ML models](https://github.com/elster-works/funkbild-ml-models) for the training code. This release contains no screenshots or videos.
