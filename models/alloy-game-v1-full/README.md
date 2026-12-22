---
license: apache-2.0
pipeline_tag: image-classification
library_name: onnx
base_model: timm/convnext_small.fb_in22k_ft_in1k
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
  - name: funkbild-game-classifier-v1-full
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
            value: 0.90989
          - type: accuracy
            name: Single-frame top-5
            value: 0.956763
          - type: f1
            name: Macro F1
            value: 0.902529
      - task:
          type: image-classification
          name: Gameplay classification
        dataset:
          name: Funkbild v1 held-out clips (1048 clips, four frames each)
          type: custom
        metrics:
          - type: accuracy
            name: Four-frame top-1
            value: 0.953244
---

# Funkbild Game Classifier v1 Full

[Funkbild](https://github.com/elster-works/funkbild) uses this model to suggest a game for an uploaded clip. The 51.3 MiB ONNX file recognizes **723 games**, including all 73 from [the original prototype](https://huggingface.co/elster-works/funkbild-game-classifier-poc/tree/d3e1d674dc0a7bffe07274c63bd7aaa06519d93f) and 650 additions. It can decline a suggestion when the evidence is weak.

Full uses the same ConvNeXt Small backbone as the prototype. It identified **999 of 1,048** held-out clips and **90.99%** of 35,479 individual screenshots. [Tiny](https://huggingface.co/elster-works/funkbild-game-classifier-v1) and [Nano](https://huggingface.co/elster-works/funkbild-game-classifier-v1-nano) use the same labels with smaller backbones.

[All three models](https://huggingface.co/collections/elster-works/funkbild-game-classifiers-6b2a9f85add8bd4fbfcaf0d4) · [All games and per-game scores](evaluation/games.csv) · [Benchmark results](evaluation/benchmarks.json) · [Training recipe](evaluation/recipe.json)

## Use it in Funkbild

In **Settings → Administration**, set the game suggestion model to `elster-works/funkbild-game-classifier-v1-full`. Funkbild downloads the three model files on first use. To change the server default, set `FUNKBILD_ML_MODEL=elster-works/funkbild-game-classifier-v1-full`. A saved admin setting takes precedence.

Keep `model.onnx`, `labels.json` and `model_config.json` from the same revision. Match labels across versions by slug. Class indices and embeddings are specific to each model.

For a pinned download, use `elster-works/funkbild-game-classifier-v1-full@v1.0` in Funkbild.

## Game coverage

New labels include League of Legends, Fortnite, Teamfight Tactics, Hearthstone, Diablo IV, StarCraft II, ARC Raiders, Escape from Tarkov and Call of Duty: Warzone.

| Catalog snapshot in 2026 | Prototype labels | v1 labels | v1 Full screenshot accuracy |
| --- | ---: | ---: | ---: |
| [Steam most played, Dec 12](https://store.steampowered.com/charts/mostplayed) | 42/91 | 90/91 | 90.6% of 5,067 |
| [Steam 250 most reviewed, Dec 13](https://steam250.com/reviews) | 63/247 | 241/247 | 91.2% of 13,077 |
| [Steam 250 top rated, Dec 13](https://steam250.com/top250) | 34/248 | 232/248 | 92.9% of 11,717 |
| [Twitch by viewer hours, 30 days to Dec 13](https://www.twitchmetrics.net/games/viewership) | 28/100 | 99/100 | 90.6% of 5,239 |
| [Twitch by live channels, 30 days to Dec 13](https://www.twitchmetrics.net/games/played) | 35/100 | 97/100 | 90.7% of 5,299 |
| [Blizzard games, US site map](https://www.blizzard.com/en-us/site-map) | 2/12 | 11/12 | 92.3% of 543 |
| [Activision games, US site map](https://www.blizzard.com/en-us/site-map) | 0/8 | 7/8 | 83.8% of 357 |
| [Epic most played, early December](https://store.epicgames.com/collection/most-played?lang=en-US) | 19/97 | 92/97 | 89.7% of 4,850 |
| [Xbox most played, US](https://www.xbox.com/en-US/games/browse/Popular) | 9/24 | 22/24 | 88.3% of 1,193 |
| [PS5 downloads, US and Canada, November](https://blog.playstation.com/2026/12/07/playstation-store-november-2026s-top-downloads/) | 4/20 | 18/20 | 86.8% of 978 |
| [PS5 downloads, Europe, November](https://blog.playstation.com/2026/12/07/playstation-store-november-2026s-top-downloads/) | 5/20 | 19/20 | 87.9% of 1,073 |
| [Switch lifetime sales through September](https://www.nintendo.co.jp/ir/en/finance/software/switch.html) | 0/10 | 8/10 | 78.4% of 310 |
| [Switch 2 lifetime sales through September](https://www.nintendo.co.jp/ir/en/finance/software/index.html) | 0/9 | 6/9 | 73.2% of 179 |

The prototype and v1 columns count games matched to each list. Accuracy is the share of held-out screenshots of those v1 games that the model identified on its first guess, before rejection. A game can appear in several lists. Both Twitch lists take the first 100 individual games after skipping general categories and events. Store lists omit utilities, desktop overlays, launchers, trainers and beta tests. Unmatched games remain in the totals. Steam matches require the exact AppID. See the [benchmark data](evaluation/benchmarks.json) for the dates and matching rules.

V1 lacks separate labels for three games on the Twitch lists (R2 Online, ARK: Survival Ascended and Perfect World) and two on the Blizzard site map (Warcraft Rumble and Call of Duty: Modern Warfare 2 Campaign Remastered). Grand Theft Auto V Enhanced shares the GTA V label, so its AppID counts as unmatched on Steam.

### Matching games across stores

[Per-game results](evaluation/games.csv) and `labels.json` include `steamgriddb_id` for **700 of 723 games**. That includes all 73 original games and 88 titles without a Steam AppID in this catalog. For example, [League of Legends](https://www.steamgriddb.com/game/1865) has SteamGridDB ID `1865`. We leave the ID blank for uncertain matches and classes that combine games, such as Pokémon Red and Blue.

[Funkbild’s current matcher](https://github.com/elster-works/funkbild/blob/8c2b44624fa5d7d1ffa0b209833afa0a3a5fc8a1/server/internal/games/match.go) uses titles and aliases and ignores the new ID field. Every verified SteamGridDB title matches a name or alias under Funkbild’s normalization rules. Availability in a user’s catalog and SteamGridDB search results can still affect which game Funkbild suggests.

## Choosing a v1 model

Each model scored the same 35,479 screenshots and 1,048 real clips. A correct clip means the first guess matched the game before applying thresholds. The two suggestion columns count decisions after rejection. CPU time covers four frames on the same host.

| Model | Screenshots | Correct clips | Suggestions | Wrong suggestions | Download | CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 90.99% | 999 / 1,048 | 983 | 24 | 51.3 MiB | 2307 ms |
| Tiny | 90.31% | 993 / 1,048 | 981 | 20 | 30.0 MiB | 1110 ms |
| Nano | 89.25% | 994 / 1,048 | 977 | 20 | 16.7 MiB | 526 ms |

Full got the most first guesses right. Once Funkbild applied each model’s thresholds, Tiny showed 961 correct suggestions, Full showed 959 and Nano showed 957. There was little difference in correct suggestions on these clips. Full’s clearest gains were on individual screenshots and rejection of unsupported games.

The next table shows the change in first-guess accuracy in percentage points, with 95% intervals from resampling games. An interval crossing zero leaves the direction of the difference uncertain.

| Comparison | Screenshots | Clips |
| --- | ---: | ---: |
| Full minus Tiny | +0.68 (+0.45 to +0.92) | +0.57 (-0.28 to +1.48) |
| Full minus Nano | +1.74 (+1.47 to +2.01) | +0.48 (-0.48 to +1.52) |

## Accuracy

We scored each pair of exports on identical inputs with ONNX Runtime 1.32.0 on an NVIDIA A100-SXM4-40GB (CUDA, TF32 disabled). All 723 v1 labels competed on every example, including the original test. Percentages show the fraction of correct first choices before rejection. The fresh screenshots cover the original 73 games with new images from separate uploader groups.

| Test inputs | Count | Prototype | v1 Full | Change in points (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Prototype screenshots | 1,596 | 89.47% | 89.72% | +0.25 (-1.63 to +1.99) |
| Fresh screenshots of original games | 2,519 | 84.68% | 92.66% | +7.98 (+5.09 to +11.45) |
| Screenshots of added games | 31,364 | — | 90.92% | — |
| All v1 screenshots | 35,479 | — | 90.99% | — |
| Clips of original games | 228 | 89.04% | 96.93% | +7.89 (+2.26 to +13.98) |
| Clips of added games | 820 | — | 94.88% | — |
| All real clips | 1,048 | — | 95.32% | — |

The last column shows v1 minus the prototype in percentage points. To estimate how much the mix of games affects the difference, we resampled whole games with replacement 5,000 times and kept each pair of predictions together.

Across the full screenshot test, v1 Full achieved 95.68% top-5 accuracy and 0.9025 macro F1. After applying the confidence and energy thresholds, v1 suggested a game for 33,718 screenshots and got 31,774 right (94.23%). On all 1,048 real clips, v1 made 983 suggestions and got 959 right (97.56%).

On the 1,596 original test images, Full predicted a newly added game 129 times. In a separate check, we ranked just the original 73 labels using the same model scores. That recovered 75 correct answers. This check assumes the game is one of the original 73. Funkbild uses the full set of labels.

The [game list](evaluation/games.csv) gives counts for each game on the original test, the fresh images and the video sample. Empty cells mean that the game or sample was unavailable for that comparison. Scores for games with few examples are less precise.

**Image sources.** A title’s chart position and the source of a screenshot are separate. On the test split, the compressed checkpoint recognized 80.45% of 4,184 Twitch previews, 94.49% of 11,877 Medal previews and 91.10% of 19,346 Steam Community screenshots. One recurring error was predicting World of Tanks for Mir Tankov (12 images).

**Real clips.** On the 228 clips covering 68 of the 73 original games, v1 Full made 209 suggestions with 3 mistakes. The prototype made 196 suggestions with 7 mistakes.

We matched playable Medal videos to held-out thumbnails by game, uploader and image content, then sampled frames at 15%, 40%, 65% and 85% of each video. We excluded clips with frames matching training, validation or unknown images. The sample covers 537 games and favors available short clips. The [evaluation report](https://huggingface.co/elster-works/funkbild-game-classifier-v1-full/blob/main/evaluation/evaluation_report.json) also contains a separate simulation using unrelated screenshots of each game.

**Unknown games.** V1 supports all 15 games that the prototype used to measure or tune rejection, including Hades and Among Us. The new collection contains 130 images identical to those from that older unknown set. They count only toward the added games. We used a new set of unknown games for v1 and kept the titles used for tuning separate from those used for testing.

We calibrated temperature on validation screenshots and chose both thresholds to retain at least 95% of validation inputs. V1 rejected 1,676 of 2,688 images from 30 held-out games (62.35%). On the same 2,688 images, the prototype rejected 40.10%.

## Size and speed

The download is 73.0% smaller than the prototype. Full processes 47% more pixels per frame (384×192 versus 224×224) and took longer to run on our CPU. On the same 228 clips of original games, Funkbild took a median 2,342 ms per four-frame request for Full and 1,708 ms for the prototype. Times varied substantially on this shared host. The 95th percentiles were 4,095 ms for Full and 3,145 ms for the prototype.

| Metric | Prototype | v1 Full |
| --- | ---: | ---: |
| ONNX file | 190.2 MiB | 51.3 MiB |
| Inference, one frame | 422.4 ms | 589.0 ms |
| Inference, four frames | 1668.6 ms | 2307.1 ms |
| Funkbild /predict, four frames | 1707.7 ms | 2341.8 ms |
| Session initialization | 666.4 ms | 256.0 ms |
| Warm session memory | 495.4 MiB | 285.5 MiB |

We ran the [prototype weights](https://huggingface.co/elster-works/funkbild-game-classifier-poc/tree/d3e1d674dc0a7bffe07274c63bd7aaa06519d93f) and v1 on a Google Colab VM (Intel(R) Xeon(R) CPU @ 2.20GHz) with ONNX Runtime 1.32.0 and two CPU threads. Inference times are medians over 60 warm runs and exclude image decoding. The Funkbild row reports the median of 228 requests per model to the [inference service](https://github.com/elster-works/funkbild/tree/8c2b44624fa5d7d1ffa0b209833afa0a3a5fc8a1/machine-learning) in process on the same clips of original games, including decoding and preprocessing. We rotated the model order on each clip. Memory is the median increase in resident memory after four batches of four frames in seven fresh processes. Hardware and runtime versions affect these numbers.

The ONNX export and compact PyTorch checkpoint agreed on the top choice and the rejection decision for all 35,479 held-out frames. We ran this check on CUDA.

## Training and limitations

The [release recipe](evaluation/recipe.json) preserves the original training arguments. The public release names changed after training. The ONNX weights, label order and calibration are unchanged.

We fine-tuned [convnext_small.fb_in22k_ft_in1k from timm](https://huggingface.co/timm/convnext_small.fb_in22k_ft_in1k/tree/fe6b358aa409414cdb522ae3d43a2c9922f7cc1b) for 18 epochs on a Google Colab NVIDIA A100-SXM4-40GB. We selected epoch 17 on validation accuracy. We trained at 352×192 and chose 384×192 for inference using the validation set. Training used 277,666 screenshots and validation used 35,433. We preserved all original train, validation and test assignments. New uploader groups stayed in one split per game. We rejected duplicate JPEGs and images within six bits of another image’s 64-bit perceptual hash across splits.

The catalog excludes general streams like Just Chatting and desktop utilities like Wallpaper Engine. We used [CLIP](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) to flag possible non-game content in 278,724 new training images. We visually checked 16,191 candidates and removed 3,611 off-topic images. The validation, test and unknown splits kept their original checksums. Funkbild runs the classifier alone.

We removed the reviewed exclusions before training Full. Its rejection benchmark measures other games. It does not measure rejection of webcams or desktop utilities.

Steam Community, Steam Store, Twitch clips indexed by TwitchMetrics, Medal and game-specific galleries supplied the images. Labels come from the source pages. They can be wrong. People can also use different names or accounts across services. Menus, overlays, edited clips, mods, similar sequels and games with few examples are harder to distinguish. Unsupported games can still get a confident match. Keep suggestions editable.

This release contains a single ONNX opset 18 graph. Large projections use 8-bit storage with per-channel scales, and inference uses float32. Input `pixel_values` is a batch of RGB frames shaped `[N, 3, 192, 384]`. The model returns `logits` and a unit-length 768-value `embedding` per frame. Use a full-frame bicubic resize to preserve the corners of the HUD.

## Standalone inference

Download the bundle and put a screenshot named `frame.jpg` in the working directory.

```sh
python -m pip install huggingface_hub onnxruntime numpy pillow
hf download elster-works/funkbild-game-classifier-v1-full --revision v1.0 model.onnx model_config.json labels.json --local-dir funkbild-game-v1-full
```

Pass one to eight frames from the same clip to `predict`. It averages logits, applies temperature scaling and returns the winning label with its confidence. Either rejection threshold can produce `None`. When `steamgriddb_id` is missing, use the slug to look up the label.

```python
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

root = Path("funkbild-game-v1-full")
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
