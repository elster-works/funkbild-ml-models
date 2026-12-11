# Alloy game classifier training

PyTorch and `timm` training pipeline, temperature/OOD calibration, held-out evaluation, ONNX export, and Google Colab GPU orchestration for Alloy's upload-time game classifier.

Contracts live in `../SPEC.md`.

## Environment setup

This project uses `uv` with Python 3.12 (`.python-version`). Locally, `pyproject.toml` pins `torch` and `torchvision` to the `pytorch-cpu` index so tests and ONNX verification install quickly without CUDA binaries. On Google Colab, `colab_runner.py` and `train_colab.ipynb` keep Colab's preinstalled CUDA PyTorch and install only `timm`, `onnx`, `onnxruntime`, `onnxscript`, and `scikit-learn`.

On NixOS:

```bash
cd machine-learning/training
nix run nixpkgs#uv -- sync
nix run nixpkgs#uv -- run pytest
```

## Model and preprocessing choices

- **Default backbone**: `convnext_small.fb_in22k_ft_in1k` (224x224). Also supports `convnext_tiny.fb_in22k_ft_in1k`, `convnext_base.fb_in22k_ft_in1k`, `eva02_tiny_patch14_224.mim_in22k`, `eva02_tiny_patch14_336.mim_in22k_ft_in1k`, `vit_small_patch14_dinov2.lvd142m`, `vit_base_patch16_siglip_224`, and `resnet18`.
- **Dual output head**: returns `(logits, embedding)`. `embedding` is the L2-normalized penultimate backbone vector. The default classifier head is a cosine head with a learnable logit scale initialized to `16.0` (`--head-type linear` switches to a standard dropout + linear layer).
- **HUD-preserving resize**: gameplay screenshots put strong cues in the 4 corners (minimap, health, killfeed, hotbar), so standard ImageNet `CenterCrop` is never used. `--resize-mode direct` (default) stretches the full frame to `input_size`; `--resize-mode letterbox` keeps aspect ratio and pads with black. Validation, test, and `alloy-ml` inference all read the exact `input_size`, `resize_mode`, `interpolation`, `mean`, and `std` saved in `model_config.json`.
- **Augmentations**: mixes gentle `RandomResizedCrop` (`scale=(0.78, 1.0)`, `p=0.6`) with full-frame resize (`p=0.4`), mild color/gamma/grayscale shifts, simulated JPEG compression (`quality 40..95`), light Gaussian blur, `RandomErasing` (overlays/facecams), and optional Mixup/CutMix (`--mixup-alpha 0.2 --cutmix-alpha 0.2`). Horizontal flips default to `0.0` because HUD layouts are asymmetric.

## Local CLI usage

Train, calibrate, evaluate, and export in one command:

```bash
nix run nixpkgs#uv -- run python -m alloy_train.train \
  --data-dir ../../data/ml/dataset \
  --output-dir ../../data/ml/artifacts/local-run \
  --export-dir ../../data/ml/model-cache/game-classification/alloy-game-v1 \
  --backbone convnext_small.fb_in22k_ft_in1k \
  --epochs 20
```

Run calibration/evaluation or ONNX export separately on an existing checkpoint:

```bash
nix run nixpkgs#uv -- run python -m alloy_train.evaluate \
  --checkpoint ../../data/ml/artifacts/local-run/best.pt \
  --data-dir ../../data/ml/dataset \
  --output-dir ../../data/ml/artifacts/local-run

nix run nixpkgs#uv -- run python -m alloy_train.export_onnx \
  --checkpoint ../../data/ml/artifacts/local-run/best.pt \
  --data-dir ../../data/ml/dataset \
  --evaluation-report ../../data/ml/artifacts/local-run/evaluation_report.json \
  --export-dir ../../data/ml/model-cache/game-classification/alloy-game-v1
```

## Google Colab GPU runner

`alloy_train.colab_runner` provisions a named Colab GPU session (with automatic GPU fallback on quota/400 errors), uploads `data/ml/dataset_bundle.tar` and a clean source tarball of `machine-learning/training/`, installs extra packages on top of Colab's CUDA PyTorch, streams training/export logs live, downloads the model bundle and evaluation reports, and stops the session in a `finally` block so GPU compute units are not leaked.

```bash
nix run nixpkgs#uv -- run python -m alloy_train.colab_runner \
  --colab-cmd "nix run nixpkgs#uv -- tool run --from google-colab-cli --with keyrings.alt colab" \
  --gpu A100 \
  --fallback-gpus L4,T4 \
  --dataset-bundle ../../data/ml/dataset_bundle.tar \
  --local-export-dir ../../data/ml/model-cache/game-classification/alloy-game-v1 \
  --local-artifacts-dir ../../data/ml/artifacts \
  --epochs 20
```

Useful flags:

- `--colab-auth adc` or `--colab-auth oauth2`: select `google-colab-cli` authentication strategy.
- `--keep-session`: leave the VM alive after downloading artifacts.
- `--download-checkpoint`: also pull `best.pt` back locally.
- `--dry-run`: print the GPU chain, paths, and generated remote script without touching Colab.

For browser-based Colab execution, upload `train_colab.ipynb` to Google Colab.
