"""Training options shared by the local CLI and the Colab launcher."""

from __future__ import annotations

import argparse

from funkbild_train.schema import DEFAULT_MODEL_NAME

DEFAULT_BACKBONE = "convnext_tiny.in12k_ft_in1k"
DEFAULT_INPUT_SIZE = (320, 192)  # width, height
DEFAULT_INFERENCE_SIZE = (352, 192)
NANO_BACKBONE = "convnext_nano.in12k"
NANO_MODEL_NAME = DEFAULT_MODEL_NAME + "-nano"
NANO_INPUT_SIZE = (288, 192)
NANO_INFERENCE_SIZE = (320, 192)
FULL_BACKBONE = "convnext_small.fb_in22k_ft_in1k"
FULL_MODEL_NAME = DEFAULT_MODEL_NAME + "-full"
FULL_INPUT_SIZE = (352, 192)
FULL_INFERENCE_SIZE = (384, 192)


class TrainingParser(argparse.ArgumentParser):
    """Apply preset defaults before explicit options, independent of argument order."""

    def parse_args(self, args=None, namespace=None):
        selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        selector.add_argument("--preset")
        selected, _ = selector.parse_known_args(args)
        defaults = None
        if selected.preset == "full":
            defaults = argparse.Namespace(
                backbone=FULL_BACKBONE,
                model_name=FULL_MODEL_NAME,
                lr=7.5e-5,
                drop_path_rate=0.2,
            )
        elif selected.preset == "nano":
            defaults = argparse.Namespace(
                backbone=NANO_BACKBONE,
                model_name=NANO_MODEL_NAME,
                lr=1.4e-4,
                head_lr=9e-4,
                drop_path_rate=0.16,
                label_smoothing=0.075,
                zoom_crop_prob=0.4,
                mix_prob=0.42,
            )
        if defaults is not None:
            if namespace is not None:
                vars(defaults).update(vars(namespace))
            namespace = defaults
        return super().parse_args(args, namespace)


def _str_to_bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in ("1", "true", "t", "yes", "y"):
        return True
    if lowered in ("0", "false", "f", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value (true/false), got {value!r}")


def validate_replay_options(args: argparse.Namespace) -> None:
    if args.replay_passes is not None and (not args.replay_train or args.replay_passes < 1):
        raise ValueError("--replay-passes requires --replay-train and a positive number of extra passes")


def training_options() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--preset", choices=("tiny", "nano", "full"), default="tiny",
        help="Choose the v1 training recipe and bundle name. Individual options override the preset.",
    )
    parser.add_argument(
        "--weight-storage",
        choices=("int8", "fp16", "fp32"),
        default="int8",
        help="Storage for large weights. int8 packs projections and keeps spatial filters at fp16. "
        "ONNX inference still uses float32.",
    )

    # Model options
    parser.add_argument("--resume", help="Initialize a new schedule from the weights in a local checkpoint.")
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE, help="timm backbone identifier.")
    parser.add_argument(
        "--pretrained",
        type=_str_to_bool,
        default=True,
        help="Load pretrained ImageNet/CLIP/DINOv2 weights (true/false).",
    )
    parser.add_argument("--head-type", default="cosine", choices=("cosine", "linear"))
    parser.add_argument("--cosine-scale", type=float, default=18.0)
    parser.add_argument("--head-dropout", type=float, default=0.1)
    parser.add_argument("--drop-path-rate", type=float, default=0.14)

    # Preprocessing & augmentations
    parser.add_argument(
        "--input-size",
        help="Training size as N or WxH. An explicit size also applies to export unless --inference-size is set.",
    )
    parser.add_argument(
        "--inference-size",
        help="Calibration and export size. Defaults are 352x192 for Tiny, 320x192 for Nano and 384x192 for Full.",
    )
    parser.add_argument("--resize-mode", default="direct", choices=("direct", "letterbox"))
    parser.add_argument("--interpolation", default=None, choices=("bicubic", "bilinear"))
    parser.add_argument("--zoom-crop-prob", type=float, default=0.38)
    parser.add_argument("--hflip-prob", type=float, default=0.0)
    parser.add_argument("--color-jitter", type=float, default=0.2)
    parser.add_argument("--gamma-prob", type=float, default=0.25)
    parser.add_argument("--grayscale-prob", type=float, default=0.05)
    parser.add_argument("--jpeg-prob", type=float, default=0.35)
    parser.add_argument("--blur-prob", type=float, default=0.12)
    parser.add_argument("--erase-prob", type=float, default=0.20)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--cutmix-alpha", type=float, default=0.2)
    parser.add_argument("--mix-prob", type=float, default=0.35)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--sampler", default="random", choices=("random", "weighted"))
    parser.add_argument(
        "--replay-train", help="Previous train.jsonl to sample more often. All images must still be in training."
    )
    parser.add_argument(
        "--replay-passes", type=int, help="Extra copies of the previous training subset per epoch (default 1)."
    )

    # Optimization & schedule
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=1)
    parser.add_argument("--warmup-epochs", type=float, default=1.75)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=9e-5, help="Backbone learning rate.")
    parser.add_argument("--head-lr", type=float, default=8e-4, help="Classifier head learning rate.")
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)

    # Hardware, calibration & export
    parser.add_argument("--amp", default="auto", choices=("auto", "bf16", "fp16", "none"))
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument(
        "--num-workers", type=int, default=-1, help="-1 selects up to 8 workers on CUDA, 0 on CPU."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-id-recall", type=float, default=0.95)
    parser.add_argument("--clip-frames", type=int, default=4)
    parser.add_argument("--trials-per-class", type=int, default=25)
    parser.add_argument("--opset", type=int, default=18, choices=(17, 18))
    parser.add_argument("--exporter", default="auto", choices=("auto", "dynamo", "legacy"))
    return parser
