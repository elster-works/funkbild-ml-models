"""Training CLI for Alloy's upload-time game classifier."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from timm.utils import ModelEmaV2
from torch.utils.data import DataLoader

from alloy_train.dataset import GameplayDataset
from alloy_train.evaluate import compute_topk_accuracy, resolve_device, run_evaluation
from alloy_train.export_onnx import export_model_bundle
from alloy_train.model import (
    DEFAULT_BACKBONE,
    GameClassifier,
    resolve_backbone_data_config,
)
from alloy_train.schema import DEFAULT_MODEL_NAME, load_catalog, utc_now_iso, write_json
from alloy_train.transforms import (
    BatchMixupCutmix,
    PreprocessConfig,
    build_eval_transform,
    build_train_transform,
    compute_classification_loss,
)


def _str_to_bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in ("1", "true", "t", "yes", "y"):
        return True
    if lowered in ("0", "false", "f", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value (true/false), got {value!r}")


def _parse_input_size(value: str | None) -> tuple[int, int] | None:
    if value is None:
        return None
    cleaned = value.strip().lower()
    if "x" in cleaned:
        w_str, h_str = cleaned.split("x", 1)
        return (int(w_str), int(h_str))
    if "," in cleaned:
        w_str, h_str = cleaned.split(",", 1)
        return (int(w_str), int(h_str))
    size = int(cleaned)
    return (size, size)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_amp_dtype(amp_mode: str, device: torch.device) -> tuple[torch.dtype | None, bool]:
    """Return (autocast_dtype, use_grad_scaler) for the active device."""
    if device.type != "cuda" or amp_mode == "none":
        return None, False
    if amp_mode == "bf16":
        return torch.bfloat16, False
    if amp_mode == "fp16":
        return torch.float16, True
    # auto: bf16 on Ampere+/Ada/Hopper (A100, L4, H100), fp16 on Turing (T4)
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def compute_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return max(0.05, float(step + 1) / float(warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def set_optimizer_lrs(
    optimizer: torch.optim.Optimizer,
    base_lrs: list[float],
    multiplier: float,
) -> None:
    for group, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
        group["lr"] = base_lr * multiplier


@torch.no_grad()
def evaluate_split_quick(
    model: torch.nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    logits_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=(device.type == "cuda"))
        labels = labels.to(device, non_blocking=(device.type == "cuda"))
        ctx = (
            torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
            if amp_dtype is not None
            else nullcontext()
        )
        with ctx:
            logits, _ = model(images)
            loss = torch.nn.functional.cross_entropy(logits, labels)
        bsz = int(labels.shape[0])
        total_loss += float(loss.item()) * bsz
        total_samples += bsz
        logits_chunks.append(logits.detach().cpu().float().numpy())
        label_chunks.append(labels.detach().cpu().numpy())

    if total_samples == 0:
        return {"loss": 0.0, "top1": 0.0, "top3": 0.0, "top5": 0.0}

    all_logits = np.concatenate(logits_chunks, axis=0)
    all_labels = np.concatenate(label_chunks, axis=0)
    return {
        "loss": total_loss / total_samples,
        "top1": compute_topk_accuracy(all_logits, all_labels, k=1),
        "top3": compute_topk_accuracy(all_logits, all_labels, k=3),
        "top5": compute_topk_accuracy(all_logits, all_labels, k=5),
    }


def _build_checkpoint_payload(
    *,
    model_state_dict: dict[str, torch.Tensor],
    model: GameClassifier,
    preprocess: PreprocessConfig,
    args: argparse.Namespace,
    epoch: int,
    best_val_top1: float,
    best_val_loss: float,
    selected_source: str,
) -> dict[str, Any]:
    return {
        "model_state_dict": {k: v.detach().cpu() for k, v in model_state_dict.items()},
        "backbone": model.backbone_name,
        "head_type": model.head_type,
        "cosine_scale": model.current_cosine_scale() or model.cosine_scale_init,
        "head_dropout": model.head_dropout_prob,
        "drop_path_rate": model.drop_path_rate,
        "num_classes": model.num_classes,
        "embedding_dim": model.embedding_dim,
        "input_size": [int(preprocess.input_size[0]), int(preprocess.input_size[1])],
        "resize_mode": preprocess.resize_mode,
        "interpolation": preprocess.interpolation,
        "mean": list(preprocess.mean),
        "std": list(preprocess.std),
        "model_name": args.model_name,
        "epoch": epoch,
        "best_val_top1": best_val_top1,
        "best_val_loss": best_val_loss,
        "selected_source": selected_source,
        "trained_at": utc_now_iso(),
        "train_args": vars(args),
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    seed_everything(args.seed)
    device = resolve_device(args.device)
    amp_dtype, use_scaler = resolve_amp_dtype(args.amp, device)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    catalog = load_catalog(data_dir / "catalog.json")
    input_size_override = _parse_input_size(args.input_size)

    model = GameClassifier(
        num_classes=catalog.num_classes,
        backbone_name=args.backbone,
        pretrained=args.pretrained,
        head_type=args.head_type,
        cosine_scale=args.cosine_scale,
        head_dropout=args.head_dropout,
        drop_path_rate=args.drop_path_rate,
        img_size=input_size_override,
    )

    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(resume_ckpt["model_state_dict"], strict=True)
        print(f"[train] resumed model weights from {args.resume}", flush=True)

    resolved_cfg = resolve_backbone_data_config(
        model.backbone,
        input_size_override=input_size_override,
        interpolation_override=args.interpolation,
    )
    preprocess = PreprocessConfig(
        input_size=resolved_cfg.input_size,
        resize_mode=args.resize_mode,
        interpolation=resolved_cfg.interpolation,
        mean=resolved_cfg.mean,
        std=resolved_cfg.std,
    )

    train_transform = build_train_transform(
        preprocess,
        zoom_crop_prob=args.zoom_crop_prob,
        hflip_prob=args.hflip_prob,
        color_jitter=args.color_jitter,
        gamma_prob=args.gamma_prob,
        grayscale_prob=args.grayscale_prob,
        jpeg_prob=args.jpeg_prob,
        blur_prob=args.blur_prob,
        erase_prob=args.erase_prob,
    )
    eval_transform = build_eval_transform(preprocess)

    train_ds = GameplayDataset(data_dir, "train", transform=train_transform, catalog=catalog)
    val_ds = GameplayDataset(data_dir, "val", transform=eval_transform, catalog=catalog)

    num_workers = args.num_workers
    if num_workers < 0:
        num_workers = min(4, os.cpu_count() or 1) if device.type == "cuda" else 0

    eval_batch_size = args.eval_batch_size or max(args.batch_size, args.batch_size * 2)
    sampler = train_ds.make_weighted_sampler(power=0.5) if args.sampler == "weighted" else None

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_ds) > args.batch_size),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model.to(device)
    backbone_lr = float(args.lr)
    head_lr = float(args.head_lr) if args.head_lr is not None else backbone_lr * 5.0

    param_groups = model.parameter_groups(
        backbone_lr=backbone_lr,
        head_lr=head_lr,
        weight_decay=args.weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups)
    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    min_lr_ratio = min(1.0, max(0.0, float(args.min_lr) / max(backbone_lr, 1e-12)))

    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    mixup_cutmix = BatchMixupCutmix(
        num_classes=catalog.num_classes,
        mixup_alpha=args.mixup_alpha,
        cutmix_alpha=args.cutmix_alpha,
        prob=args.mix_prob,
        label_smoothing=args.label_smoothing,
    )

    ema: ModelEmaV2 | None = None
    if args.ema_decay > 0.0:
        ema = ModelEmaV2(model, decay=args.ema_decay)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = int(round(min(args.warmup_epochs, max(0.0, args.epochs * 0.5)) * steps_per_epoch))

    amp_label = "none" if amp_dtype is None else ("bf16" if amp_dtype == torch.bfloat16 else "fp16")
    print(
        f"[train] device={device} amp={amp_label} backbone={args.backbone} head={args.head_type} "
        f"classes={catalog.num_classes} train={len(train_ds)} val={len(val_ds)} "
        f"input={preprocess.input_size[0]}x{preprocess.input_size[1]}({preprocess.resize_mode}) "
        f"epochs={args.epochs} freeze_epochs={args.freeze_backbone_epochs} "
        f"backbone_lr={backbone_lr:.2e} head_lr={head_lr:.2e}",
        flush=True,
    )

    metrics_path = output_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")

    best_val_top1 = -1.0
    best_val_loss = float("inf")
    best_checkpoint_path = output_dir / "best.pt"
    last_checkpoint_path = output_dir / "last.pt"
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        is_linear_probe = epoch <= args.freeze_backbone_epochs
        phase = "linear_probe" if is_linear_probe else "finetune"

        if is_linear_probe:
            model.freeze_backbone()
            model.train()
            # Keep backbone normalization stats & drop_path stable while linear-probing the head.
            model.backbone.eval()
        else:
            model.unfreeze_backbone()
            model.train()

        running_loss = 0.0
        running_correct = 0
        running_samples = 0

        for images, labels in train_loader:
            lr_mult = compute_lr_multiplier(global_step, total_steps, warmup_steps, min_lr_ratio)
            set_optimizer_lrs(optimizer, base_lrs, lr_mult)

            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, non_blocking=(device.type == "cuda"))
            mixed_images, mixed_targets = mixup_cutmix(images, labels)

            optimizer.zero_grad(set_to_none=True)
            ctx = (
                torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with ctx:
                logits, _ = model(mixed_images)
                loss = compute_classification_loss(
                    logits,
                    mixed_targets,
                    label_smoothing=args.label_smoothing,
                )

            if use_scaler:
                scaler.scale(loss).backward()
                if args.grad_clip > 0.0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if args.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

            global_step += 1

            if ema is not None:
                # Warm up EMA decay early so short runs aren't stuck near initialization.
                ema.decay = min(args.ema_decay, float(1 + global_step) / float(10 + global_step))
                ema.update(model)

            bsz = int(labels.shape[0])
            running_loss += float(loss.item()) * bsz
            preds = torch.argmax(logits.detach(), dim=-1)
            target_hard = (
                torch.argmax(mixed_targets, dim=-1) if mixed_targets.ndim == 2 else mixed_targets
            )
            running_correct += int((preds == target_hard).sum().item())
            running_samples += bsz

        train_loss = running_loss / max(running_samples, 1)
        train_top1 = running_correct / max(running_samples, 1)

        raw_val = evaluate_split_quick(model, val_loader, device, amp_dtype)
        selected_val = raw_val
        selected_state = model.state_dict()
        selected_source = "raw"
        ema_val_top1: float | None = None

        if ema is not None:
            ema_val = evaluate_split_quick(ema.module, val_loader, device, amp_dtype)
            ema_val_top1 = ema_val["top1"]
            if (ema_val["top1"] > raw_val["top1"]) or (
                ema_val["top1"] == raw_val["top1"] and ema_val["loss"] < raw_val["loss"]
            ):
                selected_val = ema_val
                selected_state = ema.module.state_dict()
                selected_source = "ema"

        improved = (selected_val["top1"] > best_val_top1) or (
            selected_val["top1"] == best_val_top1 and selected_val["loss"] < best_val_loss
        )
        if improved:
            best_val_top1 = selected_val["top1"]
            best_val_loss = selected_val["loss"]
            best_payload = _build_checkpoint_payload(
                model_state_dict=selected_state,
                model=model,
                preprocess=preprocess,
                args=args,
                epoch=epoch,
                best_val_top1=best_val_top1,
                best_val_loss=best_val_loss,
                selected_source=selected_source,
            )
            torch.save(best_payload, best_checkpoint_path)

        last_payload = _build_checkpoint_payload(
            model_state_dict=selected_state,
            model=model,
            preprocess=preprocess,
            args=args,
            epoch=epoch,
            best_val_top1=best_val_top1,
            best_val_loss=best_val_loss,
            selected_source=selected_source,
        )
        torch.save(last_payload, last_checkpoint_path)

        epoch_sec = time.perf_counter() - t0
        cur_backbone_lr = next(
            (g["lr"] for g in optimizer.param_groups if str(g.get("group_name", "")).startswith("backbone")),
            0.0,
        )
        cur_head_lr = next(
            (g["lr"] for g in optimizer.param_groups if str(g.get("group_name", "")).startswith("head")),
            0.0,
        )
        metric_row: dict[str, Any] = {
            "epoch": epoch,
            "phase": phase,
            "train_loss": round(train_loss, 6),
            "train_top1": round(train_top1, 6),
            "val_loss": round(selected_val["loss"], 6),
            "val_top1": round(selected_val["top1"], 6),
            "val_top3": round(selected_val["top3"], 6),
            "val_top5": round(selected_val["top5"], 6),
            "raw_val_top1": round(raw_val["top1"], 6),
            "ema_val_top1": None if ema_val_top1 is None else round(ema_val_top1, 6),
            "selected_source": selected_source,
            "best_val_top1": round(best_val_top1, 6),
            "backbone_lr": cur_backbone_lr,
            "head_lr": cur_head_lr,
            "cosine_scale": model.current_cosine_scale(),
            "epoch_sec": round(epoch_sec, 2),
        }
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(metric_row) + "\n")

        marker = " *best*" if improved else ""
        print(
            f"[epoch {epoch:02d}/{args.epochs:02d} {phase}] "
            f"train_loss={train_loss:.4f} train_top1={train_top1:.4f} | "
            f"val_loss={selected_val['loss']:.4f} val_top1={selected_val['top1']:.4f} "
            f"val_top5={selected_val['top5']:.4f} ({selected_source}) | "
            f"lr={cur_backbone_lr:.2e}/{cur_head_lr:.2e} | {epoch_sec:.1f}s{marker}",
            flush=True,
        )

    result: dict[str, Any] = {
        "best_checkpoint": str(best_checkpoint_path),
        "last_checkpoint": str(last_checkpoint_path),
        "metrics_path": str(metrics_path),
        "best_val_top1": best_val_top1,
        "best_val_loss": best_val_loss,
    }

    if args.export_dir:
        eval_report = run_evaluation(
            checkpoint_path=best_checkpoint_path,
            data_dir=data_dir,
            output_dir=output_dir,
            batch_size=eval_batch_size,
            num_workers=num_workers,
            device_arg=args.device,
            target_id_recall=args.target_id_recall,
            clip_frames=args.clip_frames,
            trials_per_class=args.trials_per_class,
            seed=args.seed,
        )
        export_result = export_model_bundle(
            checkpoint_path=best_checkpoint_path,
            data_dir=data_dir,
            export_dir=args.export_dir,
            evaluation_report=eval_report,
            model_name=args.model_name,
            opset=args.opset,
            exporter=args.exporter,
            verify=True,
        )
        eval_report["export_verification"] = export_result.to_dict()
        write_json(output_dir / "evaluation_report.json", eval_report)
        result["evaluation_report"] = eval_report
        result["export_verification"] = export_result.to_dict()

    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Alloy's upload-time game classifier.")
    parser.add_argument("--data-dir", required=True, help="Dataset directory containing catalog.json and splits/.")
    parser.add_argument("--output-dir", required=True, help="Directory for checkpoints, metrics.jsonl, and eval reports.")
    parser.add_argument(
        "--export-dir",
        default=None,
        help="If set, automatically runs calibration, test evaluation, and ONNX bundle export after training.",
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="Model bundle name in model_config.json.")

    # Model options
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE, help="timm backbone identifier.")
    parser.add_argument(
        "--pretrained",
        type=_str_to_bool,
        default=True,
        help="Load pretrained ImageNet/CLIP/DINOv2 weights (true/false).",
    )
    parser.add_argument("--head-type", default="cosine", choices=("cosine", "linear"))
    parser.add_argument("--cosine-scale", type=float, default=16.0)
    parser.add_argument("--head-dropout", type=float, default=0.1)
    parser.add_argument("--drop-path-rate", type=float, default=0.2)

    # Preprocessing & augmentations
    parser.add_argument("--input-size", default=None, help="Input size as N or WxH (defaults to backbone native size).")
    parser.add_argument("--resize-mode", default="direct", choices=("direct", "letterbox"))
    parser.add_argument("--interpolation", default=None, choices=("bicubic", "bilinear"))
    parser.add_argument("--zoom-crop-prob", type=float, default=0.6)
    parser.add_argument("--hflip-prob", type=float, default=0.0)
    parser.add_argument("--color-jitter", type=float, default=0.2)
    parser.add_argument("--gamma-prob", type=float, default=0.25)
    parser.add_argument("--grayscale-prob", type=float, default=0.05)
    parser.add_argument("--jpeg-prob", type=float, default=0.4)
    parser.add_argument("--blur-prob", type=float, default=0.2)
    parser.add_argument("--erase-prob", type=float, default=0.25)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--cutmix-alpha", type=float, default=0.2)
    parser.add_argument("--mix-prob", type=float, default=0.5)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--sampler", default="random", choices=("random", "weighted"))

    # Optimization & schedule
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=1)
    parser.add_argument("--warmup-epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4, help="Backbone learning rate.")
    parser.add_argument("--head-lr", type=float, default=None, help="Classifier head LR (default: 5 * backbone_lr).")
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)

    # Hardware, calibration & export
    parser.add_argument("--amp", default="auto", choices=("auto", "bf16", "fp16", "none"))
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--num-workers", type=int, default=-1, help="-1 selects auto workers (4 on CUDA, 0 on CPU).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to initialize weights from.")
    parser.add_argument("--target-id-recall", type=float, default=0.95)
    parser.add_argument("--clip-frames", type=int, default=4)
    parser.add_argument("--trials-per-class", type=int, default=25)
    parser.add_argument("--opset", type=int, default=18, choices=(17, 18))
    parser.add_argument("--exporter", default="auto", choices=("auto", "dynamo", "legacy"))
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
