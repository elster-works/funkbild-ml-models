"""Training CLI for Funkbild's upload-time game classifier."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from timm.utils import ModelEmaV3
from torch.utils.data import DataLoader

from funkbild_train.dataset import GameplayDataset
from funkbild_train.evaluate import resolve_device, run_evaluation
from funkbild_train.export_onnx import export_model_bundle
from funkbild_train.model import (
    GameClassifier,
    resolve_backbone_data_config,
)
from funkbild_train.recipe import (
    DEFAULT_BACKBONE,
    DEFAULT_INFERENCE_SIZE,
    DEFAULT_INPUT_SIZE,
    FULL_BACKBONE,
    FULL_INFERENCE_SIZE,
    FULL_INPUT_SIZE,
    NANO_BACKBONE,
    NANO_INFERENCE_SIZE,
    NANO_INPUT_SIZE,
    TrainingParser,
    training_options,
    validate_replay_options,
)
from funkbild_train.schema import DEFAULT_MODEL_NAME, load_catalog, utc_now_iso, write_json
from funkbild_train.transforms import (
    BatchMixupCutmix,
    PreprocessConfig,
    build_eval_transform,
    build_train_transform,
    compute_classification_loss,
)
from funkbild_train.weights import decode_weights, encode_weights


def _parse_input_size(value: str | None) -> tuple[int, int] | None:
    if value is None:
        return None
    parts = value.strip().lower().replace(",", "x").split("x")
    if len(parts) == 1:
        parts *= 2
    width, height = map(int, parts)
    if min(width, height) <= 0:
        raise ValueError(f"Expected positive image dimensions, got {value!r}")
    return width, height


def _frame_sizes(args: argparse.Namespace) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    training = _parse_input_size(args.input_size)
    inference = _parse_input_size(args.inference_size)
    if training is None and args.backbone == DEFAULT_BACKBONE:
        return DEFAULT_INPUT_SIZE, inference or DEFAULT_INFERENCE_SIZE
    if training is None and args.preset == "nano" and args.backbone == NANO_BACKBONE:
        return NANO_INPUT_SIZE, inference or NANO_INFERENCE_SIZE
    if training is None and args.preset == "full" and args.backbone == FULL_BACKBONE:
        return FULL_INPUT_SIZE, inference or FULL_INFERENCE_SIZE
    return training, inference or training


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
    # A T4 can allocate emulated bfloat16 tensors, but cuDNN has no matching
    # depthwise convolution kernel. Only select bfloat16 with native support.
    if torch.cuda.is_bf16_supported(including_emulation=False):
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


def _move_images(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type == "cuda":
        return images.to(device, non_blocking=True, memory_format=torch.channels_last)
    return images.to(device)


@torch.no_grad()
def validate_epoch(
    models: dict[str, torch.nn.Module],
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, dict[str, float]]:
    """Score the live and averaged models in one pass over the validation images."""
    for model in models.values():
        model.eval()
    metrics = ("loss", "top1", "top3", "top5")
    totals = {key: torch.zeros(len(metrics), device=device) for key in models}
    total_samples = 0

    for images, labels in loader:
        images = _move_images(images, device)
        labels = labels.to(device, non_blocking=(device.type == "cuda"))
        total_samples += len(labels)
        ctx = (
            torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
            if amp_dtype is not None
            else nullcontext()
        )
        with ctx:
            for key, model in models.items():
                logits, _ = model(images)
                loss = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
                # Break ties in class order, including for low-precision logits.
                ranked = logits.argsort(dim=1, descending=True, stable=True)[:, :5]
                hits = ranked == labels[:, None]
                totals[key] += torch.stack([loss, *(hits[:, :k].sum() for k in (1, 3, 5))])

    # Keep only four counters per model on the device, even for large catalogs.
    return {
        key: {name: value / max(total_samples, 1) for name, value in zip(metrics, sums.tolist(), strict=True)}
        for key, sums in totals.items()
    }


def _build_checkpoint_payload(
    *,
    model_state_dict: dict[str, torch.Tensor],
    model: GameClassifier,
    class_slugs: list[str],
    preprocess: PreprocessConfig,
    args: argparse.Namespace,
    epoch: int,
    best_val_top1: float,
    best_val_loss: float,
    selected_source: str,
) -> dict[str, Any]:
    state, scales = encode_weights(model_state_dict, args.weight_storage)
    return {
        "model_state_dict": state,
        "weight_scales": scales,
        "weight_storage": args.weight_storage,
        "backbone": model.backbone_name,
        "head_type": model.head_type,
        "cosine_scale": model.current_cosine_scale() or model.cosine_scale_init,
        "head_dropout": model.head_dropout_prob,
        "drop_path_rate": model.drop_path_rate,
        "num_classes": model.num_classes,
        "class_slugs": class_slugs,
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
    validate_replay_options(args)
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
    input_size_override, inference_size = _frame_sizes(args)

    model = GameClassifier(
        num_classes=catalog.num_classes,
        backbone_name=args.backbone,
        pretrained=args.pretrained and not args.resume,
        head_type=args.head_type,
        cosine_scale=args.cosine_scale,
        head_dropout=args.head_dropout,
        drop_path_rate=args.drop_path_rate,
        img_size=input_size_override,
    )

    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        catalog.validate_checkpoint(resume_ckpt)
        model.load_state_dict(decode_weights(resume_ckpt), strict=True)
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
    # Epoch selection uses the training resolution. Save the deployment
    # geometry before fitting temperatures and rejection thresholds.
    deployment = replace(preprocess, input_size=inference_size or preprocess.input_size)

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
    if args.replay_train:
        distinct = len(train_ds)
        train_ds.replay_training_images(args.replay_train, args.replay_passes or 1)
        print(f"[train] replay: {distinct} training images, {len(train_ds)} samples per epoch", flush=True)
    val_ds = GameplayDataset(data_dir, "val", transform=eval_transform, catalog=catalog)

    num_workers = args.num_workers
    if num_workers < 0:
        num_workers = min(8, os.cpu_count() or 1) if device.type == "cuda" else 0

    eval_batch_size = args.eval_batch_size or max(args.batch_size, args.batch_size * 2)
    sampler = train_ds.make_weighted_sampler(power=0.5) if args.sampler == "weighted" else None

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_ds) > args.batch_size),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=(device.type == "cuda"),
    )

    model.to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    backbone_lr = float(args.lr)
    head_lr = float(args.head_lr) if args.head_lr is not None else backbone_lr * 5.0

    param_groups = model.parameter_groups(
        backbone_lr=backbone_lr,
        head_lr=head_lr,
        weight_decay=args.weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups, fused=device.type == "cuda")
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

    ema: ModelEmaV3 | None = None
    if args.ema_decay > 0.0:
        ema = ModelEmaV3(model, decay=args.ema_decay)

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

        # Keep counters on the device to avoid synchronizing CUDA on every step.
        running_loss = torch.zeros((), device=device)
        running_correct = torch.zeros((), dtype=torch.long, device=device)
        running_samples = 0

        # A T4 can spend more than the Colab idle timeout on a single epoch.
        # Report completed work without synchronizing any CUDA tensors.
        next_progress = t0 + 120
        for batch, (images, labels) in enumerate(train_loader, start=1):
            lr_mult = compute_lr_multiplier(global_step, total_steps, warmup_steps, min_lr_ratio)
            set_optimizer_lrs(optimizer, base_lrs, lr_mult)

            images = _move_images(images, device)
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
            running_loss += loss.detach() * bsz
            preds = torch.argmax(logits.detach(), dim=-1)
            target_hard = (
                torch.argmax(mixed_targets, dim=-1) if mixed_targets.ndim == 2 else mixed_targets
            )
            running_correct += (preds == target_hard).sum()
            running_samples += bsz
            now = time.perf_counter()
            if now >= next_progress:
                print(
                    f"[train] epoch={epoch}/{args.epochs} batch={batch}/{len(train_loader)} "
                    f"images/s={running_samples / (now - t0):.1f}",
                    flush=True,
                )
                next_progress = now + 120

        train_loss = running_loss.item() / max(running_samples, 1)
        train_top1 = running_correct.item() / max(running_samples, 1)

        candidates: dict[str, torch.nn.Module] = {"raw": model}
        if ema is not None:
            candidates["ema"] = ema.module
        scores = validate_epoch(candidates, val_loader, device, amp_dtype)
        raw_val = scores["raw"]
        selected_val = raw_val
        selected_state = model.state_dict()
        selected_source = "raw"
        ema_val_top1: float | None = None

        if ema is not None:
            ema_val = scores["ema"]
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

        last_payload = _build_checkpoint_payload(
            model_state_dict=selected_state,
            model=model,
            class_slugs=catalog.class_slugs,
            preprocess=deployment,
            args=args,
            epoch=epoch,
            best_val_top1=best_val_top1,
            best_val_loss=best_val_loss,
            selected_source=selected_source,
        )
        if improved:
            temp = best_checkpoint_path.with_suffix(".tmp")
            torch.save(last_payload, temp)
            temp.replace(best_checkpoint_path)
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
    parser = TrainingParser(
        description="Train Funkbild's upload-time game classifier.", parents=[training_options()], allow_abbrev=False
    )
    parser.add_argument("--data-dir", required=True, help="Dataset directory containing catalog.json and splits/.")
    parser.add_argument("--output-dir", required=True, help="Directory for checkpoints, metrics.jsonl, and eval reports.")
    parser.add_argument(
        "--export-dir",
        default=None,
        help="If set, automatically runs calibration, test evaluation, and ONNX bundle export after training.",
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="Model bundle name in model_config.json.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
