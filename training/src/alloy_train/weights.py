"""Compact model weights shared by checkpoint loading and ONNX export."""

from __future__ import annotations

from typing import Any

import torch


def encode_weights(
    state: dict[str, torch.Tensor], storage: str
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Round once before calibration. Keep normalization, biases and counters unchanged."""
    if storage not in {"fp32", "fp16", "int8"}:
        raise ValueError(f"Unknown weight storage: {storage}")
    weights = {}
    scales = {}
    for key, tensor in state.items():
        value = tensor.detach()
        if storage != "fp32" and value.dtype == torch.float32 and value.ndim >= 2 and value.numel() >= 512:
            # Large linear and 1x1 projections account for most ConvNeXt weights.
            # Keep spatial filters and the classifier at higher precision.
            projection = value.ndim == 2 or (value.ndim == 4 and value.shape[2:] == (1, 1))
            if storage == "int8" and projection and value.numel() >= 65536 and key.startswith("backbone."):
                scale = value.abs().amax(dim=0, keepdim=True) / 127
                scale = torch.where(scale == 0, 1.0, scale)
                value = (value / scale).round().clamp(-127, 127).to(torch.int8)
                scales[key] = scale.cpu()
            else:
                value = value.half()
        weights[key] = value.cpu()
    return weights, scales


def decode_weights(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Recover float32 projections. load_state_dict also promotes any half weights."""
    weights = dict(checkpoint["model_state_dict"])
    for key, scale in checkpoint.get("weight_scales", {}).items():
        weights[key] = weights[key].float() * scale
    return weights
