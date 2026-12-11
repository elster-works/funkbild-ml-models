"""GameClassifier architecture wrapping timm backbones with dual logits + embedding outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import timm
import timm.data
import torch
import torch.nn as nn
import torch.nn.functional as F

from alloy_train.schema import InterpolationMode

HeadType = Literal["cosine", "linear"]

DEFAULT_BACKBONE = "convnext_small.fb_in22k_ft_in1k"

SUPPORTED_BACKBONES: tuple[str, ...] = (
    "convnext_small.fb_in22k_ft_in1k",
    "convnext_tiny.fb_in22k_ft_in1k",
    "convnext_base.fb_in22k_ft_in1k",
    "eva02_tiny_patch14_224.mim_in22k",
    "eva02_tiny_patch14_336.mim_in22k_ft_in1k",
    "vit_small_patch14_dinov2.lvd142m",
    "vit_base_patch16_siglip_224",
    "resnet18",
)

# Compatibility aliases for common tag spellings that differ slightly in timm's registry.
BACKBONE_ALIASES: dict[str, str] = {
    "eva02_tiny_patch14_224.mim_in22k_ft_in1k": "eva02_tiny_patch14_224.mim_in22k",
}


def resolve_backbone_name(backbone_name: str) -> str:
    return BACKBONE_ALIASES.get(backbone_name, backbone_name)


@dataclass(frozen=True)
class ResolvedBackboneDataConfig:
    input_size: tuple[int, int]  # (width, height)
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    interpolation: InterpolationMode


class CosineClassifier(nn.Module):
    """Cosine-normalized classification head with a learnable logit scale."""

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        init_scale: float = 16.0,
        min_scale: float = 1.0,
        max_scale: float = 64.0,
    ) -> None:
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.num_classes = int(num_classes)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)

        self.weight = nn.Parameter(torch.empty(self.num_classes, self.embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = nn.Parameter(torch.tensor(float(init_scale), dtype=torch.float32))

    def forward(self, normalized_embedding: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        scale = torch.clamp(self.scale, min=self.min_scale, max=self.max_scale)
        if torch.is_autocast_enabled():
            norm_weight = F.normalize(weight.float(), p=2, dim=-1, eps=1e-6).to(
                normalized_embedding.dtype
            )
            scale = scale.to(normalized_embedding.dtype)
        else:
            norm_weight = F.normalize(weight, p=2, dim=-1, eps=1e-6)
        return scale * F.linear(normalized_embedding, norm_weight)


def _create_timm_backbone(
    backbone_name: str,
    *,
    pretrained: bool,
    drop_path_rate: float,
    img_size: tuple[int, int] | None,
) -> nn.Module:
    base_kwargs: dict[str, Any] = {
        "pretrained": pretrained,
        "num_classes": 0,
    }
    optional_kwargs: dict[str, Any] = {}
    if drop_path_rate > 0.0:
        optional_kwargs["drop_path_rate"] = float(drop_path_rate)
    if img_size is not None:
        # timm expects (height, width) for img_size on ViT/EVA02/SigLIP/DINOv2 models.
        optional_kwargs["img_size"] = (int(img_size[1]), int(img_size[0]))

    try:
        return timm.create_model(backbone_name, **base_kwargs, **optional_kwargs)
    except TypeError:
        # Retry progressively stripping kwargs unsupported by CNN backbones (e.g. resnet18, convnext).
        if "img_size" in optional_kwargs:
            reduced = {k: v for k, v in optional_kwargs.items() if k != "img_size"}
            try:
                return timm.create_model(backbone_name, **base_kwargs, **reduced)
            except TypeError:
                pass
        return timm.create_model(backbone_name, **base_kwargs)


def resolve_backbone_data_config(
    backbone: nn.Module,
    *,
    input_size_override: tuple[int, int] | None = None,
    interpolation_override: InterpolationMode | None = None,
) -> ResolvedBackboneDataConfig:
    """Resolve mean/std/input_size/interpolation from a timm backbone with optional overrides."""
    cfg = timm.data.resolve_model_data_config(backbone)

    raw_size = cfg.get("input_size", (3, 224, 224))
    if len(raw_size) == 3:
        _, default_h, default_w = raw_size
    elif len(raw_size) == 2:
        default_h, default_w = raw_size
    else:
        default_h, default_w = 224, 224

    input_size = input_size_override if input_size_override is not None else (int(default_w), int(default_h))

    raw_interp = str(cfg.get("interpolation", "bicubic")).lower()
    if interpolation_override is not None:
        interpolation: InterpolationMode = interpolation_override
    elif raw_interp == "bilinear":
        interpolation = "bilinear"
    else:
        interpolation = "bicubic"

    raw_mean = cfg.get("mean", (0.485, 0.456, 0.406))
    raw_std = cfg.get("std", (0.229, 0.224, 0.225))
    mean = (float(raw_mean[0]), float(raw_mean[1]), float(raw_mean[2]))
    std = (float(raw_std[0]), float(raw_std[1]), float(raw_std[2]))

    return ResolvedBackboneDataConfig(
        input_size=input_size,
        mean=mean,
        std=std,
        interpolation=interpolation,
    )


class GameClassifier(nn.Module):
    """Upload-time game classifier returning (logits, l2_normalized_embedding)."""

    def __init__(
        self,
        num_classes: int,
        backbone_name: str = DEFAULT_BACKBONE,
        *,
        pretrained: bool = True,
        head_type: HeadType = "cosine",
        cosine_scale: float = 16.0,
        head_dropout: float = 0.1,
        drop_path_rate: float = 0.2,
        img_size: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if head_type not in ("cosine", "linear"):
            raise ValueError(f"head_type must be 'cosine' or 'linear', got {head_type!r}")

        self.num_classes = int(num_classes)
        self.backbone_name = resolve_backbone_name(str(backbone_name))
        self.head_type: HeadType = head_type
        self.cosine_scale_init = float(cosine_scale)
        self.head_dropout_prob = float(head_dropout)
        self.drop_path_rate = float(drop_path_rate)

        self.backbone = _create_timm_backbone(
            self.backbone_name,
            pretrained=pretrained,
            drop_path_rate=self.drop_path_rate,
            img_size=img_size,
        )
        embedding_dim = getattr(self.backbone, "num_features", None)
        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise RuntimeError(
                f"Unable to determine embedding_dim from timm backbone {self.backbone_name!r}"
            )
        self.embedding_dim = embedding_dim

        self.head_dropout = nn.Dropout(p=self.head_dropout_prob)
        if self.head_type == "cosine":
            self.head: nn.Module = CosineClassifier(
                embedding_dim=self.embedding_dim,
                num_classes=self.num_classes,
                init_scale=self.cosine_scale_init,
            )
        else:
            self.head = nn.Linear(self.embedding_dim, self.num_classes)

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.head.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True
        for param in self.head.parameters():
            param.requires_grad = True

    def current_cosine_scale(self) -> float | None:
        if isinstance(self.head, CosineClassifier):
            return float(self.head.scale.detach().clamp(self.head.min_scale, self.head.max_scale).item())
        return None

    def parameter_groups(
        self,
        *,
        backbone_lr: float,
        head_lr: float,
        weight_decay: float,
    ) -> list[dict[str, Any]]:
        """Build differential-LR AdamW parameter groups excluding 1D norms/biases/scales from decay."""
        backbone_decay: list[nn.Parameter] = []
        backbone_no_decay: list[nn.Parameter] = []
        head_decay: list[nn.Parameter] = []
        head_no_decay: list[nn.Parameter] = []

        no_decay_tokens = ("bias", "norm", "bn", "gamma", "beta", "pos_embed", "cls_token", "scale")

        for name, param in self.backbone.named_parameters():
            if param.ndim <= 1 or any(tok in name.lower() for tok in no_decay_tokens):
                backbone_no_decay.append(param)
            else:
                backbone_decay.append(param)

        for name, param in self.head.named_parameters():
            if param.ndim <= 1 or any(tok in name.lower() for tok in no_decay_tokens):
                head_no_decay.append(param)
            else:
                head_decay.append(param)

        groups: list[dict[str, Any]] = []
        if backbone_decay:
            groups.append({"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay, "group_name": "backbone_decay"})
        if backbone_no_decay:
            groups.append({"params": backbone_no_decay, "lr": backbone_lr, "weight_decay": 0.0, "group_name": "backbone_no_decay"})
        if head_decay:
            groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay, "group_name": "head_decay"})
        if head_no_decay:
            groups.append({"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0, "group_name": "head_no_decay"})
        return groups

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(pixel_values)
        if features.ndim == 4:
            features = features.mean(dim=(-2, -1))
        elif features.ndim == 3:
            features = features.mean(dim=1)

        if torch.is_autocast_enabled():
            embedding = F.normalize(features.float(), p=2, dim=-1, eps=1e-6).to(features.dtype)
        else:
            embedding = F.normalize(features, p=2, dim=-1, eps=1e-6)

        if self.head_type == "cosine":
            if self.training and self.head_dropout_prob > 0.0:
                dropped = self.head_dropout(features)
                if torch.is_autocast_enabled():
                    head_input = F.normalize(dropped.float(), p=2, dim=-1, eps=1e-6).to(features.dtype)
                else:
                    head_input = F.normalize(dropped, p=2, dim=-1, eps=1e-6)
            else:
                head_input = embedding
            logits = self.head(head_input)
        else:
            logits = self.head(self.head_dropout(features))

        return logits, embedding
