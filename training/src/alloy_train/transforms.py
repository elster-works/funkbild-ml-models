"""HUD-preserving preprocessing transforms and gameplay-tailored augmentations."""

from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode as TvInterpolationMode
from torchvision.transforms import functional as TF

from alloy_train.schema import InterpolationMode, ResizeMode


@dataclass(frozen=True)
class PreprocessConfig:
    input_size: tuple[int, int] = (224, 224)  # (width, height)
    resize_mode: ResizeMode = "direct"
    interpolation: InterpolationMode = "bicubic"
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)


def _pil_resampling(interpolation: InterpolationMode) -> Image.Resampling:
    if interpolation == "bicubic":
        return Image.Resampling.BICUBIC
    if interpolation == "bilinear":
        return Image.Resampling.BILINEAR
    raise ValueError(f"Unsupported interpolation mode: {interpolation!r}")


def _tv_interpolation(interpolation: InterpolationMode) -> TvInterpolationMode:
    if interpolation == "bicubic":
        return TvInterpolationMode.BICUBIC
    if interpolation == "bilinear":
        return TvInterpolationMode.BILINEAR
    raise ValueError(f"Unsupported interpolation mode: {interpolation!r}")


def resize_hud_preserving(
    image: Image.Image,
    *,
    input_size: tuple[int, int],
    resize_mode: ResizeMode = "direct",
    interpolation: InterpolationMode = "bicubic",
) -> Image.Image:
    """Resize an RGB gameplay screenshot without cropping away the 4 HUD corners."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    target_w, target_h = int(input_size[0]), int(input_size[1])
    resampling = _pil_resampling(interpolation)

    if resize_mode == "direct":
        if image.size == (target_w, target_h):
            return image
        return image.resize((target_w, target_h), resample=resampling)

    if resize_mode == "letterbox":
        orig_w, orig_h = image.size
        if orig_w == target_w and orig_h == target_h:
            return image
        scale = min(target_w / max(orig_w, 1), target_h / max(orig_h, 1))
        new_w = max(1, min(target_w, int(round(orig_w * scale))))
        new_h = max(1, min(target_h, int(round(orig_h * scale))))
        resized = image.resize((new_w, new_h), resample=resampling)
        canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
        offset_x = (target_w - new_w) // 2
        offset_y = (target_h - new_h) // 2
        canvas.paste(resized, (offset_x, offset_y))
        return canvas

    raise ValueError(f"Unsupported resize_mode: {resize_mode!r}")


class ResizeToTarget:
    """Deterministic HUD-preserving resize matching model_config.json."""

    def __init__(
        self,
        input_size: tuple[int, int],
        resize_mode: ResizeMode = "direct",
        interpolation: InterpolationMode = "bicubic",
    ) -> None:
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.resize_mode = resize_mode
        self.interpolation = interpolation

    def __call__(self, image: Image.Image) -> Image.Image:
        return resize_hud_preserving(
            image,
            input_size=self.input_size,
            resize_mode=self.resize_mode,
            interpolation=self.interpolation,
        )


class RandomHudPreservingCropOrResize:
    """Mixes full-frame HUD-preserving resize with gentle zoomed crops.

    With probability `zoom_crop_prob`, applies a gentle RandomResizedCrop (scale 0.78..1.0)
    to handle slightly cropped clips. Otherwise applies full-frame direct/letterbox resize
    so all 4 HUD corners stay intact.
    """

    def __init__(
        self,
        input_size: tuple[int, int],
        resize_mode: ResizeMode = "direct",
        interpolation: InterpolationMode = "bicubic",
        zoom_crop_prob: float = 0.6,
        crop_scale: tuple[float, float] = (0.78, 1.0),
        crop_ratio: tuple[float, float] = (0.85, 1.18),
    ) -> None:
        self.full_resize = ResizeToTarget(input_size, resize_mode=resize_mode, interpolation=interpolation)
        self.zoom_crop = transforms.RandomResizedCrop(
            size=(int(input_size[1]), int(input_size[0])),
            scale=crop_scale,
            ratio=crop_ratio,
            interpolation=_tv_interpolation(interpolation),
            antialias=True,
        )
        self.zoom_crop_prob = float(zoom_crop_prob)

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() < self.zoom_crop_prob:
            return self.zoom_crop(image)
        return self.full_resize(image)


class RandomGamma:
    """Simulates monitor/OBS HDR-to-SDR gamma curve shifts."""

    def __init__(self, gamma_range: tuple[float, float] = (0.8, 1.25), p: float = 0.25) -> None:
        self.gamma_min = float(gamma_range[0])
        self.gamma_max = float(gamma_range[1])
        self.p = float(p)

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return image
        gamma = random.uniform(self.gamma_min, self.gamma_max)
        return TF.adjust_gamma(image, gamma=gamma)


class RandomJpegCompression:
    """Simulates H.264 / streaming / clip re-encoding compression artifacts."""

    def __init__(self, quality_range: tuple[int, int] = (40, 95), p: float = 0.4) -> None:
        self.quality_min = int(quality_range[0])
        self.quality_max = int(quality_range[1])
        self.p = float(p)

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return image
        quality = random.randint(self.quality_min, self.quality_max)
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as reloaded:
            return reloaded.convert("RGB")


def build_eval_transform(preprocess: PreprocessConfig) -> transforms.Compose:
    """Deterministic validation/test/inference transform matching model_config.json."""
    return transforms.Compose(
        [
            ResizeToTarget(
                input_size=preprocess.input_size,
                resize_mode=preprocess.resize_mode,
                interpolation=preprocess.interpolation,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=preprocess.mean, std=preprocess.std),
        ]
    )


def build_train_transform(
    preprocess: PreprocessConfig,
    *,
    zoom_crop_prob: float = 0.6,
    hflip_prob: float = 0.0,
    color_jitter: float = 0.2,
    gamma_prob: float = 0.25,
    grayscale_prob: float = 0.05,
    jpeg_prob: float = 0.4,
    jpeg_quality: tuple[int, int] = (40, 95),
    blur_prob: float = 0.2,
    erase_prob: float = 0.25,
) -> transforms.Compose:
    """Gameplay-specific training pipeline preserving HUD signal and simulating clip artifacts."""
    ops: list[object] = [
        RandomHudPreservingCropOrResize(
            input_size=preprocess.input_size,
            resize_mode=preprocess.resize_mode,
            interpolation=preprocess.interpolation,
            zoom_crop_prob=zoom_crop_prob,
        )
    ]

    if hflip_prob > 0.0:
        ops.append(transforms.RandomHorizontalFlip(p=hflip_prob))

    if color_jitter > 0.0:
        ops.append(
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=color_jitter,
                        contrast=color_jitter,
                        saturation=color_jitter,
                        hue=min(0.05, color_jitter * 0.2),
                    )
                ],
                p=0.7,
            )
        )

    if gamma_prob > 0.0:
        ops.append(RandomGamma(gamma_range=(0.8, 1.25), p=gamma_prob))

    if grayscale_prob > 0.0:
        ops.append(transforms.RandomGrayscale(p=grayscale_prob))

    if jpeg_prob > 0.0:
        ops.append(RandomJpegCompression(quality_range=jpeg_quality, p=jpeg_prob))

    if blur_prob > 0.0:
        ops.append(
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))],
                p=blur_prob,
            )
        )

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=preprocess.mean, std=preprocess.std),
        ]
    )

    if erase_prob > 0.0:
        # Simulates facecams, Discord overlays, stream alerts, and subtitles.
        ops.append(
            transforms.RandomErasing(
                p=erase_prob,
                scale=(0.02, 0.14),
                ratio=(0.4, 2.5),
                value="random",
            )
        )

    return transforms.Compose(ops)


def preprocess_pil_numpy(image: Image.Image, preprocess: PreprocessConfig) -> np.ndarray:
    """Pure PIL + NumPy reference preprocessing matching SPEC.md Section 3 (CHW float32)."""
    resized = resize_hud_preserving(
        image,
        input_size=preprocess.input_size,
        resize_mode=preprocess.resize_mode,
        interpolation=preprocess.interpolation,
    )
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.asarray(preprocess.mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(preprocess.std, dtype=np.float32).reshape(1, 1, 3)
    normalized = (arr - mean) / std
    return np.transpose(normalized, (2, 0, 1)).astype(np.float32, copy=False)


def _sample_beta(alpha: float) -> float:
    return float(np.random.beta(alpha, alpha))


def _rand_bbox(height: int, width: int, lam: float) -> tuple[int, int, int, int]:
    cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
    cut_h = int(height * cut_ratio)
    cut_w = int(width * cut_ratio)
    cy = random.randint(0, max(height - 1, 0))
    cx = random.randint(0, max(width - 1, 0))
    y1 = max(0, cy - cut_h // 2)
    y2 = min(height, cy + cut_h // 2)
    x1 = max(0, cx - cut_w // 2)
    x2 = min(width, cx + cut_w // 2)
    return y1, y2, x1, x2


class BatchMixupCutmix:
    """Optional batch-level Mixup / CutMix producing label-smoothed soft targets."""

    def __init__(
        self,
        num_classes: int,
        *,
        mixup_alpha: float = 0.0,
        cutmix_alpha: float = 0.0,
        prob: float = 0.5,
        label_smoothing: float = 0.1,
    ) -> None:
        self.num_classes = int(num_classes)
        self.mixup_alpha = float(mixup_alpha)
        self.cutmix_alpha = float(cutmix_alpha)
        self.prob = float(prob)
        self.label_smoothing = float(label_smoothing)

    @property
    def enabled(self) -> bool:
        return (self.mixup_alpha > 0.0 or self.cutmix_alpha > 0.0) and self.prob > 0.0

    def _one_hot_smooth(self, targets: torch.Tensor) -> torch.Tensor:
        off_value = self.label_smoothing / self.num_classes
        on_value = 1.0 - self.label_smoothing + off_value
        one_hot = torch.full(
            (targets.shape[0], self.num_classes),
            off_value,
            dtype=torch.float32,
            device=targets.device,
        )
        one_hot.scatter_(1, targets.unsqueeze(1), on_value)
        return one_hot

    def __call__(
        self,
        images: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (possibly mixed images, targets either [B] int64 or [B, C] float32 soft)."""
        if not self.enabled or images.shape[0] < 2 or random.random() >= self.prob:
            return images, targets

        use_mixup = self.mixup_alpha > 0.0
        use_cutmix = self.cutmix_alpha > 0.0
        if use_mixup and use_cutmix:
            mode = "cutmix" if random.random() < 0.5 else "mixup"
        elif use_cutmix:
            mode = "cutmix"
        else:
            mode = "mixup"

        perm = torch.randperm(images.shape[0], device=images.device)
        y1 = self._one_hot_smooth(targets)
        y2 = y1[perm]

        if mode == "mixup":
            lam = _sample_beta(self.mixup_alpha)
            mixed_images = images * lam + images[perm] * (1.0 - lam)
            mixed_targets = y1 * lam + y2 * (1.0 - lam)
            return mixed_images, mixed_targets

        # CutMix
        lam = _sample_beta(self.cutmix_alpha)
        _, _, height, width = images.shape
        y_start, y_end, x_start, x_end = _rand_bbox(height, width, lam)
        mixed_images = images.clone()
        mixed_images[:, :, y_start:y_end, x_start:x_end] = images[perm, :, y_start:y_end, x_start:x_end]
        box_area = (y_end - y_start) * (x_end - x_start)
        lam_adjusted = 1.0 - (box_area / max(float(height * width), 1.0))
        mixed_targets = y1 * lam_adjusted + y2 * (1.0 - lam_adjusted)
        return mixed_images, mixed_targets


def compute_classification_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    label_smoothing: float = 0.1,
) -> torch.Tensor:
    """Computes CE loss for either hard int64 labels or Mixup/CutMix soft probability targets."""
    if targets.ndim == 2:
        log_probs = F.log_softmax(logits, dim=-1)
        return -(targets.to(logits.dtype) * log_probs).sum(dim=-1).mean()
    return F.cross_entropy(logits, targets, label_smoothing=label_smoothing)
