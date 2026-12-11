"""Image decoding, quality filtering, resizing, JPEG normalization, and perceptual hashing."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import imagehash
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from alloy_dataset.config import PipelineConfig
from alloy_dataset.models import ProcessedImage, RawCandidate

# Protect against decompression bombs from untrusted remote files
Image.MAX_IMAGE_PIXELS = 40_000_000


@dataclass(frozen=True)
class HygieneOutcome:
    ok: bool
    image: ProcessedImage | None = None
    rejection_reason: str | None = None


def compute_phash(img: Image.Image) -> tuple[str, int]:
    """Compute canonical 64-bit DCT perceptual hash as (16-char lowercase hex, uint64 int)."""
    h = imagehash.phash(img, hash_size=8)
    hex_str = str(h).lower().zfill(16)
    return hex_str, int(hex_str, 16)


def process_raw_image(
    raw_bytes: bytes,
    candidate: RawCandidate,
    cfg: PipelineConfig,
) -> HygieneOutcome:
    """Decode, validate, resize, re-encode as RGB JPEG, and hash a single raw image."""
    if not raw_bytes:
        return HygieneOutcome(ok=False, rejection_reason="corrupt_image")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            opened.load()
            img = ImageOps.exif_transpose(opened)
            if img.mode != "RGB":
                img = img.convert("RGB")
            else:
                img = img.copy()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return HygieneOutcome(ok=False, rejection_reason="corrupt_image")

    pre_w, pre_h = img.size
    if pre_w < cfg.min_pre_width or pre_h < cfg.min_pre_height:
        return HygieneOutcome(ok=False, rejection_reason="too_small_pre_resize")

    pre_ratio = pre_w / pre_h
    if pre_ratio < cfg.min_aspect_ratio or pre_ratio > cfg.max_aspect_ratio:
        return HygieneOutcome(ok=False, rejection_reason="bad_aspect_ratio")

    # Reject blank, near-solid, or all-black fade/loading frames
    arr = np.asarray(img, dtype=np.float32)
    if float(arr.std()) < cfg.min_pixel_std:
        return HygieneOutcome(ok=False, rejection_reason="low_variance_blank")
    luminance = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    non_black_ratio = float((luminance > 10.0).mean())
    if non_black_ratio < cfg.min_non_black_ratio:
        return HygieneOutcome(ok=False, rejection_reason="low_variance_blank")

    # Resize to longest side <= max_post_long_side (preserving aspect ratio, LANCZOS),
    # or restore native aspect ratio when configured for pre-squished sources.
    if candidate.restore_aspect_ratio is not None:
        target_w, target_h = candidate.restore_aspect_ratio
        resized = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    else:
        long_side = max(pre_w, pre_h)
        if long_side > cfg.max_post_long_side:
            scale = cfg.max_post_long_side / long_side
            new_w = max(1, int(round(pre_w * scale)))
            new_h = max(1, int(round(pre_h * scale)))
            resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        else:
            resized = img

    post_w, post_h = resized.size
    post_ratio = post_w / post_h
    if max(post_w, post_h) > cfg.max_post_long_side or min(post_w, post_h) < cfg.min_post_short_side:
        return HygieneOutcome(ok=False, rejection_reason="too_small_post_resize")
    if post_ratio < cfg.min_aspect_ratio or post_ratio > cfg.max_aspect_ratio:
        return HygieneOutcome(ok=False, rejection_reason="bad_aspect_ratio")

    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=cfg.jpeg_quality, optimize=True)
    jpeg_bytes = buf.getvalue()

    sha256 = hashlib.sha256(jpeg_bytes).hexdigest()
    img_id = sha256[:16]

    # Compute pHash from the exact saved JPEG bytes so offline verification matches bit-for-bit.
    with Image.open(io.BytesIO(jpeg_bytes)) as saved_img:
        saved_img.load()
        phash_hex, phash_int = compute_phash(saved_img)

    return HygieneOutcome(
        ok=True,
        image=ProcessedImage(
            id=img_id,
            sha256=sha256,
            phash_hex=phash_hex,
            phash_int=phash_int,
            width=post_w,
            height=post_h,
            jpeg_bytes=jpeg_bytes,
            slug=candidate.slug,
            name=candidate.name,
            steam_appid=candidate.steam_appid,
            is_ood=candidate.is_ood,
            source=candidate.source,
            group_id=candidate.group_id,
        ),
    )
