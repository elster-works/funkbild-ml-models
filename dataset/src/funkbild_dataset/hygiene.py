"""Image decoding, quality filtering, resizing, JPEG normalization, and perceptual hashing."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import imagehash
from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError

from funkbild_dataset.config import PipelineConfig
from funkbild_dataset.models import ProcessedImage, RawCandidate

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


def _has_sparse_playfield(gray: Image.Image, non_black_ratio: float) -> bool:
    """Keep high-contrast play on a black background, as in rhythm games."""
    if non_black_ratio < 0.04 or ImageStat.Stat(gray).stddev[0] < 20:
        return False
    # A corner watermark or a loading bar can have high contrast on its own.
    # Require bright detail across both axes in at least a quarter of the grid.
    thumb = gray.resize((192, 108), Image.Resampling.BOX)
    bright = thumb.point(lambda value: 255 if value > 64 else 0)
    grid = bright.resize((8, 6), Image.Resampling.BOX)
    cells = [i for i, value in enumerate(grid.tobytes()) if value >= 4]
    return len(cells) >= 12 and len({i % 8 for i in cells}) >= 5 and len({i // 8 for i in cells}) >= 4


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
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return HygieneOutcome(ok=False, rejection_reason="corrupt_image")

    pre_w, pre_h = img.size
    if pre_w < cfg.min_pre_width or pre_h < cfg.min_pre_height:
        return HygieneOutcome(ok=False, rejection_reason="too_small_pre_resize")

    pre_ratio = pre_w / pre_h
    if pre_ratio < cfg.min_aspect_ratio or pre_ratio > cfg.max_aspect_ratio:
        return HygieneOutcome(ok=False, rejection_reason="bad_aspect_ratio")

    # Test variation within each channel. Flat colors can have high variance
    # across RGB values. Histograms avoid expanding 4K images to float arrays.
    if max(ImageStat.Stat(img).stddev) < cfg.min_pixel_std:
        return HygieneOutcome(ok=False, rejection_reason="low_variance_blank")
    gray = img.convert("L")
    non_black_ratio = sum(gray.histogram()[11:]) / (pre_w * pre_h)
    if non_black_ratio < cfg.min_non_black_ratio and not _has_sparse_playfield(gray, non_black_ratio):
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
