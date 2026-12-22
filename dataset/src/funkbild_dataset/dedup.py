"""Global exact SHA-256 and perceptual-hash near-duplicate index."""

from __future__ import annotations

import numpy as np

from funkbild_dataset import config
from funkbild_dataset.models import ProcessedImage


def _popcount_uint64(values: np.ndarray) -> np.ndarray:
    """Vectorized bit popcount for uint64 NumPy arrays."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)
    # Fallback SWAR popcount for older NumPy versions
    x = values.astype(np.uint64, copy=True)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8)


class GlobalDeduplicator:
    """Exact global deduplicator across SHA-256, 16-hex ID, and 64-bit pHash Hamming distance."""

    def __init__(self, max_hamming: int = 6, initial_capacity: int = 24_000) -> None:
        self._max_hamming = max_hamming
        self._seen_sha256: set[str] = set()
        self._seen_ids: set[str] = set()
        self._hashes = np.empty(initial_capacity, dtype=np.uint64)
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    def _grow(self) -> None:
        new_cap = max(self._hashes.size * 2, 1024)
        new_arr = np.empty(new_cap, dtype=np.uint64)
        new_arr[: self._count] = self._hashes[: self._count]
        self._hashes = new_arr

    def try_add(self, img: ProcessedImage) -> str | None:
        """Check new downloads, base images and resumed images against the same global filters."""
        if img.id in config.NON_GAME_FRAME_IDS:
            return "non_game_frame"
        if img.sha256 in self._seen_sha256 or img.id in self._seen_ids:
            return "duplicate_sha256"

        h_val = np.uint64(img.phash_int)
        if self._count > 0:
            existing = self._hashes[: self._count]
            distances = _popcount_uint64(existing ^ h_val)
            if int(distances.min()) <= self._max_hamming:
                return "duplicate_phash"

        if self._count >= self._hashes.size:
            self._grow()
        self._hashes[self._count] = h_val
        self._count += 1
        self._seen_sha256.add(img.sha256)
        self._seen_ids.add(img.id)
        return None
