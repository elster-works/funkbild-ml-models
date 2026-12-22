"""Grouped stratified 80/10/10 train/val/test splitter keeping group_id disjoint across splits."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict

from funkbild_dataset.config import PipelineConfig
from funkbild_dataset.models import ProcessedImage, SplitName


def split_class_grouped(
    items: list[ProcessedImage],
    slug: str,
    cfg: PipelineConfig,
) -> dict[SplitName, list[ProcessedImage]]:
    """Split a single class into train/val/test with zero group_id overlap across splits.

    Official Steam Store screenshots (group_id starting with 'steam_store_') are placed in
    'train' so val and test measure real player gameplay generalization.
    """
    n_total = len(items)
    if n_total < 3:
        raise ValueError(f"Class '{slug}' has only {n_total} items; need at least 3 to split")

    groups_map: dict[str, list[ProcessedImage]] = defaultdict(list)
    for item in items:
        groups_map[item.group_id].append(item)

    if len(groups_map) < 3:
        raise ValueError(
            f"Class '{slug}' has only {len(groups_map)} distinct group_ids; need >= 3 for grouped split"
        )

    # Deterministic per-class RNG seeded by config seed + slug
    seed_bytes = hashlib.sha256(f"{cfg.random_seed}:{slug}".encode()).digest()
    rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))

    store_groups: list[tuple[str, list[ProcessedImage]]] = []
    regular_groups: list[tuple[str, list[ProcessedImage]]] = []
    for gid, gitems in sorted(groups_map.items()):
        if gid.startswith("steam_store_"):
            store_groups.append((gid, gitems))
        else:
            regular_groups.append((gid, gitems))

    # Shuffle deterministically, then order groups from smallest to largest when filling val/test
    # so val and test hit tight ~10% targets without oversized single-author bursts skewing eval.
    rng.shuffle(regular_groups)

    target_val = max(1, round(n_total * cfg.val_ratio))
    target_test = max(1, round(n_total * cfg.test_ratio))

    splits: dict[SplitName, list[ProcessedImage]] = {"train": [], "val": [], "test": []}

    # Keep official store screenshots in train whenever enough regular groups exist for val/test
    if len(regular_groups) >= 2:
        for _, gitems in store_groups:
            splits["train"].extend(gitems)
    else:
        regular_groups.extend(store_groups)
        rng.shuffle(regular_groups)

    # Keep regular groups in seeded random order so val/test match train's uploader-size
    # distribution, while guarding against any single large group overshooting an eval split.
    remaining: list[tuple[str, list[ProcessedImage]]] = []
    max_eval_group = max(target_val, target_test, 8)
    for gid, gitems in regular_groups:
        val_need = target_val - len(splits["val"])
        test_need = target_test - len(splits["test"])
        # Always guarantee at least 1 group for val and 1 for test (prefer reasonably sized groups)
        if len(splits["val"]) == 0 and len(gitems) <= max_eval_group:
            splits["val"].extend(gitems)
            continue
        if len(splits["test"]) == 0 and len(gitems) <= max_eval_group:
            splits["test"].extend(gitems)
            continue

        candidates: list[tuple[float, SplitName]] = []
        for split_name, need, target in (
            ("val", val_need, target_val),
            ("test", test_need, target_test),
        ):
            if need > 0:
                cur_err = abs(target - len(splits[split_name]))
                new_err = abs(target - (len(splits[split_name]) + len(gitems)))
                if new_err < cur_err:
                    candidates.append((need / target, split_name))

        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            chosen = candidates[0][1]
            splits[chosen].extend(gitems)
        else:
            remaining.append((gid, gitems))

    # Fallback if all groups were larger than max_eval_group (e.g., synthetic edge case)
    if not splits["val"] and remaining:
        splits["val"].extend(remaining.pop(0)[1])
    if not splits["test"] and remaining:
        splits["test"].extend(remaining.pop(0)[1])

    for _, gitems in remaining:
        splits["train"].extend(gitems)

    # Safety fallback: if train somehow ended empty (e.g., tiny synthetic test), move largest eval group
    if not splits["train"]:
        donor: SplitName = "val" if len(splits["val"]) >= len(splits["test"]) else "test"
        donor_groups: dict[str, list[ProcessedImage]] = defaultdict(list)
        for item in splits[donor]:
            donor_groups[item.group_id].append(item)
        if len(donor_groups) >= 2:
            moved_gid = next(iter(donor_groups))
            moved = donor_groups.pop(moved_gid)
            splits["train"].extend(moved)
            splits[donor] = [it for grp in donor_groups.values() for it in grp]

    # Strict invariants: non-empty splits and zero group_id leakage
    train_g = {x.group_id for x in splits["train"]}
    val_g = {x.group_id for x in splits["val"]}
    test_g = {x.group_id for x in splits["test"]}
    if not (splits["train"] and splits["val"] and splits["test"]):
        raise RuntimeError(
            f"Empty split for class '{slug}': "
            f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
        )
    if (train_g & val_g) or (train_g & test_g) or (val_g & test_g):
        raise RuntimeError(f"group_id leakage detected while splitting class '{slug}'")

    for split_name in ("train", "val", "test"):
        for item in splits[split_name]:
            item.split = split_name

    return splits
