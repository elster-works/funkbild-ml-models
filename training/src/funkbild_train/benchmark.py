"""Compare ONNX bundles on held-out screenshots or clips, aligned by game slug."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from sklearn.metrics import f1_score

from funkbild_train.evaluate import compute_energy, compute_softmax, compute_topk_accuracy
from funkbild_train.ort_profile import cpu_session, profile_startup
from funkbild_train.schema import SplitRecord, file_sha256, load_split_records, write_json
from funkbild_train.transforms import PreprocessConfig, preprocess_pil_numpy


def select_subset(records: list[SplitRecord], base: list[SplitRecord], *, added_games: bool) -> list[SplitRecord]:
    """Split an extension into new games and fresh examples of the original games."""
    known = {row.slug for row in base if row.class_index >= 0}
    if added_games:
        return [row for row in records if row.slug not in known]

    # Exclude every original split, including training, and fail if another
    # frame from a prior uploader would enter the fresh comparison.
    seen = {row.id for row in base}
    groups = {(row.slug, row.group_id) for row in base}
    fresh = [row for row in records if row.slug in known and row.id not in seen]
    if any((row.slug, row.group_id) in groups for row in fresh):
        raise ValueError("Fresh samples reuse an uploader group from the base dataset")
    return fresh


def load_clips(path: Path, records: list[SplitRecord]) -> tuple[list[SplitRecord], dict[str, list[Path]]]:
    """Anchor every clip to one existing split record and take the label from that record."""
    split = {record.id: record for record in records}
    clips: dict[str, list[Path]] = {}
    root = path.parent.resolve()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        key, frames = item["image_id"], item["frames"]
        if not isinstance(key, str) or key not in split or key in clips:
            raise ValueError(f"Unknown or repeated clip image_id in {path}: {key}")
        if not isinstance(frames, list) or not 1 <= len(frames) <= 8:
            raise ValueError(f"Expected 1 to 8 frames for {key}")
        if any(not isinstance(frame, str) or Path(frame).is_absolute() for frame in frames):
            raise ValueError(f"Expected relative frame paths for {key}")
        paths = [(root / frame).resolve() for frame in frames]
        if any(not p.is_relative_to(root) or not p.is_file() for p in paths):
            raise ValueError(f"Expected frame files under {root} for {key}")
        clips[key] = paths
    if not clips:
        raise ValueError(f"No clips in {path}")
    return [split[key] for key in clips], clips


def select_unknown(
    records: list[SplitRecord], report: dict[str, Any], prior: list[SplitRecord]
) -> list[SplitRecord]:
    """Keep unknown test games absent from both earlier training and calibration."""
    held_out = set(report.get("ood_test", {}).get("games", []))
    calibration = set(report.get("ood", {}).get("games", []))
    if not held_out or held_out & calibration or held_out | calibration != {r.slug for r in records}:
        raise ValueError("Expected disjoint calibration and test games matching the unknown split")
    seen = {r.id for r in prior}
    unseen_games = held_out - {r.slug for r in prior}
    return [r for r in records if r.slug in unseen_games and r.id not in seen]


def _targets(labels: list[dict[str, Any]], records: list[SplitRecord], *, unknown: bool = False) -> np.ndarray:
    indices = {label["slug"]: label["index"] for label in labels}
    if len(indices) != len(labels) or sorted(indices.values()) != list(range(len(labels))):
        raise ValueError("Bundle labels must have unique slugs and contiguous indices")
    if unknown:
        if any(record.class_index != -1 or record.slug in indices for record in records):
            raise ValueError("Unknown comparison includes a supported game")
        return np.full(len(records), -1, dtype=np.int64)
    missing = {record.slug for record in records} - indices.keys()
    if missing:
        raise ValueError(f"Bundle does not cover the entire benchmark split: {sorted(missing)}")
    return np.array([indices[record.slug] for record in records], dtype=np.int64)


def _latency(session: ort.InferenceSession, frames: np.ndarray, runs: int) -> dict[str, float]:
    """Time only warm CPU inference, as Funkbild requests just the logits by default."""
    inputs = {"pixel_values": frames}
    for _ in range(5):
        session.run(["logits"], inputs)
    times = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        session.run(["logits"], inputs)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return {"median_ms": round(float(np.median(times)), 3), "p95_ms": round(float(np.percentile(times, 95)), 3)}


def _accuracy_session(path: Path, threads: int, device: str) -> ort.InferenceSession:
    """Keep the scoring provider explicit so a GPU run cannot silently fall back to CPU."""
    if device == "cpu":
        return cpu_session(path, threads)
    if device != "cuda":
        raise ValueError(f"Unknown accuracy device: {device}")
    provider = "CUDAExecutionProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError("CUDA scoring requires a CUDA-enabled ONNX Runtime installation")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    cuda_options = {"use_tf32": 0, "cudnn_conv_algo_search": "HEURISTIC"}
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=[(provider, cuda_options), "CPUExecutionProvider"]
    )
    if session.get_providers()[0] != provider:
        raise RuntimeError("Failed to initialize the CUDA execution provider")
    if str(session.get_provider_options()[provider].get("use_tf32")).lower() not in ("0", "false"):
        raise RuntimeError("CUDA scoring requires TF32 to be disabled")
    return session


def compare_predictions(
    slugs: list[str], baseline: np.ndarray, candidate: np.ndarray, *, metric: str = "top1"
) -> dict[str, int | float]:
    """Compare paired outcomes on identical inputs and bootstrap the change by game."""
    if not slugs:
        raise ValueError("A paired comparison requires at least one example")
    changes: Counter[str] = Counter()
    for slug, before, after in zip(slugs, baseline, candidate, strict=True):
        changes[slug] += int(after) - int(before)
    # Sample whole games so related images and clips always move together.
    # Keep the original weighting by example even for games of unequal size.
    games = sorted(changes)
    counts = Counter(slugs)
    sizes = np.array([counts[s] for s in games])
    gains = np.array([changes[s] for s in games])
    rng = np.random.default_rng(42)
    draws = rng.integers(len(games), size=(5000, len(games)))
    deltas = gains[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    lower, upper = np.quantile(deltas, [0.025, 0.975])
    return {
        f"{metric}_change": round(float(gains.sum() / len(slugs)), 6),
        f"{metric}_change_game_bootstrap_95_low": round(float(lower), 6),
        f"{metric}_change_game_bootstrap_95_high": round(float(upper), 6),
        "both_correct": int((baseline & candidate).sum()),
        "baseline_only": int((baseline & ~candidate).sum()),
        "candidate_only": int((~baseline & candidate).sum()),
        "both_wrong": int((~baseline & ~candidate).sum()),
        "games_improved": sum(n > 0 for n in changes.values()),
        "games_tied": sum(n == 0 for n in changes.values()),
        "games_declined": sum(n < 0 for n in changes.values()),
    }


def benchmark_bundle(
    bundle: Path,
    data_dir: Path,
    records: list[SplitRecord],
    *,
    threads: int = 2,
    accuracy_device: str = "cpu",
    runs: int = 50,
    batch_size: int = 16,
    clips: dict[str, list[Path]] | None = None,
    unknown: bool = False,
    per_game: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    """Return metrics and a mask of correct predictions or correct rejections."""
    config = json.loads((bundle / "model_config.json").read_text())
    labels = json.loads((bundle / "labels.json").read_text())["labels"]
    targets = _targets(labels, records, unknown=unknown)
    if len(labels) != config["num_classes"]:
        raise ValueError("Labels and model configuration disagree")
    if not records or threads < 1 or batch_size < 1 or runs < 0:
        raise ValueError("Expected a non-empty split, positive threads and batch size, and non-negative runs")
    height, width = config["input_size"]
    preprocess = PreprocessConfig(
        input_size=(width, height),
        resize_mode=config["resize_mode"],
        interpolation=config["interpolation"],
        mean=tuple(config["mean"]),
        std=tuple(config["std"]),
    )
    model_path = bundle / "model.onnx"
    session = _accuracy_session(model_path, threads, accuracy_device)

    def prepare(path: Path) -> np.ndarray:
        with Image.open(path) as image:
            return preprocess_pil_numpy(ImageOps.exif_transpose(image), preprocess)

    logits_batches = []
    if clips is None:
        for start in range(0, len(records), batch_size):
            batch = np.stack([prepare(data_dir / row.rel_path) for row in records[start : start + batch_size]])
            logits_batches.append(session.run(["logits"], {"pixel_values": batch})[0])
    else:
        for row in records:
            batch = np.stack([prepare(frame) for frame in clips[row.id]])
            values = session.run(["logits"], {"pixel_values": batch})[0]
            # Funkbild averages logits before temperature scaling and both rejection gates.
            logits_batches.append(values.mean(axis=0, keepdims=True, dtype=np.float64))
    result, correct = score_logits(
        np.concatenate(logits_batches), records, targets, config, unknown=unknown, per_game=per_game
    )
    result.update(onnx_bytes=model_path.stat().st_size, onnx_sha256=file_sha256(model_path))
    if runs:
        if accuracy_device != "cpu":
            session = cpu_session(model_path, threads)
        paths = clips[records[0].id] if clips else [data_dir / r.rel_path for r in records[:4]]
        sample = np.stack([prepare(paths[i % len(paths)]) for i in range(4)])
        result["latency"] = {str(n): _latency(session, sample[:n], runs) for n in (1, 4)}
    return result, correct


def score_logits(
    logits: np.ndarray,
    records: list[SplitRecord],
    targets: np.ndarray,
    config: dict[str, Any],
    *,
    unknown: bool = False,
    per_game: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    """Score one cohort from a shared inference pass, keeping all output classes in competition."""
    if not records or logits.shape != (len(records), config["num_classes"]) or targets.shape != (len(records),):
        raise ValueError("Logits, labels and model configuration disagree")
    if unknown:
        if (targets != -1).any():
            raise ValueError("Unknown games require target -1")
    elif (targets < 0).any() or (targets >= config["num_classes"]).any():
        raise ValueError("Targets must use the model's label indices")
    if not np.isfinite(logits).all():
        raise ValueError("Model produced non-finite logits")

    temperature = config["temperature"]
    accepted = (compute_softmax(logits, temperature).max(axis=1) >= config["confidence_threshold"]) & (
        compute_energy(logits, temperature) <= config["ood_energy_threshold"]
    )
    result: dict[str, Any] = {
        "model_name": config["model_name"],
        "num_classes": config["num_classes"],
        "count": len(records),
        "games": len({r.slug for r in records}),
        "accepted": int(accepted.sum()),
    }
    f1_by_index: dict[int, float] = {}
    if unknown:
        correct = ~accepted
        result.update(rejected=int(correct.sum()), rejection_rate=round(float(correct.mean()), 6))
    else:
        # Keep every output class in competition, even for an older, smaller benchmark.
        predictions = logits.argmax(axis=1)
        correct = predictions == targets
        observed = np.unique(targets)
        scores = f1_score(targets, predictions, labels=observed, average=None)
        if per_game:
            f1_by_index = dict(zip(observed.tolist(), scores.tolist(), strict=True))
        result.update(
            correct=int(correct.sum()),
            top1=round(float(correct.mean()), 6),
            top5=round(compute_topk_accuracy(logits, targets, k=5), 6),
            macro_f1=round(float(scores.mean()), 6),
            accepted_correct=int((correct & accepted).sum()),
        )
    if per_game:
        groups: dict[str, list[int]] = defaultdict(list)
        for i, record in enumerate(records):
            groups[record.slug].append(i)
        by_game = {}
        for slug, indices in groups.items():
            hits = int(correct[indices].sum())
            totals: dict[str, int | float] = {"count": len(indices), "accepted": int(accepted[indices].sum())}
            if unknown:
                totals["rejected"] = hits
            else:
                totals.update(
                    correct=hits,
                    accepted_correct=int((correct[indices] & accepted[indices]).sum()),
                    f1=round(f1_by_index[targets[indices[0]]], 6),
                )
            by_game[slug] = totals
        result["per_game"] = by_game
    return result, correct


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Common dataset snapshot.")
    parser.add_argument("--bundle", type=Path, action="append", required=True, help="Repeat for each export.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "val"), default="test")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--fresh-for", type=Path, help="Only fresh examples of games in this base dataset.")
    subset.add_argument("--added-since", type=Path, help="Only games introduced after this base dataset.")
    parser.add_argument(
        "--unknown-report", type=Path, help="Measure rejection on this report's unknown test games."
    )
    parser.add_argument("--clip-manifest", type=Path, help="JSONL of split image_id and its video frame paths.")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--accuracy-device", choices=("cpu", "cuda"), default="cpu",
        help="Device for accuracy scoring. Latency and startup measurements always use the CPU.",
    )
    parser.add_argument("--runs", type=int, default=50, help="Timed runs per batch size, 0 skips timing.")
    parser.add_argument("--startup-runs", type=int, default=0, help="Fresh processes for startup and RSS medians.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for scoring.")
    parser.add_argument("--per-game", action="store_true", help="Include results by game slug in the JSON file.")
    args = parser.parse_args(argv)
    if args.startup_runs < 0:
        parser.error("--startup-runs cannot be negative")
    unknown = args.unknown_report is not None
    if unknown and (args.split != "test" or args.clip_manifest or args.fresh_for):
        parser.error("--unknown-report accepts only test screenshots and optional --added-since")
    split_name = "ood" if unknown else args.split
    split = args.data_dir / "splits" / f"{split_name}.jsonl"
    records = load_split_records(split, allow_ood=unknown)
    clips = None
    if args.clip_manifest:
        records, clips = load_clips(args.clip_manifest, records)
    base = args.fresh_for or args.added_since
    prior = load_split_records(base / "manifest.jsonl", allow_ood=True) if base else []
    subset_name = "all"
    if unknown:
        subset_name = "unseen_games" if base else "unknown_test"
        records = select_unknown(records, json.loads(args.unknown_report.read_text()), prior)
    elif base:
        added = args.added_since is not None
        subset_name = "added_games" if added else "fresh_samples"
        records = select_subset(records, prior, added_games=added)
    if not records:
        parser.error(f"No {subset_name} in the requested split")
    results = []
    first_correct = None
    for bundle in args.bundle:
        result, correct = benchmark_bundle(
            bundle,
            args.data_dir,
            records,
            threads=args.threads,
            accuracy_device=args.accuracy_device,
            runs=args.runs,
            batch_size=args.batch_size,
            clips=clips,
            unknown=unknown,
            per_game=args.per_game,
        )
        if args.startup_runs:
            result["startup"] = profile_startup(bundle, args.threads, args.startup_runs)
        if first_correct is None:
            first_correct = correct
        else:
            result["paired_with_first"] = compare_predictions(
                [r.slug for r in records], first_correct, correct, metric="rejection_rate" if unknown else "top1"
            )
        print(json.dumps({k: v for k, v in result.items() if k != "per_game"}, indent=2), flush=True)
        results.append(result)
    write_json(
        args.output,
        {
            "split": split_name,
            "split_sha256": file_sha256(split),
            **({"held_out_games": sorted({r.slug for r in records})} if unknown else {}),
            "subset": subset_name,
            "base_manifest_sha256": file_sha256(base / "manifest.jsonl") if base else None,
            "clip_manifest_sha256": file_sha256(args.clip_manifest) if args.clip_manifest else None,
            "onnxruntime": ort.__version__,
            "accuracy_provider": "CUDAExecutionProvider" if args.accuracy_device == "cuda" else "CPUExecutionProvider",
            **({"use_tf32": False} if args.accuracy_device == "cuda" else {}),
            **({"latency_provider": "CPUExecutionProvider"} if args.runs or args.startup_runs else {}),
            "threads": args.threads,
            "runs": args.runs,
            "startup_runs": args.startup_runs,
            "batch_size": args.batch_size,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
