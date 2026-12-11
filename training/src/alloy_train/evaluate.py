"""Temperature scaling, OOD threshold calibration, held-out & multi-frame evaluation."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

from alloy_train.dataset import GameplayDataset
from alloy_train.model import GameClassifier
from alloy_train.schema import DatasetCatalog, load_catalog, utc_now_iso, write_json
from alloy_train.transforms import PreprocessConfig, build_eval_transform


@dataclass(frozen=True)
class TemperatureCalibrationResult:
    temperature: float
    nll_before: float
    nll_after: float
    ece_before: float
    ece_after: float


@dataclass(frozen=True)
class OodCalibrationResult:
    confidence_threshold: float
    ood_energy_threshold: float
    target_id_recall: float
    val_id_recall: float
    val_ood_rejection_rate: float | None
    energy_auroc: float | None
    msp_auroc: float | None
    energy_fpr_at_95_id_tpr: float | None
    msp_fpr_at_95_id_tpr: float | None
    val_id_count: int
    ood_count: int


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_arg)


def load_checkpoint_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[GameClassifier, dict[str, Any], PreprocessConfig]:
    """Load a saved GameClassifier checkpoint and its exact PreprocessConfig."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    input_size_raw = ckpt["input_size"]
    input_size = (int(input_size_raw[0]), int(input_size_raw[1]))

    model = GameClassifier(
        num_classes=int(ckpt["num_classes"]),
        backbone_name=str(ckpt["backbone"]),
        pretrained=False,
        head_type=ckpt.get("head_type", "cosine"),
        cosine_scale=float(ckpt.get("cosine_scale", 16.0)),
        head_dropout=float(ckpt.get("head_dropout", 0.1)),
        drop_path_rate=0.0,
        img_size=input_size,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    preprocess = PreprocessConfig(
        input_size=input_size,
        resize_mode=ckpt["resize_mode"],
        interpolation=ckpt["interpolation"],
        mean=tuple(float(x) for x in ckpt["mean"]),  # type: ignore[arg-type]
        std=tuple(float(x) for x in ckpt["std"]),  # type: ignore[arg-type]
    )
    return model, ckpt, preprocess


def compute_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def compute_energy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """SPEC.md energy score: -T * logsumexp(logits / T). Lower = more ID, higher = more OOD."""
    t = float(temperature)
    scaled = np.asarray(logits, dtype=np.float64) / t
    max_val = np.max(scaled, axis=-1, keepdims=True)
    lse = max_val[..., 0] + np.log(np.sum(np.exp(scaled - max_val), axis=-1))
    return -t * lse


def compute_nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    idx = np.arange(len(labels))
    return float(-np.mean(log_probs[idx, labels]))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error with uniform confidence bins."""
    if len(labels) == 0:
        return 0.0
    confidences = np.max(probs, axis=-1)
    predictions = np.argmax(probs, axis=-1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(len(labels))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / total) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_topk_accuracy(logits: np.ndarray, labels: np.ndarray, k: int) -> float:
    if len(labels) == 0:
        return 0.0
    effective_k = min(int(k), logits.shape[1])
    top_indices = np.argpartition(-logits, kth=effective_k - 1, axis=-1)[:, :effective_k]
    hits = np.any(top_indices == labels[:, None], axis=-1)
    return float(np.mean(hits))


def fit_temperature(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    *,
    min_temp: float = 0.25,
    max_temp: float = 10.0,
) -> TemperatureCalibrationResult:
    """Fit scalar temperature T via L-BFGS on validation logits minimizing NLL."""
    logits_np = np.asarray(val_logits, dtype=np.float64)
    labels_np = np.asarray(val_labels, dtype=np.int64)

    nll_before = compute_nll(logits_np, labels_np, temperature=1.0)
    probs_before = compute_softmax(logits_np, temperature=1.0)
    ece_before = compute_ece(probs_before, labels_np)

    # When validation has zero errors, NLL decreases monotonically as T -> 0+;
    # cap sharpening at 0.5 to prevent pathological overconfidence on unseen clips.
    has_errors = bool(np.any(np.argmax(logits_np, axis=-1) != labels_np))
    eff_min_temp = min_temp if has_errors else max(min_temp, 0.5)

    logits_t = torch.from_numpy(logits_np).to(dtype=torch.float64)
    labels_t = torch.from_numpy(labels_np).to(dtype=torch.long)

    log_t = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_t).clamp(min=eff_min_temp, max=max_temp)
        loss = F.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return loss

    try:
        optimizer.step(closure)
        best_temp = float(torch.exp(log_t).clamp(min=eff_min_temp, max=max_temp).item())
    except RuntimeError:
        best_temp = 1.0

    best_nll = compute_nll(logits_np, labels_np, temperature=best_temp) if np.isfinite(best_temp) else float("inf")

    # Guard against degenerate L-BFGS steps on very small splits using a fine log-grid check.
    grid_temps = np.geomspace(eff_min_temp, max_temp, num=81)
    for cand in np.append(grid_temps, 1.0):
        cand_nll = compute_nll(logits_np, labels_np, temperature=float(cand))
        if cand_nll + 1e-9 < best_nll:
            best_nll = cand_nll
            best_temp = float(cand)

    probs_after = compute_softmax(logits_np, temperature=best_temp)
    ece_after = compute_ece(probs_after, labels_np)

    return TemperatureCalibrationResult(
        temperature=best_temp,
        nll_before=nll_before,
        nll_after=best_nll,
        ece_before=ece_before,
        ece_after=ece_after,
    )


def _compute_fpr_at_95_id_tpr(id_ood_scores: np.ndarray, ood_ood_scores: np.ndarray) -> float:
    """Fraction of OOD samples falsely accepted as ID when threshold accepts 95% of ID samples.

    Inputs are OOD scores where higher values mean MORE likely OOD.
    """
    threshold = float(np.quantile(id_ood_scores, 0.95))
    return float(np.mean(ood_ood_scores <= threshold))


def calibrate_ood_thresholds(
    val_logits: np.ndarray,
    ood_logits: np.ndarray | None,
    temperature: float,
    *,
    target_id_recall: float = 0.95,
) -> OodCalibrationResult:
    """Calibrate confidence_threshold and ood_energy_threshold matching SPEC.md Section 3.

    SPEC.md rule:
        isOutOfDistribution = (top1_prob < confidence_threshold) or (energy > ood_energy_threshold)
    """
    val_probs = compute_softmax(val_logits, temperature=temperature)
    val_msp = np.max(val_probs, axis=-1)
    val_energy = compute_energy(val_logits, temperature=temperature)

    if ood_logits is None or len(ood_logits) == 0:
        conf_thr = float(np.clip(np.quantile(val_msp, 1.0 - target_id_recall), 0.20, 0.65))
        energy_thr = float(np.quantile(val_energy, target_id_recall))
        val_id_recall = float(np.mean((val_msp >= conf_thr) & (val_energy <= energy_thr)))
        return OodCalibrationResult(
            confidence_threshold=conf_thr,
            ood_energy_threshold=energy_thr,
            target_id_recall=float(target_id_recall),
            val_id_recall=val_id_recall,
            val_ood_rejection_rate=None,
            energy_auroc=None,
            msp_auroc=None,
            energy_fpr_at_95_id_tpr=None,
            msp_fpr_at_95_id_tpr=None,
            val_id_count=int(len(val_logits)),
            ood_count=0,
        )

    ood_probs = compute_softmax(ood_logits, temperature=temperature)
    ood_msp = np.max(ood_probs, axis=-1)
    ood_energy = compute_energy(ood_logits, temperature=temperature)

    y_ood = np.concatenate([np.zeros(len(val_logits), dtype=np.int64), np.ones(len(ood_logits), dtype=np.int64)])
    energy_scores = np.concatenate([val_energy, ood_energy])
    msp_ood_scores = np.concatenate([1.0 - val_msp, 1.0 - ood_msp])

    energy_auroc = float(roc_auc_score(y_ood, energy_scores))
    msp_auroc = float(roc_auc_score(y_ood, msp_ood_scores))
    energy_fpr95 = _compute_fpr_at_95_id_tpr(val_energy, ood_energy)
    msp_fpr95 = _compute_fpr_at_95_id_tpr(1.0 - val_msp, 1.0 - ood_msp)

    # Build candidate thresholds spanning ID tail, OOD upper tail, and midpoints between them.
    id_low_q = np.linspace(0.0, 0.10, 21)
    conf_candidates = set(float(np.clip(np.quantile(val_msp, q), 0.15, 0.85)) for q in id_low_q)
    conf_candidates.update(float(np.clip(x, 0.15, 0.85)) for x in (0.20, 0.30, 0.35, 0.45, 0.55, 0.65, 0.75))
    mid_conf = 0.5 * (float(np.quantile(val_msp, 0.05)) + float(np.quantile(ood_msp, 0.95)))
    conf_candidates.add(float(np.clip(mid_conf, 0.15, 0.85)))

    id_high_q = np.linspace(0.90, 1.0, 21)
    energy_candidates = set(float(np.quantile(val_energy, q)) for q in id_high_q)
    mid_energy = 0.5 * (float(np.quantile(val_energy, 0.95)) + float(np.quantile(ood_energy, 0.05)))
    energy_candidates.add(mid_energy)
    energy_candidates.add(float(np.max(val_energy)) + 0.5)

    # Relax recall floor slightly only when validation sets are tiny (< 20 items).
    effective_recall_floor = target_id_recall if len(val_logits) >= 20 else min(target_id_recall, 0.90)

    id_energy_span = max(float(np.std(val_energy)), 1e-3)
    best_tuple: tuple[float, float, float, float, float] | None = None
    best_pair: tuple[float, float] | None = None
    best_stats: tuple[float, float] | None = None

    for c_thr in sorted(conf_candidates):
        id_ok_c = val_msp >= c_thr
        ood_rej_c = ood_msp < c_thr
        for e_thr in sorted(energy_candidates):
            id_recall = float(np.mean(id_ok_c & (val_energy <= e_thr)))
            if id_recall + 1e-12 < effective_recall_floor:
                continue
            ood_rejection = float(np.mean(ood_rej_c | (ood_energy > e_thr)))
            # Prefer highest OOD rejection, then higher ID recall, then a centered margin away from ID boundary.
            conf_margin = float(np.quantile(val_msp, 0.05)) - c_thr
            energy_margin = (e_thr - float(np.quantile(val_energy, 0.95))) / id_energy_span
            margin_score = min(max(conf_margin, -0.5), 0.3) + min(max(energy_margin, -2.0), 1.0)
            score_key = (round(ood_rejection, 6), round(id_recall, 6), margin_score, -abs(c_thr - 0.40), -e_thr)
            if best_tuple is None or score_key > best_tuple:
                best_tuple = score_key
                best_pair = (c_thr, e_thr)
                best_stats = (id_recall, ood_rejection)

    if best_pair is None or best_stats is None:
        # Fallback if no candidate hit recall floor.
        conf_thr = float(np.clip(np.quantile(val_msp, 0.025), 0.15, 0.85))
        energy_thr = float(np.quantile(val_energy, 0.975))
        id_recall = float(np.mean((val_msp >= conf_thr) & (val_energy <= energy_thr)))
        ood_rejection = float(np.mean((ood_msp < conf_thr) | (ood_energy > energy_thr)))
    else:
        conf_thr, energy_thr = best_pair
        id_recall, ood_rejection = best_stats

    return OodCalibrationResult(
        confidence_threshold=float(conf_thr),
        ood_energy_threshold=float(energy_thr),
        target_id_recall=float(target_id_recall),
        val_id_recall=float(id_recall),
        val_ood_rejection_rate=float(ood_rejection),
        energy_auroc=energy_auroc,
        msp_auroc=msp_auroc,
        energy_fpr_at_95_id_tpr=energy_fpr95,
        msp_fpr_at_95_id_tpr=msp_fpr95,
        val_id_count=int(len(val_logits)),
        ood_count=int(len(ood_logits)),
    )


def evaluate_multiframe_clips(
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    *,
    temperature: float,
    confidence_threshold: float,
    ood_energy_threshold: float,
    clip_frames: int = 4,
    trials_per_class: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate Alloy clip uploads by averaging raw logits across random N-frame groups per game."""
    rng = np.random.default_rng(seed)
    unique_classes = np.unique(test_labels)
    clip_logits_list: list[np.ndarray] = []
    clip_labels_list: list[int] = []

    for cls_idx in unique_classes:
        indices = np.flatnonzero(test_labels == cls_idx)
        if len(indices) == 0:
            continue
        replace = len(indices) < clip_frames
        for _ in range(trials_per_class):
            chosen = rng.choice(indices, size=clip_frames, replace=replace)
            clip_logits_list.append(np.mean(test_logits[chosen], axis=0))
            clip_labels_list.append(int(cls_idx))

    if not clip_logits_list:
        return {
            "clip_frames": clip_frames,
            "trials_per_class": trials_per_class,
            "total_clips": 0,
            "top1": 0.0,
            "top3": 0.0,
            "id_acceptance_rate": 0.0,
        }

    clip_logits = np.stack(clip_logits_list, axis=0)
    clip_labels = np.asarray(clip_labels_list, dtype=np.int64)
    clip_probs = compute_softmax(clip_logits, temperature=temperature)
    clip_msp = np.max(clip_probs, axis=-1)
    clip_energy = compute_energy(clip_logits, temperature=temperature)
    clip_id_accepted = (clip_msp >= confidence_threshold) & (clip_energy <= ood_energy_threshold)

    return {
        "clip_frames": int(clip_frames),
        "trials_per_class": int(trials_per_class),
        "total_clips": int(len(clip_labels)),
        "top1": round(compute_topk_accuracy(clip_logits, clip_labels, k=1), 6),
        "top3": round(compute_topk_accuracy(clip_logits, clip_labels, k=3), 6),
        "id_acceptance_rate": round(float(np.mean(clip_id_accepted)), 6),
    }


@torch.no_grad()
def collect_predictions(
    model: GameClassifier,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    for images, labels in loader:
        images = images.to(device, non_blocking=(device.type == "cuda"))
        logits, _ = model(images)
        logits_chunks.append(logits.detach().cpu().float().numpy())
        label_chunks.append(labels.detach().cpu().numpy())

    if not logits_chunks:
        return np.empty((0, model.num_classes), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.concatenate(logits_chunks, axis=0), np.concatenate(label_chunks, axis=0)


def _build_per_class_and_confusions(
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    test_probs: np.ndarray,
    catalog: DatasetCatalog,
    *,
    max_confused_pairs: int = 25,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    preds = np.argmax(test_logits, axis=-1)
    per_class_f1 = f1_score(
        test_labels,
        preds,
        labels=list(range(catalog.num_classes)),
        average=None,
        zero_division=0,
    )

    per_class: list[dict[str, Any]] = []
    for cls in catalog.classes:
        mask = test_labels == cls.index
        support = int(np.sum(mask))
        correct = int(np.sum(preds[mask] == cls.index)) if support > 0 else 0
        acc = (correct / support) if support > 0 else 0.0
        mean_conf = float(np.mean(np.max(test_probs[mask], axis=-1))) if support > 0 else 0.0
        per_class.append(
            {
                "index": cls.index,
                "slug": cls.slug,
                "name": cls.name,
                "support": support,
                "correct": correct,
                "accuracy": round(acc, 6),
                "f1": round(float(per_class_f1[cls.index]), 6),
                "mean_confidence": round(mean_conf, 6),
            }
        )
    per_class.sort(key=lambda item: (item["accuracy"], item["slug"]))

    pair_counts: dict[tuple[int, int], int] = {}
    for true_idx, pred_idx in zip(test_labels.tolist(), preds.tolist(), strict=True):
        if true_idx != pred_idx:
            key = (true_idx, pred_idx)
            pair_counts[key] = pair_counts.get(key, 0) + 1

    confused_pairs = [
        {
            "true_index": t_idx,
            "true_slug": catalog.class_by_index(t_idx).slug,
            "true_name": catalog.class_by_index(t_idx).name,
            "pred_index": p_idx,
            "pred_slug": catalog.class_by_index(p_idx).slug,
            "pred_name": catalog.class_by_index(p_idx).name,
            "count": count,
        }
        for (t_idx, p_idx), count in sorted(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_confused_pairs]
    ]
    return per_class, confused_pairs


def render_evaluation_summary_md(report: dict[str, Any]) -> str:
    cal = report["calibration"]
    ood = report["ood"]
    test = report["test_single_frame"]
    mf = report["test_multiframe"]
    val = report["val"]

    lines = [
        f"# Evaluation summary: {report['model_name']}",
        "",
        f"- Architecture: `{report['architecture']}`",
        f"- Input: `{report['preprocess']['input_size'][0]}x{report['preprocess']['input_size'][1]}` "
        f"(`{report['preprocess']['resize_mode']}`, `{report['preprocess']['interpolation']}`)",
        f"- Classes: `{report['num_classes']}`",
        f"- Evaluated at: `{report['evaluated_at']}`",
        "",
        "## Classification metrics",
        "",
        "| Split | Samples | Top-1 | Top-3 | Top-5 | Macro F1 | Weighted F1 | ECE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Val (single frame) | {val['count']} | {val['top1']:.4f} | {val['top3']:.4f} | "
        f"{val['top5']:.4f} | {val['macro_f1']:.4f} | {val['weighted_f1']:.4f} | {cal['ece_after']:.4f} |",
        f"| Test (single frame) | {test['count']} | {test['top1']:.4f} | {test['top3']:.4f} | "
        f"{test['top5']:.4f} | {test['macro_f1']:.4f} | {test['weighted_f1']:.4f} | {test['ece']:.4f} |",
        f"| Test ({mf['clip_frames']}-frame clips) | {mf['total_clips']} | {mf['top1']:.4f} | "
        f"{mf['top3']:.4f} | - | - | - | - |",
        "",
        "## Calibration and OOD rejection",
        "",
        f"- Temperature: `{cal['temperature']:.4f}` "
        f"(val NLL `{cal['nll_before']:.4f}` -> `{cal['nll_after']:.4f}`, "
        f"ECE `{cal['ece_before']:.4f}` -> `{cal['ece_after']:.4f}`)",
        f"- Calibrated `confidence_threshold`: `{ood['confidence_threshold']:.4f}`",
        f"- Calibrated `ood_energy_threshold`: `{ood['ood_energy_threshold']:.4f}`",
        f"- Val ID recall at thresholds: `{ood['val_id_recall']:.4f}` (target `{ood['target_id_recall']:.2f}`)",
        f"- Test single-frame ID acceptance: `{test['id_acceptance_rate']:.4f}`",
        f"- Test {mf['clip_frames']}-frame clip ID acceptance: `{mf['id_acceptance_rate']:.4f}`",
    ]

    if ood["ood_count"] > 0:
        lines.extend(
            [
                f"- OOD samples: `{ood['ood_count']}`",
                f"- OOD energy AUROC: `{ood['energy_auroc']:.4f}` (FPR@95% ID TPR: `{ood['energy_fpr_at_95_id_tpr']:.4f}`)",
                f"- OOD MSP AUROC: `{ood['msp_auroc']:.4f}` (FPR@95% ID TPR: `{ood['msp_fpr_at_95_id_tpr']:.4f}`)",
                f"- Joint OOD rejection rate: `{ood['val_ood_rejection_rate']:.4f}`",
            ]
        )
    else:
        lines.append("- OOD split: not provided (thresholds derived from val ID quantiles)")

    worst_classes = report["per_class"][:10]
    if worst_classes:
        lines.extend(
            [
                "",
                "## Lowest-accuracy classes on test",
                "",
                "| Game | Support | Correct | Accuracy | F1 | Mean conf |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in worst_classes:
            lines.append(
                f"| {item['name']} (`{item['slug']}`) | {item['support']} | {item['correct']} | "
                f"{item['accuracy']:.4f} | {item['f1']:.4f} | {item['mean_confidence']:.4f} |"
            )

    confused = report["top_confused_pairs"][:15]
    if confused:
        lines.extend(
            [
                "",
                "## Top confused game pairs on test",
                "",
                "| True game | Predicted game | Count |",
                "| --- | --- | ---: |",
            ]
        )
        for pair in confused:
            lines.append(
                f"| {pair['true_name']} (`{pair['true_slug']}`) | "
                f"{pair['pred_name']} (`{pair['pred_slug']}`) | {pair['count']} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    *,
    checkpoint_path: str | Path,
    data_dir: str | Path,
    output_dir: str | Path,
    batch_size: int = 64,
    num_workers: int = 0,
    device_arg: str = "auto",
    target_id_recall: float = 0.95,
    clip_frames: int = 4,
    trials_per_class: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Run temperature scaling, OOD threshold calibration, and held-out test evaluation."""
    device = resolve_device(device_arg)
    data_root = Path(data_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    catalog = load_catalog(data_root / "catalog.json")
    model, ckpt, preprocess = load_checkpoint_model(checkpoint_path, device)
    eval_transform = build_eval_transform(preprocess)

    def _make_loader(split_name: str, allow_ood: bool = False) -> DataLoader[tuple[torch.Tensor, int]]:
        ds = GameplayDataset(
            data_root,
            split_name,
            transform=eval_transform,
            catalog=catalog,
            allow_ood=allow_ood,
        )
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )

    val_logits, val_labels = collect_predictions(model, _make_loader("val"), device)
    test_logits, test_labels = collect_predictions(model, _make_loader("test"), device)

    ood_split_path = data_root / "splits" / "ood.jsonl"
    ood_logits: np.ndarray | None = None
    if ood_split_path.is_file():
        ood_loader = _make_loader("ood", allow_ood=True)
        if len(ood_loader.dataset) > 0:  # type: ignore[arg-type]
            ood_logits, _ = collect_predictions(model, ood_loader, device)

    temp_result = fit_temperature(val_logits, val_labels)
    ood_result = calibrate_ood_thresholds(
        val_logits,
        ood_logits,
        temperature=temp_result.temperature,
        target_id_recall=target_id_recall,
    )

    val_preds = np.argmax(val_logits, axis=-1)
    test_probs = compute_softmax(test_logits, temperature=temp_result.temperature)
    test_preds = np.argmax(test_logits, axis=-1)
    test_msp = np.max(test_probs, axis=-1)
    test_energy = compute_energy(test_logits, temperature=temp_result.temperature)
    test_id_accepted = (test_msp >= ood_result.confidence_threshold) & (
        test_energy <= ood_result.ood_energy_threshold
    )

    multiframe = evaluate_multiframe_clips(
        test_logits,
        test_labels,
        temperature=temp_result.temperature,
        confidence_threshold=ood_result.confidence_threshold,
        ood_energy_threshold=ood_result.ood_energy_threshold,
        clip_frames=clip_frames,
        trials_per_class=trials_per_class,
        seed=seed,
    )

    per_class, confused_pairs = _build_per_class_and_confusions(
        test_logits,
        test_labels,
        test_probs,
        catalog,
    )

    report: dict[str, Any] = {
        "evaluated_at": utc_now_iso(),
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "model_name": str(ckpt.get("model_name", "alloy-game-v1")),
        "architecture": str(ckpt["backbone"]),
        "head_type": str(ckpt.get("head_type", "cosine")),
        "num_classes": int(catalog.num_classes),
        "embedding_dim": int(model.embedding_dim),
        "preprocess": {
            "input_size": [int(preprocess.input_size[0]), int(preprocess.input_size[1])],
            "resize_mode": preprocess.resize_mode,
            "interpolation": preprocess.interpolation,
            "mean": list(preprocess.mean),
            "std": list(preprocess.std),
        },
        "calibration": {k: round(float(v), 6) for k, v in asdict(temp_result).items()},
        "ood": {
            k: (round(float(v), 6) if isinstance(v, float) else v)
            for k, v in asdict(ood_result).items()
        },
        "val": {
            "count": int(len(val_labels)),
            "top1": round(compute_topk_accuracy(val_logits, val_labels, k=1), 6),
            "top3": round(compute_topk_accuracy(val_logits, val_labels, k=3), 6),
            "top5": round(compute_topk_accuracy(val_logits, val_labels, k=5), 6),
            "macro_f1": round(float(f1_score(val_labels, val_preds, average="macro", zero_division=0)), 6),
            "weighted_f1": round(float(f1_score(val_labels, val_preds, average="weighted", zero_division=0)), 6),
        },
        "test_single_frame": {
            "count": int(len(test_labels)),
            "top1": round(compute_topk_accuracy(test_logits, test_labels, k=1), 6),
            "top3": round(compute_topk_accuracy(test_logits, test_labels, k=3), 6),
            "top5": round(compute_topk_accuracy(test_logits, test_labels, k=5), 6),
            "macro_f1": round(float(f1_score(test_labels, test_preds, average="macro", zero_division=0)), 6),
            "weighted_f1": round(float(f1_score(test_labels, test_preds, average="weighted", zero_division=0)), 6),
            "nll": round(compute_nll(test_logits, test_labels, temperature=temp_result.temperature), 6),
            "ece": round(compute_ece(test_probs, test_labels), 6),
            "id_acceptance_rate": round(float(np.mean(test_id_accepted)), 6),
        },
        "test_multiframe": multiframe,
        "per_class": per_class,
        "top_confused_pairs": confused_pairs,
    }

    report_path = write_json(out_root / "evaluation_report.json", report)
    summary_md = render_evaluation_summary_md(report)
    summary_path = out_root / "evaluation_summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")

    print(
        f"[eval] val_top1={report['val']['top1']:.4f} "
        f"test_top1={report['test_single_frame']['top1']:.4f} "
        f"test_top5={report['test_single_frame']['top5']:.4f} "
        f"test_{clip_frames}f_top1={multiframe['top1']:.4f} "
        f"temp={temp_result.temperature:.4f} "
        f"ece={temp_result.ece_before:.4f}->{temp_result.ece_after:.4f} "
        f"ood_auroc={ood_result.energy_auroc}",
        flush=True,
    )
    print(f"[eval] wrote {report_path} and {summary_path}", flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calibrate temperature/OOD thresholds and evaluate Alloy game classifier.")
    parser.add_argument("--checkpoint", required=True, help="Path to saved model checkpoint (e.g. best.pt).")
    parser.add_argument("--data-dir", required=True, help="Dataset directory containing catalog.json and splits/.")
    parser.add_argument("--output-dir", required=True, help="Directory to write evaluation_report.json and evaluation_summary.md.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--target-id-recall", type=float, default=0.95)
    parser.add_argument("--clip-frames", type=int, default=4)
    parser.add_argument("--trials-per-class", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_evaluation(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_arg=args.device,
        target_id_recall=args.target_id_recall,
        clip_frames=args.clip_frames,
        trials_per_class=args.trials_per_class,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
