"""Regression tests for comparisons between catalogs and open-set evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from funkbild_train.benchmark import (
    _accuracy_session,
    _targets,
    compare_predictions,
    load_clips,
    score_logits,
    select_subset,
    select_unknown,
)
from funkbild_train.evaluate import (
    _evaluate_unknown_games,
    _ood_test_mask,
    calibrate_ood_thresholds,
    compute_energy,
    compute_softmax,
)
from funkbild_train.schema import SplitRecord


def test_cuda_scoring_checks_provider_and_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    path = Path("model.onnx")
    cuda, cpu = "CUDAExecutionProvider", "CPUExecutionProvider"
    monkeypatch.setattr(ort, "get_available_providers", lambda: [cpu])
    with pytest.raises(RuntimeError, match="CUDA-enabled"):
        _accuracy_session(path, 2, "cuda")

    class Session:
        providers = [cpu]
        tf32 = "1"

        def __init__(self, path, *, sess_options, providers):
            assert sess_options.intra_op_num_threads == 2 and sess_options.inter_op_num_threads == 1
            assert providers[0][0] == cuda and providers[0][1]["use_tf32"] == 0

        def get_providers(self):
            return self.providers

        def get_provider_options(self):
            return {cuda: {"use_tf32": self.tf32}}

    monkeypatch.setattr(ort, "get_available_providers", lambda: [cuda, cpu])
    monkeypatch.setattr(ort, "InferenceSession", Session)
    with pytest.raises(RuntimeError, match="initialize"):
        _accuracy_session(path, 2, "cuda")
    Session.providers = [cuda, cpu]
    with pytest.raises(RuntimeError, match="TF32"):
        _accuracy_session(path, 2, "cuda")
    Session.tf32 = "0"
    assert _accuracy_session(path, 2, "cuda").get_providers() == [cuda, cpu]


def test_paired_results_separate_regressions_from_gains() -> None:
    slugs = ["a", "a", "b", "c", "a", "d", "b"]
    first = np.array([True, False, True, False, True, False, True])
    second = np.array([False, True, False, True, True, False, False])
    result = compare_predictions(slugs, first, second)
    assert result.pop("top1_change") == round(-1 / 7, 6)
    assert -1 <= result.pop("top1_change_game_bootstrap_95_low") < 0
    assert 0 < result.pop("top1_change_game_bootstrap_95_high") <= 1
    assert result == {
        "both_correct": 1,
        "baseline_only": 3,
        "candidate_only": 2,
        "both_wrong": 1,
        "games_improved": 1,
        "games_tied": 2,
        "games_declined": 1,
    }


def test_paired_interval_resamples_games_and_preserves_input_pairs() -> None:
    slugs = ["small", "large", "large", "large"]
    first = np.array([False, True, True, True])
    second = ~first
    result = compare_predictions(slugs, first, second)
    assert result["top1_change"] == -0.5
    assert result["top1_change_game_bootstrap_95_low"] == -1
    assert result["top1_change_game_bootstrap_95_high"] == 1
    assert compare_predictions(slugs[::-1], first[::-1], second[::-1]) == result
    tied = compare_predictions(slugs, first, first)
    assert tied["top1_change_game_bootstrap_95_low"] == tied["top1_change_game_bootstrap_95_high"] == 0


def test_score_subset_keeps_other_labels_in_competition_and_applies_both_gates() -> None:
    config = {
        "model_name": "example",
        "num_classes": 3,
        "temperature": 1.0,
        "confidence_threshold": 0.6,
        "ood_energy_threshold": -2.0,
    }
    records = [
        SplitRecord(id=str(i), rel_path=str(i), slug="foo", name="Foo", class_index=0, group_id=str(i))
        for i in range(4)
    ]
    # Foo has index 1 in this model. Row 1 predicts a different game. Rows 2
    # and 3 predict Foo but fail the energy and confidence gates, respectively.
    logits = np.array([[0, 6, 0], [0, 2, 6], [-8, 0, -8], [5, 5.1, 5]], dtype=np.float32)
    targets = np.ones(4, dtype=int)
    result, correct = score_logits(logits, records, targets, config, per_game=True)
    assert correct.tolist() == [True, False, True, True]
    assert result["num_classes"] == 3 and result["games"] == 1
    assert result["accepted"] == 2 and result["accepted_correct"] == 1
    assert result["per_game"]["foo"]["correct"] == 3
    assert result["top1"] == 0.75
    with pytest.raises(ValueError, match="disagree"):
        score_logits(logits[:, :2], records, targets, config)
    with pytest.raises(ValueError, match="disagree"):
        score_logits(logits, records, targets[:-1], config)
    with pytest.raises(ValueError, match="label indices"):
        score_logits(logits, records, -targets, config)
    with pytest.raises(ValueError, match="target -1"):
        score_logits(logits, records, targets, config, unknown=True)


def test_fresh_comparison_excludes_old_frames_groups_and_new_labels() -> None:
    def row(key: str, game: str, group: str, index: int = 0) -> SplitRecord:
        return SplitRecord(id=key, rel_path=key, slug=game, name=game, group_id=group, class_index=index)

    base = [row("a", "old", "1"), row("b", "old", "2"), row("c", "unknown", "3", -1)]
    fresh = row("d", "old", "3", 1)
    added = [row("e", "new", "1"), row("f", "unknown", "2", 2)]
    records = [row("b", "old", "2", 1), fresh, *added]
    assert select_subset(records, base, added_games=False) == [fresh]
    assert select_subset(records, base, added_games=True) == added
    with pytest.raises(ValueError, match="uploader group"):
        select_subset([row("g", "old", "1")], base, added_games=False)


def test_benchmark_maps_by_slug_and_requires_every_game() -> None:
    records = [SplitRecord(id="a", rel_path="a.jpg", slug="game", name="Game", class_index=0)]
    labels = [{"slug": "added", "index": 0}, {"slug": "game", "index": 1}]
    assert _targets(labels, records).tolist() == [1]
    with pytest.raises(ValueError, match="entire benchmark split"):
        _targets(labels[:1], records)
    with pytest.raises(ValueError, match="unique slugs"):
        _targets([labels[0], labels[0]], records)


def test_unknown_comparison_excludes_prior_training_and_both_calibration_sets() -> None:
    def row(game: str, index: int = -1) -> SplitRecord:
        return SplitRecord(id=game, rel_path=game, slug=game, name=game, class_index=index)

    prior = [row("known", 0), row("old-calibration")]
    records = [row(name) for name in ("known", "old-calibration", "calibration", "new")]
    report = {"ood": {"games": ["calibration"]}, "ood_test": {"games": ["known", "old-calibration", "new"]}}
    assert select_unknown(records, report, prior) == [row("new")]
    assert _targets([{"slug": "other", "index": 0}], [row("new")], unknown=True).tolist() == [-1]
    with pytest.raises(ValueError, match="supported game"):
        _targets([{"slug": "new", "index": 0}], [row("new")], unknown=True)
    with pytest.raises(ValueError, match="disjoint"):
        select_unknown(records[:-1], report, prior)
    report["ood"]["games"].append("new")
    with pytest.raises(ValueError, match="disjoint"):
        select_unknown(records, report, prior)


def test_clip_manifest_uses_only_labels_from_the_requested_split(tmp_path: Path) -> None:
    record = SplitRecord(id="a", rel_path="a.jpg", slug="game", name="Game", class_index=0)
    parent = tmp_path / "clips"
    parent.mkdir()
    path = parent / "clips.jsonl"
    frame = parent / "frame.jpg"
    frame.touch()
    (tmp_path / "outside.jpg").touch()
    (parent / "symlink.jpg").symlink_to(tmp_path / "outside.jpg")
    for n in (1, 4, 8):
        item = {"image_id": "a", "frames": [frame.name] * n, "slug": "bad-label"}
        path.write_text(json.dumps(item) + "\n")
        records, clips = load_clips(path, [record])
        assert records == [record]
        assert clips == {"a": [frame] * n}
    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match="repeated"):
        load_clips(path, [record])
    for frames in ([], [frame.name] * 9, ["../outside.jpg"], ["symlink.jpg"], [str(frame)], ["missing.jpg"], [1]):
        path.write_text(json.dumps({"image_id": "a", "frames": frames}))
        with pytest.raises(ValueError, match="frame"):
            load_clips(path, [record])
    path.write_text(json.dumps({"image_id": "train-record", "frames": [frame.name]}))
    with pytest.raises(ValueError, match="Unknown"):
        load_clips(path, [record])
    path.write_text("\n")
    with pytest.raises(ValueError, match="No clips"):
        load_clips(path, [record])


def test_unknown_games_are_disjoint_for_calibration_and_evaluation() -> None:
    games = ["a", "b", "c", "a", "d", "b", "c", "d"]
    mask = _ood_test_mask(games, seed=42)
    assert mask.sum() == 4
    assert set(np.array(games)[mask]).isdisjoint(np.array(games)[~mask])
    np.testing.assert_array_equal(mask, _ood_test_mask(games[::-1], seed=42)[::-1])
    assert not _ood_test_mask(["only", "only"], seed=42).any()


@pytest.mark.parametrize("with_ood", [True, False])
def test_joint_calibration_keeps_recall_after_export_for_many_classes(with_ood: bool) -> None:
    rng = np.random.default_rng(42)
    # Even the best class is often far below 15% for a 200-game catalog.
    known = rng.normal(size=(101, 200))
    other = rng.normal(size=(60, 200)) - 1
    calibration = calibrate_ood_thresholds(known, other if with_ood else None, 1.0, target_id_recall=0.95)
    energy = compute_energy(known)
    msp = compute_softmax(known).max(axis=1)
    accepted = (msp >= round(calibration.confidence_threshold, 6)) & (
        energy <= round(calibration.ood_energy_threshold, 6)
    )
    assert accepted.mean() == calibration.val_id_recall
    assert accepted.mean() >= 0.95
    result = _evaluate_unknown_games(other, energy, msp, 1.0, calibration)
    assert result["count"] == len(other)
    assert result["energy_auroc"] == 1
    assert result["rejected"] == len(other)
    with pytest.raises(ValueError, match="target_id_recall"):
        calibrate_ood_thresholds(known, None, 1.0, target_id_recall=1.1)
