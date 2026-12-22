"""Cross-check published v1 results without downloading models or screenshots."""

import csv
import json
from pathlib import Path

import pytest

MODELS = Path(__file__).resolve().parents[2] / "models"
VARIANTS = ("funkbild-game-v1", "funkbild-game-v1-nano", "funkbild-game-v1-full")


def _recorded_model_name(release: Path) -> str:
    """Map current release directory names to the names recorded in frozen v1 JSON artifacts."""
    return release.parent.name.replace("funkbild-", "alloy-", 1)


@pytest.fixture(params=VARIANTS)
def release(request: pytest.FixtureRequest) -> Path:
    return MODELS / request.param / "evaluation"


def test_v1_is_distinct_from_the_archived_prototype(release: Path) -> None:
    report = json.loads((release / "benchmarks.json").read_text())
    reference = report["reference"]
    prototype, current = report["evaluations"]["comparison"]["results"]
    recorded_name = _recorded_model_name(release)
    assert reference["repo"] == "zekurio/alloy-game-classifier-poc"
    assert reference["revision"] == "d3e1d674dc0a7bffe07274c63bd7aaa06519d93f"
    assert len(bytes.fromhex(reference["archive_revision"])) == 20
    assert reference["archive_revision"] != reference["revision"]
    assert reference["original_model_name"] == "alloy-game-v1"
    assert prototype["model_name"] == reference["comparison_name"] == "alloy-game-poc"
    assert prototype["num_classes"] == 73
    assert current["model_name"] == recorded_name
    assert current["num_classes"] == 723
    assert current["onnx_sha256"] != prototype["onnx_sha256"]
    assert current["onnx_sha256"] == report["model_sha256"]["model.onnx"]

    card = (release.parent / "README.md").read_text()
    repo = release.parent.name.replace("funkbild-game-", "elster-works/funkbild-game-classifier-")
    poc_repo = reference["repo"].replace("zekurio/alloy-game-classifier-", "elster-works/funkbild-game-classifier-")
    assert f"{repo}@v1.0" in card
    assert f"{poc_repo}/tree/{reference['revision']}" in card


def test_releases_share_labels_and_inputs() -> None:
    folders = [MODELS / variant / "evaluation" for variant in VARIANTS]
    reports = [json.loads((folder / "benchmarks.json").read_text()) for folder in folders]
    tiny, nano, full = reports
    assert len({doc["model_sha256"]["model.onnx"] for doc in reports}) == len(VARIANTS)
    assert len({doc["model_sha256"]["labels.json"] for doc in reports}) == 1
    for report in reports[1:]:
        assert tiny["reference"] == report["reference"]
        assert tiny["dataset"]["manifest_sha256"] == report["dataset"]["manifest_sha256"]
        for key, metrics in tiny["evaluations"].items():
            other = report["evaluations"][key]
            for field in ("split_sha256", "clip_manifest_sha256", "base_manifest_sha256"):
                assert metrics[field] == other[field]
            if len(metrics["results"]) == 2:
                baseline, repeated = metrics["results"][0], other["results"][0]
                for field in ("onnx_sha256", "count", "accepted", "correct", "accepted_correct", "rejected"):
                    assert baseline.get(field) == repeated.get(field)
    assert tiny["hardware"] == nano["hardware"]
    assert tiny["alloy_service"]["nano_vs_tiny"] == nano["alloy_service"]["nano_vs_tiny"]
    for first, second, comparison in (
        (tiny, nano, "nano_vs_tiny"),
        (tiny, full, "full_vs_tiny"),
        (nano, full, "full_vs_nano"),
    ):
        paired = second["alloy_service"][comparison]
        # Tiny and Nano each publish only their own and the prototype’s runtime measurements.
        for report, name in ((first, paired["baseline"]), (second, paired["candidate"])):
            expected = report["model_sha256"]["model.onnx"]
            assert report["alloy_service"]["models"][name] == expected
            assert full["alloy_service"]["models"][name] == expected
        for subset, result in paired["samples"].items():
            after = second["alloy_service"]["samples"][subset][paired["candidate"]]
            before = first["alloy_service"]["samples"][subset][paired["baseline"]]
            assert after["count"] == before["count"]
            assert after["correct"] == result["both_correct"] + result["candidate_only"]
            assert before["correct"] == result["both_correct"] + result["baseline_only"]
            assert result["top1_change"] == round((after["correct"] - before["correct"]) / after["count"], 6)
    games = []
    for folder in folders:
        with (folder / "games.csv").open(encoding="utf-8", newline="") as stream:
            games.append(
                [
                    (row["index"], row["slug"], row["name"], row["steam_appid"], row["steamgriddb_id"])
                    for row in csv.DictReader(stream)
                ]
            )
    assert games[0] == games[1] == games[2]


def test_full_matches_smaller_exports_on_the_same_screenshots() -> None:
    reports = {
        name: json.loads((MODELS / name / "evaluation/benchmarks.json").read_text())
        for name in VARIANTS
    }
    full = reports["funkbild-game-v1-full"]
    pairs = full["full_vs_smaller"]
    assert pairs["candidate"] == "alloy-game-v1-full"
    assert pairs["split_sha256"] == full["evaluations"]["expanded"]["split_sha256"]
    assert set(pairs["comparisons"]) == {"alloy-game-v1", "alloy-game-v1-nano"}
    for name, changes in pairs["comparisons"].items():
        local_name = name.replace("alloy-", "funkbild-", 1)
        assert set(changes) == {"expanded", "original", "fresh", "added"}
        for cohort, result in changes.items():
            key = "comparison" if cohort == "original" else cohort
            first = reports[local_name]["evaluations"][key]["results"][-1]
            second = full["evaluations"][key]["results"][-1]
            assert first["count"] == second["count"]
            assert first["correct"] == result["both_correct"] + result["baseline_only"]
            assert second["correct"] == result["both_correct"] + result["candidate_only"]
            assert result["top1_change"] == round((second["correct"] - first["correct"]) / first["count"], 6)
    reranked = full["original_label_diagnostic"]["models"]
    recorded_variants = tuple(name.replace("funkbild-", "alloy-", 1) for name in VARIANTS)
    assert set(reranked) == set(recorded_variants)
    for name, info in reranked.items():
        local_name = name.replace("alloy-", "funkbild-", 1)
        assert info["onnx_sha256"] == reports[local_name]["model_sha256"]["model.onnx"]
        assert set(info["samples"]) == {"comparison", "fresh", "video-legacy"}
        for cohort, ranking in info["samples"].items():
            baseline, actual = reports[local_name]["evaluations"][cohort]["results"]
            assert ranking["poc"] == baseline["correct"]
            assert ranking["all_classes"] == actual["correct"]
            assert ranking["original_classes_only"] == actual["correct"] + ranking["recovered"]
            assert 0 <= ranking["recovered"] <= ranking["predicted_added_game"] <= ranking["n"]
            assert ranking["n"] == actual["count"]
    costs = full["same_session_cpu"]
    assert costs["runs"] == 60 and costs["startup_runs"] == 7
    assert {row["model_name"]: row["onnx_sha256"] for row in costs["results"]} == full["alloy_service"]["models"]
    assert set(full["alloy_service"]["models"]) == {"alloy-game-poc", *recorded_variants}


def test_release_game_ids_and_chart_scope(release: Path) -> None:
    with (release / "games.csv").open(encoding="utf-8", newline="") as stream:
        games = {row["slug"]: row for row in csv.DictReader(stream)}
    data = json.loads((release / "benchmarks.json").read_text())
    ids = [int(g["steamgriddb_id"]) for g in games.values() if g["steamgriddb_id"]]
    assert len(set(ids)) == len(ids) == data["dataset"]["steamgriddb_matches"]
    assert all(0 < i < 2**31 for i in ids)
    assert len(ids) == sum(data["dataset"]["steamgriddb_titles"].values())
    assert games["counter-strike-2"]["steamgriddb_id"] == "5363838"
    assert games["counter-strike-2"]["steam_appid"] == "730"
    assert games["league-of-legends"]["steamgriddb_id"] == "1865"
    assert games["league-of-legends"]["steam_appid"] == ""
    assert all(g["steamgriddb_id"] for g in games.values() if g["introduced"] == "poc")
    assert not games["pokemon-red-blue"]["steamgriddb_id"]
    promoted = data["dataset"]["formerly_unknown"]
    assert len(promoted["games"]) == 15
    assert all(games[slug]["introduced"] == "v1" for slug in promoted["games"])
    assert set(promoted["games"]).isdisjoint(data["unknown_games"]["games"])
    assert not set(games).intersection({"just-chatting", "wallpaper-engine", "bongo-cat", "obs-studio"})
    assert not {"431960", "1905180", "3419430"}.intersection(g["steam_appid"] for g in games.values())
    for name in ("twitch_watched", "twitch_streamed", "steam", "epic"):
        chart = data["coverage"][name]
        by_rank = {int(g[name + "_rank"]): s for s, g in games.items() if g[name + "_rank"]}
        assert set(by_rank.values()) == set(chart["poc_matches"] + chart["added_matches"])
        assert min(by_rank) >= 1 and max(by_rank) <= chart["denominator"]
        assert chart["denominator"] == {"steam": 91, "epic": 97}.get(name, 100)


def test_selected_recipe_matches_validation_trials(release: Path) -> None:
    recipe = json.loads((release / "recipe.json").read_text())
    report = json.loads((release / "benchmarks.json").read_text())
    ref = recipe["poc_validation"]
    expected = report["evaluations"]["comparison"]["results"][0]["onnx_sha256"]
    assert ref["original"]["onnx_sha256"] == ref["fresh"]["onnx_sha256"] == expected
    valid = recipe["validation"]
    assert valid["all"]["n"] == report["dataset"]["splits"]["val"]
    assert valid["original"]["n"] == ref["original"]["count"]
    assert valid["fresh"]["n"] == ref["fresh"]["count"]
    assert valid["all"]["n"] == sum(valid[key]["n"] for key in ("original", "fresh", "added"))
    (chosen,) = [c for c in recipe["comparisons"] if c["name"] == recipe["selected"]]
    assert chosen["backbone"] == recipe["train_args"]["backbone"]
    assert chosen["epoch"] == recipe["epoch"]
    assert len(bytes.fromhex(recipe["training_checkpoint_sha256"])) == 32
    assert recipe["model"] == _recorded_model_name(release)
    assert recipe["checkpoint_sha256"] == report["test_output_comparison"]["checkpoint_sha256"]
    size = recipe["inference_size"]
    (result,) = [
        row
        for row in chosen["results"]
        if row["storage"] == recipe["weight_storage"]
        and (row["width"], row["height"]) == (size["width"], size["height"])
    ]
    assert result["top1"] == valid["all"]["top1"]
    assert result["macro_f1"] == valid["all"]["f1"]
    assert result["clips"]["legacy"]["n"] == ref["legacy_videos"]["count"]
    videos = recipe["validation_videos"]
    assert videos["count"] == videos["original_count"] + videos["added_count"]
    assert videos["frames"] == 4 * videos["count"]
    assert videos["original_manifest_sha256"] == ref["legacy_video_manifest_sha256"]
    for trial in recipe["comparisons"]:
        assert trial["validation_video_manifest_sha256"] == videos["manifest_sha256"]
        for size in trial["results"]:
            if size["storage"] == recipe["weight_storage"]:
                assert size["clips"]["all"]["n"] == videos["count"]
                assert size["clips"]["legacy"]["n"] == videos["original_count"]
                assert size["clips"]["added"]["n"] == videos["added_count"]


def test_training_presets_match_the_release_recipes(release: Path) -> None:
    from funkbild_train.train import _frame_sizes, build_arg_parser

    recipe = json.loads((release / "recipe.json").read_text())
    preset = release.parent.name.removeprefix("funkbild-game-v1").lstrip("-") or "tiny"
    args = build_arg_parser().parse_args(["--data-dir", ".", "--output-dir", ".", "--preset", preset])
    assert args.model_name == release.parent.name
    assert args.weight_storage == recipe["weight_storage"]
    training, inference = _frame_sizes(args)
    assert "x".join(map(str, training)) == recipe["train_args"]["input_size"]
    assert inference == (recipe["inference_size"]["width"], recipe["inference_size"]["height"])
    # Hardware choices and the training-only checkpoint format differ from a one-step export.
    for key, value in recipe["train_args"].items():
        if key not in {"device", "eval_batch_size", "num_workers", "weight_storage", "input_size", "model_name"}:
            assert getattr(args, key) == value, key


def test_runtime_measurements_use_the_published_models(release: Path) -> None:
    report = json.loads((release / "benchmarks.json").read_text())
    hardware = report["hardware"]
    assert hardware["provider"] == "CPUExecutionProvider"
    assert hardware["accuracy_provider"] == "CUDAExecutionProvider" and not hardware["use_tf32"]
    service = report["alloy_service"]
    assert hardware["runtime_commit"] == service["runtime_commit"]
    assert hardware["threads"] == service["threads"] == 2
    timing = report["evaluations"]["comparison"]
    assert timing["runs"] == 60
    assert timing["onnxruntime"] == hardware["onnxruntime"] == service["onnxruntime"]
    baseline, candidate = timing["results"]
    assert candidate["model_name"] == _recorded_model_name(release)
    assert 0 < candidate["onnx_bytes"] < baseline["onnx_bytes"]
    for model in (baseline, candidate):
        assert service["models"][model["model_name"]] == model["onnx_sha256"]
        assert model["startup"]["runs"] == 7
        assert model["startup"]["warm_rss_increase_bytes"] > 0
        for batch in ("1", "4"):
            assert model["latency"][batch]["median_ms"] > 0
    for subset, sample in (("legacy", "legacy_4"), ("added", "added_4"), ("clips", "all_4")):
        for model in report["evaluations"]["video-" + subset]["results"]:
            actual = service["samples"][sample][model["model_name"]]
            assert actual["median_ms"] > 0
            for field in ("count", "games", "correct", "accepted", "accepted_correct"):
                assert model[field] == actual[field]


def test_release_metrics_cover_each_game_and_test_sample_once(release: Path) -> None:
    with (release / "games.csv").open(encoding="utf-8", newline="") as stream:
        games = list(csv.DictReader(stream))
    data = json.loads((release / "benchmarks.json").read_text())
    recipe = json.loads((release / "recipe.json").read_text())
    snapshot = data["dataset"]
    assert snapshot["catalog_sha256"] == recipe["catalog_sha256"]
    assert snapshot["manifest_sha256"] == recipe["manifest_sha256"]
    review = snapshot["training_frame_review"]
    # The collector can add more exclusions after the v1 snapshot.
    assert len(bytes.fromhex(review["ids_sha256"])) == 32
    assert review["removed"] == sum(review["by_source"].values())
    assert 0 < review["removed"] <= review["inspected"] <= review["screened"]
    assert review["unchanged_splits"] == {k: recipe["split_hashes"][k] for k in ("val", "test", "ood")}
    # Full was trained after the excluded images were removed. The other
    # releases retain the aggregate webcam and desktop rejection check.
    if release.parent.name == "funkbild-game-v1-full":
        assert "off_topic_check" not in data
    else:
        before, after = data["off_topic_check"]["results"]
        assert before["ids_sha256"] == after["ids_sha256"]
        assert 0 < before["count"] == after["count"] <= review["removed"]
        assert after["onnx_sha256"] == data["model_sha256"]["model.onnx"]
        for result in (before, after):
            for metric in ("count", "rejected"):
                assert sum(x[metric] for x in result["by_flag"].values()) == result[metric]
    assert len({g["slug"] for g in games}) == len(games)
    assert [int(g["index"]) for g in games] == list(range(len(games)))
    for split in ("train", "val", "test"):
        assert sum(int(g[split]) for g in games) == snapshot["splits"][split]

    scores = data["evaluations"]
    full = scores["expanded"]["results"][-1]
    assert full["games"] == full["num_classes"] == len(games)
    assert full["count"] == snapshot["splits"]["test"]
    assert full["correct"] == sum(int(g["correct"]) for g in games)
    parity = data["test_output_comparison"]
    assert parity["n"] == full["count"] and parity["onnx_correct"] == full["correct"]
    assert parity["onnx_sha256"] == full["onnx_sha256"]
    assert parity["top1_mismatch"] == parity["acceptance_mismatch"] == 0
    assert parity["split_sha256"] == recipe["split_hashes"]["test"]
    assert parity["checkpoint_sha256"] == recipe["checkpoint_sha256"]
    assert max(parity["logits_max_abs_diff"], parity["embedding_max_abs_diff"]) < 1e-3
    assert full["onnx_sha256"] == data["model_sha256"]["model.onnx"]
    assert scores["expanded"]["split_sha256"] == recipe["split_hashes"]["test"]
    assert sum(g["introduced"] == "poc" for g in games) == scores["comparison"]["results"][0]["num_classes"]
    for field in ("count", "correct", "accepted", "accepted_correct"):
        assert full[field] == sum(scores[k]["results"][-1][field] for k in ("comparison", "fresh", "added"))
        assert scores["video-clips"]["results"][-1][field] == sum(
            scores[k]["results"][-1][field] for k in ("video-legacy", "video-added")
        )


def test_release_comparisons_pair_the_same_inputs(release: Path) -> None:
    data = json.loads((release / "benchmarks.json").read_text())
    for name in ("comparison", "fresh", "video-legacy", "unknown"):
        old, new = data["evaluations"][name]["results"]
        paired = new["paired_with_first"]
        assert (
            new["count"]
            == old["count"]
            == sum(paired[k] for k in ("baseline_only", "candidate_only", "both_correct", "both_wrong"))
        )
        outcome = "rejected" if name == "unknown" else "correct"
        if name == "unknown":
            assert set(data["evaluations"][name]["held_out_games"]) <= set(data["unknown_games"]["games"])
            assert (
                data["evaluations"][name]["split_sha256"]
                == json.loads((release / "recipe.json").read_text())["split_hashes"]["ood"]
            )
        assert old[outcome] == paired["both_correct"] + paired["baseline_only"]
        assert new[outcome] == paired["both_correct"] + paired["candidate_only"]
        assert (
            new["games"]
            == old["games"]
            == sum(paired[k] for k in ("games_improved", "games_tied", "games_declined"))
        )
        assert new["onnx_sha256"] == data["model_sha256"]["model.onnx"]


def test_release_per_game_breakdowns_follow_the_matched_cohorts(release: Path) -> None:
    with (release / "games.csv").open(encoding="utf-8", newline="") as stream:
        games = list(csv.DictReader(stream))
    data = json.loads((release / "benchmarks.json").read_text())
    scores = data["evaluations"]
    original = [row for row in games if row["introduced"] == "poc"]

    def total(rows, field):
        return sum(int(game[field] or 0) for game in rows)

    for row in games:
        assert 0 <= int(row["accepted_correct"]) <= min(int(row["accepted"]), int(row["correct"]))
        assert max(int(row["accepted"]), int(row["correct"])) <= int(row["test"])
        assert abs(float(row["top1"]) - int(row["correct"]) / int(row["test"])) <= 1e-6
        if row["introduced"] == "v1":
            assert not (row["original_test"] or row["fresh_test"] or row["poc_clips_correct"])
        else:
            assert int(row["test"]) == int(row["original_test"]) + int(row["fresh_test"] or 0)
    for version, index in (("poc", 0), ("v1", 1)):
        for name, prefix in (("comparison", "original"), ("fresh", "fresh")):
            result = scores[name]["results"][index]
            assert total(original, f"{prefix}_test") == result["count"]
            assert total(original, f"{version}_{prefix}_correct") == result["correct"]
        assert total(original, f"{version}_clips_correct") == scores["video-legacy"]["results"][index]["correct"]
    assert total(games, "clips") == scores["video-clips"]["results"][-1]["count"]
    assert total(games, "v1_clips_correct") == scores["video-clips"]["results"][-1]["correct"]
    for field in ("accepted", "accepted_correct"):
        assert total(games, field) == scores["expanded"]["results"][-1][field]
    all_slugs = {game["slug"] for game in games}
    prior_slugs = {game["slug"] for game in original}
    for chart in data["coverage"].values():
        old, added = set(chart["poc_matches"]), set(chart["added_matches"])
        assert chart["poc"] == len(old)
        assert chart["v1"] == len(old | added) <= chart["denominator"]
        assert old <= prior_slugs and added <= all_slugs - prior_slugs


def test_release_catalog_results_include_only_the_listed_games(release: Path) -> None:
    with (release / "games.csv").open(encoding="utf-8", newline="") as stream:
        games = {r["slug"]: r for r in csv.DictReader(stream)}
    data = json.loads((release / "benchmarks.json").read_text())
    legacy = {s for s, r in games.items() if r["introduced"] == "poc"}
    for chart in data["coverage"].values():
        matches = set(chart["poc_matches"]) | set(chart["added_matches"])
        assert len(matches) == chart["v1"] <= chart["denominator"]
        assert len(matches & legacy) == chart["poc"]
        assert matches & legacy == set(chart["poc_matches"])
        assert not legacy.intersection(chart["added_matches"])
        for key, count, correct in (
            ("v1_screenshots", "test", "correct"),
            ("v1_clips", "clips", "v1_clips_correct"),
        ):
            rows = [games[s] for s in matches if games[s][count]]
            scores = chart[key]
            assert scores["games"] == len(rows)
            assert scores["count"] == sum(int(r[count]) for r in rows)
            assert scores["correct"] == sum(int(r[correct]) for r in rows)
            assert scores["top1"] == (round(scores["correct"] / scores["count"], 6) if rows else None)
