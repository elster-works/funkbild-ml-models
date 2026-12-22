"""End-to-end CPU smoke tests for training, calibration, ONNX export, and Colab runner."""

from __future__ import annotations

import ast
import json
import os
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from PIL import Image, ImageDraw

from funkbild_train import colab_runner
from funkbild_train import train as train_module
from funkbild_train.benchmark import benchmark_bundle
from funkbild_train.benchmark import main as benchmark_main
from funkbild_train.dataset import GameplayDataset
from funkbild_train.evaluate import compute_energy, compute_softmax, load_checkpoint_model
from funkbild_train.export_onnx import export_model_bundle
from funkbild_train.model import GameClassifier
from funkbild_train.ort_profile import profile_startup
from funkbild_train.schema import file_sha256, load_catalog, load_split_records
from funkbild_train.transforms import (
    BatchMixupCutmix,
    PreprocessConfig,
    RandomHudPreservingCropOrResize,
    build_eval_transform,
    compute_classification_loss,
    preprocess_pil_numpy,
    resize_hud_preserving,
)

TRAINING_ROOT = Path(__file__).resolve().parents[1]


def _make_hud_screenshot(
    rng: np.random.Generator,
    *,
    bg_rgb: tuple[int, int, int],
    corners: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
    width: int = 320,
    height: int = 180,
) -> Image.Image:
    """Create a synthetic 16:9 gameplay-like frame with distinct 4-corner HUD blocks."""
    noise = rng.integers(-18, 19, size=(height, width, 3), dtype=np.int16)
    base = np.asarray(bg_rgb, dtype=np.int16).reshape(1, 1, 3)
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    tl, tr, bl, br = corners
    # Top-left minimap box
    draw.rectangle([8, 8, 66, 62], fill=tl, outline=(255, 255, 255), width=2)
    # Top-right killfeed bar
    draw.rectangle([width - 96, 10, width - 8, 34], fill=tr)
    # Bottom-left health/armor bar
    draw.rectangle([10, height - 34, 110, height - 10], fill=bl)
    # Bottom-right ammo/hotbar box
    draw.rectangle([width - 84, height - 42, width - 10, height - 10], fill=br)
    return img


def _make_ood_screenshot(
    rng: np.random.Generator,
    *,
    width: int = 320,
    height: int = 180,
) -> Image.Image:
    """Create an OOD frame visually distinct from the 4 ID classes."""
    arr = rng.integers(100, 155, size=(height, width, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    for x in range(-height, width, 20):
        draw.line([(x, 0), (x + height, height)], fill=(235, 235, 235), width=4)
    return img


def _build_synthetic_dataset(root: Path) -> Path:
    """Build a SPEC.md-compliant 4-class + 2-OOD synthetic dataset."""
    rng = np.random.default_rng(7)
    classes = [
        {
            "index": 0,
            "slug": "counter-strike-2",
            "name": "Counter-Strike 2",
            "steam_appid": 730,
            "steamgriddb_id": 5363838,
            "aliases": ["CS2"],
            "bg": (170, 150, 110),
            "corners": ((30, 60, 140), (220, 60, 40), (40, 200, 90), (240, 210, 60)),
        },
        {
            "index": 1,
            "slug": "valorant",
            "name": "Valorant",
            "steam_appid": None,
            "aliases": ["VAL"],
            "bg": (55, 75, 115),
            "corners": ((220, 40, 90), (40, 220, 210), (240, 240, 240), (255, 80, 100)),
        },
        {
            "index": 2,
            "slug": "minecraft",
            "name": "Minecraft",
            "steam_appid": None,
            "aliases": ["MC"],
            "bg": (70, 155, 70),
            "corners": ((110, 80, 45), (130, 190, 245), (210, 35, 35), (150, 150, 150)),
        },
        {
            "index": 3,
            "slug": "rocket-league",
            "name": "Rocket League",
            "steam_appid": 252950,
            "aliases": ["RL"],
            "bg": (45, 115, 195),
            "corners": ((245, 140, 25), (30, 90, 230), (25, 210, 240), (255, 190, 20)),
        },
    ]

    split_counts = {"train": 16, "val": 6, "test": 8}
    split_rows: dict[str, list[dict[str, object]]] = {"train": [], "val": [], "test": [], "ood": []}

    for cls in classes:
        cls_dir = root / "images" / str(cls["slug"])
        cls_dir.mkdir(parents=True, exist_ok=True)
        idx = 0
        for split_name, count in split_counts.items():
            for _ in range(count):
                sample_id = f"{cls['slug']}-{idx:04d}"
                rel_path = f"images/{cls['slug']}/{sample_id}.jpg"
                img = _make_hud_screenshot(
                    rng,
                    bg_rgb=cls["bg"],  # type: ignore[arg-type]
                    corners=cls["corners"],  # type: ignore[arg-type]
                )
                img.save(root / rel_path, format="JPEG", quality=90)
                split_rows[split_name].append(
                    {
                        "id": sample_id,
                        "rel_path": rel_path,
                        "slug": cls["slug"],
                        "name": cls["name"],
                        "class_index": cls["index"],
                        "steam_appid": cls["steam_appid"],
                        "source": "synthetic",
                        "group_id": f"grp_{split_name}_{idx // 2}",
                        "width": 320,
                        "height": 180,
                        "phash": f"{idx:016x}",
                        "split": split_name,
                    }
                )
                idx += 1

    unknown_games = [
        {"slug": "hades", "name": "Hades", "steam_appid": 1145360, "count": 12},
        {"slug": "portal-2", "name": "Portal 2", "steam_appid": 620, "count": 12},
    ]
    for game in unknown_games:
        slug = str(game["slug"])
        (root / "ood_images" / slug).mkdir(parents=True, exist_ok=True)
        for i in range(12):
            sample_id = f"{slug}-{i:04d}"
            rel_path = f"ood_images/{slug}/{sample_id}.jpg"
            img = _make_ood_screenshot(rng)
            img.save(root / rel_path, format="JPEG", quality=90)
            split_rows["ood"].append(
                {
                    "id": sample_id,
                    "rel_path": rel_path,
                    "slug": slug,
                    "name": game["name"],
                    "class_index": -1,
                    "steam_appid": game["steam_appid"],
                    "source": "synthetic_ood",
                    "group_id": f"ood_grp_{sample_id}",
                    "width": 320,
                    "height": 180,
                    "phash": f"{(1000 + len(split_rows['ood'])):016x}",
                    "split": "ood",
                }
            )

    catalog = {
        "version": 1,
        "created_at": "2026-12-10T17:00:00Z",
        "classes": [
            {
                "index": c["index"],
                "slug": c["slug"],
                "name": c["name"],
                "steam_appid": c["steam_appid"],
                "steamgriddb_id": c.get("steamgriddb_id"),
                "aliases": c["aliases"],
                "source_counts": {"synthetic": sum(split_counts.values())},
            }
            for c in classes
        ],
        "ood_games": unknown_games,
    }
    (root / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")

    splits_dir = root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in split_rows.items():
        content = "\n".join(json.dumps(r) for r in rows) + "\n"
        (splits_dir / f"{split_name}.jsonl").write_text(content, encoding="utf-8")

    return root


@pytest.mark.parametrize("value", [0, -5, True, 2**31, 23.0, "23", 5363838])
def test_catalog_requires_distinct_positive_grid_ids(tmp_path: Path, value) -> None:
    path = tmp_path / "catalog.json"
    catalog = {
        "classes": [{"index": 0, "slug": "cs2", "name": "Counter-Strike 2", "steamgriddb_id": 5363838}],
        "ood_games": [{"slug": "other", "name": "Other", "steamgriddb_id": value}],
    }
    path.write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="SteamGridDB ID"):
        load_catalog(path)


def test_end_to_end_train_eval_export_smoke(tmp_path: Path) -> None:
    data_dir = _build_synthetic_dataset(tmp_path / "dataset")
    output_dir = tmp_path / "artifacts"
    export_dir = tmp_path / "model-cache" / "game-classification" / "funkbild-game-v1"

    train_module.main(
        [
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            "--export-dir",
            str(export_dir),
            "--backbone",
            "resnet18",
            "--weight-storage",
            "fp16",
            "--pretrained",
            "false",
            "--head-type",
            "cosine",
            "--resize-mode",
            "direct",
            "--epochs",
            "3",
            "--freeze-backbone-epochs",
            "1",
            "--warmup-epochs",
            "0.5",
            "--batch-size",
            "16",
            "--lr",
            "3e-3",
            "--mixup-alpha",
            "0.0",
            "--cutmix-alpha",
            "0.0",
            "--ema-decay",
            "0.95",
            "--device",
            "cpu",
            "--amp",
            "none",
            "--num-workers",
            "0",
            "--trials-per-class",
            "10",
            "--seed",
            "42",
        ]
    )

    # 1. Verify training artifacts
    assert (output_dir / "best.pt").is_file()
    assert (output_dir / "last.pt").is_file()
    checkpoint = torch.load(output_dir / "best.pt", map_location="cpu", weights_only=True)
    assert checkpoint["weight_storage"] == "fp16"
    assert checkpoint["model_state_dict"]["backbone.conv1.weight"].dtype == torch.float16
    assert checkpoint["model_state_dict"]["backbone.bn1.weight"].dtype == torch.float32
    catalog = load_catalog(data_dir / "catalog.json")
    assert checkpoint["class_slugs"] == catalog.class_slugs
    with pytest.raises(ValueError, match="order"):
        catalog.validate_checkpoint({**checkpoint, "class_slugs": catalog.class_slugs[::-1]})
    with pytest.raises(ValueError, match="class counts"):
        catalog.validate_checkpoint({"num_classes": 5})
    catalog.validate_checkpoint({"num_classes": 4})  # Legacy checkpoint.
    metrics_lines = [
        json.loads(line)
        for line in (output_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(metrics_lines) == 3
    assert metrics_lines[0]["phase"] == "linear_probe"
    assert metrics_lines[1]["phase"] == "finetune"
    assert metrics_lines[2]["phase"] == "finetune"

    # 2. Verify evaluation outputs
    eval_report = json.loads((output_dir / "evaluation_report.json").read_text(encoding="utf-8"))
    eval_summary = (output_dir / "evaluation_summary.md").read_text(encoding="utf-8")
    assert "funkbild-game-v1" in eval_summary
    assert eval_report["checkpoint_sha256"] == file_sha256(output_dir / "best.pt")
    assert eval_report["test_by_source"]["synthetic"]["count"] == 32
    assert eval_report["test_by_source"]["synthetic"]["top1"] == eval_report["test_single_frame"]["top1"]
    assert eval_report["num_classes"] == 4
    assert eval_report["calibration"]["temperature"] > 0.0
    assert eval_report["ood"]["ood_count"] == eval_report["ood_test"]["count"] == 12
    assert sorted(eval_report["ood"]["games"] + eval_report["ood_test"]["games"]) == ["hades", "portal-2"]
    assert "Held out for testing" in eval_summary
    assert eval_report["test_by_source"]["synthetic"]["accepted_correct"] == eval_report["test_single_frame"]["accepted_correct"]
    assert 0.0 <= eval_report["ood"]["energy_auroc"] <= 1.0
    assert 0.0 <= eval_report["ood"]["energy_fpr_at_95_id_tpr"] <= 1.0
    assert eval_report["test_single_frame"]["count"] == 32
    assert eval_report["test_multiframe"]["clip_frames"] == 4
    assert eval_report["test_multiframe"]["total_clips"] == 40
    assert len(eval_report["per_class"]) == 4
    assert eval_report["export_verification"]["is_single_file"] is True
    assert [b["batch_size"] for b in eval_report["export_verification"]["parity_batches"]] == [1, 4, 8]
    with pytest.raises(ValueError, match="different checkpoint"):
        export_model_bundle(
            checkpoint_path=output_dir / "best.pt",
            data_dir=data_dir,
            export_dir=export_dir,
            evaluation_report={**eval_report, "checkpoint_sha256": "0" * 64},
        )

    # 3. Verify SPEC.md Section 3 model bundle contract
    onnx_path = export_dir / "model.onnx"
    assert onnx_path.is_file()
    assert not (export_dir / "model.onnx.data").exists()
    graph = onnx.load(onnx_path).graph
    assert any(t.data_type == onnx.TensorProto.FLOAT16 for t in graph.initializer)
    assert all(t.type.tensor_type.elem_type == onnx.TensorProto.FLOAT for t in [*graph.input, *graph.output])

    model_config = json.loads((export_dir / "model_config.json").read_text(encoding="utf-8"))
    expected_config_keys = {
        "schema_version",
        "model_name",
        "architecture",
        "input_size",
        "resize_mode",
        "interpolation",
        "mean",
        "std",
        "temperature",
        "confidence_threshold",
        "ood_energy_threshold",
        "num_classes",
        "embedding_dim",
        "trained_at",
        "metrics",
    }
    assert set(model_config.keys()) == expected_config_keys
    assert model_config["schema_version"] == 1
    assert model_config["model_name"] == "funkbild-game-v1"
    assert model_config["architecture"] == "resnet18"
    assert model_config["input_size"] == [224, 224]
    assert model_config["resize_mode"] == "direct"
    assert model_config["interpolation"] in ("bicubic", "bilinear")
    assert len(model_config["mean"]) == 3
    assert len(model_config["std"]) == 3
    assert model_config["num_classes"] == 4
    assert model_config["embedding_dim"] == 512
    assert model_config["metrics"]["ood_auroc"] == eval_report["ood_test"]["energy_auroc"]
    measured = tmp_path / "rejection.json"
    benchmark_main(
        [
            "--data-dir", str(data_dir),
            "--unknown-report", str(output_dir / "evaluation_report.json"),
            "--bundle", str(export_dir),
            "--runs", "0",
            "--output", str(measured),
        ]
    )
    unknown = json.loads(measured.read_text())
    assert unknown["accuracy_provider"] == "CPUExecutionProvider"
    assert "latency_provider" not in unknown
    assert unknown["split"] == "ood"
    assert unknown["held_out_games"] == eval_report["ood_test"]["games"]
    rejection = unknown["results"][0]
    assert rejection["count"] == 12 and rejection["games"] == 1
    assert rejection["rejected"] == eval_report["ood_test"]["rejected"]
    assert rejection["accepted"] + rejection["rejected"] == 12
    assert "top1" not in rejection
    assert set(model_config["metrics"].keys()) == {
        "val_top1",
        "test_top1",
        "test_top5",
        "test_macro_f1",
        "ood_auroc",
    }

    labels_payload = json.loads((export_dir / "labels.json").read_text(encoding="utf-8"))
    assert set(labels_payload.keys()) == {"schema_version", "labels"}
    assert labels_payload["schema_version"] == 1
    assert [entry["index"] for entry in labels_payload["labels"]] == [0, 1, 2, 3]
    assert labels_payload["labels"][0]["steamgriddb_id"] == 5363838
    for entry in labels_payload["labels"][1:]:
        assert set(entry.keys()) == {"index", "slug", "name", "steam_appid", "aliases"}

    test_records = load_split_records(data_dir / "splits" / "test.jsonl")
    scored, correct = benchmark_bundle(export_dir, data_dir, test_records, runs=2, per_game=True)
    assert scored["count"] == 32
    assert correct.shape == (32,) and int(correct.sum()) == scored["correct"]
    assert scored["top1"] == eval_report["test_single_frame"]["top1"]
    assert set(scored["latency"]) == {"1", "4"}
    by_game = scored["per_game"]
    assert set(by_game) == {row.slug for row in test_records}
    for metric in ("count", "correct", "accepted", "accepted_correct"):
        assert sum(r[metric] for r in by_game.values()) == scored[metric]
    assert np.mean([r["f1"] for r in by_game.values()]) == pytest.approx(scored["macro_f1"], abs=1e-6)
    unknown_records = load_split_records(data_dir / "splits" / "ood.jsonl", allow_ood=True)
    rejected, _ = benchmark_bundle(export_dir, data_dir, unknown_records, runs=0, unknown=True, per_game=True)
    assert sum(r["rejected"] for r in rejected["per_game"].values()) == rejected["rejected"]
    for totals in rejected["per_game"].values():
        assert totals["count"] == totals["rejected"] + totals["accepted"]
    startup = profile_startup(export_dir, threads=2, runs=1)
    assert startup["init_ms"] > 0 and startup["first_four_frames_ms"] > 0
    if Path("/proc/self/status").is_file():
        assert startup["warm_rss_increase_bytes"] > 0

    # 4. Verify ONNX Runtime parity and SPEC.md multi-frame inference behavior
    pt_model, _, preprocess = load_checkpoint_model(output_dir / "best.pt", torch.device("cpu"))
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == ["pixel_values"]
    assert [o.name for o in session.get_outputs()] == ["logits", "embedding"]

    test_img_paths = [data_dir / record.rel_path for record in test_records[:4]]
    np_batch = np.stack(
        [preprocess_pil_numpy(Image.open(p).convert("RGB"), preprocess) for p in test_img_paths],
        axis=0,
    )
    tv_transform = build_eval_transform(preprocess)
    pt_batch = torch.stack(
        [tv_transform(Image.open(p).convert("RGB")) for p in test_img_paths],
        dim=0,
    )
    assert np.max(np.abs(np_batch - pt_batch.numpy())) < 1e-5

    with torch.no_grad():
        pt_logits, pt_emb = pt_model(pt_batch)
    ort_logits, ort_emb = session.run(["logits", "embedding"], {"pixel_values": np_batch})

    assert ort_logits.shape == (4, 4)
    assert ort_emb.shape == (4, 512)
    assert np.max(np.abs(pt_logits.numpy() - ort_logits)) < 1e-3
    assert np.max(np.abs(pt_emb.numpy() - ort_emb)) < 1e-3
    assert np.allclose(np.linalg.norm(ort_emb, axis=-1), 1.0, atol=1e-4)

    # Multi-frame aggregation formula from SPEC.md Section 3
    mean_logits = ort_logits.mean(axis=0, keepdims=True, dtype=np.float64)
    temp = float(model_config["temperature"])
    energy = float(compute_energy(mean_logits, temperature=temp)[0])
    probs = compute_softmax(mean_logits, temperature=temp)[0]
    assert np.isfinite(energy)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-6)
    anchor = test_records[0]
    clip, _ = benchmark_bundle(export_dir, data_dir, [anchor], runs=0, clips={anchor.id: test_img_paths})
    assert clip["count"] == 1
    assert clip["correct"] == int(probs.argmax() == anchor.class_index)
    assert clip["accepted"] == int(
        probs.max() >= model_config["confidence_threshold"] and energy <= model_config["ood_energy_threshold"]
    )
    assert clip["accepted_correct"] == clip["correct"] * clip["accepted"]


@pytest.mark.parametrize("native_bf16", [False, True])
def test_auto_amp_requires_native_bfloat16(monkeypatch, native_bf16: bool) -> None:
    def supports_bf16(including_emulation: bool = True) -> bool:
        return native_bf16 or including_emulation

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supports_bf16)
    expected = (torch.bfloat16, False) if native_bf16 else (torch.float16, True)
    assert train_module.resolve_amp_dtype("auto", torch.device("cuda")) == expected
    assert train_module.resolve_amp_dtype("auto", torch.device("cpu")) == (None, False)


def test_calibration_restores_training_precision_on_error() -> None:
    from funkbild_train.evaluate import _calibration_precision

    original = torch.get_float32_matmul_precision()
    cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        with pytest.raises(RuntimeError, match="bad frame"), _calibration_precision(torch.device("cuda")):
            assert torch.get_float32_matmul_precision() == "highest"
            assert not torch.backends.cudnn.allow_tf32
            raise RuntimeError("bad frame")
        assert torch.get_float32_matmul_precision() == "high"
        assert torch.backends.cudnn.allow_tf32
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn
        torch.set_float32_matmul_precision(original)


def test_epoch_validation_reads_each_image_once_for_both_models() -> None:
    logits = torch.tensor([[2.0, 2, 1, 0, -1, -2], [4.0, 3, 2, 1, 0, -1], [1.0, 2, 3, 4, 5, 6]])
    labels = torch.tensor([0, 2, 0])
    reads = []

    class Samples(torch.utils.data.TensorDataset):
        def __getitem__(self, index):
            reads.append(index)
            return super().__getitem__(index)

    class Classifier(torch.nn.Module):
        def __init__(self, sign):
            super().__init__()
            self.sign = sign

        def forward(self, inputs):
            assert not self.training and not torch.is_grad_enabled()
            return self.sign * inputs, inputs

    loader = torch.utils.data.DataLoader(Samples(logits, labels), batch_size=2)
    models = {"raw": Classifier(1), "ema": Classifier(-1)}
    scores = train_module.validate_epoch(models, loader, torch.device("cpu"), None)
    assert reads == [0, 1, 2]
    for key, model in models.items():
        values = model.sign * logits
        expected = torch.nn.functional.cross_entropy(values, labels)
        assert scores[key]["loss"] == pytest.approx(expected.item())
        ranked = np.argsort(-values.numpy(), axis=1, kind="stable")
        for k in (1, 3, 5):
            hits = (ranked[:, :k] == labels.numpy()[:, None]).any(axis=1)
            assert scores[key][f"top{k}"] == pytest.approx(hits.mean())


def test_direct_and_letterbox_resize_preserve_hud_corners() -> None:
    # 16:9 image with bright markers in all 4 HUD corners
    img = Image.new("RGB", (320, 180), (20, 20, 20))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 15, 15], fill=(255, 0, 0))  # top-left
    draw.rectangle([304, 0, 319, 15], fill=(0, 255, 0))  # top-right
    draw.rectangle([0, 164, 15, 179], fill=(0, 0, 255))  # bottom-left
    draw.rectangle([304, 164, 319, 179], fill=(255, 255, 0))  # bottom-right

    direct = resize_hud_preserving(img, input_size=(224, 224), resize_mode="direct", interpolation="bicubic")
    assert direct.size == (224, 224)
    # All 4 corner colors stay present at the 4 corners
    assert direct.getpixel((2, 2))[0] > 200
    assert direct.getpixel((221, 2))[1] > 200
    assert direct.getpixel((2, 221))[2] > 200
    assert direct.getpixel((221, 221))[0] > 200 and direct.getpixel((221, 221))[1] > 200

    letterbox = resize_hud_preserving(img, input_size=(224, 224), resize_mode="letterbox", interpolation="bilinear")
    assert letterbox.size == (224, 224)
    # Top and bottom padding strips are black; horizontal HUD corners remain intact at y ~ 49..174
    assert letterbox.getpixel((112, 2)) == (0, 0, 0)
    assert letterbox.getpixel((112, 221)) == (0, 0, 0)
    assert letterbox.getpixel((2, 52))[0] > 200
    assert letterbox.getpixel((221, 52))[1] > 200

    cfg = PreprocessConfig(input_size=(224, 224), resize_mode="letterbox", interpolation="bilinear")
    np_out = preprocess_pil_numpy(img, cfg)
    tv_out = build_eval_transform(cfg)(img).numpy()
    assert np.max(np.abs(np_out - tv_out)) < 1e-5


def test_training_crop_uses_source_aspect_ratio() -> None:
    image = Image.new("RGB", (320, 180))
    for corner in [(0, 0), (319, 0), (0, 179), (319, 179)]:
        image.putpixel(corner, (255, 0, 0))
    crop = RandomHudPreservingCropOrResize(
        image.size, zoom_crop_prob=1.0, crop_scale=(1.0, 1.0), crop_ratio=(1.0, 1.0)
    )
    assert crop(image).tobytes() == image.tobytes()


def test_linear_head_and_mixup_cutmix_forward() -> None:
    model = GameClassifier(num_classes=5, backbone_name="resnet18", pretrained=False, head_type="linear")
    x = torch.randn(4, 3, 224, 224)
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    mix = BatchMixupCutmix(num_classes=5, mixup_alpha=0.4, cutmix_alpha=0.4, prob=1.0, label_smoothing=0.1)
    mx, my = mix(x, y)
    assert mx.shape == x.shape
    assert my.shape == (4, 5)
    assert torch.allclose(my.sum(dim=-1), torch.ones(4), atol=1e-5)

    logits, emb = model(mx)
    assert logits.shape == (4, 5)
    assert emb.shape == (4, model.embedding_dim)
    assert torch.allclose(torch.linalg.norm(emb, dim=-1), torch.ones(4), atol=1e-5)

    loss = compute_classification_loss(logits, my, label_smoothing=0.1)
    assert torch.isfinite(loss)
    loss.backward()


def test_colab_runner_packaging_fallback_and_guaranteed_stop(tmp_path: Path, monkeypatch) -> None:
    # 1. Verify training tarball excludes caches/venvs and includes src + pyproject
    tar_path = tmp_path / "code.tar.gz"
    colab_runner.package_training_code(TRAINING_ROOT, tar_path)
    with tarfile.open(tar_path, "r:gz") as tf:
        names = set(tf.getnames())
    assert "pyproject.toml" in names
    assert "src/funkbild_train/train.py" in names
    assert not any(".venv" in n or "__pycache__" in n for n in names)

    # 2. Verify keyring env default on Linux
    env = colab_runner.build_colab_env({})
    if sys.platform.startswith("linux"):
        assert env["PYTHON_KEYRING_BACKEND"] == "keyrings.alt.file.PlaintextKeyring"
    ca_path = str(tmp_path / "ca-bundle.crt")
    Path(ca_path).touch()
    assert colab_runner.build_colab_env({"SSL_CERT_FILE": ca_path})["WEBSOCKET_CLIENT_CA_BUNDLE"] == ca_path
    env = colab_runner.build_colab_env({"WEBSOCKET_CLIENT_CA_BUNDLE": "custom", "SSL_CERT_FILE": ca_path})
    assert env["WEBSOCKET_CLIENT_CA_BUNDLE"] == "custom"

    # 3. Verify GPU fallback parsing
    assert colab_runner.parse_gpu_fallback_chain("a100", "L4, T4, a100") == ["A100", "L4", "T4"]
    with pytest.raises(ValueError):
        colab_runner.parse_gpu_fallback_chain("UNKNOWN_GPU", "")

    # 4. End-to-end mock colab CLI: test A100 quota 400 -> L4 fallback -> download -> stop
    log_file = tmp_path / "colab_calls.jsonl"
    mock_colab = tmp_path / "mock_colab.py"
    mock_colab.write_text(
        f"""#!{sys.executable}
import json
import os
import sys
from pathlib import Path

log_path = Path({str(log_file)!r})
args = sys.argv[1:]
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"args": args, "keyring": os.environ.get("PYTHON_KEYRING_BACKEND")}}) + "\\n")

cmd = args[0]
if cmd == "new":
    if "--gpu" in args and args[args.index("--gpu") + 1] == "A100":
        sys.stderr.write("HTTP 400: No quota for A100 on this account\\n")
        sys.exit(1)
    sys.exit(0)
if cmd == "exec" and os.environ.get("MOCK_FAIL_EXEC") == "1":
    sys.stderr.write("simulated training crash\\n")
    sys.exit(2)
if cmd == "download":
    local_dest = Path(args[-1])
    local_dest.parent.mkdir(parents=True, exist_ok=True)
    data = "training complete\\nFUNKBILD_TRAIN_EXIT=0\\n" if args[-2].endswith(".log") else "mock-artifact"
    local_dest.write_text(data, encoding="utf-8")
sys.exit(0)
""",
        encoding="utf-8",
    )
    mock_colab.chmod(mock_colab.stat().st_mode | stat.S_IXUSR)

    fake_bundle = tmp_path / "dataset_bundle.tar"
    fake_bundle.write_bytes(b"mock-tar")
    export_dir = tmp_path / "out_export"
    artifacts_dir = tmp_path / "out_artifacts"

    parser = colab_runner.build_arg_parser()
    args = parser.parse_args(
        [
            "--colab-cmd",
            f"{sys.executable} {mock_colab}",
            "--session-name",
            "test-session-1",
            "--gpu",
            "A100",
            "--fallback-gpus",
            "L4,T4",
            "--dataset-bundle",
            str(fake_bundle),
            "--training-dir",
            str(TRAINING_ROOT),
            "--local-export-dir",
            str(export_dir),
            "--local-artifacts-dir",
            str(artifacts_dir),
        ]
    )
    res = colab_runner.run_colab_training(args)
    assert res["gpu"] == "L4"
    for fname in ("model.onnx", "model_config.json", "labels.json"):
        assert (export_dir / fname).is_file()
    for fname in ("evaluation_report.json", "evaluation_summary.md", "metrics.jsonl"):
        assert (artifacts_dir / fname).is_file()

    calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    subcommands = [c["args"][0] for c in calls]
    assert subcommands[0] == "new" and "A100" in calls[0]["args"]
    assert subcommands[1] == "new" and "L4" in calls[1]["args"]
    assert "install" in subcommands
    assert "exec" in subcommands
    assert subcommands[-1] == "stop"

    # 5. Verify `colab stop` STILL fires when `colab exec` fails
    log_file.unlink()
    monkeypatch.setattr(colab_runner.time, "sleep", lambda _: None)
    os.environ["MOCK_FAIL_EXEC"] = "1"
    try:
        with pytest.raises(subprocess.CalledProcessError):
            colab_runner.run_colab_training(args)
    finally:
        os.environ.pop("MOCK_FAIL_EXEC", None)

    fail_calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert fail_calls[-1]["args"][0] == "stop"
    assert "test-session-1" in fail_calls[-1]["args"]


def test_replay_preserves_current_training_labels_paths_and_splits(tmp_path: Path) -> None:
    data = _build_synthetic_dataset(tmp_path / "data")
    train = GameplayDataset(data, "train")
    val = GameplayDataset(data, "val")
    original = list(train.records)
    held_out = list(val.records)
    manifest = tmp_path / "previous.jsonl"
    records = [json.loads(line) for line in (data / "splits/train.jsonl").read_text().splitlines()]
    # Changes in label order and the original file location are harmless.
    row = dict(records[0], class_index=47, rel_path="unused.jpg")
    for bad in (
        [],
        [row, row],
        [dict(row, id=held_out[0].id)],
        [dict(row, group_id="different")],
        [dict(row, slug="wrong-game")],
        [dict(row, split="test")],
        [dict(row, split="ood", class_index=-1)],
    ):
        manifest.write_text("".join(json.dumps(r) + "\n" for r in bad))
        with pytest.raises(ValueError):
            train.replay_training_images(manifest, 1)
        assert train.records == original
    manifest.write_text(json.dumps(records[-1]) + "\n" + json.dumps(row))
    with pytest.raises(ValueError):
        val.replay_training_images(manifest, 1)
    for passes in (0, -1):
        with pytest.raises(ValueError):
            train.replay_training_images(manifest, passes)
    train.replay_training_images(manifest, 3)
    assert train.records == original + [original[0], original[-1]] * 3
    assert val.records == held_out


def test_inference_size_preserves_explicit_training_sizes_and_native_defaults() -> None:
    def sizes(*options):
        args = train_module.build_arg_parser().parse_args(["--data-dir", ".", "--output-dir", ".", *options])
        return train_module._frame_sizes(args)

    assert sizes("--input-size", "256x160") == ((256, 160), (256, 160))
    assert sizes("--preset", "nano") == ((288, 192), (320, 192))
    assert sizes("--preset", "nano", "--input-size", "288x160") == ((288, 160), (288, 160))
    assert sizes("--preset", "nano", "--inference-size", "320x224") == ((288, 192), (320, 224))
    assert sizes("--preset", "full") == ((352, 192), (384, 192))
    assert sizes("--preset", "full", "--input-size", "288x160") == ((288, 160), (288, 160))
    assert sizes("--preset", "full", "--inference-size", "352x224") == ((352, 192), (352, 224))
    assert sizes("--preset", "full", "--backbone", "resnet18") == (None, None)
    assert sizes("--backbone", "resnet18") == (None, None)
    assert sizes("--backbone", "convnext_nano.in12k", "--input-size", "288x192", "--inference-size", "320x192") == (
        (288, 192), (320, 192)
    )
    with pytest.raises(ValueError, match="positive"):
        sizes("--inference-size", "320x0")


@pytest.mark.parametrize(
    "flags,backbone,training_size,inference_size,name,limit_mib",
    [
        ([], "convnext_tiny.in12k_ft_in1k", (320, 192), (352, 192), "funkbild-game-v1", 32),
        (["--preset", "nano"], "convnext_nano.in12k", (288, 192), (320, 192), "funkbild-game-v1-nano", 18),
        (["--preset", "full"], "convnext_small.fb_in22k_ft_in1k", (352, 192), (384, 192), "funkbild-game-v1-full", 54),
    ],
    ids=["tiny", "nano", "full"],
)
def test_v1_defaults_train_and_export_compact_widescreen_model(
    tmp_path: Path, flags, backbone, training_size, inference_size, name, limit_mib
) -> None:
    """Run each release backbone and storage path offline, including dynamic batches."""
    data_dir = _build_synthetic_dataset(tmp_path / "dataset")
    artifacts = tmp_path / "artifacts"
    bundle = tmp_path / "bundle"
    train_module.main([
        *flags,
        "--data-dir", str(data_dir),
        "--output-dir", str(artifacts),
        "--pretrained", "false",
        "--device", "cpu",
        "--epochs", "1",
        "--batch-size", "8",
        "--num-workers", "0",
    ])
    best = artifacts / "best.pt"
    ckpt = torch.load(best, map_location="cpu", weights_only=True)
    assert ckpt["backbone"] == backbone
    assert tuple(ckpt["input_size"]) == inference_size
    assert train_module._frame_sizes(train_module.build_arg_parser().parse_args(
        [*flags, "--data-dir", ".", "--output-dir", "."]
    )) == (training_size, inference_size)
    assert ckpt["weight_storage"] == "int8" and ckpt["weight_scales"]
    assert {torch.int8, torch.float16, torch.float32} <= {v.dtype for v in ckpt["model_state_dict"].values()}
    result = export_model_bundle(
        checkpoint_path=best, data_dir=data_dir, export_dir=bundle, verify=True, benchmark_runs=2,
    )
    assert result.exporter_used == "dynamo"
    assert result.is_single_file
    assert result.model_size_bytes < limit_mib * 1024**2
    assert [b.batch_size for b in result.parity_batches] == [1, 4, 8]
    assert all(b.same_frame_max_abs_diff < 1e-3 for b in result.parity_batches)
    config = json.loads((bundle / "model_config.json").read_text())
    assert config["model_name"] == name
    assert config["input_size"] == list(reversed(inference_size))


def test_export_detects_cross_frame_interference(tmp_path: Path, monkeypatch) -> None:
    """Two implementations can agree exactly while mixing frames before pooling."""
    from types import SimpleNamespace

    from funkbild_train.export_onnx import _verify_onnx_contract_and_parity

    class MixedFrames(torch.nn.Module):
        num_classes = 2
        embedding_dim = 1

        def forward(self, x):
            return x.mean().expand(len(x), 2), x.new_ones(len(x), 1)

    model = MixedFrames()
    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="pixel_values")],
        get_outputs=lambda: [SimpleNamespace(name=k) for k in ("logits", "embedding")],
        run=lambda _, feed: [t.numpy() for t in model(torch.from_numpy(feed["pixel_values"]))],
    )
    monkeypatch.setattr(ort, "InferenceSession", lambda *args, **kwargs: session)
    with pytest.raises(RuntimeError, match="depends on other frames"):
        _verify_onnx_contract_and_parity(model, tmp_path / "model.onnx", input_size=(5, 3))


def test_supported_backbones_forward_and_convnext_onnx_export(tmp_path: Path) -> None:
    """Keep the original prototype checkpoint and the other supported backbones usable."""
    from funkbild_train.model import resolve_backbone_data_config

    # 1. Verify the prototype ConvNeXt-Small forward + single-file ONNX export parity
    convnext = GameClassifier(
        num_classes=4,
        backbone_name="convnext_small.fb_in22k_ft_in1k",
        pretrained=False,
        head_type="cosine",
    )
    convnext.eval()
    cfg = resolve_backbone_data_config(convnext.backbone)
    assert cfg.input_size == (224, 224)
    assert convnext.embedding_dim == 768

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits, emb = convnext(x)
    assert logits.shape == (2, 4)
    assert emb.shape == (2, 768)
    assert torch.allclose(torch.linalg.norm(emb, dim=-1), torch.ones(2), atol=1e-5)

    # Save minimal checkpoint + catalog and run full ONNX export & ORT parity check on ConvNeXt-Small
    data_dir = tmp_path / "convnext_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    catalog = {
        "version": 1,
        "created_at": "2026-12-10T17:00:00Z",
        "classes": [
            {"index": i, "slug": f"game-{i}", "name": f"Game {i}", "steam_appid": None, "aliases": []}
            for i in range(4)
        ],
        "ood_games": [],
    }
    (data_dir / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
    ckpt_path = tmp_path / "convnext.pt"
    torch.save(
        {
            "model_state_dict": convnext.state_dict(),
            "backbone": convnext.backbone_name,
            "head_type": "cosine",
            "cosine_scale": 16.0,
            "head_dropout": 0.1,
            "drop_path_rate": 0.2,
            "num_classes": 4,
            "embedding_dim": convnext.embedding_dim,
            "input_size": [224, 224],
            "resize_mode": "direct",
            "interpolation": cfg.interpolation,
            "mean": list(cfg.mean),
            "std": list(cfg.std),
            "model_name": "funkbild-game-v1",
            "best_val_top1": 0.9,
        },
        ckpt_path,
    )
    export_res = export_model_bundle(
        checkpoint_path=ckpt_path,
        data_dir=data_dir,
        export_dir=tmp_path / "convnext_export",
        verify=True,
        benchmark_runs=2,
    )
    assert export_res.is_single_file is True
    assert not (tmp_path / "convnext_export" / "model.onnx.data").exists()

    # 2. Verify ViT/EVA02/DINOv2/SigLIP backbones cleanly accept 224x224 forward passes
    for backbone_name in (
        "convnext_tiny.fb_in22k_ft_in1k",
        "eva02_tiny_patch14_224.mim_in22k_ft_in1k",
        "vit_small_patch14_dinov2.lvd142m",
        "vit_base_patch16_siglip_224",
    ):
        m = GameClassifier(
            num_classes=4,
            backbone_name=backbone_name,
            pretrained=False,
            head_type="cosine",
            img_size=(224, 224),
        )
        m.eval()
        with torch.no_grad():
            out_logits, out_emb = m(torch.randn(1, 3, 224, 224))
        assert out_logits.shape == (1, 4)
        assert out_emb.shape == (1, m.embedding_dim)
        assert torch.allclose(torch.linalg.norm(out_emb, dim=-1), torch.ones(1), atol=1e-5)


def test_colab_notebook_is_valid_nbformat4() -> None:
    nb_path = TRAINING_ROOT / "train_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] >= 0
    assert len(nb["cells"]) >= 6

    for cell in nb["cells"]:
        assert cell["cell_type"] in ("markdown", "code")
        assert isinstance(cell["source"], list)
        if cell["cell_type"] == "code":
            code = "".join(line for line in cell["source"] if not line.lstrip().startswith("!"))
            ast.parse(code)
