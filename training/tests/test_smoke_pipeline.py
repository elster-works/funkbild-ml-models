"""End-to-end CPU smoke tests for training, calibration, ONNX export, and Colab runner."""

from __future__ import annotations

import ast
import json
import os
import stat
import sys
import tarfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from PIL import Image, ImageDraw

from alloy_train import colab_runner, train as train_module
from alloy_train.evaluate import compute_energy, compute_softmax, load_checkpoint_model
from alloy_train.model import GameClassifier
from alloy_train.transforms import (
    BatchMixupCutmix,
    PreprocessConfig,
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
    """Build a SPEC.md-compliant 4-class + 1-OOD synthetic dataset."""
    rng = np.random.default_rng(7)
    classes = [
        {
            "index": 0,
            "slug": "counter-strike-2",
            "name": "Counter-Strike 2",
            "steam_appid": 730,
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

    ood_dir = root / "ood_images" / "hades"
    ood_dir.mkdir(parents=True, exist_ok=True)
    for i in range(12):
        sample_id = f"hades-{i:04d}"
        rel_path = f"ood_images/hades/{sample_id}.jpg"
        img = _make_ood_screenshot(rng)
        img.save(root / rel_path, format="JPEG", quality=90)
        split_rows["ood"].append(
            {
                "id": sample_id,
                "rel_path": rel_path,
                "slug": "hades",
                "name": "Hades",
                "class_index": -1,
                "steam_appid": 1145360,
                "source": "synthetic_ood",
                "group_id": f"ood_grp_{i}",
                "width": 320,
                "height": 180,
                "phash": f"{(1000 + i):016x}",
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
                "aliases": c["aliases"],
                "source_counts": {"synthetic": sum(split_counts.values())},
            }
            for c in classes
        ],
        "ood_games": [
            {
                "slug": "hades",
                "name": "Hades",
                "steam_appid": 1145360,
                "count": 12,
            }
        ],
    }
    (root / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")

    splits_dir = root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in split_rows.items():
        content = "\n".join(json.dumps(r) for r in rows) + "\n"
        (splits_dir / f"{split_name}.jsonl").write_text(content, encoding="utf-8")

    return root


def test_end_to_end_train_eval_export_smoke(tmp_path: Path) -> None:
    data_dir = _build_synthetic_dataset(tmp_path / "dataset")
    output_dir = tmp_path / "artifacts"
    export_dir = tmp_path / "model-cache" / "game-classification" / "alloy-game-v1"

    train_module.main(
        [
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            "--export-dir",
            str(export_dir),
            "--model-name",
            "alloy-game-v1",
            "--backbone",
            "resnet18",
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
    assert "# Evaluation summary: alloy-game-v1" in eval_summary
    assert eval_report["num_classes"] == 4
    assert eval_report["calibration"]["temperature"] > 0.0
    assert eval_report["ood"]["ood_count"] == 12
    assert 0.0 <= eval_report["ood"]["energy_auroc"] <= 1.0
    assert 0.0 <= eval_report["ood"]["energy_fpr_at_95_id_tpr"] <= 1.0
    assert eval_report["test_single_frame"]["count"] == 32
    assert eval_report["test_multiframe"]["clip_frames"] == 4
    assert eval_report["test_multiframe"]["total_clips"] == 40
    assert len(eval_report["per_class"]) == 4
    assert eval_report["export_verification"]["is_single_file"] is True

    # 3. Verify SPEC.md Section 3 model bundle contract
    onnx_path = export_dir / "model.onnx"
    assert onnx_path.is_file()
    assert not (export_dir / "model.onnx.data").exists()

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
    assert model_config["model_name"] == "alloy-game-v1"
    assert model_config["architecture"] == "resnet18"
    assert model_config["input_size"] == [224, 224]
    assert model_config["resize_mode"] == "direct"
    assert model_config["interpolation"] in ("bicubic", "bilinear")
    assert len(model_config["mean"]) == 3
    assert len(model_config["std"]) == 3
    assert model_config["num_classes"] == 4
    assert model_config["embedding_dim"] == 512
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
    for entry in labels_payload["labels"]:
        assert set(entry.keys()) == {"index", "slug", "name", "steam_appid", "aliases"}

    # 4. Verify ONNX Runtime parity and SPEC.md multi-frame inference behavior
    pt_model, _, preprocess = load_checkpoint_model(output_dir / "best.pt", torch.device("cpu"))
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == ["pixel_values"]
    assert [o.name for o in session.get_outputs()] == ["logits", "embedding"]

    test_img_paths = sorted((data_dir / "images" / "counter-strike-2").glob("*.jpg"))[:4]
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
    mean_logits = ort_logits.mean(axis=0, keepdims=True)
    temp = float(model_config["temperature"])
    energy = float(compute_energy(mean_logits, temperature=temp)[0])
    probs = compute_softmax(mean_logits, temperature=temp)[0]
    assert np.isfinite(energy)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-6)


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


def test_colab_runner_packaging_fallback_and_guaranteed_stop(tmp_path: Path) -> None:
    # 1. Verify training tarball excludes caches/venvs and includes src + pyproject
    tar_path = tmp_path / "code.tar.gz"
    colab_runner.package_training_code(TRAINING_ROOT, tar_path)
    with tarfile.open(tar_path, "r:gz") as tf:
        names = set(tf.getnames())
    assert "pyproject.toml" in names
    assert "src/alloy_train/train.py" in names
    assert not any(".venv" in n or "__pycache__" in n for n in names)

    # 2. Verify keyring env default on Linux
    env = colab_runner.build_colab_env({})
    if sys.platform.startswith("linux"):
        assert env["PYTHON_KEYRING_BACKEND"] == "keyrings.alt.file.PlaintextKeyring"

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
    local_dest.write_text("mock-artifact", encoding="utf-8")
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
    os.environ["MOCK_FAIL_EXEC"] = "1"
    try:
        with pytest.raises(Exception):
            colab_runner.run_colab_training(args)
    finally:
        os.environ.pop("MOCK_FAIL_EXEC", None)

    fail_calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert fail_calls[-1]["args"][0] == "stop"
    assert "test-session-1" in fail_calls[-1]["args"]


def test_supported_backbones_forward_and_convnext_onnx_export(tmp_path: Path) -> None:
    """Verify default ConvNeXt and ViT/DINOv2 backbones instantiate and ConvNeXt exports cleanly."""
    from alloy_train.export_onnx import export_model_bundle
    from alloy_train.model import DEFAULT_BACKBONE, resolve_backbone_data_config

    # 1. Verify default ConvNeXt-Small forward + single-file ONNX export parity
    convnext = GameClassifier(
        num_classes=4,
        backbone_name=DEFAULT_BACKBONE,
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
            "backbone": DEFAULT_BACKBONE,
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
            "model_name": "alloy-game-v1",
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
