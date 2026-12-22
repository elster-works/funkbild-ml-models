"""ONNX export, SPEC.md bundle writer, and ONNX Runtime parity + latency verifier."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnx
import torch
from onnxscript import FLOAT, opset18, optimizer

from funkbild_train.evaluate import load_checkpoint_model
from funkbild_train.model import GameClassifier
from funkbild_train.ort_profile import cpu_session
from funkbild_train.schema import (
    DEFAULT_MODEL_NAME,
    SCHEMA_VERSION,
    ModelBundleConfig,
    ModelMetricsSummary,
    file_sha256,
    load_catalog,
    utc_now_iso,
    write_json,
)

SINGLE_FILE_MAX_BYTES = int(1.8 * 1024**3)
ExporterMode = Literal["auto", "dynamo", "legacy"]


@dataclass(frozen=True)
class ParityCheckBatchResult:
    batch_size: int
    logits_max_abs_diff: float
    embedding_max_abs_diff: float
    embedding_max_norm_err: float
    same_frame_max_abs_diff: float


@dataclass(frozen=True)
class ExportVerificationResult:
    exporter_used: str
    opset_version: int
    model_size_bytes: int
    is_single_file: bool
    parity_batches: list[ParityCheckBatchResult]
    latency_batch_1_ms: float
    latency_batch_4_ms: float
    latency_batch_4_per_frame_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "exporter_used": self.exporter_used,
            "opset_version": self.opset_version,
            "model_size_bytes": self.model_size_bytes,
            "is_single_file": self.is_single_file,
            "parity_batches": [asdict(b) for b in self.parity_batches],
            "latency_batch_1_ms": round(self.latency_batch_1_ms, 3),
            "latency_batch_4_ms": round(self.latency_batch_4_ms, 3),
            "latency_batch_4_per_frame_ms": round(self.latency_batch_4_per_frame_ms, 3),
        }


def _cleanup_external_data_sidecars(onnx_path: Path) -> None:
    """Remove any leftover external-data sidecar file once embedded into model.onnx."""
    candidates = [
        Path(f"{onnx_path}.data"),
        onnx_path.with_suffix(".onnx.data"),
        onnx_path.with_suffix(".data"),
    ]
    for sidecar in candidates:
        if sidecar.exists() and sidecar != onnx_path:
            sidecar.unlink()


def _estimate_model_bytes(onnx_path: Path) -> int:
    total = onnx_path.stat().st_size if onnx_path.exists() else 0
    for suffix in (f"{onnx_path}.data", str(onnx_path.with_suffix(".onnx.data"))):
        p = Path(suffix)
        if p.exists() and p != onnx_path:
            total += p.stat().st_size
    return total


def _exact_gelu(self: FLOAT, approximate: str = "none") -> FLOAT:
    """Keep x * (1 + erf(x / sqrt(2))) together so ORT can fuse the preceding bias."""
    if approximate != "none":
        raise ValueError("This translation requires an exact GELU")
    op = opset18
    return op.Mul(op.Mul(self, op.Add(op.Erf(op.Div(self, 2.0**0.5)), 1.0)), 0.5)


def _export_with_dynamo(
    model: GameClassifier,
    dummy_input: torch.Tensor,
    onnx_path: Path,
    opset_version: int,
    *,
    compact: bool,
) -> None:
    batch_dim = torch.export.Dim("batch", min=1)
    translations = {}
    if model.backbone_name.startswith("convnext_"):
        translations[torch.ops.aten.gelu.default] = _exact_gelu
    torch.onnx.export(
        model,
        (dummy_input,),
        str(onnx_path),
        input_names=["pixel_values"],
        output_names=["logits", "embedding"],
        dynamic_shapes={"pixel_values": {0: batch_dim}},
        opset_version=max(opset_version, 18),
        dynamo=True,
        verbose=False,
        custom_translation_table=translations,
        # Packing needs the original named projections, before transposition or BN folding.
        optimize=not compact,
        external_data=False,
    )


def _export_with_legacy(
    model: GameClassifier,
    dummy_input: torch.Tensor,
    onnx_path: Path,
    opset_version: int,
    *,
    fold_constants: bool = True,
) -> None:
    torch.onnx.export(
        model,
        (dummy_input,),
        str(onnx_path),
        input_names=["pixel_values"],
        output_names=["logits", "embedding"],
        dynamic_axes={
            "pixel_values": {0: "batch"},
            "logits": {0: "batch"},
            "embedding": {0: "batch"},
        },
        opset_version=min(max(opset_version, 17), 18),
        do_constant_folding=fold_constants,
        dynamo=False,
    )


def _pack_weights(onnx_path: Path, checkpoint: dict[str, Any], *, dynamo: bool) -> int:
    """Reproduce the checkpoint's compact representation without any new rounding.

    Store linear projections in the layout consumed by MatMul. This avoids
    expanding a float32 matrix just to transpose it when opening the model.
    Leave convolutions in their native layout for runtime constant folding.
    """
    graph_model = onnx.load(onnx_path)
    graph = graph_model.graph
    decoders = []
    scales = checkpoint.get("weight_scales", {})
    constants = []
    uses = Counter(name for node in graph.node for name in node.input)
    uses.update(output.name for output in graph.output)
    transposes = {
        node.input[0]: node.output[0]
        for node in graph.node
        if node.op_type == "Transpose"
        and uses[node.input[0]] == 1
        and all(list(attr.ints) == [1, 0] for attr in node.attribute if attr.name == "perm")
    }
    folded = set()
    for tensor in graph.initializer:
        if tensor.data_type != onnx.TensorProto.FLOAT or len(tensor.dims) < 2:
            continue
        values = onnx.numpy_helper.to_array(tensor)
        if values.size < 512:
            continue
        name = tensor.name
        if name in scales:
            codes = checkpoint["model_state_dict"][name].numpy()
            scale = scales[name].numpy()
            if not np.array_equal(codes.astype(np.float32) * scale, values):
                raise RuntimeError(f"Exported projection differs from calibrated weights: {name}")
            if codes.ndim == 2 and name in transposes:
                # Input channels are rows after transposition. Use the same
                # per-channel scales as the calibrated checkpoint.
                tensor.CopyFrom(onnx.numpy_helper.from_array(codes.T, name=f"{name}.int8"))
                constants.append(onnx.numpy_helper.from_array(scale.reshape(-1), name=f"{name}.scale"))
                decoders.append(
                    onnx.helper.make_node(
                        "DequantizeLinear", [tensor.name, f"{name}.scale"], [transposes[name]], axis=0
                    )
                )
                folded.add(transposes[name])
                continue
            tensor.CopyFrom(onnx.numpy_helper.from_array(codes, name=f"{name}.int8"))
            constants.append(onnx.numpy_helper.from_array(scale, name=f"{name}.scale"))
            decoders.append(onnx.helper.make_node("Cast", [tensor.name], [f"{name}.cast"], to=onnx.TensorProto.FLOAT))
            decoders.append(onnx.helper.make_node("Mul", [f"{name}.cast", f"{name}.scale"], [name]))
            continue
        with np.errstate(over="ignore"):
            half = values.astype(np.float16)
        if not np.array_equal(half.astype(np.float32), values):
            continue
        tensor.CopyFrom(onnx.numpy_helper.from_array(half, name=f"{name}.fp16"))
        decoders.append(onnx.helper.make_node("Cast", [tensor.name], [name], to=onnx.TensorProto.FLOAT))
    if not decoders:
        raise RuntimeError("Compact checkpoint produced no packable weights")
    # Producers must precede their consumers in the serialized graph.
    nodes = [node for node in graph.node if not (node.op_type == "Transpose" and node.output[0] in folded)]
    del graph.node[:]
    graph.initializer.extend(constants)
    graph.node.extend([*decoders, *nodes])
    if dynamo:
        # Drop source paths and stack traces. Fold small shape expressions only,
        # leaving the packed parameters for the inference runtime to decode.
        for item in [
            graph_model, graph, *graph.node, *graph.initializer, *graph.value_info, *graph.input, *graph.output,
        ]:
            item.ClearField("metadata_props")
        graph_model = optimizer.optimize(graph_model, input_size_limit=128, output_size_limit=1024)
    if scales and not any(t.data_type == onnx.TensorProto.INT8 for t in graph_model.graph.initializer):
        raise RuntimeError("Export folded all packed projections back to float32")
    onnx.checker.check_model(graph_model)
    onnx.save_model(graph_model, onnx_path)
    return onnx_path.stat().st_size


def _consolidate_single_file_onnx(onnx_path: Path) -> tuple[bool, int]:
    """Ensure model.onnx is self-contained with no dangling external tensor data when < 1.8 GB."""
    estimated_bytes = _estimate_model_bytes(onnx_path)
    sidecar_exists = Path(f"{onnx_path}.data").exists() or onnx_path.with_suffix(".onnx.data").exists()

    if sidecar_exists and estimated_bytes < SINGLE_FILE_MAX_BYTES:
        proto = onnx.load(str(onnx_path), load_external_data=True)
        tmp_path = onnx_path.with_suffix(".tmp.onnx")
        onnx.save_model(proto, str(tmp_path), save_as_external_data=False)
        tmp_path.replace(onnx_path)
        _cleanup_external_data_sidecars(onnx_path)
    elif not sidecar_exists and estimated_bytes < SINGLE_FILE_MAX_BYTES:
        # Validate protobuf integrity directly.
        onnx.checker.check_model(str(onnx_path))

    if onnx_path.stat().st_size < SINGLE_FILE_MAX_BYTES:
        onnx.checker.check_model(str(onnx_path))

    still_has_sidecar = Path(f"{onnx_path}.data").exists() or onnx_path.with_suffix(".onnx.data").exists()
    return (not still_has_sidecar), onnx_path.stat().st_size


def _verify_onnx_contract_and_parity(
    model: GameClassifier,
    onnx_path: Path,
    *,
    input_size: tuple[int, int],
    tolerance: float = 1e-3,
    benchmark_runs: int = 8,
) -> tuple[list[ParityCheckBatchResult], float, float]:
    """Verify ONNX graph I/O names, dynamic batch parity vs PyTorch, and measure CPU latency."""
    session = cpu_session(onnx_path)

    input_meta = session.get_inputs()
    output_meta = session.get_outputs()
    input_names = [m.name for m in input_meta]
    output_names = [m.name for m in output_meta]
    if input_names != ["pixel_values"]:
        raise RuntimeError(f"Expected ONNX input ['pixel_values'], got {input_names}")
    if output_names != ["logits", "embedding"]:
        raise RuntimeError(f"Expected ONNX outputs ['logits', 'embedding'], got {output_names}")

    width, height = int(input_size[0]), int(input_size[1])
    rng = np.random.default_rng(12345)
    model.eval()

    # Funkbild pools per-frame logits. Changing the other frames in a clip must
    # not change the prediction or embedding of the first frame.
    frames = rng.standard_normal((8, 3, height, width), dtype=np.float32)
    parity_results: list[ParityCheckBatchResult] = []
    first_frame = None
    for batch_size in (1, 4, 8):
        sample_np = frames[:batch_size]
        with torch.no_grad():
            pt_logits_t, pt_emb_t = model(torch.from_numpy(sample_np))
        pt_logits = pt_logits_t.cpu().numpy()
        pt_emb = pt_emb_t.cpu().numpy()

        ort_logits, ort_emb = session.run(["logits", "embedding"], {"pixel_values": sample_np})

        if ort_logits.shape != (batch_size, model.num_classes):
            raise RuntimeError(
                f"Unexpected ONNX logits shape {ort_logits.shape} for batch={batch_size} "
                f"(expected {(batch_size, model.num_classes)})"
            )
        if ort_emb.shape != (batch_size, model.embedding_dim):
            raise RuntimeError(
                f"Unexpected ONNX embedding shape {ort_emb.shape} for batch={batch_size} "
                f"(expected {(batch_size, model.embedding_dim)})"
            )

        logits_diff = float(np.max(np.abs(pt_logits - ort_logits)))
        emb_diff = float(np.max(np.abs(pt_emb - ort_emb)))
        emb_norms = np.linalg.norm(ort_emb, axis=-1)
        norm_err = float(np.max(np.abs(emb_norms - 1.0)))

        if not np.isfinite([logits_diff, emb_diff, norm_err]).all():
            raise RuntimeError(f"Non-finite ONNX or PyTorch output for batch={batch_size}")
        if logits_diff >= tolerance or emb_diff >= tolerance:
            raise RuntimeError(
                f"ONNX parity check failed for batch={batch_size}: "
                f"logits_max_abs_diff={logits_diff:.6f}, embedding_max_abs_diff={emb_diff:.6f} "
                f"(tolerance={tolerance})"
            )
        if norm_err >= 1e-3:
            raise RuntimeError(
                f"ONNX embedding L2 norm check failed for batch={batch_size}: max_norm_err={norm_err:.6f}"
            )

        frame = np.concatenate((ort_logits[0], ort_emb[0]))
        if first_frame is None:
            first_frame = frame
        frame_diff = float(np.max(np.abs(frame - first_frame)))
        if frame_diff >= tolerance:
            raise RuntimeError(f"ONNX prediction depends on other frames in batch={batch_size}: {frame_diff:.6f}")

        parity_results.append(
            ParityCheckBatchResult(
                batch_size=batch_size,
                logits_max_abs_diff=logits_diff,
                embedding_max_abs_diff=emb_diff,
                embedding_max_norm_err=norm_err,
                same_frame_max_abs_diff=frame_diff,
            )
        )

    def _benchmark_batch(batch_size: int) -> float:
        x = rng.standard_normal((batch_size, 3, height, width), dtype=np.float32)
        # Warmup
        for _ in range(2):
            session.run(["logits"], {"pixel_values": x})
        t0 = time.perf_counter()
        for _ in range(max(1, benchmark_runs)):
            session.run(["logits"], {"pixel_values": x})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return elapsed_ms / max(1, benchmark_runs)

    latency_b1 = _benchmark_batch(1)
    latency_b4 = _benchmark_batch(4)
    return parity_results, latency_b1, latency_b4


def export_model_bundle(
    *,
    checkpoint_path: str | Path,
    data_dir: str | Path,
    export_dir: str | Path,
    evaluation_report: dict[str, Any] | str | Path | None = None,
    model_name: str | None = None,
    opset: int = 18,
    exporter: ExporterMode = "auto",
    verify: bool = True,
    tolerance: float = 1e-3,
    benchmark_runs: int = 8,
) -> ExportVerificationResult:
    """Export model.onnx, model_config.json, and labels.json conforming to SPEC.md Section 3."""
    out_dir = Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog = load_catalog(Path(data_dir) / "catalog.json")
    model, ckpt, preprocess = load_checkpoint_model(checkpoint_path, torch.device("cpu"))
    catalog.validate_checkpoint(ckpt)
    model.eval()

    report_dict: dict[str, Any] | None = None
    if isinstance(evaluation_report, (str, Path)):
        report_dict = json.loads(Path(evaluation_report).read_text(encoding="utf-8"))
    elif isinstance(evaluation_report, dict):
        report_dict = evaluation_report
    if report_dict is not None:
        # A stale calibration can look plausible even for a different run of the same model.
        if "checkpoint_sha256" in report_dict and report_dict["checkpoint_sha256"] != file_sha256(checkpoint_path):
            raise ValueError("Evaluation report was produced with a different checkpoint")
        if "per_class" in report_dict:
            ordered = sorted(report_dict["per_class"], key=lambda item: item["index"])
            if [entry["slug"] for entry in ordered] != catalog.class_slugs:
                raise ValueError("Evaluation report labels do not match catalog.json")

    width, height = preprocess.input_size
    # Batch size 2 avoids specialization of batch dim=1 during torch.export tracing.
    dummy_input = torch.randn(2, 3, height, width, dtype=torch.float32)
    onnx_path = out_dir / "model.onnx"
    _cleanup_external_data_sidecars(onnx_path)

    compact = ckpt.get("weight_storage") in {"fp16", "int8"}

    def write_model(dynamo: bool) -> tuple[str, int, bool, int]:
        if dynamo:
            _export_with_dynamo(model, dummy_input, onnx_path, opset, compact=compact)
            version = max(opset, 18)
        else:
            _export_with_legacy(model, dummy_input, onnx_path, opset, fold_constants=not compact)
            version = min(max(opset, 17), 18)
        single_file, size = _consolidate_single_file_onnx(onnx_path)
        if compact and single_file:
            size = _pack_weights(onnx_path, ckpt, dynamo=dynamo)
        return "dynamo" if dynamo else "legacy", version, single_file, size

    use_dynamo = exporter == "dynamo" or (exporter == "auto" and opset >= 18)
    try:
        exporter_used, actual_opset, is_single_file, model_size_bytes = write_model(use_dynamo)
    except Exception as exc:
        if exporter != "auto" or not use_dynamo:
            raise
        print(f"[export] Dynamo export failed ({exc}). Trying the legacy exporter.", flush=True)
        _cleanup_external_data_sidecars(onnx_path)
        exporter_used, actual_opset, is_single_file, model_size_bytes = write_model(False)

    if verify:
        parity_batches, latency_b1, latency_b4 = _verify_onnx_contract_and_parity(
            model,
            onnx_path,
            input_size=preprocess.input_size,
            tolerance=tolerance,
            benchmark_runs=benchmark_runs,
        )
    else:
        parity_batches = []
        latency_b1 = 0.0
        latency_b4 = 0.0

    # Assemble calibrated parameters + metrics from evaluation_report (or sensible defaults).
    if report_dict is not None:
        temperature = float(report_dict["calibration"]["temperature"])
        confidence_threshold = float(report_dict["ood"]["confidence_threshold"])
        ood_energy_threshold = float(report_dict["ood"]["ood_energy_threshold"])
        metrics = ModelMetricsSummary(
            val_top1=float(report_dict["val"]["top1"]),
            test_top1=float(report_dict["test_single_frame"]["top1"]),
            test_top5=float(report_dict["test_single_frame"]["top5"]),
            test_macro_f1=float(report_dict["test_single_frame"]["macro_f1"]),
            ood_auroc=report_dict.get("ood_test", {}).get("energy_auroc"),
        )
    else:
        temperature = 1.0
        confidence_threshold = 0.35
        ood_energy_threshold = -5.0
        metrics = ModelMetricsSummary(
            val_top1=float(ckpt.get("best_val_top1", 0.0)),
            test_top1=0.0,
            test_top5=0.0,
            test_macro_f1=0.0,
            ood_auroc=None,
        )

    bundle_config = ModelBundleConfig(
        schema_version=SCHEMA_VERSION,
        model_name=str(model_name or ckpt.get("model_name") or DEFAULT_MODEL_NAME),
        architecture=str(ckpt["backbone"]),
        input_size=preprocess.input_size,
        resize_mode=preprocess.resize_mode,
        interpolation=preprocess.interpolation,
        mean=preprocess.mean,
        std=preprocess.std,
        temperature=temperature,
        confidence_threshold=confidence_threshold,
        ood_energy_threshold=ood_energy_threshold,
        num_classes=catalog.num_classes,
        embedding_dim=model.embedding_dim,
        trained_at=str(ckpt.get("trained_at") or utc_now_iso()),
        metrics=metrics,
    )

    write_json(out_dir / "model_config.json", bundle_config.to_dict())
    write_json(out_dir / "labels.json", catalog.to_labels_payload())

    result = ExportVerificationResult(
        exporter_used=exporter_used,
        opset_version=actual_opset,
        model_size_bytes=model_size_bytes,
        is_single_file=is_single_file,
        parity_batches=parity_batches,
        latency_batch_1_ms=latency_b1,
        latency_batch_4_ms=latency_b4,
        latency_batch_4_per_frame_ms=latency_b4 / 4.0 if latency_b4 > 0 else 0.0,
    )

    parity_str = ", ".join(
        f"b{b.batch_size}(logits={b.logits_max_abs_diff:.2e}, emb={b.embedding_max_abs_diff:.2e})"
        for b in parity_batches
    )
    print(
        f"[export] wrote {onnx_path} ({model_size_bytes / (1024 * 1024):.2f} MiB, "
        f"single_file={is_single_file}, exporter={exporter_used}, opset={actual_opset})",
        flush=True,
    )
    if verify:
        print(
            f"[export] ORT parity OK: {parity_str} | CPU latency: "
            f"1-frame={latency_b1:.1f} ms, 4-frame={latency_b4:.1f} ms ({latency_b4 / 4.0:.1f} ms/frame)",
            flush=True,
        )
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export trained Funkbild game classifier to ONNX bundle.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint (e.g. best.pt).")
    parser.add_argument("--data-dir", required=True, help="Dataset directory containing catalog.json.")
    parser.add_argument("--export-dir", required=True, help="Destination bundle directory.")
    parser.add_argument("--evaluation-report", default=None, help="Optional path to evaluation_report.json.")
    parser.add_argument("--model-name", default=None, help="Override model_name written to model_config.json.")
    parser.add_argument("--opset", type=int, default=18, choices=(17, 18))
    parser.add_argument("--exporter", default="auto", choices=("auto", "dynamo", "legacy"))
    parser.add_argument("--no-verify", action="store_true", help="Skip ONNX Runtime parity and latency verification.")
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--benchmark-runs", type=int, default=8)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    export_model_bundle(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        export_dir=args.export_dir,
        evaluation_report=args.evaluation_report,
        model_name=args.model_name,
        opset=args.opset,
        exporter=args.exporter,
        verify=not args.no_verify,
        tolerance=args.tolerance,
        benchmark_runs=args.benchmark_runs,
    )


if __name__ == "__main__":
    main()
