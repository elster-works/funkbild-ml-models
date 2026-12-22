"""Profile CPU bundle startup in a fresh process without importing PyTorch."""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def cpu_session(model_path: Path, threads: int = 2) -> ort.InferenceSession:
    """Use Funkbild's CPU execution settings for parity, timing and memory checks."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])


def _resident_bytes() -> int | None:
    # Linux reports VmRSS in KiB. Keep timing available on other platforms.
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _measure(bundle: Path, threads: int) -> dict[str, float | int]:
    config = json.loads((bundle / "model_config.json").read_text())
    height, width = config["input_size"]
    pixels = np.random.default_rng(42).standard_normal((4, 3, height, width), dtype=np.float32)
    before = _resident_bytes()
    start = time.perf_counter_ns()
    session = cpu_session(bundle / "model.onnx", threads)
    ready = time.perf_counter_ns()
    session.run(["logits"], {"pixel_values": pixels})
    first = time.perf_counter_ns()
    result = {"init_ms": (ready - start) / 1e6, "first_four_frames_ms": (first - ready) / 1e6}
    for _ in range(3):
        session.run(["logits"], {"pixel_values": pixels})
    warm = _resident_bytes()
    if before is not None and warm is not None:
        result["warm_rss_increase_bytes"] = warm - before
    return result


def profile_startup(bundle: Path, threads: int, runs: int) -> dict[str, float | int]:
    """Report medians across independent sessions, including one allocator per run."""
    if runs < 1:
        raise ValueError("Startup profiling requires at least one run")
    command = [sys.executable, __file__, str(bundle), str(threads)]
    samples = [json.loads(subprocess.check_output(command)) for _ in range(runs)]
    return {"runs": runs, **{k: round(statistics.median(r[k] for r in samples), 3) for k in samples[0]}}


if __name__ == "__main__":
    print(json.dumps(_measure(Path(sys.argv[1]), int(sys.argv[2]))))
