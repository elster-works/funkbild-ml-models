"""Google Colab GPU orchestration runner built on google-colab-cli."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from alloy_train.model import DEFAULT_BACKBONE
from alloy_train.schema import DEFAULT_MODEL_NAME

VALID_GPU_TARGETS: tuple[str, ...] = ("A100", "H100", "L4", "G4", "T4", "CPU")
COLAB_EXTRA_PACKAGES: tuple[str, ...] = (
    "timm",
    "onnx",
    "onnxruntime",
    "onnxscript",
    "scikit-learn",
)

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".git",
    }
)
EXCLUDED_SUFFIXES: tuple[str, ...] = (".pyc", ".pyo", ".egg-info")

AUTH_ERROR_MARKERS: tuple[str, ...] = (
    "401",
    "403",
    "unauthenticated",
    "unauthorized",
    "invalid_grant",
    "oauth",
    "credentials",
)


def default_training_dir() -> Path:
    # src/alloy_train/colab_runner.py -> machine-learning/training
    return Path(__file__).resolve().parents[2]


def default_repo_root() -> Path:
    # machine-learning/training -> repo root
    return default_training_dir().parents[1]


def build_colab_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Ensure PlaintextKeyring is configured on headless Linux if unset."""
    env = dict(os.environ if base_env is None else base_env)
    if sys.platform.startswith("linux") and not env.get("PYTHON_KEYRING_BACKEND"):
        env["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
    return env


def build_base_colab_cmd(
    colab_cmd: str,
    *,
    colab_auth: str | None = None,
    colab_config: str | None = None,
) -> list[str]:
    cmd = shlex.split(colab_cmd)
    if not cmd:
        raise ValueError("--colab-cmd must not be empty")
    if colab_auth:
        cmd.extend(["--auth", colab_auth])
    if colab_config:
        cmd.extend(["--config", colab_config])
    return cmd


def parse_gpu_fallback_chain(primary_gpu: str, fallback_gpus: str) -> list[str]:
    raw_items = [primary_gpu] + [item for item in fallback_gpus.split(",") if item.strip()]
    chain: list[str] = []
    for raw in raw_items:
        gpu = raw.strip().upper()
        if not gpu:
            continue
        if gpu not in VALID_GPU_TARGETS:
            raise ValueError(
                f"Unsupported GPU target {raw!r}. Choose from: {', '.join(VALID_GPU_TARGETS)}"
            )
        if gpu not in chain:
            chain.append(gpu)
    if not chain:
        raise ValueError("At least one GPU target must be specified.")
    return chain


def package_training_code(training_dir: str | Path, dest_tar_gz: str | Path) -> Path:
    """Create a clean, compact tarball of machine-learning/training/ excluding venvs and caches."""
    root = Path(training_dir).resolve()
    src_dir = root / "src"
    pyproject = root / "pyproject.toml"
    if not src_dir.is_dir() or not pyproject.is_file():
        raise FileNotFoundError(
            f"Expected training package at {root} containing pyproject.toml and src/"
        )

    out_path = Path(dest_tar_gz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _should_skip(rel_path: Path) -> bool:
        for part in rel_path.parts:
            if part in EXCLUDED_DIR_NAMES or part.endswith(".egg-info"):
                return True
        return any(rel_path.name.endswith(sfx) for sfx in EXCLUDED_SUFFIXES)

    with tarfile.open(out_path, "w:gz") as tar:
        tar.add(pyproject, arcname="pyproject.toml")
        readme = root / "README.md"
        if readme.is_file():
            tar.add(readme, arcname="README.md")
        for path in sorted(src_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if _should_skip(rel):
                continue
            tar.add(path, arcname=rel.as_posix(), recursive=False)

    return out_path


def generate_remote_train_script(
    *,
    model_name: str,
    train_args: list[str],
    remote_dataset_tar: str = "/content/dataset_bundle.tar",
    remote_code_tar: str = "/content/training_code.tar.gz",
    remote_dataset_dir: str = "/content/dataset",
    remote_code_dir: str = "/content/training",
    remote_artifacts_dir: str = "/content/artifacts",
    remote_export_root: str = "/content/export",
) -> str:
    """Build the Python runner script executed inside the Colab kernel via `colab exec -f`."""
    remote_export_dir = f"{remote_export_root}/{model_name}"
    config_blob = json.dumps(
        {
            "model_name": model_name,
            "train_args": train_args,
            "remote_dataset_tar": remote_dataset_tar,
            "remote_code_tar": remote_code_tar,
            "remote_dataset_dir": remote_dataset_dir,
            "remote_code_dir": remote_code_dir,
            "remote_artifacts_dir": remote_artifacts_dir,
            "remote_export_dir": remote_export_dir,
        },
        indent=2,
    )

    return f'''"""Auto-generated remote Alloy training runner executed on Google Colab."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

CFG = json.loads({config_blob!r})


def extract_tar(tar_path: Path, dest_dir: Path) -> None:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest_dir, filter="data")
        else:
            tf.extractall(dest_dir)


def find_dataset_root(extract_dir: Path) -> Path:
    if (extract_dir / "catalog.json").is_file():
        return extract_dir
    for candidate in extract_dir.iterdir():
        if candidate.is_dir() and (candidate / "catalog.json").is_file():
            return candidate
    raise FileNotFoundError(f"catalog.json not found after extracting into {{extract_dir}}")


def main() -> None:
    import torch

    print(
        f"[colab-vm] python={{sys.version.split()[0]}} torch={{torch.__version__}} "
        f"cuda_available={{torch.cuda.is_available()}}",
        flush=True,
    )
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        print(
            f"[colab-vm] gpu={{props.name}} vram={{vram_gb:.1f}}GiB "
            f"bf16={{torch.cuda.is_bf16_supported()}}",
            flush=True,
        )
        subprocess.run(["nvidia-smi"], check=False)

    dataset_tar = Path(CFG["remote_dataset_tar"])
    code_tar = Path(CFG["remote_code_tar"])
    dataset_extract = Path(CFG["remote_dataset_dir"])
    code_dir = Path(CFG["remote_code_dir"])
    artifacts_dir = Path(CFG["remote_artifacts_dir"])
    export_dir = Path(CFG["remote_export_dir"])

    print(f"[colab-vm] extracting {{dataset_tar}} -> {{dataset_extract}}", flush=True)
    extract_tar(dataset_tar, dataset_extract)
    dataset_root = find_dataset_root(dataset_extract)
    print(f"[colab-vm] dataset root: {{dataset_root}}", flush=True)

    print(f"[colab-vm] extracting {{code_tar}} -> {{code_dir}}", flush=True)
    extract_tar(code_tar, code_dir)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    src_path = str(code_dir / "src")
    env["PYTHONPATH"] = f"{{src_path}}:{{env['PYTHONPATH']}}" if env.get("PYTHONPATH") else src_path
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "alloy_train.train",
        "--data-dir",
        str(dataset_root),
        "--output-dir",
        str(artifacts_dir),
        "--export-dir",
        str(export_dir),
        "--model-name",
        str(CFG["model_name"]),
        *CFG["train_args"],
    ]
    print("[colab-vm] running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)

    expected = [
        export_dir / "model.onnx",
        export_dir / "model_config.json",
        export_dir / "labels.json",
        artifacts_dir / "evaluation_report.json",
        artifacts_dir / "evaluation_summary.md",
        artifacts_dir / "metrics.jsonl",
    ]
    for path in expected:
        if not path.is_file():
            raise FileNotFoundError(f"Expected output artifact missing on Colab VM: {{path}}")
        print(f"[colab-vm] ready: {{path}} ({{path.stat().st_size}} bytes)", flush=True)


if __name__ == "__main__":
    main()
'''


def _run_cmd(
    cmd: list[str],
    *,
    env: dict[str, str],
    capture: bool = False,
    check: bool = True,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    print(f"[colab-runner] $ {shlex.join(cmd)}", flush=True)
    if capture:
        proc = subprocess.run(
            cmd, env=env, text=True, capture_output=True, check=False, timeout=timeout
        )
        if proc.stdout:
            sys.stdout.write(proc.stdout)
            sys.stdout.flush()
        if proc.stderr:
            sys.stderr.write(proc.stderr)
            sys.stderr.flush()
        if check and proc.returncode != 0:
            raise subprocess.CalledProcessError(
                proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr
            )
        return proc

    proc = subprocess.run(cmd, env=env, text=True, check=False, timeout=timeout)
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    return proc


def _is_auth_failure(output: str) -> bool:
    lowered = output.lower()
    return any(marker in lowered for marker in AUTH_ERROR_MARKERS)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _run_cmd_with_retry(
    cmd: list[str],
    *,
    env: dict[str, str],
    attempts: int = 3,
    capture: bool = False,
    timeout: float | None = 300.0,
) -> subprocess.CompletedProcess[str]:
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return _run_cmd(cmd, env=env, capture=capture, check=True, timeout=timeout)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            last_exc = exc
            if attempt >= attempts:
                raise
            delay = 2.0 * attempt
            print(
                f"[colab-runner] command failed (attempt {attempt}/{attempts}); retrying in {delay:.0f}s...",
                flush=True,
            )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _upload_file_chunked(
    *,
    base_cmd: list[str],
    session_name: str,
    local_path: Path,
    remote_path: str,
    tmp_dir: Path,
    env: dict[str, str],
    chunk_bytes: int,
) -> None:
    file_size = local_path.stat().st_size
    if chunk_bytes <= 0 or file_size <= chunk_bytes:
        _run_cmd_with_retry(
            [*base_cmd, "upload", "-s", session_name, str(local_path), remote_path],
            env=env,
        )
        return

    expected_sha256 = _sha256_file(local_path)
    total_parts = (file_size + chunk_bytes - 1) // chunk_bytes
    print(
        f"[colab-runner] chunked upload {local_path.name} ({file_size / (1024**2):.1f} MiB) "
        f"in {total_parts} parts of <= {chunk_bytes / (1024**2):.0f} MiB (sha256={expected_sha256[:12]})",
        flush=True,
    )

    remote_chunk_prefix = f"{remote_path}.part"
    chunk_file = tmp_dir / f"{local_path.name}.chunk"
    part_names: list[str] = []

    with local_path.open("rb") as src:
        for idx in range(total_parts):
            data = src.read(chunk_bytes)
            if not data:
                break
            chunk_file.write_bytes(data)
            remote_part = f"{remote_chunk_prefix}{idx:04d}"
            part_names.append(remote_part)
            print(
                f"[colab-runner] uploading part {idx + 1}/{total_parts} ({len(data) / (1024**2):.1f} MiB) -> {remote_part}",
                flush=True,
            )
            _run_cmd_with_retry(
                [*base_cmd, "upload", "-s", session_name, str(chunk_file), remote_part],
                env=env,
            )
    if chunk_file.exists():
        chunk_file.unlink()

    reassemble_script = tmp_dir / f"reassemble_{local_path.name}.py"
    reassemble_script.write_text(
        f"""
import hashlib
from pathlib import Path

parts = {part_names!r}
dest = Path({remote_path!r})
dest.parent.mkdir(parents=True, exist_ok=True)
h = hashlib.sha256()
with dest.open("wb") as out:
    for p_str in parts:
        p = Path(p_str)
        data = p.read_bytes()
        h.update(data)
        out.write(data)
        p.unlink()
actual = h.hexdigest()
expected = {expected_sha256!r}
if actual != expected:
    raise RuntimeError(f"SHA256 mismatch for {{dest}}: expected {{expected}}, got {{actual}}")
print(f"[colab-vm] reassembled {{dest}} ({{dest.stat().st_size}} bytes, sha256={{actual[:12]}} OK)", flush=True)
""".strip()
        + "\n",
        encoding="utf-8",
    )
    _run_cmd(
        [*base_cmd, "exec", "-s", session_name, "--timeout", "120", "-f", str(reassemble_script)],
        env=env,
        timeout=180.0,
    )


def _download_file_chunked(
    *,
    base_cmd: list[str],
    session_name: str,
    remote_path: str,
    local_path: Path,
    tmp_dir: Path,
    env: dict[str, str],
    chunk_bytes: int,
) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if chunk_bytes <= 0:
        _run_cmd_with_retry(
            [*base_cmd, "download", "-s", session_name, remote_path, str(local_path)],
            env=env,
        )
        return

    # Inspect remote file size & split on the VM only if larger than chunk_bytes.
    prep_script = tmp_dir / f"prep_dl_{local_path.name}.py"
    remote_prefix = f"/content/.dl_chunk_{local_path.name}_"
    prep_script.write_text(
        f"""
import hashlib, json
from pathlib import Path

src = Path({remote_path!r})
if not src.is_file():
    raise FileNotFoundError(f"Remote file not found: {{src}}")
size = src.stat().st_size
chunk_bytes = {chunk_bytes!r}
h = hashlib.sha256()
parts = []
if size > chunk_bytes:
    with src.open("rb") as fh:
        idx = 0
        while True:
            data = fh.read(chunk_bytes)
            if not data:
                break
            h.update(data)
            part_path = f"{remote_prefix}{{idx:04d}}"
            Path(part_path).write_bytes(data)
            parts.append(part_path)
            idx += 1
else:
    with src.open("rb") as fh:
        while True:
            data = fh.read(1024 * 1024)
            if not data:
                break
            h.update(data)
print("ALLOY_DL_META:" + json.dumps({{"size": size, "sha256": h.hexdigest(), "parts": parts}}), flush=True)
""".strip()
        + "\n",
        encoding="utf-8",
    )
    proc = _run_cmd(
        [*base_cmd, "exec", "-s", session_name, "--timeout", "120", "-f", str(prep_script)],
        env=env,
        capture=True,
        check=True,
        timeout=180.0,
    )
    meta: dict[str, object] | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("ALLOY_DL_META:"):
            meta = json.loads(line.split("ALLOY_DL_META:", 1)[1])
    if meta is None:
        # Fallback to direct download if mock/custom colab CLI didn't emit metadata.
        _run_cmd_with_retry(
            [*base_cmd, "download", "-s", session_name, remote_path, str(local_path)],
            env=env,
        )
        return

    parts = list(meta["parts"])  # type: ignore[arg-type]
    expected_sha256 = str(meta["sha256"])
    if not parts:
        _run_cmd_with_retry(
            [*base_cmd, "download", "-s", session_name, remote_path, str(local_path)],
            env=env,
        )
    else:
        print(
            f"[colab-runner] chunked download {local_path.name} ({int(meta['size']) / (1024**2):.1f} MiB) "
            f"in {len(parts)} parts (sha256={expected_sha256[:12]})",
            flush=True,
        )
        part_tmp = tmp_dir / f"dl_{local_path.name}.chunk"
        with local_path.open("wb") as out:
            for idx, remote_part in enumerate(parts):
                print(
                    f"[colab-runner] downloading part {idx + 1}/{len(parts)} <- {remote_part}",
                    flush=True,
                )
                _run_cmd_with_retry(
                    [*base_cmd, "download", "-s", session_name, str(remote_part), str(part_tmp)],
                    env=env,
                )
                out.write(part_tmp.read_bytes())
        if part_tmp.exists():
            part_tmp.unlink()
        cleanup_script = tmp_dir / f"cleanup_dl_{local_path.name}.py"
        cleanup_script.write_text(
            f"from pathlib import Path\nfor p in {parts!r}:\n    Path(p).unlink(missing_ok=True)\n",
            encoding="utf-8",
        )
        _run_cmd(
            [*base_cmd, "exec", "-s", session_name, "--timeout", "60", "-f", str(cleanup_script)],
            env=env,
            check=False,
        )

    actual_sha256 = _sha256_file(local_path)
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"Downloaded file {local_path} SHA256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )


def build_train_cli_args(args: argparse.Namespace) -> list[str]:
    train_args = [
        "--backbone",
        str(args.backbone),
        "--head-type",
        str(args.head_type),
        "--resize-mode",
        str(args.resize_mode),
        "--epochs",
        str(args.epochs),
        "--freeze-backbone-epochs",
        str(args.freeze_backbone_epochs),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--label-smoothing",
        str(args.label_smoothing),
        "--ema-decay",
        str(args.ema_decay),
        "--mixup-alpha",
        str(args.mixup_alpha),
        "--cutmix-alpha",
        str(args.cutmix_alpha),
        "--hflip-prob",
        str(args.hflip_prob),
        "--sampler",
        str(args.sampler),
        "--seed",
        str(args.seed),
        "--opset",
        str(args.opset),
    ]
    if args.head_lr is not None:
        train_args.extend(["--head-lr", str(args.head_lr)])
    if args.input_size:
        train_args.extend(["--input-size", str(args.input_size)])
    if args.interpolation:
        train_args.extend(["--interpolation", str(args.interpolation)])
    if args.extra_train_args:
        train_args.extend(shlex.split(args.extra_train_args))
    return train_args


def run_colab_training(args: argparse.Namespace) -> dict[str, str]:
    dataset_bundle = Path(args.dataset_bundle).resolve()
    training_dir = Path(args.training_dir).resolve()
    local_export_dir = Path(args.local_export_dir).resolve()
    local_artifacts_dir = Path(args.local_artifacts_dir).resolve()

    if not args.dry_run and not dataset_bundle.is_file():
        raise FileNotFoundError(
            f"Dataset bundle not found at {dataset_bundle}. Build it with Part 1 first."
        )

    base_cmd = build_base_colab_cmd(
        args.colab_cmd,
        colab_auth=args.colab_auth,
        colab_config=args.colab_config,
    )
    gpu_chain = parse_gpu_fallback_chain(args.gpu, args.fallback_gpus)
    session_name = args.session_name or f"alloy-train-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    env = build_colab_env()
    train_cli_args = build_train_cli_args(args)
    remote_script_src = generate_remote_train_script(
        model_name=args.model_name,
        train_args=train_cli_args,
    )

    if args.dry_run:
        print(f"[colab-runner] dry-run session={session_name} gpu_chain={gpu_chain}")
        print(f"[colab-runner] base_cmd={shlex.join(base_cmd)}")
        print(f"[colab-runner] dataset_bundle={dataset_bundle}")
        print(f"[colab-runner] training_dir={training_dir}")
        print(f"[colab-runner] local_export_dir={local_export_dir}")
        print(f"[colab-runner] local_artifacts_dir={local_artifacts_dir}")
        print("[colab-runner] remote script preview:")
        print(remote_script_src)
        return {
            "session": session_name,
            "gpu": gpu_chain[0],
            "export_dir": str(local_export_dir),
            "artifacts_dir": str(local_artifacts_dir),
        }

    session_created = False
    active_gpu = ""

    with tempfile.TemporaryDirectory(prefix="alloy-colab-") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        code_tar = package_training_code(training_dir, tmp_dir / "training_code.tar.gz")
        remote_script_path = tmp_dir / "run_alloy_train.py"
        remote_script_path.write_text(remote_script_src, encoding="utf-8")

        try:
            # 1. Provision Colab session with GPU fallback chain.
            errors: list[str] = []
            for gpu in gpu_chain:
                new_cmd = [*base_cmd, "new", "-s", session_name]
                if gpu != "CPU":
                    new_cmd.extend(["--gpu", gpu])
                if args.high_mem and gpu not in ("L4", "CPU"):
                    new_cmd.append("--high-mem")

                proc = _run_cmd(new_cmd, env=env, capture=True, check=False)
                if proc.returncode == 0:
                    session_created = True
                    active_gpu = gpu
                    print(
                        f"[colab-runner] provisioned session '{session_name}' on {active_gpu}",
                        flush=True,
                    )
                    break

                combined = f"{proc.stdout}\n{proc.stderr}".strip()
                errors.append(f"{gpu}: exit={proc.returncode}: {combined}")
                if _is_auth_failure(combined):
                    raise RuntimeError(
                        f"Colab authentication failed while creating session '{session_name}':\n{combined}"
                    )
                print(
                    f"[colab-runner] GPU {gpu} unavailable (exit {proc.returncode}); trying next fallback...",
                    flush=True,
                )

            if not session_created:
                raise RuntimeError(
                    "Failed to provision a Colab session for any requested GPU "
                    f"({', '.join(gpu_chain)}):\n" + "\n---\n".join(errors)
                )

            # 2. Upload dataset bundle and clean training source tarball.
            chunk_bytes = int(max(0, args.chunk_mb) * 1024 * 1024)
            _upload_file_chunked(
                base_cmd=base_cmd,
                session_name=session_name,
                local_path=dataset_bundle,
                remote_path="/content/dataset_bundle.tar",
                tmp_dir=tmp_dir,
                env=env,
                chunk_bytes=chunk_bytes,
            )
            _upload_file_chunked(
                base_cmd=base_cmd,
                session_name=session_name,
                local_path=code_tar,
                remote_path="/content/training_code.tar.gz",
                tmp_dir=tmp_dir,
                env=env,
                chunk_bytes=chunk_bytes,
            )

            # 3. Install required extra packages while reusing Colab's preinstalled CUDA PyTorch.
            _run_cmd(
                [*base_cmd, "install", "-s", session_name, *COLAB_EXTRA_PACKAGES],
                env=env,
            )

            # 4. Run training + calibration + evaluation + ONNX export with live log streaming.
            _run_cmd(
                [
                    *base_cmd,
                    "exec",
                    "-s",
                    session_name,
                    "--timeout",
                    str(args.exec_timeout),
                    "-f",
                    str(remote_script_path),
                ],
                env=env,
            )

            # 5. Download trained model bundle and evaluation artifacts.
            local_export_dir.mkdir(parents=True, exist_ok=True)
            local_artifacts_dir.mkdir(parents=True, exist_ok=True)

            remote_export_dir = f"/content/export/{args.model_name}"
            downloads: list[tuple[str, Path]] = [
                (f"{remote_export_dir}/model.onnx", local_export_dir / "model.onnx"),
                (f"{remote_export_dir}/model_config.json", local_export_dir / "model_config.json"),
                (f"{remote_export_dir}/labels.json", local_export_dir / "labels.json"),
                ("/content/artifacts/evaluation_report.json", local_artifacts_dir / "evaluation_report.json"),
                ("/content/artifacts/evaluation_summary.md", local_artifacts_dir / "evaluation_summary.md"),
                ("/content/artifacts/metrics.jsonl", local_artifacts_dir / "metrics.jsonl"),
            ]
            if args.download_checkpoint:
                downloads.append(("/content/artifacts/best.pt", local_artifacts_dir / "best.pt"))

            for remote_path, local_path in downloads:
                is_large_artifact = local_path.suffix in (".onnx", ".pt", ".tar")
                _download_file_chunked(
                    base_cmd=base_cmd,
                    session_name=session_name,
                    remote_path=remote_path,
                    local_path=local_path,
                    tmp_dir=tmp_dir,
                    env=env,
                    chunk_bytes=chunk_bytes if is_large_artifact else 0,
                )

            print(
                f"[colab-runner] downloaded model bundle to {local_export_dir} "
                f"and artifacts to {local_artifacts_dir}",
                flush=True,
            )
            return {
                "session": session_name,
                "gpu": active_gpu,
                "export_dir": str(local_export_dir),
                "artifacts_dir": str(local_artifacts_dir),
            }
        finally:
            if session_created:
                if args.keep_session:
                    print(
                        f"[colab-runner] --keep-session set; session '{session_name}' left running. "
                        f"Stop it later with: {shlex.join([*base_cmd, 'stop', '-s', session_name])}",
                        flush=True,
                    )
                else:
                    print(f"[colab-runner] stopping Colab session '{session_name}'...", flush=True)
                    stop_proc = _run_cmd(
                        [*base_cmd, "stop", "-s", session_name],
                        env=env,
                        capture=True,
                        check=False,
                        timeout=60.0,
                    )
                    if stop_proc.returncode != 0:
                        print(
                            f"[colab-runner] warning: failed to stop session '{session_name}' "
                            f"(exit {stop_proc.returncode}); check `colab sessions` manually!",
                            file=sys.stderr,
                            flush=True,
                        )


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = default_repo_root()
    parser = argparse.ArgumentParser(
        description="Run Alloy game classifier training, calibration, and ONNX export on Google Colab GPU."
    )
    parser.add_argument(
        "--colab-cmd",
        default="colab",
        help=(
            "Command prefix for google-colab-cli (e.g. "
            "'nix run nixpkgs#uv -- tool run --from google-colab-cli --with keyrings.alt colab')."
        ),
    )
    parser.add_argument("--colab-auth", default=None, choices=("oauth2", "adc"))
    parser.add_argument("--colab-config", default=None, help="Optional isolated session state file for colab.")
    parser.add_argument("--session-name", default=None, help="Named Colab session (auto-generated if omitted).")
    parser.add_argument("--gpu", default="A100", help="Primary Colab GPU target (A100, L4, T4, G4, H100, CPU).")
    parser.add_argument(
        "--fallback-gpus",
        default="L4,T4",
        help="Comma-separated fallback GPU targets tried if the primary GPU fails quota/400.",
    )
    parser.add_argument("--high-mem", action="store_true", help="Request high-RAM Colab shape when supported.")
    parser.add_argument("--keep-session", action="store_true", help="Do not stop the Colab session on exit.")
    parser.add_argument(
        "--exec-timeout",
        type=float,
        default=0.0,
        help="Colab exec idle-output timeout in seconds (0 disables idle timeout during training).",
    )
    parser.add_argument(
        "--dataset-bundle",
        default=str(repo_root / "data/ml/dataset_bundle.tar"),
        help="Local path to dataset_bundle.tar.",
    )
    parser.add_argument(
        "--training-dir",
        default=str(default_training_dir()),
        help="Local path to machine-learning/training/.",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help="Model bundle name (default: alloy-game-v1).",
    )
    parser.add_argument(
        "--local-export-dir",
        default=None,
        help="Local destination for model.onnx, model_config.json, labels.json.",
    )
    parser.add_argument(
        "--local-artifacts-dir",
        default=str(repo_root / "data/ml/artifacts"),
        help="Local destination for evaluation_report.json, evaluation_summary.md, metrics.jsonl.",
    )
    parser.add_argument("--download-checkpoint", action="store_true", help="Also download best.pt from Colab.")
    parser.add_argument(
        "--chunk-mb",
        type=int,
        default=20,
        help="Chunk size in MiB for large uploads/downloads over Colab Contents API (0 disables chunking).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print plan and remote script without calling Colab.")

    # Training hyperparameters forwarded to alloy_train.train
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE)
    parser.add_argument("--head-type", default="cosine", choices=("cosine", "linear"))
    parser.add_argument("--resize-mode", default="direct", choices=("direct", "letterbox"))
    parser.add_argument("--input-size", default=None)
    parser.add_argument("--interpolation", default=None, choices=("bicubic", "bilinear"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--cutmix-alpha", type=float, default=0.2)
    parser.add_argument("--hflip-prob", type=float, default=0.0)
    parser.add_argument("--sampler", default="random", choices=("random", "weighted"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--opset", type=int, default=18, choices=(17, 18))
    parser.add_argument(
        "--extra-train-args",
        default="",
        help="Additional quoted flags forwarded verbatim to `python -m alloy_train.train`.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.local_export_dir is None:
        args.local_export_dir = str(
            default_repo_root() / "data/ml/model-cache/game-classification" / args.model_name
        )
    run_colab_training(args)


if __name__ == "__main__":
    main()
