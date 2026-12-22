"""Google Colab GPU orchestration runner built on google-colab-cli."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from funkbild_train.recipe import TrainingParser, training_options, validate_replay_options
from funkbild_train.schema import DEFAULT_MODEL_NAME, file_sha256

VALID_GPU_TARGETS: tuple[str, ...] = ("A100", "H100", "L4", "G4", "T4", "CPU")
UPLOAD_BATCH_PARTS = 32
COLAB_EXTRA_PACKAGES: tuple[str, ...] = (
    "timm==1.0.32",
    "onnx==1.23.2",
    "onnxruntime==1.32.0",
    "onnxscript==0.7.2",
    "pillow==13.0.0",
    "scikit-learn",
)

REMOTE_INPUTS = {"resume": "/content/warm_start.pt", "replay_train": "/content/replay.jsonl"}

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


def missing_colab_packages() -> list[str]:
    """Return extras the notebook must install to match the Colab CLI."""
    missing = []
    for requirement in COLAB_EXTRA_PACKAGES:
        name, _, expected = requirement.partition("==")
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            missing.append(requirement)
        else:
            if expected and installed != expected:
                missing.append(requirement)
    return missing


def default_training_dir() -> Path:
    # src/funkbild_train/colab_runner.py -> training
    return Path(__file__).resolve().parents[2]


def default_repo_root() -> Path:
    # training -> repo root
    return default_training_dir().parent


def build_colab_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Use the host's configured keyring and certificate bundle for Colab."""
    env = dict(os.environ if base_env is None else base_env)
    if sys.platform.startswith("linux") and not env.get("PYTHON_KEYRING_BACKEND"):
        env["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
    # On NixOS the Python used by uv tool run can lack a default OpenSSL CA
    # file. The CLI's HTTPS uploads work through requests but kernel WebSockets
    # need the system trust store as well.
    if "WEBSOCKET_CLIENT_CA_BUNDLE" not in env:
        for path in (env.get("SSL_CERT_FILE"), env.get("NIX_SSL_CERT_FILE"), "/etc/ssl/certs/ca-bundle.crt"):
            if path and Path(path).is_file():
                env["WEBSOCKET_CLIENT_CA_BUNDLE"] = path
                break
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
    """Create a clean, compact tarball of training/ excluding venvs and caches."""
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
    train_only: bool = False,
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
            "train_only": train_only,
            "remote_dataset_tar": remote_dataset_tar,
            "remote_code_tar": remote_code_tar,
            "remote_dataset_dir": remote_dataset_dir,
            "remote_code_dir": remote_code_dir,
            "remote_artifacts_dir": remote_artifacts_dir,
            "remote_export_dir": remote_export_dir,
        },
        indent=2,
    )

    return f'''"""Auto-generated remote Funkbild training runner executed on Google Colab."""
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
            f"native_bf16={{torch.cuda.is_bf16_supported(including_emulation=False)}}",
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

    env = dict(os.environ)
    src_path = str(code_dir / "src")
    env["PYTHONPATH"] = f"{{src_path}}:{{env['PYTHONPATH']}}" if env.get("PYTHONPATH") else src_path
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "funkbild_train.train",
        "--data-dir",
        str(dataset_root),
        "--output-dir",
        str(artifacts_dir),
        "--model-name",
        str(CFG["model_name"]),
        *CFG["train_args"],
    ]
    expected = [artifacts_dir / "best.pt", artifacts_dir / "metrics.jsonl"]
    if not CFG["train_only"]:
        cmd.extend(["--export-dir", str(export_dir)])
        expected.extend([
            export_dir / "model.onnx",
            export_dir / "model_config.json",
            export_dir / "labels.json",
            artifacts_dir / "evaluation_report.json",
            artifacts_dir / "evaluation_summary.md",
        ])
    print("[colab-vm] running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)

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
    check: bool = True,
    quiet: bool = False,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    if not quiet:
        print(f"[colab-runner] $ {shlex.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True, check=False, timeout=timeout)

    # Failed transfers can include a signed Colab runtime URL in the CLI traceback.
    def redact(text: str) -> str:
        return re.sub(r"colab-runtime-proxy-token=[^&\s]+", "colab-runtime-proxy-token=[redacted]", text)

    proc.stdout = redact(proc.stdout)
    proc.stderr = redact(proc.stderr)
    if not quiet:
        print(proc.stdout, end="", flush=True)
        print(proc.stderr, end="", file=sys.stderr, flush=True)
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr)
    return proc


def _is_auth_failure(output: str) -> bool:
    lowered = output.lower()
    return any(marker in lowered for marker in AUTH_ERROR_MARKERS)


def _run_cmd_with_retry(
    cmd: list[str],
    *,
    env: dict[str, str],
    attempts: int = 3,
    timeout: float | None = 300.0,
) -> subprocess.CompletedProcess[str]:
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return _run_cmd(cmd, env=env, check=True, timeout=timeout)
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

    expected_sha256 = file_sha256(local_path)
    total_parts = (file_size + chunk_bytes - 1) // chunk_bytes
    print(
        f"[colab-runner] chunked upload {local_path.name} ({file_size / (1024**2):.1f} MiB) "
        f"in {total_parts} parts of <= {chunk_bytes / (1024**2):.0f} MiB (sha256={expected_sha256[:12]})",
        flush=True,
    )

    part_names = [f"{remote_path}.part{idx:04d}" for idx in range(total_parts)]

    def upload_part(idx: int) -> None:
        remote_part = part_names[idx]
        chunk_file = tmp_dir / f"{local_path.name}.part{idx:04d}"
        try:
            with local_path.open("rb") as src:
                src.seek(idx * chunk_bytes)
                data = src.read(chunk_bytes)
            chunk_file.write_bytes(data)
            print(
                f"[colab-runner] uploading part {idx + 1}/{total_parts} ({len(data) / (1024**2):.1f} MiB) -> {remote_part}",
                flush=True,
            )
            _run_cmd_with_retry(
                [*base_cmd, "upload", "-s", session_name, str(chunk_file), remote_part],
                env=env,
            )
        finally:
            chunk_file.unlink(missing_ok=True)

    def assemble(parts: list[str], destination: str, expected: str) -> None:
        reassemble_script = tmp_dir / f"reassemble_{local_path.name}.py"
        reassemble_script.write_text(
            f"""
import hashlib
from pathlib import Path

parts = [Path(name) for name in {parts!r}]
dest = Path({destination!r})
dest.parent.mkdir(parents=True, exist_ok=True)
expected = {expected!r}
if all(p.is_file() for p in parts):
    h = hashlib.sha256()
    temp = dest.with_name(dest.name + ".partial")
    with temp.open("wb") as out:
        for p in parts:
            with p.open("rb") as src:
                while data := src.read(1024 * 1024):
                    h.update(data)
                    out.write(data)
    actual = h.hexdigest()
    if actual == expected:
        temp.replace(dest)
else:
    # The kernel may have finished the previous attempt after a disconnect.
    with dest.open("rb") as src:
        actual = hashlib.file_digest(src, "sha256").hexdigest()
if actual != expected:
    raise RuntimeError(f"SHA256 mismatch for {{dest}}: expected {{expected}}, got {{actual}}")
for p in parts:
    p.unlink(missing_ok=True)
print(f"[colab-vm] reassembled {{dest}} ({{dest.stat().st_size}} bytes, sha256={{actual[:12]}} OK)", flush=True)
""".strip()
            + "\n",
            encoding="utf-8",
        )
        _run_cmd_with_retry(
            [*base_cmd, "exec", "-s", session_name, "--timeout", "120", "-f", str(reassemble_script)],
            env=env,
            timeout=180.0,
        )

    # Validate a large upload as it goes. This limits the number of unverified
    # files on the VM and detects corruption before uploading the entire archive.
    batches = []
    with ThreadPoolExecutor(max_workers=2) as pool, local_path.open("rb") as src:
        for start in range(0, total_parts, UPLOAD_BATCH_PARTS):
            indices = range(start, min(start + UPLOAD_BATCH_PARTS, total_parts))
            list(pool.map(upload_part, indices))
            if len(indices) == total_parts:
                assemble(part_names, remote_path, expected_sha256)
                return
            batch = f"{remote_path}.batch{len(batches):04d}"
            digest = hashlib.sha256()
            for _ in indices:
                digest.update(src.read(chunk_bytes))
            assemble([part_names[i] for i in indices], batch, digest.hexdigest())
            batches.append(batch)
    assemble(batches, remote_path, expected_sha256)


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
print("FUNKBILD_DL_META:" + json.dumps({{"size": size, "sha256": h.hexdigest(), "parts": parts}}), flush=True)
""".strip()
        + "\n",
        encoding="utf-8",
    )
    proc = _run_cmd_with_retry(
        [*base_cmd, "exec", "-s", session_name, "--timeout", "120", "-f", str(prep_script)],
        env=env,
        timeout=180.0,
    )
    meta: dict[str, object] | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("FUNKBILD_DL_META:"):
            meta = json.loads(line.split("FUNKBILD_DL_META:", 1)[1])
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
        try:
            _run_cmd(
                [*base_cmd, "exec", "-s", session_name, "--timeout", "60", "-f", str(cleanup_script)],
                env=env,
                check=False,
                timeout=90,
            )
        except subprocess.TimeoutExpired:
            print("[colab-runner] Remote chunk cleanup timed out. Stopping the VM will remove the parts.")

    actual_sha256 = file_sha256(local_path)
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"Downloaded file {local_path} SHA256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )


def _launch_and_follow(
    *,
    base_cmd: list[str],
    session_name: str,
    script: str,
    tmp_dir: Path,
    env: dict[str, str],
    idle_timeout: float,
    save_progress: Callable[[], None] | None = None,
) -> None:
    """Run one worker and follow its output in bounded Colab cells.

    A retry may reach Colab after training has already started. Use one
    exclusive log per launch. The worker survives a dropped WebSocket and
    records the exit code even if the trainer runs out of memory.
    """
    remote_log = f"/content/{tmp_dir.name}.log"
    local_log = tmp_dir / "train.log"
    marker = "FUNKBILD_TRAIN_EXIT="
    worker = (
        "import subprocess, sys\n"
        f"code = subprocess.call([sys.executable, '-u', '-c', {script!r}])\n"
        f"print('\\n{marker}' + str(code), flush=True)\n"
    )
    launcher = tmp_dir / "launch.py"
    launch_code = f"""
import subprocess, sys, time
from pathlib import Path

log = Path({remote_log!r})
if not log.exists() and position == 0:
    with log.open("x") as out:
        subprocess.Popen([sys.executable, "-u", "-c", {worker!r}], stdout=out,
                         stderr=subprocess.STDOUT, start_new_session=True)
with log.open("rb") as stream:
    stream.seek(position)
    for _ in range(wait_seconds):
        if stream.read(1):
            break
        time.sleep(1)
"""
    download = [*base_cmd, "download", "-s", session_name, remote_log, str(local_log)]
    position = 0
    offset = 0
    last_output = time.monotonic()
    last_backup = None
    pending_backup = False
    errors = 0
    print(f"[colab-runner] Following training output from {remote_log}", flush=True)
    while True:
        # A long silent cell can lose its WebSocket while the worker is
        # still training. Keep each wait below a minute, even on long epochs.
        wait_seconds = 45
        if idle_timeout > 0:
            remaining = idle_timeout - (time.monotonic() - last_output)
            if remaining <= 0:
                raise TimeoutError(f"No training output for {idle_timeout}s")
            wait_seconds = min(wait_seconds, max(1, int(remaining)))
        launcher.write_text(
            f"position = {position}\nwait_seconds = {wait_seconds}\n" + launch_code, encoding="utf-8"
        )
        disconnected = False
        try:
            _run_cmd(
                [*base_cmd, "exec", "-s", session_name, "--timeout", "75", "-f", str(launcher)],
                env=env,
                quiet=True,
                timeout=105,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            # The output remains available via the file API when exec disconnects.
            disconnected = True
            print("[colab-runner] Lost the kernel connection. Checking the training log.", file=sys.stderr)
        try:
            _run_cmd(download, env=env, quiet=True, timeout=60)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            errors += 1
            if errors >= 5:
                raise
            time.sleep(15)
        else:
            errors = 0
            position = local_log.stat().st_size
            text = local_log.read_text(encoding="utf-8", errors="replace")
            output, done, status = text.rpartition("\n" + marker)
            if not done:
                output = text
            if len(output) > offset:
                print(output[offset:], end="", flush=True)
                pending_backup |= "*best*" in output[offset:]
                offset = len(output)
                last_output = time.monotonic()
            elif disconnected and not done:
                time.sleep(15)
            # Colab can reclaim the VM before a long run finishes. Copy an
            # improved checkpoint at most once every ten minutes while it runs.
            if save_progress and pending_backup and not done:
                if last_backup is None or time.monotonic() - last_backup >= 600:
                    try:
                        save_progress()
                    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                        print(f"[colab-runner] intermediate download failed: {exc}", file=sys.stderr)
                    else:
                        pending_backup = False
                    last_backup = time.monotonic()
            if done and status.endswith("\n"):
                if int(status) != 0:
                    raise RuntimeError(f"Colab training failed with exit code {status.strip()}")
                return


def build_train_cli_args(args: argparse.Namespace) -> list[str]:
    validate_replay_options(args)
    train_args = []
    for key in vars(training_options().parse_args([])):
        value = getattr(args, key)
        if value is not None:
            train_args.extend(["--" + key.replace("_", "-"), REMOTE_INPUTS.get(key, str(value))])
    if args.extra_train_args:
        train_args.extend(shlex.split(args.extra_train_args))
    if args.train_only and any(arg.split("=", 1)[0] == "--export-dir" for arg in train_args):
        raise ValueError("--train-only cannot be combined with --export-dir")
    return train_args


def _download_group(files: list[tuple[str, Path]], download: Callable[[str, Path], None]) -> None:
    """Finish every transfer before replacing any part of an existing local bundle."""
    with ExitStack() as cleanup:
        staging: dict[Path, Path] = {}
        for remote, dest in files:
            if dest.is_dir():
                raise IsADirectoryError(dest)
            if dest.parent not in staging:
                # The model cache and the training artifacts may live on different filesystems.
                dest.parent.mkdir(parents=True, exist_ok=True)
                temp = tempfile.TemporaryDirectory(prefix=".funkbild-download-", dir=dest.parent)
                staging[dest.parent] = Path(cleanup.enter_context(temp))
            staged = staging[dest.parent] / dest.name
            download(remote, staged)
            if not staged.is_file() or not staged.stat().st_size:
                raise RuntimeError(f"Colab returned an empty or missing file: {remote}")
        for _, dest in files:
            (staging[dest.parent] / dest.name).replace(dest)


def run_colab_training(args: argparse.Namespace) -> dict[str, str]:
    dataset_bundle = Path(args.dataset_bundle).resolve()
    training_dir = Path(args.training_dir).resolve()
    local_export_dir = Path(
        args.local_export_dir or default_repo_root() / "data/ml/model-cache/game-classification" / args.model_name
    ).resolve()
    artifacts = "artifacts" if args.preset == "tiny" else f"{args.preset}-artifacts"
    local_artifacts_dir = Path(args.local_artifacts_dir or default_repo_root() / "data/ml" / artifacts).resolve()

    if not args.dry_run and not dataset_bundle.is_file():
        raise FileNotFoundError(
            f"Dataset bundle not found at {dataset_bundle}. Build it with Part 1 first."
        )
    inputs = {path: Path(getattr(args, key)) for key, path in REMOTE_INPUTS.items() if getattr(args, key)}
    for local_path in inputs.values():
        if not args.dry_run and not local_path.is_file():
            raise FileNotFoundError(f"Training input not found: {local_path}")

    base_cmd = build_base_colab_cmd(
        args.colab_cmd,
        colab_auth=args.colab_auth,
        colab_config=args.colab_config,
    )
    gpu_chain = parse_gpu_fallback_chain(args.gpu, args.fallback_gpus)
    session_name = args.session_name or f"funkbild-train-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    env = build_colab_env()
    train_cli_args = build_train_cli_args(args)
    remote_script_src = generate_remote_train_script(
        model_name=args.model_name,
        train_args=train_cli_args,
        train_only=args.train_only,
    )
    destinations = {"artifacts_dir": str(local_artifacts_dir)}
    if not args.train_only:
        destinations["export_dir"] = str(local_export_dir)

    if args.dry_run:
        print(f"[colab-runner] dry-run session={session_name} gpu_chain={gpu_chain}")
        print(f"[colab-runner] base_cmd={shlex.join(base_cmd)}")
        print(f"[colab-runner] dataset_bundle={dataset_bundle}")
        print(f"[colab-runner] training_dir={training_dir}")
        if not args.train_only:
            print(f"[colab-runner] local_export_dir={local_export_dir}")
        print(f"[colab-runner] local_artifacts_dir={local_artifacts_dir}")
        print("[colab-runner] remote script preview:")
        print(remote_script_src)
        return {"session": session_name, "gpu": gpu_chain[0], **destinations}

    session_created = False
    active_gpu = ""

    with tempfile.TemporaryDirectory(prefix="funkbild-colab-") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        code_tar = package_training_code(training_dir, tmp_dir / "training_code.tar.gz")
        try:
            # 1. Provision Colab session with GPU fallback chain.
            errors: list[str] = []
            for gpu in gpu_chain:
                new_cmd = [*base_cmd, "new", "-s", session_name]
                if gpu != "CPU":
                    new_cmd.extend(["--gpu", gpu])
                if args.high_mem and gpu not in ("L4", "CPU"):
                    new_cmd.append("--high-mem")

                proc = _run_cmd(new_cmd, env=env, check=False)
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
            for remote_path, local_path in inputs.items():
                _upload_file_chunked(
                    base_cmd=base_cmd,
                    session_name=session_name,
                    local_path=local_path,
                    remote_path=remote_path,
                    tmp_dir=tmp_dir,
                    env=env,
                    chunk_bytes=chunk_bytes,
                )

            # 3. Install required extra packages while reusing Colab's preinstalled CUDA PyTorch.
            _run_cmd_with_retry(
                [*base_cmd, "install", "-s", session_name, *COLAB_EXTRA_PACKAGES],
                env=env,
            )

            def download(remote: str, dest: Path) -> None:
                _download_file_chunked(
                    base_cmd=base_cmd,
                    session_name=session_name,
                    remote_path=remote,
                    local_path=dest,
                    tmp_dir=tmp_dir,
                    env=env,
                    chunk_bytes=chunk_bytes if dest.suffix in (".pt", ".onnx") else 0,
                )

            def save_progress() -> None:
                checkpoints = [
                    (f"/content/artifacts/{name}", local_artifacts_dir / name) for name in ("best.pt", "metrics.jsonl")
                ]
                _download_group(checkpoints, download)

            # 4. Follow a single training run, even if a kernel connection drops.
            _launch_and_follow(
                base_cmd=base_cmd,
                session_name=session_name,
                script=remote_script_src,
                tmp_dir=tmp_dir,
                env=env,
                idle_timeout=args.exec_timeout,
                save_progress=save_progress if args.download_checkpoint else None,
            )

            # 5. Keep experimental runs independent of calibration and test data.
            local_artifacts_dir.mkdir(parents=True, exist_ok=True)
            if args.train_only:
                save_progress()
                print(f"[colab-runner] downloaded checkpoint and metrics to {local_artifacts_dir}", flush=True)
                return {"session": session_name, "gpu": active_gpu, **destinations}

            local_export_dir.mkdir(parents=True, exist_ok=True)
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

            _download_group(downloads, download)

            print(
                f"[colab-runner] downloaded model bundle to {local_export_dir} "
                f"and artifacts to {local_artifacts_dir}",
                flush=True,
            )
            return {"session": session_name, "gpu": active_gpu, **destinations}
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
    parser = TrainingParser(
        description="Run Funkbild game classifier training, calibration, and ONNX export on Google Colab GPU.",
        parents=[training_options()],
        allow_abbrev=False,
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
        default=1800.0,
        help="Stop after this many seconds without training output (0 disables the idle timeout).",
    )
    parser.add_argument(
        "--dataset-bundle",
        default=str(repo_root / "data/ml/dataset_bundle.tar"),
        help="Local path to dataset_bundle.tar.",
    )
    parser.add_argument(
        "--training-dir",
        default=str(default_training_dir()),
        help="Local path to training/.",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help="Model bundle name. Tiny uses funkbild-game-v1. Nano and Full append -nano and -full respectively.",
    )
    parser.add_argument(
        "--local-export-dir",
        default=None,
        help="Local destination for model.onnx, model_config.json, labels.json.",
    )
    parser.add_argument(
        "--local-artifacts-dir",
        help="Override the preset's checkpoint and report directory under data/ml.",
    )
    parser.add_argument(
        "--download-checkpoint", action="store_true", help="Save best.pt during training and after export."
    )
    parser.add_argument(
        "--train-only", action="store_true",
        help="Skip test evaluation and export. Download best.pt and metrics.jsonl for model selection.",
    )
    parser.add_argument(
        "--chunk-mb",
        type=int,
        default=20,
        help="Chunk size in MiB for large uploads/downloads over Colab Contents API (0 disables chunking).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print plan and remote script without calling Colab.")

    parser.add_argument(
        "--extra-train-args",
        default="",
        help="Additional quoted flags forwarded verbatim to `python -m funkbild_train.train`.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_colab_training(args)


if __name__ == "__main__":
    main()
