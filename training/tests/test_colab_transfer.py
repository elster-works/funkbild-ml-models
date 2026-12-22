"""Offline checks for the same recipe on Colab and restartable chunk reassembly."""

from __future__ import annotations

import runpy
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from funkbild_train import colab_runner, train
from funkbild_train.recipe import training_options


def test_notebook_installs_absent_and_mismatched_colab_extras(monkeypatch) -> None:
    monkeypatch.setattr(colab_runner, "COLAB_EXTRA_PACKAGES", ("timm==2", "onnx==1", "onnxscript", "pillow"))

    def installed_version(package: str) -> str:
        if package == "onnxscript":
            raise colab_runner.metadata.PackageNotFoundError(package)
        return "1"

    monkeypatch.setattr(colab_runner.metadata, "version", installed_version)
    assert colab_runner.missing_colab_packages() == ["timm==2", "onnxscript"]


def test_colab_hides_signed_runtime_url_on_failed_transfers(capsys) -> None:
    dummy = "https://example.test?authuser=0&colab-runtime-proxy-token=example.signature"
    with pytest.raises(subprocess.CalledProcessError) as error:
        colab_runner._run_cmd(
            [sys.executable, "-c", "import os,sys; print(os.environ['URL'],file=sys.stderr); sys.exit(1)"],
            env={"URL": dummy},
        )
    stderr = capsys.readouterr().err
    assert "example.signature" not in stderr
    assert "[redacted]" in stderr
    assert stderr == error.value.stderr


def test_colab_forwards_local_recipe_and_overrides() -> None:
    for flags in (
        [],
        ["--preset", "nano"],
        ["--preset", "full"],
        ["--drop-path-rate", "0.1", "--preset=full", "--lr", "0.00015"],
        ["--weight-storage", "fp32", "--input-size", "256x160", "--zoom-crop-prob", "0.12"],
        ["--mix-prob", "0.65", "--preset=nano", "--input-size", "256x160", "--lr", "0.001"],
    ):
        cli = colab_runner.build_arg_parser().parse_args(flags)
        args = colab_runner.build_train_cli_args(cli)
        paths = ["--data-dir", "unused", "--output-dir", "unused"]
        forwarded = train.build_arg_parser().parse_args(paths + args)
        local = train.build_arg_parser().parse_args(paths + flags)
        for key in vars(training_options().parse_args([])):
            assert getattr(forwarded, key) == getattr(local, key)
    for flags in (["--replay-passes", "2"], ["--replay-train", "train.jsonl", "--replay-passes", "0"]):
        cli = colab_runner.build_arg_parser().parse_args(flags)
        with pytest.raises(ValueError, match="replay-passes"):
            colab_runner.build_train_cli_args(cli)


@pytest.mark.parametrize(
    "preset,model,artifacts",
    [
        ("tiny", "funkbild-game-v1", "artifacts"),
        ("nano", "funkbild-game-v1-nano", "nano-artifacts"),
        ("full", "funkbild-game-v1-full", "full-artifacts"),
    ],
)
def test_colab_keeps_preset_outputs_separate(preset: str, model: str, artifacts: str) -> None:
    args = colab_runner.build_arg_parser().parse_args(["--preset", preset, "--dry-run"])
    paths = colab_runner.run_colab_training(args)
    assert Path(paths["export_dir"]).name == model
    assert Path(paths["artifacts_dir"]).name == artifacts


def test_preset_defaults_and_explicit_overrides_are_isolated() -> None:
    parser = colab_runner.build_arg_parser()
    full = parser.parse_args(["--preset", "full"])
    assert full.model_name == "funkbild-game-v1-full"
    assert full.backbone == "convnext_small.fb_in22k_ft_in1k"
    assert (full.lr, full.head_lr, full.drop_path_rate) == (0.000075, 0.0008, 0.2)
    custom = parser.parse_args(["--lr", "0.0002", "--preset=full", "--model-name", "custom"])
    assert (custom.lr, custom.model_name) == (0.0002, "custom")
    nano = parser.parse_args(["--preset", "nano"])
    assert nano.model_name == "funkbild-game-v1-nano"
    assert nano.backbone == "convnext_nano.in12k"
    assert (nano.lr, nano.head_lr) == (0.00014, 0.0009)
    assert (nano.drop_path_rate, nano.label_smoothing, nano.zoom_crop_prob, nano.mix_prob) == (0.16, 0.075, 0.4, 0.42)
    custom = parser.parse_args(["--lr", "0.001", "--preset=nano", "--model-name", "custom", "--mix-prob", "0"])
    assert (custom.lr, custom.mix_prob, custom.model_name) == (0.001, 0, "custom")
    tiny = parser.parse_args([])
    assert tiny.model_name == "funkbild-game-v1"
    assert (tiny.lr, tiny.head_lr) == (0.00009, 0.0008)


def test_colab_selection_skips_evaluation_and_saves_weights(tmp_path, monkeypatch) -> None:
    bundle = tmp_path / "input.tar"
    with tarfile.open(bundle, "w") as archive:
        archive.addfile(tarfile.TarInfo("catalog.json"))
    artifacts = tmp_path / "trial"
    args = colab_runner.build_arg_parser().parse_args(
        ["--dataset-bundle", str(bundle), "--local-artifacts-dir", str(artifacts), "--train-only"]
    )
    expected = {"best.pt", "metrics.jsonl"}
    vm = tmp_path / "vm"

    def run_train(cmd, **kwargs):
        assert "--export-dir" not in cmd
        assert cmd[3] == "funkbild_train.train"
        for name in expected:
            (vm / name).write_bytes(b"finished")

    def follow(script, **kwargs):
        path = tmp_path / "trial.py"
        path.write_text(script)
        remote = runpy.run_path(str(path))
        remote["CFG"].update(
            remote_artifacts_dir=str(vm),
            remote_dataset_tar=str(bundle),
            remote_code_tar=str(bundle),
            remote_dataset_dir=str(tmp_path / "data"),
            remote_code_dir=str(tmp_path / "code"),
            remote_export_dir=str(tmp_path / "export"),
        )
        monkeypatch.setattr("torch.cuda.is_available", lambda: False)
        monkeypatch.setattr(subprocess, "run", run_train)
        remote["main"]()

    def download(remote_path, local_path, **kwargs):
        assert remote_path in {f"/content/artifacts/{name}" for name in expected}
        shutil.copyfile(vm / Path(remote_path).name, local_path)

    monkeypatch.setattr(colab_runner, "_run_cmd", lambda *a, **kw: subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(colab_runner, "_upload_file_chunked", lambda **kw: None)
    monkeypatch.setattr(colab_runner, "_launch_and_follow", follow)
    monkeypatch.setattr(colab_runner, "_download_file_chunked", download)
    result = colab_runner.run_colab_training(args)
    assert "export_dir" not in result
    assert {p.name for p in artifacts.iterdir()} == expected

    args.extra_train_args = "--export-dir=/tmp/model"
    with pytest.raises(ValueError, match="train-only"):
        colab_runner.build_train_cli_args(args)


@pytest.mark.parametrize("batch_size", [3, 32])
def test_upload_reassembly_after_disconnect(tmp_path, monkeypatch, batch_size) -> None:
    monkeypatch.setattr(colab_runner, "UPLOAD_BATCH_PARTS", batch_size)
    source = tmp_path / "original.tar"
    source.write_bytes(bytes(range(251)) * 3)
    remote = tmp_path / "remote"
    remote.mkdir()
    dest = remote / "dataset_bundle.tar"

    def run(cmd, **kwargs):
        if cmd[1] == "upload":
            shutil.copyfile(cmd[-2], cmd[-1])
        else:
            assert cmd[1] == "exec"
            script = Path(cmd[-1])
            runpy.run_path(str(script))
            assert not list(remote.glob("*.part*"))
            # A dropped WebSocket can lose the success response after the parts were deleted.
            runpy.run_path(str(script))

    monkeypatch.setattr(colab_runner, "_run_cmd_with_retry", run)
    colab_runner._upload_file_chunked(
        base_cmd=["mock-colab"],
        session_name="test",
        local_path=source,
        remote_path=str(dest),
        tmp_dir=tmp_path,
        env={},
        chunk_bytes=104,
    )
    assert dest.read_bytes() == source.read_bytes()
    assert list(remote.iterdir()) == [dest]
    assert not list(tmp_path.glob("*.part*"))


@pytest.mark.parametrize("exit_code", [0, 7])
def test_training_reconnects_without_restarting(tmp_path, monkeypatch, capsys, exit_code) -> None:
    launches = []
    log = tmp_path / "remote.log"

    def launch(cmd, *, stdout, **kwargs):
        launches.append(cmd)
        compile(cmd[-1], "<worker>", "exec")
        stdout.write("epoch 1 *best*\n")

    cells = []

    def follow(cmd, **kwargs):
        if cmd[1] == "download":
            return download(cmd)
        script = Path(cmd[-1])
        script.write_text(script.read_text().replace(f"/content/{tmp_path.name}.log", str(log)))
        cells.append(runpy.run_path(str(script))["position"])
        if len(cells) == 1:  # Kernel started training, but the client lost the response.
            raise subprocess.CalledProcessError(1, cmd)

    results = iter([log, None, log])

    def download(cmd, **kwargs):
        if next(results) is None:
            with log.open("a") as out:
                out.write(f"epoch 2\n\nFUNKBILD_TRAIN_EXIT={exit_code}\n")
            raise subprocess.CalledProcessError(1, cmd)
        shutil.copyfile(log, cmd[-1])

    monkeypatch.setattr(colab_runner, "_run_cmd", follow)
    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(colab_runner.time, "sleep", lambda _: None)

    progress = []

    def train_once():
        colab_runner._launch_and_follow(
            base_cmd=["mock-colab"],
            session_name="test",
            script="print('test')",
            tmp_dir=tmp_path,
            env={},
            idle_timeout=60,
            save_progress=lambda: progress.append(log.read_text()),
        )

    if exit_code:
        with pytest.raises(RuntimeError, match="exit code 7"):
            train_once()
    else:
        train_once()
    output = capsys.readouterr().out
    assert progress == ["epoch 1 *best*\n"]
    assert cells == [0, len(progress[0]), len(progress[0])]
    assert len(launches) == 1
    assert output.count("epoch 1") == output.count("epoch 2") == 1


def test_corrupt_batch_stops_upload_before_replacing_a_good_archive(tmp_path, monkeypatch) -> None:
    source = tmp_path / "input.tar"
    source.write_bytes(b"0123456789")
    dest = tmp_path / "dataset.tar"
    dest.write_bytes(b"good")
    sent = []

    def run(cmd, **kwargs):
        if cmd[1] == "upload":
            sent.append(cmd[-1])
            Path(cmd[-1]).write_bytes(b"corrupt")
        else:
            runpy.run_path(cmd[-1])

    monkeypatch.setattr(colab_runner, "_run_cmd_with_retry", run)
    monkeypatch.setattr(colab_runner, "UPLOAD_BATCH_PARTS", 2)
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        colab_runner._upload_file_chunked(
            base_cmd=["mock-colab"],
            session_name="test",
            local_path=source,
            remote_path=str(dest),
            tmp_dir=tmp_path,
            env={},
            chunk_bytes=2,
        )
    assert len(sent) == 2
    assert dest.read_bytes() == b"good"


@pytest.mark.parametrize("failure", ["interrupted", "missing", "empty"])
def test_incomplete_download_never_mixes_weights_labels_or_reports(tmp_path, failure) -> None:
    cache, artifacts = tmp_path / "cache", tmp_path / "artifacts"
    cache.mkdir()
    artifacts.mkdir()
    files = [
        ("model", cache / "model.onnx"),
        ("config", cache / "model_config.json"),
        ("report", artifacts / "evaluation_report.json"),
        ("labels", cache / "labels.json"),
    ]
    for _, dest in files:
        dest.write_text("original")

    def interrupted(remote, dest):
        if remote != "labels":
            dest.write_text("updated")
        elif failure == "interrupted":
            dest.write_text("partial")
            raise RuntimeError("interrupted")
        elif failure == "empty":
            dest.touch()

    with pytest.raises(RuntimeError, match="interrupted|empty or missing"):
        colab_runner._download_group(files, interrupted)
    assert all(dest.read_text() == "original" for _, dest in files)
    assert not list(tmp_path.rglob(".funkbild-download-*"))
    colab_runner._download_group(files, lambda remote, dest: dest.write_text(remote))
    assert all(dest.read_text() == remote for remote, dest in files)


def test_colab_can_warm_start_and_retain_the_last_successful_download(tmp_path, monkeypatch) -> None:
    bundle = tmp_path / "input.tar"
    bundle.touch()
    old = tmp_path / "old.pt"
    old.write_bytes(b"old")
    previous = tmp_path / "train.jsonl"
    previous.touch()
    artifacts = tmp_path / "artifacts"
    args = colab_runner.build_arg_parser().parse_args(
        [
            "--dataset-bundle",
            str(bundle),
            "--resume",
            str(old),
            "--replay-train",
            str(previous),
            "--replay-passes",
            "3",
            "--download-checkpoint",
            "--local-artifacts-dir",
            str(artifacts),
            "--local-export-dir",
            str(tmp_path / "model"),
        ]
    )
    commands = []

    def run(cmd, **kwargs):
        commands.append(cmd[1])
        return subprocess.CompletedProcess(cmd, 0)

    uploads = {}

    def upload(**kwargs):
        uploads[kwargs["remote_path"]] = kwargs["local_path"]

    def download(remote_path, local_path, **kwargs):
        local_path.parent.mkdir(exist_ok=True)
        if remote_path.endswith("best.pt") and (artifacts / "best.pt").exists():
            local_path.write_bytes(b"incomplete")
            raise RuntimeError("interrupted transfer")
        local_path.write_bytes(b"saved")

    def follow(script, save_progress, **kwargs):
        assert "/content/warm_start.pt" in script
        assert "/content/replay.jsonl" in script
        assert str(previous) not in script
        save_progress()
        with pytest.raises(RuntimeError, match="interrupted transfer"):
            save_progress()
        raise RuntimeError("session reclaimed")

    monkeypatch.setattr(colab_runner, "_run_cmd", run)
    monkeypatch.setattr(colab_runner, "_upload_file_chunked", upload)
    monkeypatch.setattr(colab_runner, "_download_file_chunked", download)
    monkeypatch.setattr(colab_runner, "_launch_and_follow", follow)
    with pytest.raises(RuntimeError, match="session reclaimed"):
        colab_runner.run_colab_training(args)
    assert uploads["/content/warm_start.pt"] == old
    assert uploads["/content/replay.jsonl"] == previous
    assert (artifacts / "best.pt").read_bytes() == b"saved"
    assert (artifacts / "metrics.jsonl").read_bytes() == b"saved"
    assert not list(artifacts.glob("*.partial"))
    assert commands[-1] == "stop"
