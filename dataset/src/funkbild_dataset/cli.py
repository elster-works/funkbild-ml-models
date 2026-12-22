"""Command-line entrypoints for building, verifying, and bundling the Funkbild dataset."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from funkbild_dataset.bundle import pack_dataset_bundle
from funkbild_dataset.config import PipelineConfig
from funkbild_dataset.pipeline import run_dataset_pipeline
from funkbild_dataset.verify import verify_dataset


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def main_build(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scrape, clean, deduplicate, split, and bundle Funkbild dataset.")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Override output dataset directory")
    parser.add_argument("--bundle-path", type=Path, default=None, help="Override output tar bundle path")
    parser.add_argument("--target-per-class", type=int, default=PipelineConfig.target_per_class)
    parser.add_argument("--target-per-ood", type=int, default=PipelineConfig.target_per_ood)
    parser.add_argument(
        "--resume", action="store_true", help="Continue a previous collection with the same settings"
    )
    parser.add_argument("--base-dataset", type=Path, help="Extend a verified dataset, preserving its splits")
    parser.add_argument(
        "--only-new-games",
        action="store_true",
        help="Keep existing game samples fixed and only fetch games missing from --base-dataset",
    )
    parser.add_argument(
        "--steam-top", type=int, default=0, help="Also consider the top N live Steam entries (0–100)"
    )
    parser.add_argument("--no-bundle", action="store_true", help="Skip creating dataset_bundle.tar")
    parser.add_argument("--limit-train", type=int, default=None, help="Limit training games (smoke test)")
    parser.add_argument("--limit-ood", type=int, default=None, help="Limit OOD games (smoke test)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    _setup_logging(args.verbose)
    base_cfg = PipelineConfig.default()
    if args.only_new_games and not args.base_dataset:
        parser.error("--only-new-games requires --base-dataset")
    if not 0 <= args.steam_top <= 100:
        parser.error("--steam-top must be in [0, 100]")
    if not base_cfg.min_per_class <= args.target_per_class <= base_cfg.max_per_class:
        parser.error(f"--target-per-class must be in [{base_cfg.min_per_class}, {base_cfg.max_per_class}]")
    if not base_cfg.min_per_ood <= args.target_per_ood <= base_cfg.max_per_ood:
        parser.error(f"--target-per-ood must be in [{base_cfg.min_per_ood}, {base_cfg.max_per_ood}]")
    cfg = PipelineConfig(
        repo_root=base_cfg.repo_root,
        dataset_dir=args.dataset_dir.resolve() if args.dataset_dir else base_cfg.dataset_dir,
        bundle_path=args.bundle_path.resolve() if args.bundle_path else base_cfg.bundle_path,
        target_per_class=args.target_per_class,
        target_per_ood=args.target_per_ood,
        steam_top=args.steam_top,
        only_new_games=args.only_new_games,
    )

    stats = asyncio.run(
        run_dataset_pipeline(
            cfg,
            pack_bundle=not args.no_bundle,
            base_dataset=args.base_dataset,
            resume=args.resume,
            limit_train_games=args.limit_train,
            limit_ood_games=args.limit_ood,
        )
    )
    print(json.dumps({k: v for k, v in stats.items() if k != "excluded_candidates"}, indent=2))
    return 0


def main_verify(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify dataset schema, image integrity, zero leakage, and tar bundle."
    )
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--bundle-path", type=Path, default=None)
    parser.add_argument("--skip-bundle", action="store_true")
    parser.add_argument(
        "--base-dataset", type=Path, help="Require every previously known image to retain its split and group"
    )
    parser.add_argument(
        "--no-scale-bounds", action="store_true", help="Skip min/max class count bounds (for small fixtures)"
    )
    args = parser.parse_args(argv)

    base_cfg = PipelineConfig.default()
    dataset_dir = args.dataset_dir.resolve() if args.dataset_dir else base_cfg.dataset_dir
    bundle_path = (
        None if args.skip_bundle else (args.bundle_path.resolve() if args.bundle_path else base_cfg.bundle_path)
    )

    report = verify_dataset(
        dataset_dir=dataset_dir,
        bundle_path=bundle_path,
        cfg=base_cfg,
        enforce_scale_bounds=not args.no_scale_bounds,
        base_dataset=args.base_dataset,
    )
    print(json.dumps(report.summary, indent=2))
    if report.warnings:
        print("\nWARNINGS:", file=sys.stderr)
        for w in report.warnings:
            print(f"  - {w}", file=sys.stderr)
    if not report.ok:
        print(f"\nVERIFICATION FAILED ({len(report.errors)} errors):", file=sys.stderr)
        for err in report.errors[:50]:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("\nImage, split and duplicate checks passed.")
    print("Archive verified." if bundle_path else "Archive check skipped.")
    return 0


def main_pack(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pack data/ml/dataset/ into data/ml/dataset_bundle.tar.")
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--bundle-path", type=Path, default=None)
    args = parser.parse_args(argv)

    base_cfg = PipelineConfig.default()
    dataset_dir = args.dataset_dir.resolve() if args.dataset_dir else base_cfg.dataset_dir
    bundle_path = args.bundle_path.resolve() if args.bundle_path else base_cfg.bundle_path
    file_count, size_bytes = pack_dataset_bundle(dataset_dir, bundle_path)
    print(f"Packed {file_count} files into {bundle_path} ({size_bytes / (1024 * 1024):.2f} MiB)")
    return 0
