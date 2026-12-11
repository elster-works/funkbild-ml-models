"""Offline unit tests for hygiene filtering, global deduplication, grouped splitting, HTML parsing, and verification."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from alloy_dataset.bundle import pack_dataset_bundle
from alloy_dataset.catalog import is_denylisted_steam_app
from alloy_dataset.config import PipelineConfig
from alloy_dataset.dedup import GlobalDeduplicator
from alloy_dataset.hygiene import process_raw_image
from alloy_dataset.models import CatalogClass, CatalogOodGame, DatasetCatalog, ManifestRecord, RawCandidate
from alloy_dataset.scrapers.steam import parse_steam_homecontent_cards
from alloy_dataset.split import split_class_grouped
from alloy_dataset.verify import verify_dataset


def _make_textured_image(
    width: int,
    height: int,
    seed: int,
    fmt: str = "PNG",
) -> bytes:
    """Create a deterministic high-variance synthetic image with distinct frequency patterns."""
    rng = np.random.default_rng(seed)
    # Combine low-frequency gradients/blocks with noise so distinct seeds yield distant pHashes
    gx = np.linspace(0, 2 * np.pi * (1 + (seed % 5)), width, dtype=np.float32)
    gy = np.linspace(0, 2 * np.pi * (1 + ((seed // 5) % 5)), height, dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)
    phase = (seed * 0.73) % (2 * np.pi)
    r = (127.5 + 90.0 * np.sin(xx + phase) * np.cos(yy * 0.7)).clip(0, 255)
    g = (127.5 + 90.0 * np.cos(xx * 0.5 - phase) * np.sin(yy + seed)).clip(0, 255)
    b = rng.integers(0, 256, size=(height, width), dtype=np.int32).astype(np.float32)
    # Add random rectangles so DCT pHash varies sharply per seed
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    for _ in range(12):
        x0 = int(rng.integers(0, max(1, width - 40)))
        y0 = int(rng.integers(0, max(1, height - 40)))
        bw = int(rng.integers(20, max(21, width // 3)))
        bh = int(rng.integers(20, max(21, height // 3)))
        arr[y0 : y0 + bh, x0 : x0 + bw] = rng.integers(0, 256, size=3, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


def _cand(slug: str = "counter-strike-2", group_id: str = "author_1", is_ood: bool = False) -> RawCandidate:
    return RawCandidate(
        slug=slug,
        name="Counter-Strike 2" if not is_ood else "Hades",
        steam_appid=730 if not is_ood else 1145360,
        is_ood=is_ood,
        source="steam_community",
        group_id=group_id,
        url="https://example.invalid/img.jpg",
    )


def test_denylist_filters_utilities_and_non_games() -> None:
    assert is_denylisted_steam_app(431960, "Wallpaper Engine", "game") is not None
    assert is_denylisted_steam_app(993090, "Lossless Scaling", "game") is not None
    assert is_denylisted_steam_app(3240220, "Grand Theft Auto V Enhanced", "game") is not None
    assert is_denylisted_steam_app(999999, "Some Game Soundtrack", "music") is not None
    assert is_denylisted_steam_app(999998, "Some Dedicated Server", "game") is not None
    assert is_denylisted_steam_app(730, "Counter-Strike 2", "game") is None


def test_hygiene_accepts_clean_and_rejects_bad_images(tmp_path: Path) -> None:
    cfg = PipelineConfig(repo_root=tmp_path, dataset_dir=tmp_path / "ds", bundle_path=tmp_path / "b.tar")

    # 1. Valid 16:9 image downscales cleanly to 512x288 RGB JPEG
    good_bytes = _make_textured_image(1280, 720, seed=1)
    out = process_raw_image(good_bytes, _cand(), cfg)
    assert out.ok and out.image is not None
    assert out.image.width == 512
    assert out.image.height == 288
    assert len(out.image.id) == 16
    assert len(out.image.phash_hex) == 16

    # 2. Corrupt bytes rejected
    assert process_raw_image(b"not an image", _cand(), cfg).rejection_reason == "corrupt_image"

    # 3. Too small pre-resize rejected
    small = _make_textured_image(300, 170, seed=2)
    assert process_raw_image(small, _cand(), cfg).rejection_reason == "too_small_pre_resize"

    # 4. Vertical portrait aspect ratio (< 0.8) rejected
    tall = _make_textured_image(400, 900, seed=3)
    assert process_raw_image(tall, _cand(), cfg).rejection_reason == "bad_aspect_ratio"

    # 5. All-black / blank frame rejected
    blank_buf = io.BytesIO()
    Image.new("RGB", (640, 360), color=(4, 4, 4)).save(blank_buf, format="PNG")
    assert process_raw_image(blank_buf.getvalue(), _cand(), cfg).rejection_reason == "low_variance_blank"


def test_global_deduplicator_catches_exact_and_near_duplicates(tmp_path: Path) -> None:
    cfg = PipelineConfig(repo_root=tmp_path, dataset_dir=tmp_path / "ds", bundle_path=tmp_path / "b.tar")
    dedup = GlobalDeduplicator(max_hamming=6)

    raw_a = _make_textured_image(640, 360, seed=42)
    img_a = process_raw_image(raw_a, _cand(), cfg).image
    assert img_a is not None
    assert dedup.try_add(img_a) is None

    # Exact duplicate rejected
    img_a_dup = process_raw_image(raw_a, _cand(slug="other-game"), cfg).image
    assert img_a_dup is not None
    assert dedup.try_add(img_a_dup) == "duplicate_sha256"

    # Slight brightness/re-encode tweak triggers pHash near-duplicate rejection
    with Image.open(io.BytesIO(raw_a)) as im:
        arr = np.asarray(im, dtype=np.int16)
        arr = np.clip(arr + 4, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
    img_near = process_raw_image(buf.getvalue(), _cand(slug="other-game"), cfg).image
    assert img_near is not None
    assert dedup.try_add(img_near) == "duplicate_phash"

    # Visually distinct image accepted
    img_b = process_raw_image(_make_textured_image(640, 360, seed=999), _cand(), cfg).image
    assert img_b is not None
    assert dedup.try_add(img_b) is None
    assert dedup.count == 2


def test_grouped_split_preserves_group_disjointness_and_ratios(tmp_path: Path) -> None:
    cfg = PipelineConfig(repo_root=tmp_path, dataset_dir=tmp_path / "ds", bundle_path=tmp_path / "b.tar")
    items = []
    for i in range(100):
        # 25 distinct groups of 4 images each
        gid = f"steam_author_{i // 4}"
        out = process_raw_image(_make_textured_image(480, 270, seed=1000 + i), _cand(group_id=gid), cfg)
        assert out.ok and out.image is not None
        items.append(out.image)

    splits = split_class_grouped(items, "counter-strike-2", cfg)
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 100
    assert 72 <= len(splits["train"]) <= 88
    assert 6 <= len(splits["val"]) <= 14
    assert 6 <= len(splits["test"]) <= 14

    g_train = {x.group_id for x in splits["train"]}
    g_val = {x.group_id for x in splits["val"]}
    g_test = {x.group_id for x in splits["test"]}
    assert not (g_train & g_val)
    assert not (g_train & g_test)
    assert not (g_val & g_test)


def test_steam_html_parser_extracts_screenshot_cards_and_author() -> None:
    sample_html = """
    <div class="apphub_Card modalContentLink interactable ugc" data-publishedfileid="3457406121">
      <div class="apphub_CardContentType">Screenshot</div>
      <img class="apphub_CardContentPreviewImage"
           src="https://images.steamusercontent.com/ugc/23188016140367649/12487E9C306101BBA0ECC091D61502E1DCCE2B1E/?imw=1024&letterbox=false"
           width="1024" height="576" />
      <div class="apphub_friend_block" data-miniprofile="1040228279"></div>
    </div>
    <div class="apphub_Card modalContentLink interactable ugc" data-publishedfileid="999999">
      <div class="apphub_CardContentType">Artwork</div>
      <img class="apphub_CardContentPreviewImage"
           src="https://images.steamusercontent.com/ugc/111/AAAA/?imw=1024"
           width="1024" height="576" />
    </div>
    """
    cards = parse_steam_homecontent_cards(sample_html, target_width=640)
    assert len(cards) == 1
    assert cards[0].published_file_id == "3457406121"
    assert cards[0].author_id == "mp_1040228279"
    assert "imw=640" in cards[0].image_url
    assert "letterbox=false" in cards[0].image_url


def test_verify_and_bundle_end_to_end(tmp_path: Path) -> None:
    ds_dir = tmp_path / "dataset"
    bundle_path = tmp_path / "dataset_bundle.tar"
    cfg = PipelineConfig(repo_root=tmp_path, dataset_dir=ds_dir, bundle_path=bundle_path)
    dedup = GlobalDeduplicator(max_hamming=6)

    (ds_dir / "images" / "counter-strike-2").mkdir(parents=True)
    (ds_dir / "ood_images" / "hades").mkdir(parents=True)
    (ds_dir / "splits").mkdir(parents=True)

    train_items = []
    seed = 5000
    while len(train_items) < 20:
        seed += 1
        gid = f"steam_author_{len(train_items) // 2}"
        out = process_raw_image(_make_textured_image(640, 360, seed=seed), _cand("counter-strike-2", gid), cfg)
        assert out.ok and out.image is not None
        if dedup.try_add(out.image) is None:
            train_items.append(out.image)

    ood_items = []
    while len(ood_items) < 4:
        seed += 1
        out = process_raw_image(
            _make_textured_image(640, 360, seed=seed),
            _cand("hades", f"steam_author_ood_{len(ood_items)}", is_ood=True),
            cfg,
        )
        assert out.ok and out.image is not None
        if dedup.try_add(out.image) is None:
            ood_items.append(out.image)

    splits = split_class_grouped(train_items, "counter-strike-2", cfg)
    all_records: list[ManifestRecord] = []
    split_recs: dict[str, list[ManifestRecord]] = {"train": [], "val": [], "test": [], "ood": []}

    for split_name in ("train", "val", "test"):
        for it in splits[split_name]:
            rel = f"images/counter-strike-2/{it.id}.jpg"
            (ds_dir / rel).write_bytes(it.jpeg_bytes)
            rec = ManifestRecord(
                id=it.id,
                rel_path=rel,
                slug="counter-strike-2",
                name="Counter-Strike 2",
                class_index=0,
                steam_appid=730,
                source="steam_community",
                group_id=it.group_id,
                width=it.width,
                height=it.height,
                phash=it.phash_hex,
                split=split_name,
            )
            split_recs[split_name].append(rec)
            all_records.append(rec)

    for it in ood_items:
        rel = f"ood_images/hades/{it.id}.jpg"
        (ds_dir / rel).write_bytes(it.jpeg_bytes)
        rec = ManifestRecord(
            id=it.id,
            rel_path=rel,
            slug="hades",
            name="Hades",
            class_index=-1,
            steam_appid=1145360,
            source="steam_community",
            group_id=it.group_id,
            width=it.width,
            height=it.height,
            phash=it.phash_hex,
            split="ood",
        )
        split_recs["ood"].append(rec)
        all_records.append(rec)

    catalog = DatasetCatalog(
        version=1,
        created_at="2026-12-10T17:00:00Z",
        classes=[
            CatalogClass(
                index=0,
                slug="counter-strike-2",
                name="Counter-Strike 2",
                steam_appid=730,
                aliases=["CS2"],
                source_counts={"steam_community": 20},
            )
        ],
        ood_games=[CatalogOodGame(slug="hades", name="Hades", steam_appid=1145360, count=4)],
    )
    (ds_dir / "catalog.json").write_text(catalog.model_dump_json(indent=2), encoding="utf-8")
    (ds_dir / "stats.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
    for sname, recs in split_recs.items():
        (ds_dir / "splits" / f"{sname}.jsonl").write_text(
            "\n".join(r.model_dump_json() for r in recs) + "\n", encoding="utf-8"
        )
    (ds_dir / "manifest.jsonl").write_text(
        "\n".join(r.model_dump_json() for r in all_records) + "\n", encoding="utf-8"
    )

    file_count, size_bytes = pack_dataset_bundle(ds_dir, bundle_path)
    assert file_count == 7 + 24
    assert size_bytes > 0
    with tarfile.open(bundle_path, "r") as tf:
        assert "catalog.json" in tf.getnames()
        assert "splits/ood.jsonl" in tf.getnames()

    report = verify_dataset(ds_dir, bundle_path, cfg, enforce_scale_bounds=False)
    assert report.ok, f"Unexpected verification errors: {report.errors}"
    assert report.summary["phash_violations"] == 0
