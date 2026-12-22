"""Offline unit tests for hygiene filtering, global deduplication, grouped splitting, HTML parsing, and verification."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from funkbild_dataset import config
from funkbild_dataset.bundle import pack_dataset_bundle
from funkbild_dataset.catalog import is_denylisted_steam_app
from funkbild_dataset.config import PipelineConfig
from funkbild_dataset.dedup import GlobalDeduplicator
from funkbild_dataset.hygiene import process_raw_image
from funkbild_dataset.models import CatalogClass, CatalogOodGame, DatasetCatalog, ManifestRecord, RawCandidate
from funkbild_dataset.scrapers.steam import parse_steam_homecontent_cards
from funkbild_dataset.split import split_class_grouped
from funkbild_dataset.verify import _check_global_phash_leakage, verify_dataset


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


def test_phash_verifier_matches_all_pairs_across_blocks() -> None:
    hashes = [0, 0x3F, 0x7F, 0xFFFFFFFFFFFFFFFF, 0x1234567890ABCDEF, 0, 0xFFFFFFFFFFFFFFFE]
    paths = [f"image-{i}" for i in range(len(hashes))]
    expected = []
    for i, first in enumerate(hashes):
        for j in range(i + 1, len(hashes)):
            distance = (first ^ hashes[j]).bit_count()
            if distance <= 6:
                expected.append((paths[i], paths[j], distance))
    for size in (1, 3, 10):
        hits = _check_global_phash_leakage(np.array(hashes, dtype=np.uint64), paths, 6, block_size=size)
        assert sorted(hits) == expected


def test_large_phash_check_finds_every_single_matching_band_and_reports_each_pair_once() -> None:
    hashes = np.random.default_rng(42).integers(0, 2**64, size=8192, dtype=np.uint64)
    paths = [f"image-{i}" for i in range(len(hashes))]
    # One differing bit per band except for one equal band, including the final 10-bit band.
    expected = []
    bits = [1 << (64 * j // 7) for j in range(7)]
    for i, equal in enumerate(bits):
        hashes[-1 - i] = hashes[i] ^ np.uint64(sum(bits) - equal)
        expected.append((paths[i], paths[-1 - i], 6))
    hashes[-8] = hashes[7]
    expected.append((paths[7], paths[-8], 0))
    hashes[-9] = hashes[8] ^ np.uint64(127)  # Seven differences in just the low band.
    actual = _check_global_phash_leakage(hashes, paths, 6, block_size=16)
    assert sorted(actual) == sorted(expected)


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

    # 4. Portrait phone captures work. Extremely narrow strips still fail.
    tall = _make_textured_image(400, 900, seed=3)
    assert process_raw_image(tall, _cand(), cfg).ok
    strip = _make_textured_image(400, 1100, seed=4)
    assert process_raw_image(strip, _cand(), cfg).rejection_reason == "bad_aspect_ratio"

    # 5. All-black / blank frame rejected
    blank_buf = io.BytesIO()
    Image.new("RGB", (640, 360), color=(4, 4, 4)).save(blank_buf, format="PNG")
    assert process_raw_image(blank_buf.getvalue(), _cand(), cfg).rejection_reason == "low_variance_blank"


def test_dark_playfields_pass_but_loading_screens_and_flat_colors_fail(tmp_path: Path) -> None:
    def accepted(image: Image.Image) -> bool:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return process_raw_image(buf.getvalue(), _cand(), PipelineConfig.default(tmp_path)).ok

    assert not accepted(Image.new("RGB", (640, 360), "red"))
    loading = Image.new("RGB", (640, 360), "black")
    ImageDraw.Draw(loading).rectangle((48, 295, 592, 320), fill="white")
    assert not accepted(loading)
    corner = Image.new("RGB", (640, 360), "black")
    ImageDraw.Draw(corner).rectangle((480, 250, 640, 360), fill="white")
    assert not accepted(corner)
    play = Image.new("RGB", (640, 360), "black")
    draw = ImageDraw.Draw(play)
    for x in range(80, 600, 160):
        for y in range(60, 350, 110):
            draw.ellipse((x - 30, y - 30, x + 30, y + 30), outline="white", width=6)
    assert accepted(play)


def test_reviewed_non_game_frame_cannot_return_under_another_title(tmp_path, monkeypatch) -> None:
    cfg = PipelineConfig.default(tmp_path)
    raw = _make_textured_image(640, 360, seed=81)
    image = process_raw_image(raw, _cand(), cfg).image
    assert image is not None
    monkeypatch.setattr(config, "NON_GAME_FRAME_IDS", frozenset([image.id]))
    dedup = GlobalDeduplicator()
    for candidate in (_cand(), _cand("other-title"), _cand("unknown", is_ood=True)):
        repeat = process_raw_image(raw, candidate, cfg).image
        assert repeat is not None
        assert dedup.try_add(repeat) == "non_game_frame"
    assert dedup.count == 0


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


def test_verify_and_bundle_end_to_end(tmp_path: Path, monkeypatch) -> None:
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
        assert all(m.mtime == 0 and not m.uname and not m.gname for m in tf)
    original = bundle_path.read_bytes()
    (ds_dir / "catalog.json").touch()
    pack_dataset_bundle(ds_dir, bundle_path)
    assert bundle_path.read_bytes() == original

    report = verify_dataset(ds_dir, bundle_path, cfg, enforce_scale_bounds=False)
    assert report.ok, f"Unexpected verification errors: {report.errors}"
    assert report.summary["phash_violations"] == 0

    with monkeypatch.context() as patch:
        patch.setattr(config, "NON_GAME_FRAME_IDS", frozenset([all_records[0].id]))
        report = verify_dataset(ds_dir, cfg=cfg, enforce_scale_bounds=False)
        assert not report.ok
        assert any("Excluded non-game frame" in error for error in report.errors)

    # A stale or corrupted archive can have exactly the right member names.
    with tarfile.open(bundle_path) as tf:
        image = next(member for member in tf if member.name.endswith(".jpg"))
    with bundle_path.open("r+b") as output:
        output.seek(image.offset_data)
        output.write(b"corrupt")
    report = verify_dataset(ds_dir, bundle_path, cfg, enforce_scale_bounds=False)
    assert not report.ok
    assert any("Archive content differs" in error for error in report.errors)

    catalog.classes[0].steamgriddb_id = 5363838
    catalog.ood_games[0].steamgriddb_id = 5363838
    catalog.ood_games[0].name = "Just Chatting"
    (ds_dir / "catalog.json").write_text(catalog.model_dump_json(), encoding="utf-8")
    report = verify_dataset(ds_dir, cfg=cfg, enforce_scale_bounds=False)
    assert not report.ok
    assert any("Duplicate SteamGridDB ID" in error for error in report.errors)
    assert any("Excluded catalog entry" in error for error in report.errors)


def test_downloads_refill_in_order_and_stop_at_target(tmp_path, monkeypatch) -> None:
    import asyncio
    from collections import Counter
    from dataclasses import replace

    from funkbild_dataset import pipeline
    from funkbild_dataset.models import GameSpec

    spec = GameSpec("counter-strike-2", "Counter-Strike 2", 730)
    cfg = replace(PipelineConfig.default(tmp_path), download_concurrency=2, target_per_class=6)
    candidates = [_cand(group_id=str(i)) for i in range(20)]
    images = [_make_textured_image(400, 225, seed=i) for i in range(7)]
    first_duplicate = asyncio.Event()
    refilled = asyncio.Event()
    started = set()
    rejected = Counter()

    async def download(http, candidate, config):
        i = int(candidate.group_id)
        started.add(i)
        if i == 0:
            await first_duplicate.wait()
        if i == 1:
            first_duplicate.set()
        if i == 5:
            # A slow download should not block the next request.
            await refilled.wait()
        if i == 6:
            refilled.set()
        if i >= 7:
            await asyncio.Event().wait()  # Speculative requests must be cancelled.
        result = process_raw_image(images[0 if i == 1 else i], candidate, config)
        return result.image, result.rejection_reason

    monkeypatch.setattr(pipeline, "_download_and_process_one", download)

    async def collect():
        return await asyncio.wait_for(
            pipeline._process_game_candidates(
                None, spec, candidates, GlobalDeduplicator(), tmp_path, cfg, rejected, []
            ),
            timeout=3,
        )

    accepted = asyncio.run(collect())
    assert [item.group_id for item in accepted] == ["0", "2", "3", "4", "5", "6"]
    assert rejected == {"duplicate_sha256": 1}
    assert max(started) <= 9


def test_extend_dataset_preserves_old_splits_and_registers_prior_images(tmp_path, monkeypatch) -> None:
    """An earlier test frame must never become training data, even under another label."""
    import asyncio
    from dataclasses import replace

    import pytest

    from funkbild_dataset import pipeline
    from funkbild_dataset.models import GameSpec

    base = tmp_path / "v1"
    cfg = replace(
        PipelineConfig.default(tmp_path),
        dataset_dir=base,
        min_per_class=3,
        target_per_class=6,
        min_classes=1,
        min_ood_games=0,
    )
    old = GameSpec("old", "Old", 111)
    new = GameSpec("another", "Another", 222, steamgriddb_id=333)
    specs = [old]
    images = {str(i): _make_textured_image(320, 180, 4000 + i) for i in range(20)}

    async def resolve(_http, _cfg):
        return specs, [], {}, []

    async def discover(_http, spec, _info, _cfg):
        def card(index: int, group: int) -> RawCandidate:
            return RawCandidate(
                spec.slug, spec.name, spec.steam_appid, False, "steam_community", f"author_{group}", str(index)
            )

        if spec is new:
            return [card(0, 100)] + [card(i, i) for i in range(13, 20)], 0
        return [card(i, i) for i in range(6)] + [card(6, 1)] + [card(i, i) for i in range(7, 13)], 0

    async def download(_self, url, **_kwargs):
        return images[url]

    monkeypatch.setattr(pipeline, "resolve_candidate_catalog", resolve)
    monkeypatch.setattr(pipeline, "collect_steam_candidates", discover)
    monkeypatch.setattr(pipeline.PoliteHttpClient, "get_bytes", download)
    asyncio.run(pipeline.run_dataset_pipeline(cfg, pack_bundle=False))

    def manifest(folder: Path) -> list[ManifestRecord]:
        return [
            ManifestRecord.model_validate_json(line)
            for line in (folder / "manifest.jsonl").read_text().splitlines()
        ]

    old_rows = manifest(base)
    assert len(old_rows) == 6
    specs.insert(0, new)
    expanded = replace(cfg, dataset_dir=tmp_path / "v2", target_per_class=12)
    process = pipeline._process_game_candidates
    processed = []

    async def interrupt_once(http, spec, *args):
        processed.append(spec.slug)
        if len(processed) == 2:
            raise RuntimeError("interrupted during second game")
        return await process(http, spec, *args)

    monkeypatch.setattr(pipeline, "_process_game_candidates", interrupt_once)
    with pytest.raises(ExceptionGroup) as error:
        asyncio.run(pipeline.run_dataset_pipeline(expanded, base_dataset=base))
    assert str(error.value.exceptions[0]) == "interrupted during second game"
    with pytest.raises(ValueError, match="matching collection"):
        changed = replace(expanded, target_per_class=14)
        asyncio.run(pipeline.run_dataset_pipeline(changed, base_dataset=base, resume=True))
    stats = asyncio.run(pipeline.run_dataset_pipeline(expanded, base_dataset=base, resume=True))
    assert processed == ["another", "old", "old"]
    assert not (expanded.dataset_dir / "_staging").exists()
    assert stats["rejections"]["duplicate_sha256"] == 1
    assert stats["num_classes"] == 2
    catalog = json.loads((expanded.dataset_dir / "catalog.json").read_text())
    assert catalog["classes"][0]["steamgriddb_id"] == 333
    new_rows = {r.id: r for r in manifest(expanded.dataset_dir)}
    for record in old_rows:
        assert new_rows[record.id] == record.model_copy(update={"class_index": 1})
    assert sum(r.group_id == "author_1" for r in new_rows.values()) == 1
    report = verify_dataset(expanded.dataset_dir, expanded.bundle_path, expanded, base_dataset=base)
    assert report.ok, report.errors
    assert report.summary["retained_base_splits"] == {"train": 4, "val": 1, "test": 1}
    assert manifest(base) == old_rows
    frozen = replace(expanded, only_new_games=True, dataset_dir=tmp_path / "new-only")
    with pytest.raises(ValueError, match="requires a base"):
        asyncio.run(pipeline.run_dataset_pipeline(frozen))
    asyncio.run(pipeline.run_dataset_pipeline(frozen, base_dataset=base, pack_bundle=False))
    frozen_rows = manifest(frozen.dataset_dir)
    assert {r.slug for r in frozen_rows} == {"old", "another"}
    assert {r.id for r in frozen_rows if r.slug == "old"} == {r.id for r in old_rows}
    changed = old_rows[0].model_copy(update={"group_id": "changed-author"})
    (base / "manifest.jsonl").write_text(changed.model_dump_json() + "\n")
    report = verify_dataset(expanded.dataset_dir, cfg=expanded, base_dataset=base)
    assert not report.ok and "reassigned base" in report.errors[0]
    with pytest.raises(ValueError, match="must differ"):
        asyncio.run(pipeline.run_dataset_pipeline(cfg, base_dataset=base))
    with pytest.raises(ValueError, match="nested"):
        asyncio.run(pipeline.run_dataset_pipeline(cfg, base_dataset=base / "_staging"))
