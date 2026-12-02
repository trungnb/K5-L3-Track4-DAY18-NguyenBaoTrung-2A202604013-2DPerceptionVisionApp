"""Tests for strip utilities and prepared DenPAR + P-141 dataset invariants."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.strip_utils import (
    CLASS_NAMES,
    STRIP_H,
    STRIP_W,
    compose_strip_rgb,
    extract_strip_from_masks,
    rbl_to_class,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "dataset"
MANIFEST_PATH = REPO_ROOT / "docs" / "splits_manifest.json"


def test_rbl_to_class_boundaries() -> None:
    assert rbl_to_class(0.0) == "0_low"
    assert rbl_to_class(14.99) == "0_low"
    assert rbl_to_class(15.0) == "1_moderate"
    assert rbl_to_class(24.5) == "1_moderate"
    assert rbl_to_class(33.0) == "1_moderate"
    assert rbl_to_class(33.01) == "2_severe"
    assert rbl_to_class(80.0) == "2_severe"


def test_compose_strip_rgb_preserves_interdental_bone() -> None:
    gray = np.full((32, 32), 120, dtype=np.uint8)
    mask_a = np.zeros((32, 32), dtype=np.uint8)
    mask_b = np.zeros((32, 32), dtype=np.uint8)
    mask_a[:, :8] = 255
    mask_b[:, 24:] = 255

    rgb = compose_strip_rgb(gray, mask_a, mask_b, alpha=0.20)
    assert rgb.shape == (32, 32, 3)
    assert rgb.dtype == np.uint8

    # Interdental gap [8:24] must remain exact raw grayscale [120, 120, 120]
    gap = rgb[:, 8:24, :]
    assert np.all(gap == 120)

    # Tooth A tinted cyan (blue > red), Tooth B tinted amber (red > blue)
    assert rgb[0, 0, 2] > rgb[0, 0, 0]
    assert rgb[0, 28, 0] > rgb[0, 28, 2]


def test_extract_strip_from_masks_shape_and_flip() -> None:
    h, w = 900, 1100
    gray = np.zeros((h, w), dtype=np.uint8)
    # Put bright marker near top-left and darker near bottom
    gray[100:200, 300:700] = 200
    gray[700:800, 300:700] = 50

    mask_a = np.zeros((h, w), dtype=np.uint8)
    mask_b = np.zeros((h, w), dtype=np.uint8)
    mask_a[150:650, 300:430] = 255
    mask_b[150:650, 520:660] = 255

    crop_img, crop_a, crop_b, _ = extract_strip_from_masks(gray, mask_a, mask_b, flip_vertical=False)
    assert crop_img.shape == (STRIP_H, STRIP_W)
    assert crop_a.shape == (STRIP_H, STRIP_W)
    assert crop_b.shape == (STRIP_H, STRIP_W)
    assert crop_img[:250].mean() > crop_img[-250:].mean()

    crop_img_f, _, _, _ = extract_strip_from_masks(gray, mask_a, mask_b, flip_vertical=True)
    assert crop_img_f.shape == (STRIP_H, STRIP_W)
    assert crop_img_f[-250:].mean() > crop_img_f[:250].mean()


def test_prepared_dataset_and_manifest_invariants() -> None:
    if not MANIFEST_PATH.is_file() or not DATASET_DIR.is_dir():
        pytest.skip("Prepared dataset not generated yet")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["leakage_checks"]["testing_excluded"] is True
    assert manifest["leakage_checks"]["md5_overlap_across_splits"] == 0
    assert manifest["leakage_checks"]["film_overlap_across_splits"] == 0

    train_fids = set(manifest["film_splits"]["train"]["film_ids"])
    val_fids = set(manifest["film_splits"]["val"]["film_ids"])
    test_fids = set(manifest["film_splits"]["test"]["film_ids"])
    assert train_fids.isdisjoint(val_fids)
    assert train_fids.isdisjoint(test_fids)
    assert val_fids.isdisjoint(test_fids)

    # Verify zero Testing references in metadata CSV and filenames
    meta_df = pd.read_csv(DATASET_DIR / "cls_metadata.csv", dtype={"strip_id": str, "orig_split": str, "film_id": str})
    assert set(meta_df["orig_split"].unique()).issubset({"Training", "Validation"})
    assert not meta_df["strip_id"].str.contains("testing", case=False, na=False).any()
    assert set(meta_df["lab_split"].unique()) == {"train", "val", "test"}

    # Check MD5 disjointness of seg images across splits & valid YOLO polygons
    split_md5s: dict[str, set[str]] = {}
    for sp in ("train", "val", "test"):
        img_dir = DATASET_DIR / "seg" / "images" / sp
        lbl_dir = DATASET_DIR / "seg" / "labels" / sp
        imgs = sorted(img_dir.glob("*.jpg"))
        assert len(imgs) == manifest["film_splits"][sp]["count"]
        md5s: set[str] = set()
        for img_p in imgs:
            assert "testing" not in img_p.name.lower()
            md5s.add(hashlib.md5(img_p.read_bytes()).hexdigest())
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            assert lbl_p.is_file()
            lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) >= 1
            for ln in lines:
                parts = ln.split()
                assert parts[0] == "0"
                coords = [float(x) for x in parts[1:]]
                assert len(coords) >= 6 and len(coords) % 2 == 0
                assert all(0.0 <= c <= 1.0 for c in coords)
        split_md5s[sp] = md5s

    assert split_md5s["train"].isdisjoint(split_md5s["val"])
    assert split_md5s["train"].isdisjoint(split_md5s["test"])
    assert split_md5s["val"].isdisjoint(split_md5s["test"])

    # Verify cls_base oversampling vs untouched val/test
    r0_train_counts = {c: len(list((DATASET_DIR / "cls_r0" / "train" / c).glob("*.jpg"))) for c in CLASS_NAMES}
    base_train_counts = {c: len(list((DATASET_DIR / "cls_base" / "train" / c).glob("*.jpg"))) for c in CLASS_NAMES}
    assert base_train_counts["0_low"] == r0_train_counts["0_low"]
    assert base_train_counts["1_moderate"] == r0_train_counts["1_moderate"]
    assert base_train_counts["2_severe"] == max(r0_train_counts.values())

    for sp in ("val", "test"):
        for c in CLASS_NAMES:
            r0_files = sorted(p.name for p in (DATASET_DIR / "cls_r0" / sp / c).glob("*.jpg"))
            base_files = sorted(p.name for p in (DATASET_DIR / "cls_base" / sp / c).glob("*.jpg"))
            assert r0_files == base_files
