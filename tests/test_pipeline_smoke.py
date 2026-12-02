"""End-to-end smoke test for PerioVisionPipeline and Gradio run_inference."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.app import build_app, run_inference
from src.pipeline import PerioVisionPipeline
from src.strip_utils import CLASS_NAMES

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
SAMPLES_DIR = REPO_ROOT / "samples"


def test_pipeline_and_app_end_to_end() -> None:
    if not (MODELS_DIR / "seg_final.pt").is_file() or not (MODELS_DIR / "cls_final.pt").is_file():
        pytest.skip("Trained weights not present in models/")

    sample_files = sorted(SAMPLES_DIR.glob("*.jpg"))
    assert len(sample_files) >= 3

    pipe = PerioVisionPipeline(
        seg_weights=MODELS_DIR / "seg_final.pt",
        cls_weights=MODELS_DIR / "cls_final.pt",
        seg_conf_path=MODELS_DIR / "seg_conf.txt",
        cls_conf_path=MODELS_DIR / "cls_conf.txt",
    )
    ok, _ = pipe.weights_ready()
    assert ok

    arr = np.array(Image.open(sample_files[0]).convert("RGB"))
    jaw = "upper" if "upper" in sample_files[0].stem.lower() else "lower"
    res = pipe.predict_film(arr, jaw=jaw)

    assert res["annotated_image"].shape == arr.shape
    assert res["summary"]["n_teeth"] >= 2
    assert res["summary"]["n_septa"] >= 1
    assert len(res["septa"]) == res["summary"]["n_septa"]
    for s in res["septa"]:
        assert s["pred_class"] in CLASS_NAMES
        assert 0.0 <= s["max_prob"] <= 1.0

    # Verify Gradio app build & inference function
    demo = build_app()
    assert demo is not None
    ann, md, rows, gallery = run_inference(arr, "Hàm dưới (lower)", pipe.default_seg_conf, pipe.default_cls_conf)
    assert ann.shape == arr.shape
    assert "Kết luận toàn phim" in md
    assert len(rows) == res["summary"]["n_septa"]
    assert len(gallery) == res["summary"]["n_septa"]


def test_classify_strip_matches_file_path_channel_order() -> None:
    strip_path = REPO_ROOT / "dataset" / "cls_r0" / "test" / "2_severe" / "Validation_1205_2.jpg"
    if not strip_path.is_file() or not (MODELS_DIR / "cls_final.pt").is_file():
        pytest.skip("Strip test image or cls_final.pt not present")

    from ultralytics import YOLO

    pipe = PerioVisionPipeline(cls_weights=MODELS_DIR / "cls_final.pt")
    pipe._ensure_models()

    rgb_arr = np.array(Image.open(strip_path).convert("RGB"))
    got = pipe._classify_strip(rgb_arr)

    ref_res = YOLO(str(MODELS_DIR / "cls_final.pt")).predict(str(strip_path), imgsz=256, verbose=False)[0]
    ref_probs = {str(ref_res.names[i]): float(v) for i, v in enumerate(ref_res.probs.data.cpu().numpy())}

    max_diff = max(abs(got[c] - ref_probs[c]) for c in CLASS_NAMES)
    assert max_diff < 1e-4, f"RGB/BGR channel mismatch: max_diff={max_diff}"


def test_deduplicate_overlapping_teeth() -> None:
    m1 = np.zeros((100, 100), dtype=np.uint8)
    m1[10:80, 10:35] = 1
    m2 = np.zeros((100, 100), dtype=np.uint8)
    m2[15:75, 12:34] = 1  # heavily overlaps m1 (>45% of m2)
    m3 = np.zeros((100, 100), dtype=np.uint8)
    m3[10:80, 45:70] = 1

    raw_teeth = [
        {"mask": m1, "bbox": (10, 10, 34, 79), "cx": 22.0, "cy": 45.0, "width": 25.0, "conf": 0.90},
        {"mask": m2, "bbox": (12, 15, 33, 74), "cx": 22.5, "cy": 45.0, "width": 22.0, "conf": 0.55},
        {"mask": m3, "bbox": (45, 10, 69, 79), "cx": 57.0, "cy": 45.0, "width": 25.0, "conf": 0.85},
    ]
    kept = PerioVisionPipeline._deduplicate_teeth(raw_teeth, overlap_thresh=0.45)
    assert len(kept) == 2
    assert kept[0]["conf"] == pytest.approx(0.90)
    assert kept[1]["conf"] == pytest.approx(0.85)
    assert [t["tooth_idx"] for t in kept] == [1, 2]

    pairs = PerioVisionPipeline._pair_adjacent_teeth(kept)
    assert len(pairs) == 1

    # Vertically stacked split fragments in the same x-column must not form a fake septum
    stacked = [
        {"mask": m1, "bbox": (10, 10, 34, 40), "cx": 22.0, "cy": 25.0, "width": 25.0, "conf": 0.90, "tooth_idx": 1},
        {"mask": m2, "bbox": (12, 50, 33, 80), "cx": 23.0, "cy": 65.0, "width": 22.0, "conf": 0.80, "tooth_idx": 2},
    ]
    assert PerioVisionPipeline._pair_adjacent_teeth(stacked) == []
