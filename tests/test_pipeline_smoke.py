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
