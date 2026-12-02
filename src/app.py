"""Gradio web app for 2-stage periodontal bone loss (%RBL) screening on DenPAR radiographs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import (  # noqa: E402
    PerioVisionPipeline,
    format_septa_rows,
    format_summary_markdown,
)

SAMPLES_DIR = REPO_ROOT / "samples"
_PIPELINE = PerioVisionPipeline(
    seg_weights=REPO_ROOT / "models" / "seg_final.pt",
    cls_weights=REPO_ROOT / "models" / "cls_final.pt",
    seg_conf_path=REPO_ROOT / "models" / "seg_conf.txt",
    cls_conf_path=REPO_ROOT / "models" / "cls_conf.txt",
)


def _discover_examples() -> list[list]:
    if not SAMPLES_DIR.is_dir():
        return []
    examples: list[list] = []
    for p in sorted(SAMPLES_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            jaw = "Hàm trên (upper)" if "upper" in p.stem.lower() else "Hàm dưới (lower)"
            examples.append([str(p), jaw])
    return examples


def run_inference(image: np.ndarray | None, jaw_choice: str, seg_conf: float, cls_conf: float):
    if image is None:
        return None, "Vui lòng chọn hoặc tải lên một phim X-quang cận chóp.", [], []

    ready, msg = _PIPELINE.weights_ready()
    if not ready:
        return image, f"**Chưa có trọng số mô hình:** {msg}", [], []

    jaw = "upper" if "upper" in jaw_choice else "lower"
    res = _PIPELINE.predict_film(image, jaw=jaw, seg_conf=seg_conf, cls_conf=cls_conf)
    return (
        res["annotated_image"],
        format_summary_markdown(res),
        format_septa_rows(res),
        res["strip_gallery"],
    )


def build_app() -> gr.Blocks:
    examples = _discover_examples()
    with gr.Blocks(title="PerioVision 2-Stage · Lab Day 18") as demo:
        gr.Markdown(
            "# PerioVision 2-Stage: Tách răng & Phân loại mức tiêu xương kẽ răng (%RBL)\n"
            "Hệ thống 2 tầng Ultralytics: **Stage 1** tách từng răng (`YOLO-seg`) → cắt vùng vách kẽ răng "
            "→ **Stage 2** phân 3 mức `%RBL` (`<15%`, `15–33%`, `>33%`) và gắn cờ các ca gần ngưỡng cần bác sĩ xem lại."
        )
        with gr.Row():
            with gr.Column(scale=1):
                in_img = gr.Image(label="Phim X-quang cận chóp", type="numpy")
                jaw_radio = gr.Radio(
                    choices=["Hàm dưới (lower)", "Hàm trên (upper)"],
                    value="Hàm dưới (lower)",
                    label="Vùng hàm (lật dọc chuẩn hoá cho hàm trên)",
                )
                seg_slider = gr.Slider(
                    minimum=0.10,
                    maximum=0.80,
                    step=0.05,
                    value=_PIPELINE.default_seg_conf,
                    label="Ngưỡng tin cậy Stage 1 (seg_conf)",
                )
                cls_slider = gr.Slider(
                    minimum=0.35,
                    maximum=0.90,
                    step=0.05,
                    value=_PIPELINE.default_cls_conf,
                    label="Ngưỡng gắn cờ bác sĩ xem Stage 2 (cls_conf)",
                )
                run_btn = gr.Button("Phân tích phim", variant="primary")
            with gr.Column(scale=1):
                out_img = gr.Image(label="Kết quả tách răng & cảnh báo từng vách", type="numpy")
                out_md = gr.Markdown("Tải ảnh lên và nhấn **Phân tích phim**.")

        out_table = gr.Dataframe(
            headers=["Vách", "Cặp răng", "Dự đoán %RBL", "P(<15%)", "P(15-33%)", "P(>33%)", "Margin (p1-p2)", "Trạng thái"],
            label="Chi tiết từng vách kẽ răng",
            interactive=False,
        )
        out_gallery = gr.Gallery(label="Dải vách kẽ răng đưa vào Stage 2", columns=4, height=260)

        if examples:
            gr.Examples(
                examples=examples,
                inputs=[in_img, jaw_radio],
                label="Phim mẫu kiểm thử nhanh",
            )

        run_btn.click(
            fn=run_inference,
            inputs=[in_img, jaw_radio, seg_slider, cls_slider],
            outputs=[out_img, out_md, out_table, out_gallery],
        )
    return demo


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PerioVision 2-Stage Gradio app.")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    demo = build_app()
    demo.launch(server_name=args.server_name, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
