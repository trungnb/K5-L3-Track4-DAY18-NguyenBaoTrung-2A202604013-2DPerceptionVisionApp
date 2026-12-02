"""Two-stage periodontal bone loss (%RBL) inference pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.strip_utils import (
    CLASS_LABELS_VI,
    CLASS_NAMES,
    compose_strip_rgb,
    extract_strip_from_masks,
    to_grayscale_2d,
)

DEFAULT_SEG_CONF = 0.25
DEFAULT_CLS_CONF = 0.55

SEVERITY_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "0_low": (34, 197, 94),       # green
    "1_moderate": (245, 158, 11), # amber
    "2_severe": (239, 68, 68),    # red
}

TOOTH_PALETTE_RGB: list[tuple[int, int, int]] = [
    (56, 189, 248),
    (251, 191, 36),
    (52, 211, 153),
    (167, 139, 250),
    (244, 114, 182),
]


def read_threshold_file(path: str | Path, default: float) -> float:
    p = Path(path)
    if p.is_file():
        try:
            return float(p.read_text(encoding="utf-8").strip().splitlines()[0])
        except (ValueError, IndexError):
            return default
    return default


class PerioVisionPipeline:
    """Two-stage tooth segmentation + interdental %RBL severity classification."""

    def __init__(
        self,
        seg_weights: str | Path = "models/seg_final.pt",
        cls_weights: str | Path = "models/cls_final.pt",
        seg_conf_path: str | Path = "models/seg_conf.txt",
        cls_conf_path: str | Path = "models/cls_conf.txt",
        margin_thresh: float = 0.15,
    ) -> None:
        self.seg_weights = Path(seg_weights)
        self.cls_weights = Path(cls_weights)
        self.seg_conf_path = Path(seg_conf_path)
        self.cls_conf_path = Path(cls_conf_path)
        self.default_seg_conf = read_threshold_file(self.seg_conf_path, DEFAULT_SEG_CONF)
        self.default_cls_conf = read_threshold_file(self.cls_conf_path, DEFAULT_CLS_CONF)
        self.margin_thresh = float(margin_thresh)
        self._seg_model: Any = None
        self._cls_model: Any = None

    def weights_ready(self) -> tuple[bool, str]:
        missing = [str(p) for p in (self.seg_weights, self.cls_weights) if not p.is_file()]
        if missing:
            return False, f"Chưa tìm thấy weights: {', '.join(missing)}. Cần hoàn tất train trên Colab và đặt file vào models/."
        return True, "OK"

    def _ensure_models(self) -> None:
        ok, msg = self.weights_ready()
        if not ok:
            raise FileNotFoundError(msg)
        if self._seg_model is None or self._cls_model is None:
            from ultralytics import YOLO

            if self._seg_model is None:
                self._seg_model = YOLO(str(self.seg_weights))
            if self._cls_model is None:
                self._cls_model = YOLO(str(self.cls_weights))

    @staticmethod
    def _deduplicate_teeth(
        teeth: list[dict[str, Any]], overlap_thresh: float = 0.45
    ) -> list[dict[str, Any]]:
        """Suppress overlapping duplicate tooth masks by confidence, keeping left-to-right order."""
        if len(teeth) <= 1:
            for idx, t in enumerate(teeth, start=1):
                t["tooth_idx"] = idx
            return list(teeth)

        by_conf = sorted(teeth, key=lambda t: t["conf"], reverse=True)
        kept: list[dict[str, Any]] = []
        for cand in by_conf:
            c_mask = cand["mask"] > 0
            c_area = int(c_mask.sum())
            if c_area == 0:
                continue
            is_dup = False
            for prev in kept:
                p_mask = prev["mask"] > 0
                inter = int(np.logical_and(c_mask, p_mask).sum())
                if inter == 0:
                    continue
                min_area = min(c_area, int(p_mask.sum()))
                if min_area > 0 and (inter / float(min_area)) > overlap_thresh:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(cand)

        kept.sort(key=lambda t: t["cx"])
        for idx, t in enumerate(kept, start=1):
            t["tooth_idx"] = idx
        return kept

    @staticmethod
    def _extract_teeth(seg_res: Any, width: int, height: int) -> list[dict[str, Any]]:
        if seg_res.masks is None or seg_res.boxes is None or len(seg_res.boxes) == 0:
            return []
        masks_data = seg_res.masks.data.cpu().numpy()
        confs = seg_res.boxes.conf.cpu().numpy()
        teeth: list[dict[str, Any]] = []
        for idx in range(len(masks_data)):
            raw_m = masks_data[idx]
            if raw_m.shape[0] != height or raw_m.shape[1] != width:
                raw_m = cv2.resize(raw_m, (width, height), interpolation=cv2.INTER_NEAREST)
            bin_m = (raw_m > 0.5).astype(np.uint8)
            ys, xs = np.where(bin_m > 0)
            if len(xs) < 25:
                continue
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            teeth.append(
                {
                    "mask": bin_m,
                    "bbox": (x1, y1, x2, y2),
                    "cx": float(xs.mean()),
                    "cy": float(ys.mean()),
                    "width": float(max(1, x2 - x1)),
                    "conf": float(confs[idx]),
                }
            )
        return PerioVisionPipeline._deduplicate_teeth(teeth)

    @staticmethod
    def _pair_adjacent_teeth(teeth: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        if len(teeth) < 2:
            return []
        mean_w = float(np.mean([t["width"] for t in teeth]))
        max_gap = 1.2 * mean_w
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for i in range(len(teeth) - 1):
            left = teeth[i]
            right = teeth[i + 1]
            cx_dist = float(right["cx"] - left["cx"])
            min_w = float(min(left["width"], right["width"]))
            # Skip vertically stacked / split fragments sharing the same horizontal column
            if cx_dist < 0.45 * min_w:
                continue
            gap = max(0.0, float(right["bbox"][0] - left["bbox"][2]))
            if gap <= max_gap:
                pairs.append((left, right))
        return pairs

    def _classify_strip(self, strip_rgb: np.ndarray) -> dict[str, float]:
        # Ultralytics interprets numpy arrays as BGR (OpenCV convention), so convert RGB -> BGR.
        strip_bgr = strip_rgb[:, :, ::-1].copy()
        res = self._cls_model.predict(strip_bgr, imgsz=256, verbose=False)[0]
        raw_probs = res.probs.data.cpu().numpy()
        names = res.names
        prob_map = {cls_name: 0.0 for cls_name in CLASS_NAMES}
        for i, p in enumerate(raw_probs):
            cname = str(names[i]) if isinstance(names, dict) else str(names[i])
            if cname in prob_map:
                prob_map[cname] = float(p)
        return prob_map

    @staticmethod
    def _render_overlay(
        base_rgb: np.ndarray,
        teeth: list[dict[str, Any]],
        septa: list[dict[str, Any]],
        jaw: str,
    ) -> np.ndarray:
        canvas = base_rgb.copy().astype(np.float32)
        h, w = canvas.shape[:2]

        for idx, t in enumerate(teeth):
            color = np.array(TOOTH_PALETTE_RGB[idx % len(TOOTH_PALETTE_RGB)], dtype=np.float32)
            m = t["mask"] > 0
            canvas[m] = 0.78 * canvas[m] + 0.22 * color

        out = np.clip(np.round(canvas), 0, 255).astype(np.uint8)

        for idx, t in enumerate(teeth):
            color = TOOTH_PALETTE_RGB[idx % len(TOOTH_PALETTE_RGB)]
            contours, _ = cv2.findContours(t["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, color, 2)
            cx, cy = int(round(t["cx"])), int(round(t["cy"]))
            label = f"T{t['tooth_idx']}"
            cv2.putText(out, label, (max(4, cx - 14), max(20, cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, label, (max(4, cx - 14), max(20, cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        for s in septa:
            color = SEVERITY_COLORS_RGB[s["pred_class"]]
            ta = teeth[s["left_tooth_idx"] - 1]
            tb = teeth[s["right_tooth_idx"] - 1]
            mx = int(round(0.5 * (ta["cx"] + tb["cx"])))
            y_top = max(24, min(ta["bbox"][1], tb["bbox"][1]))
            y_bot = min(h - 24, max(ta["bbox"][3], tb["bbox"][3]))
            cv2.line(out, (mx, y_top), (mx, y_bot), color, 3 if s["needs_review"] else 2, cv2.LINE_AA)

            tag = f"V{s['septum_idx']}:{s['pred_short']}{'?' if s['needs_review'] else ''}"
            tx = max(6, min(w - 110, mx - 35))
            ty = max(24, y_top - 8)
            cv2.rectangle(out, (tx - 3, ty - 16), (tx + len(tag) * 9 + 4, ty + 4), (15, 23, 42), -1)
            cv2.rectangle(out, (tx - 3, ty - 16), (tx + len(tag) * 9 + 4, ty + 4), color, 1)
            cv2.putText(out, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        return out

    def predict_film(
        self,
        image_rgb: np.ndarray,
        jaw: str = "lower",
        seg_conf: float | None = None,
        cls_conf: float | None = None,
    ) -> dict[str, Any]:
        """Run Stage 1 tooth segmentation + Stage 2 septum %RBL classification on one film."""
        self._ensure_models()
        eff_seg_conf = self.default_seg_conf if seg_conf is None else float(seg_conf)
        eff_cls_conf = self.default_cls_conf if cls_conf is None else float(cls_conf)

        arr = np.asarray(image_rgb)
        if arr.ndim == 2:
            rgb = np.stack([arr, arr, arr], axis=-1).astype(np.uint8)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            rgb = arr[:, :, :3].astype(np.uint8)
        else:
            raise ValueError(f"Unsupported image shape: {arr.shape}")

        h, w = rgb.shape[:2]
        if h > 1400 or h < 450:
            target_h = 886
            target_w = max(64, int(round(w * (target_h / float(h)))))
            rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA if h > target_h else cv2.INTER_LINEAR)
            h, w = rgb.shape[:2]
        gray = to_grayscale_2d(rgb)

        # Ultralytics expects BGR numpy arrays; convert RGB -> BGR to match disk-loaded images.
        bgr = rgb[:, :, ::-1].copy()
        seg_res = self._seg_model.predict(bgr, conf=eff_seg_conf, imgsz=640, retina_masks=True, verbose=False)[0]
        teeth = self._extract_teeth(seg_res, w, h)
        pairs = self._pair_adjacent_teeth(teeth)

        septa: list[dict[str, Any]] = []
        strip_gallery: list[tuple[np.ndarray, str]] = []
        counts = {c: 0 for c in CLASS_NAMES}
        n_needs_review = 0

        for s_idx, (ta, tb) in enumerate(pairs, start=1):
            crop_img, crop_a, crop_b, _ = extract_strip_from_masks(
                gray,
                ta["mask"] * 255,
                tb["mask"] * 255,
                flip_vertical=(jaw == "upper"),
            )
            strip_rgb = compose_strip_rgb(crop_img, crop_a, crop_b, alpha=0.20)
            prob_map = self._classify_strip(strip_rgb)

            ordered = sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)
            pred_class, max_prob = ordered[0]
            second_prob = ordered[1][1]
            margin = float(max_prob - second_prob)
            needs_review = bool((max_prob < eff_cls_conf) or (margin < self.margin_thresh))

            counts[pred_class] += 1
            if needs_review:
                n_needs_review += 1

            short_map = {"0_low": "<15%", "1_moderate": "15-33%", "2_severe": ">33%"}
            septa.append(
                {
                    "septum_idx": s_idx,
                    "pair_label": f"T{ta['tooth_idx']}-T{tb['tooth_idx']}",
                    "left_tooth_idx": ta["tooth_idx"],
                    "right_tooth_idx": tb["tooth_idx"],
                    "pred_class": pred_class,
                    "pred_label_vi": CLASS_LABELS_VI[pred_class],
                    "pred_short": short_map[pred_class],
                    "p_low": round(prob_map["0_low"], 4),
                    "p_moderate": round(prob_map["1_moderate"], 4),
                    "p_severe": round(prob_map["2_severe"], 4),
                    "max_prob": round(max_prob, 4),
                    "margin": round(margin, 4),
                    "needs_review": needs_review,
                }
            )
            flag_txt = " | CẦN BÁC SĨ XEM" if needs_review else ""
            cap = f"V{s_idx} (T{ta['tooth_idx']}-T{tb['tooth_idx']}): {CLASS_LABELS_VI[pred_class]} ({max_prob:.0%}{flag_txt})"
            strip_gallery.append((strip_rgb, cap))

        if len(septa) == 0:
            alert = "Chưa phát hiện đủ cặp răng kề nhau để đánh giá vách kẽ răng"
        elif counts["2_severe"] > 0:
            alert = "Cảnh báo tiêu xương nặng (> 33%)"
        elif counts["1_moderate"] > 0:
            alert = "Theo dõi tiêu xương trung bình (15–33%)"
        else:
            alert = "Nhẹ (< 15%)"

        if n_needs_review > 0 and len(septa) > 0:
            alert += f" · Có {n_needs_review} vách cần bác sĩ xem lại"

        annotated = self._render_overlay(rgb, teeth, septa, jaw)
        summary = {
            "jaw": jaw,
            "n_teeth": len(teeth),
            "n_septa": len(septa),
            "counts": counts,
            "n_needs_review": n_needs_review,
            "overall_alert": alert,
            "seg_conf": eff_seg_conf,
            "cls_conf": eff_cls_conf,
        }
        return {
            "annotated_image": annotated,
            "summary": summary,
            "septa": septa,
            "strip_gallery": strip_gallery,
        }


def format_summary_markdown(result: dict[str, Any]) -> str:
    s = result["summary"]
    c = s["counts"]
    jaw_vi = "Hàm trên (Upper)" if s["jaw"] == "upper" else "Hàm dưới (Lower)"
    return (
        f"### Kết luận toàn phim: {s['overall_alert']}\n\n"
        f"- **Vùng hàm:** {jaw_vi} · **Số răng tách được:** `{s['n_teeth']}` · **Số vách kẽ răng:** `{s['n_septa']}`\n"
        f"- **Phân bố mức tiêu xương (%RBL):** "
        f"Nhẹ (`<15%`): **{c['0_low']}** · "
        f"Trung bình (`15–33%`): **{c['1_moderate']}** · "
        f"Nặng (`>33%`): **{c['2_severe']}**\n"
        f"- **Vách gắn cờ cần bác sĩ xem (gần ngưỡng / tin cậy thấp):** **{s['n_needs_review']}**\n"
        f"- **Ngưỡng áp dụng:** `seg_conf={s['seg_conf']:.2f}`, `cls_conf={s['cls_conf']:.2f}`"
    )


def format_septa_rows(result: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for s in result["septa"]:
        rows.append(
            [
                f"V{s['septum_idx']}",
                s["pair_label"],
                s["pred_label_vi"],
                f"{s['p_low']:.2f}",
                f"{s['p_moderate']:.2f}",
                f"{s['p_severe']:.2f}",
                f"{s['margin']:.2f}",
                "Cần bác sĩ xem" if s["needs_review"] else "Đạt ngưỡng",
            ]
        )
    return rows
