"""Shared constants and strip geometry/composition helpers for Day 18 PerioVision."""
from __future__ import annotations

import numpy as np

CLASS_NAMES: list[str] = ["0_low", "1_moderate", "2_severe"]
CLASS_LABELS_VI: dict[str, str] = {
    "0_low": "Nhẹ (< 15%)",
    "1_moderate": "Trung bình (15–33%)",
    "2_severe": "Nặng (> 33%)",
}

STRIP_W: int = 448
STRIP_H: int = 704


def rbl_to_class(rbl: float) -> str:
    """Map %RBL severity score to one of the three KR2 classes."""
    val = float(rbl)
    if val < 15.0:
        return "0_low"
    if val <= 33.0:
        return "1_moderate"
    return "2_severe"


def to_grayscale_2d(img: np.ndarray) -> np.ndarray:
    """Convert an RGB or grayscale image array to 2D uint8 grayscale."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        return arr.astype(np.uint8, copy=False)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            return arr[:, :, 0].astype(np.uint8, copy=False)
        rgb = arr[:, :, :3].astype(np.float32)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        return np.clip(np.round(gray), 0, 255).astype(np.uint8)
    raise ValueError(f"Unsupported image shape for grayscale conversion: {arr.shape}")


def compose_strip_rgb(
    img_gray: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    alpha: float = 0.20,
) -> np.ndarray:
    """Compose a 3-channel RGB strip highlighting tooth A (cyan) and tooth B (amber).

    Interdental bone pixels where both ``mask_a`` and ``mask_b`` are zero remain
    untouched raw grayscale so bone trabeculae and alveolar crest contrast are preserved.
    """
    gray = to_grayscale_2d(img_gray).astype(np.float32)
    rgb = np.stack([gray, gray, gray], axis=-1)

    m_a = np.asarray(mask_a) > 0
    m_b = np.asarray(mask_b) > 0

    cyan = np.array([0.0, 210.0, 255.0], dtype=np.float32)
    amber = np.array([255.0, 190.0, 0.0], dtype=np.float32)

    a = float(alpha)
    if np.any(m_a):
        rgb[m_a] = (1.0 - a) * rgb[m_a] + a * cyan
    if np.any(m_b):
        rgb[m_b] = (1.0 - a) * rgb[m_b] + a * amber

    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def _crop_with_zero_pad(
    arr: np.ndarray, x0: int, y0: int, out_w: int, out_h: int
) -> np.ndarray:
    """Crop ``[y0:y0+out_h, x0:x0+out_w]`` from 2D ``arr`` with zero padding outside bounds."""
    h, w = arr.shape[:2]
    out = np.zeros((out_h, out_w), dtype=arr.dtype)

    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(w, x0 + out_w)
    src_y1 = min(h, y0 + out_h)

    if src_x1 > src_x0 and src_y1 > src_y0:
        dst_x0 = src_x0 - x0
        dst_y0 = src_y0 - y0
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        dst_y1 = dst_y0 + (src_y1 - src_y0)
        out[dst_y0:dst_y1, dst_x0:dst_x1] = arr[src_y0:src_y1, src_x0:src_x1]
    return out


def extract_strip_from_masks(
    img_gray: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    flip_vertical: bool = False,
    out_w: int = STRIP_W,
    out_h: int = STRIP_H,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """Extract a ``(out_h, out_w)`` interdental strip centered between two adjacent tooth masks."""
    gray = to_grayscale_2d(img_gray)
    h, w = gray.shape
    ma = (np.asarray(mask_a) > 0).astype(np.uint8) * 255
    mb = (np.asarray(mask_b) > 0).astype(np.uint8) * 255

    if ma.shape != (h, w) or mb.shape != (h, w):
        raise ValueError(
            f"Mask shapes {ma.shape}, {mb.shape} do not match image shape {(h, w)}"
        )

    if flip_vertical:
        gray = np.flipud(gray).copy()
        ma = np.flipud(ma).copy()
        mb = np.flipud(mb).copy()

    ys_a, xs_a = np.where(ma > 0)
    ys_b, xs_b = np.where(mb > 0)
    if len(xs_a) == 0 or len(xs_b) == 0:
        raise ValueError("Both tooth masks must be non-empty to extract an interdental strip")

    cx_a = float(xs_a.mean())
    cx_b = float(xs_b.mean())
    if cx_a > cx_b:
        ma, mb = mb, ma
        xs_a, xs_b = xs_b, xs_a
        ys_a, ys_b = ys_b, ys_a
        cx_a, cx_b = cx_b, cx_a

    # Compute facing-wall midpoint across rows where both teeth appear.
    both_rows = np.where((ma > 0).any(axis=1) & (mb > 0).any(axis=1))[0]
    if len(both_rows) > 0:
        mids = []
        for y in both_rows:
            row_a = np.where(ma[y] > 0)[0]
            row_b = np.where(mb[y] > 0)[0]
            mids.append(0.5 * (float(row_a.max()) + float(row_b.min())))
        mid_x = float(np.median(mids))
    else:
        mid_x = 0.5 * (cx_a + cx_b)

    x0 = int(round(mid_x - out_w / 2.0))

    y_min = int(min(ys_a.min(), ys_b.min()))
    y_max = int(max(ys_a.max(), ys_b.max()))
    if h >= out_h:
        y0 = int(max(0, min(h - out_h, y_min - 20)))
    else:
        y0 = int(round(0.5 * (y_min + y_max) - out_h / 2.0))

    crop_img = _crop_with_zero_pad(gray, x0, y0, out_w, out_h)
    crop_a = _crop_with_zero_pad(ma, x0, y0, out_w, out_h)
    crop_b = _crop_with_zero_pad(mb, x0, y0, out_w, out_h)
    return crop_img, crop_a, crop_b, (x0, y0)
