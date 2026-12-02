"""Deterministic data preparation for Lab Day 18 (DenPAR + P-141 strips).

Reads ONLY DenPAR Training and Validation (never Testing), deduplicates by MD5,
splits Training 80/20 by film_id into Lab-Train / Lab-Val, holds out Validation as
Lab-Test, builds Stage 1 YOLO-seg + Stage 2 YOLO-cls (R0 and Base), writes
docs/splits_manifest.json, and packages build/day18_denpar_data.zip.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.strip_utils import CLASS_NAMES, compose_strip_rgb, rbl_to_class  # noqa: E402

ALLOWED_ORIG_SPLITS = ("Training", "Validation")
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _assert_no_testing(value: str, context: str) -> None:
    if "testing" in value.lower():
        raise RuntimeError(f"FORBIDDEN Testing reference detected in {context}: {value!r}")


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_images(split_dir: Path, orig_split: str) -> dict[str, tuple[Path, str]]:
    _assert_no_testing(str(split_dir), "collect_images")
    img_dir = split_dir / "Images"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Missing Images dir: {img_dir}")
    out: dict[str, tuple[Path, str]] = {}
    for p in sorted(img_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            _assert_no_testing(p.name, f"{orig_split}/Images")
            out[p.stem] = (p, _md5_file(p))
    return out


def _mask_to_yolo_polygon(mask_path: Path, width: int, height: int) -> str | None:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.shape[1] != width or mask.shape[0] != height:
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    binary = (mask > 127).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 25.0:
        return None
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.0015 * peri, True)
    pts = approx.reshape(-1, 2) if len(approx) >= 3 else cnt.reshape(-1, 2)
    if len(pts) < 3:
        return None
    coords: list[str] = []
    for x, y in pts:
        nx = min(1.0, max(0.0, float(x) / float(width)))
        ny = min(1.0, max(0.0, float(y) / float(height)))
        coords.append(f"{nx:.6f} {ny:.6f}")
    return "0 " + " ".join(coords)


def _save_jpeg(src_path: Path, dst_path: Path) -> tuple[int, int]:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as im:
        w, h = im.size
        if src_path.suffix.lower() in {".jpg", ".jpeg"}:
            shutil.copy2(src_path, dst_path)
        else:
            im.convert("RGB").save(dst_path, format="JPEG", quality=95)
    return w, h


def prepare_dataset(
    p141_root: Path,
    out_dir: Path,
    manifest_path: Path,
    zip_out: Path,
    seed: int = 141,
) -> dict:
    raw_root = p141_root / "data" / "raw" / "denpar"
    strips_root = p141_root / "data" / "derived" / "strips"
    index_csv = strips_root / "index.csv"
    tap_csv = p141_root / "labels" / "tap_huan_luyen.csv"

    for req in (raw_root / "Training", raw_root / "Validation", index_csv, tap_csv):
        if not req.exists():
            raise FileNotFoundError(f"Required source path missing: {req}")

    # 1. Collect images & MD5 hashes (Training & Validation ONLY)
    tr_imgs = _collect_images(raw_root / "Training", "Training")
    va_imgs = _collect_images(raw_root / "Validation", "Validation")

    # Assert 0 intra-Validation duplicates
    va_seen: dict[str, str] = {}
    va_intra_dupes: list[dict] = []
    for fid, (_, md5) in sorted(va_imgs.items()):
        if md5 in va_seen:
            va_intra_dupes.append({"dropped": fid, "kept": va_seen[md5], "md5": md5})
        else:
            va_seen[md5] = fid
    if va_intra_dupes:
        raise RuntimeError(f"Unexpected intra-Validation MD5 duplicates: {va_intra_dupes}")

    # Drop Training films matching Validation MD5
    va_md5_set = set(va_seen.keys())
    cross_split_dropped: list[dict] = []
    tr_after_cross: dict[str, tuple[Path, str]] = {}
    for fid, (p, md5) in sorted(tr_imgs.items()):
        if md5 in va_md5_set:
            cross_split_dropped.append({"film_id": fid, "md5": md5, "matched_val": va_seen[md5]})
        else:
            tr_after_cross[fid] = (p, md5)

    # Drop intra-Training duplicate MD5s deterministically (keep lowest sorted film_id)
    tr_seen: dict[str, str] = {}
    intra_training_dropped: list[dict] = []
    tr_unique: dict[str, tuple[Path, str]] = {}
    for fid, (p, md5) in sorted(tr_after_cross.items()):
        if md5 in tr_seen:
            intra_training_dropped.append({"dropped": fid, "kept": tr_seen[md5], "md5": md5})
        else:
            tr_seen[md5] = fid
            tr_unique[fid] = (p, md5)

    # 2. Film-level 80/20 split of remaining unique Training films
    tr_fids = sorted(tr_unique.keys())
    rng = random.Random(seed)
    shuffled_fids = list(tr_fids)
    rng.shuffle(shuffled_fids)
    n_train = int(round(0.8 * len(shuffled_fids)))
    train_fids = sorted(shuffled_fids[:n_train])
    val_fids = sorted(shuffled_fids[n_train:])
    test_fids = sorted(va_imgs.keys())

    film_to_lab_split: dict[str, str] = {}
    film_to_orig_split: dict[str, str] = {}
    film_to_img: dict[str, tuple[Path, str]] = {}
    for fid in train_fids:
        film_to_lab_split[fid] = "train"
        film_to_orig_split[fid] = "Training"
        film_to_img[fid] = tr_unique[fid]
    for fid in val_fids:
        film_to_lab_split[fid] = "val"
        film_to_orig_split[fid] = "Training"
        film_to_img[fid] = tr_unique[fid]
    for fid in test_fids:
        film_to_lab_split[fid] = "test"
        film_to_orig_split[fid] = "Validation"
        film_to_img[fid] = va_imgs[fid]

    # Verify zero overlap across splits (film_id and MD5)
    split_sets = {"train": set(train_fids), "val": set(val_fids), "test": set(test_fids)}
    assert split_sets["train"].isdisjoint(split_sets["val"])
    assert split_sets["train"].isdisjoint(split_sets["test"])
    assert split_sets["val"].isdisjoint(split_sets["test"])
    md5_sets = {
        sp: {film_to_img[fid][1] for fid in fids}
        for sp, fids in split_sets.items()
    }
    assert md5_sets["train"].isdisjoint(md5_sets["val"])
    assert md5_sets["train"].isdisjoint(md5_sets["test"])
    assert md5_sets["val"].isdisjoint(md5_sets["test"])

    # Clean output dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 3. Build Stage 1 YOLO-seg dataset
    seg_dir = out_dir / "seg"
    seg_counts = {
        sp: {"films": 0, "teeth_masks": 0, "teeth_polygons": 0, "skipped_masks": 0}
        for sp in ("train", "val", "test")
    }

    for fid in sorted(film_to_lab_split.keys()):
        lab_sp = film_to_lab_split[fid]
        orig_sp = film_to_orig_split[fid]
        _assert_no_testing(orig_sp, f"seg film {fid}")
        src_img, _ = film_to_img[fid]
        dst_img = seg_dir / "images" / lab_sp / f"{fid}.jpg"
        dst_lbl = seg_dir / "labels" / lab_sp / f"{fid}.txt"
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)

        w, h = _save_jpeg(src_img, dst_img)
        mask_dir = raw_root / orig_sp / "Masks (Tooth-wise)" / fid
        if not mask_dir.is_dir():
            raise FileNotFoundError(f"Missing mask dir for film {fid}: {mask_dir}")

        poly_lines: list[str] = []
        for mp in sorted(mask_dir.glob("*.png")):
            seg_counts[lab_sp]["teeth_masks"] += 1
            line = _mask_to_yolo_polygon(mp, w, h)
            if line is None:
                seg_counts[lab_sp]["skipped_masks"] += 1
            else:
                poly_lines.append(line)
                seg_counts[lab_sp]["teeth_polygons"] += 1

        dst_lbl.write_text("\n".join(poly_lines) + ("\n" if poly_lines else ""), encoding="utf-8")
        seg_counts[lab_sp]["films"] += 1

    data_yaml = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "tooth"},
    }
    (seg_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    # 4. Read strip CSVs (filter strictly to Training & Validation)
    idx_df = pd.read_csv(index_csv, dtype={"strip_id": str, "split": str, "film": str, "jaw": str, "fdiA": str, "fdiB": str})
    tap_df = pd.read_csv(tap_csv, dtype={"strip_id": str, "split": str})

    idx_df = idx_df[idx_df["split"].isin(ALLOWED_ORIG_SPLITS)].copy()
    tap_df = tap_df[tap_df["split"].isin(ALLOWED_ORIG_SPLITS)].copy()

    # Guard against any Testing string in strip_id or split
    for s_id in idx_df["strip_id"].astype(str):
        _assert_no_testing(s_id, "index.csv strip_id")
    for s_id in tap_df["strip_id"].astype(str):
        _assert_no_testing(s_id, "tap_huan_luyen.csv strip_id")

    # Build film_jaw_map.json (majority jaw per film from index.csv)
    film_jaw_votes: dict[str, Counter] = defaultdict(Counter)
    for _, row in idx_df.iterrows():
        fid = str(row["film"])
        if fid in film_to_lab_split and pd.notna(row["jaw"]):
            film_jaw_votes[fid][str(row["jaw"])] += 1
    film_jaw_map: dict[str, str] = {}
    for fid in sorted(film_to_lab_split.keys()):
        votes = film_jaw_votes.get(fid)
        film_jaw_map[fid] = votes.most_common(1)[0][0] if votes else "unknown"
    (out_dir / "film_jaw_map.json").write_text(
        json.dumps(film_jaw_map, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    merged = idx_df.merge(
        tap_df[["strip_id", "split", "in_use", "reason"]],
        on="strip_id",
        how="inner",
        suffixes=("", "_tap"),
    )
    if not (merged["split"] == merged["split_tap"]).all():
        raise RuntimeError("Split mismatch between index.csv and tap_huan_luyen.csv")

    total_strips_in_allowed = int(len(merged))
    merged = merged[merged["in_use"] == 1].copy()
    strips_in_use = int(len(merged))

    # Filter out strips belonging to deduplicated-out Training films
    merged["film"] = merged["film"].astype(str)
    dropped_dupe_strips = int((~merged["film"].isin(film_to_lab_split)).sum())
    merged = merged[merged["film"].isin(film_to_lab_split)].copy()

    # Compute rbl_max and drop NaN
    merged["rblA_num"] = pd.to_numeric(merged["rblA"], errors="coerce")
    merged["rblB_num"] = pd.to_numeric(merged["rblB"], errors="coerce")
    merged["rbl_max"] = merged[["rblA_num", "rblB_num"]].max(axis=1)
    dropped_nan_rbl = int(merged["rbl_max"].isna().sum())
    merged = merged[merged["rbl_max"].notna()].copy()

    # 5. Build Stage 2 cls_r0 dataset & cls_metadata.csv
    cls_r0_dir = out_dir / "cls_r0"
    for sp in ("train", "val", "test"):
        for cls_name in CLASS_NAMES:
            (cls_r0_dir / sp / cls_name).mkdir(parents=True, exist_ok=True)

    meta_rows: list[dict] = []
    cls_r0_counts: dict[str, Counter] = {sp: Counter() for sp in ("train", "val", "test")}

    for _, row in merged.sort_values(["split", "film", "line"]).iterrows():
        orig_sp = str(row["split"])
        fid = str(row["film"])
        strip_id = str(row["strip_id"])
        line = int(row["line"])
        _assert_no_testing(orig_sp, f"strip {strip_id}")
        _assert_no_testing(strip_id, "strip loop")

        lab_sp = film_to_lab_split[fid]
        rbl_max = float(row["rbl_max"])
        label_cls = rbl_to_class(rbl_max)

        strip_folder = strips_root / orig_sp / f"{fid}_{line}"
        img_p = strip_folder / "img.png"
        ta_p = strip_folder / "toothA.png"
        tb_p = strip_folder / "toothB.png"
        if not (img_p.exists() and ta_p.exists() and tb_p.exists()):
            raise FileNotFoundError(f"Missing strip assets in {strip_folder}")

        img_arr = np.array(Image.open(img_p))
        ta_arr = np.array(Image.open(ta_p))
        tb_arr = np.array(Image.open(tb_p))
        rgb = compose_strip_rgb(img_arr, ta_arr, tb_arr, alpha=0.20)

        rel_path = f"{lab_sp}/{label_cls}/{strip_id}.jpg"
        dst_jpg = cls_r0_dir / rel_path
        Image.fromarray(rgb).save(dst_jpg, format="JPEG", quality=90)

        d15 = abs(rbl_max - 15.0)
        d33 = abs(rbl_max - 33.0)
        meta_rows.append(
            {
                "strip_id": strip_id,
                "orig_split": orig_sp,
                "lab_split": lab_sp,
                "film_id": fid,
                "line": line,
                "jaw": str(row["jaw"]) if pd.notna(row["jaw"]) else "",
                "fdiA": str(row["fdiA"]) if pd.notna(row["fdiA"]) else "",
                "fdiB": str(row["fdiB"]) if pd.notna(row["fdiB"]) else "",
                "rblA": "" if pd.isna(row["rblA_num"]) else round(float(row["rblA_num"]), 2),
                "rblB": "" if pd.isna(row["rblB_num"]) else round(float(row["rblB_num"]), 2),
                "rbl_max": round(rbl_max, 2),
                "label_class": label_cls,
                "dist_to_15": round(d15, 3),
                "dist_to_33": round(d33, 3),
                "min_dist_to_boundary": round(min(d15, d33), 3),
                "rel_path": rel_path,
            }
        )
        cls_r0_counts[lab_sp][label_cls] += 1

    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_csv(out_dir / "cls_metadata.csv", index=False)

    # 6. Build Stage 2 cls_base (oversample 2_severe in train ONLY to match majority class)
    cls_base_dir = out_dir / "cls_base"
    for sp in ("train", "val", "test"):
        for cls_name in CLASS_NAMES:
            src_cls_dir = cls_r0_dir / sp / cls_name
            dst_cls_dir = cls_base_dir / sp / cls_name
            dst_cls_dir.mkdir(parents=True, exist_ok=True)
            for p in sorted(src_cls_dir.glob("*.jpg")):
                shutil.copy2(p, dst_cls_dir / p.name)

    train_majority = max(cls_r0_counts["train"].values())
    severe_src_files = sorted((cls_r0_dir / "train" / "2_severe").glob("*.jpg"))
    n_needed = max(0, train_majority - len(severe_src_files))
    os_rng = random.Random(seed)
    oversample_plan: list[dict[str, str]] = []
    for idx in range(1, n_needed + 1):
        picked = os_rng.choice(severe_src_files)
        dst_name = f"os{idx:03d}_{picked.name}"
        shutil.copy2(picked, cls_base_dir / "train" / "2_severe" / dst_name)
        oversample_plan.append({"src": picked.name, "dst": dst_name})

    (out_dir / "cls_base_oversample.json").write_text(
        json.dumps(oversample_plan, indent=2) + "\n", encoding="utf-8"
    )

    cls_base_counts: dict[str, dict[str, int]] = {}
    for sp in ("train", "val", "test"):
        cls_base_counts[sp] = {
            c: len(list((cls_base_dir / sp / c).glob("*.jpg")))
            for c in CLASS_NAMES
        }

    # 7. Write docs/splits_manifest.json
    manifest = {
        "seed": seed,
        "source_root": "<P141_ROOT>",
        "leakage_checks": {
            "testing_excluded": True,
            "md5_overlap_across_splits": 0,
            "film_overlap_across_splits": 0,
            "intra_validation_md5_dupes": len(va_intra_dupes),
        },
        "deduplication": {
            "raw_training_films": len(tr_imgs),
            "raw_validation_films": len(va_imgs),
            "cross_split_dropped_count": len(cross_split_dropped),
            "cross_split_dropped": cross_split_dropped,
            "intra_training_dropped_count": len(intra_training_dropped),
            "intra_training_dropped": intra_training_dropped,
            "unique_training_films_remaining": len(tr_unique),
        },
        "film_splits": {
            "train": {"count": len(train_fids), "film_ids": train_fids},
            "val": {"count": len(val_fids), "film_ids": val_fids},
            "test": {"count": len(test_fids), "film_ids": test_fids},
        },
        "stage1_seg": seg_counts,
        "stage2_strips": {
            "total_strips_in_training_validation": total_strips_in_allowed,
            "strips_in_use_eq_1": strips_in_use,
            "dropped_due_to_dupe_films": dropped_dupe_strips,
            "dropped_due_to_nan_rbl": dropped_nan_rbl,
            "total_valid_strips": int(len(meta_df)),
            "cls_r0": {sp: {c: int(cls_r0_counts[sp][c]) for c in CLASS_NAMES} for sp in ("train", "val", "test")},
            "cls_base": cls_base_counts,
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 8. Package build/day18_denpar_data.zip (omit cls_base; Colab reconstructs from cls_r0 + cls_base_oversample.json)
    zip_out.parent.mkdir(parents=True, exist_ok=True)
    if zip_out.exists():
        zip_out.unlink()

    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root_item in [
            out_dir / "seg",
            out_dir / "cls_r0",
        ]:
            for fpath in sorted(root_item.rglob("*")):
                if fpath.is_file():
                    arc = fpath.relative_to(REPO_ROOT).as_posix()
                    zf.write(fpath, arcname=arc)
        for single in [
            out_dir / "cls_base_oversample.json",
            out_dir / "cls_metadata.csv",
            out_dir / "film_jaw_map.json",
            manifest_path,
        ]:
            zf.write(single, arcname=single.relative_to(REPO_ROOT).as_posix())

    zip_mb = zip_out.stat().st_size / (1024.0 * 1024.0)
    manifest["zip_out"] = str(zip_out)
    manifest["zip_size_mb"] = round(zip_mb, 2)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare DenPAR + P-141 datasets for Lab Day 18.")
    env_root = os.environ.get("P141_ROOT", "").strip()
    parser.add_argument(
        "--p141-root",
        type=Path,
        default=Path(env_root) if env_root else None,
        help="Path to local DenPAR + P-141 data root (or set P141_ROOT env var).",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "docs" / "splits_manifest.json")
    parser.add_argument("--zip-out", type=Path, default=REPO_ROOT / "build" / "day18_denpar_data.zip")
    parser.add_argument("--seed", type=int, default=141)
    args = parser.parse_args()
    if args.p141_root is None:
        parser.error("Provide --p141-root <DATA_ROOT> or set the P141_ROOT environment variable.")

    res = prepare_dataset(
        p141_root=args.p141_root,
        out_dir=args.out_dir,
        manifest_path=args.manifest,
        zip_out=args.zip_out,
        seed=args.seed,
    )
    print("PREPARE_DATA_OK")
    print(f"  Films: train={res['film_splits']['train']['count']}, val={res['film_splits']['val']['count']}, test={res['film_splits']['test']['count']}")
    print(f"  Dedup dropped: cross={res['deduplication']['cross_split_dropped_count']}, intra={res['deduplication']['intra_training_dropped_count']}")
    print(f"  Stage 1 seg polygons: train={res['stage1_seg']['train']['teeth_polygons']}, val={res['stage1_seg']['val']['teeth_polygons']}, test={res['stage1_seg']['test']['teeth_polygons']}")
    print(f"  Stage 2 cls_r0: {res['stage2_strips']['cls_r0']}")
    print(f"  Stage 2 cls_base: {res['stage2_strips']['cls_base']}")
    print(f"  Zip: {res['zip_out']} ({res['zip_size_mb']} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
