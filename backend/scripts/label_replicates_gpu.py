"""
Local RTX GPU multi-label classifier for existing RBC markers in MR1, MR2, FR1, FR2.

Strict guarantees:
- NEVER repositions grid_roi, fov, or any cell (cx, cy).
- NEVER adds or removes cells.
- NEVER removes or edits existing labels (normal / abnormal_cells counts stay 100% identical).
- Uses Cellpose-SAM v2 on CUDA GPU to extract true cell contours at existing (cx, cy) points
  (falling back to brightfield rim tracing if Cellpose didn't mask a point).
- Runs RTX-trained MobileNetV3 (4x TTA, FP16 CUDA) + brightfield morphometry to assign
  multi-label Cell Shape, Size Variation, and Membrane Condition tags.
- Saves locally to SQLite + saved_datasets/<Rep>/seed.json (does NOT push to GitHub/Render).
"""
import gc
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import find_objects

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend"))

# Ensure we stay 100% local (do not push to GitHub/Render during local labeling)
os.environ.pop("GITHUB_TOKEN", None)

from app import database as db
from app.cloud_sync import build_replicate_seed_and_save_local
from app.ml.classifier import predict_crops_cnn
from app.ml.morphometry import classify_cells_morphometry
from app.ml.preprocess import preprocess_brightfield
from app.ml.segment import _cleanup_gpu, _get_cellpose_model, _refine_contour_from_point

TARGET_REPLICATES = ["MR1", "MR2", "FR1", "FR2"]
SIZE_LABELS = {"smaller_than_normal", "size_normal", "larger_than_normal"}
SHAPE_MEMBRANE_LABELS = {"target_cell", "teardrop_cell", "pencil_shape", "broken", "spikey", "damaged"}


def run_cellpose_masks_for_field(
    img_bgr: np.ndarray,
    grid_roi: Optional[Dict[str, Any]],
    existing_cells: List[Dict[str, Any]],
) -> Tuple[Optional[np.ndarray], int, int]:
    """Run Cellpose-SAM on the bounding box covering grid_roi + all existing cells."""
    model, mode = _get_cellpose_model()
    if model is None:
        return None, 0, 0

    h, w = img_bgr.shape[:2]
    xs = [c["cx"] for c in existing_cells]
    ys = [c["cy"] for c in existing_cells]
    if grid_roi and "x" in grid_roi and "y" in grid_roi:
        gw = grid_roi.get("w", grid_roi.get("width", 0.0))
        gh = grid_roi.get("h", grid_roi.get("height", 0.0))
        if gw and gh:
            xs.extend([grid_roi["x"] * w, (grid_roi["x"] + gw) * w])
            ys.extend([grid_roi["y"] * h, (grid_roi["y"] + gh) * h])
    if not xs or not ys:
        return None, 0, 0

    pad = 80
    x1 = max(0, int(math.floor(min(xs))) - pad)
    y1 = max(0, int(math.floor(min(ys))) - pad)
    x2 = min(w, int(math.ceil(max(xs))) + pad)
    y2 = min(h, int(math.ceil(max(ys))) + pad)
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None, 0, 0

    if mode == "v3":
        masks, _, _, _ = model.eval(crop, diameter=None, channels=[0, 0], flow_threshold=0.5, cellprob_threshold=-0.5)
    else:
        masks, _, _ = model.eval(crop, diameter=None, flow_threshold=0.5, cellprob_threshold=-0.5)

    return masks.astype(np.int32), x1, y1


def extract_contour_from_mask_id(
    masks: np.ndarray,
    slices: List[Optional[Tuple[slice, slice]]],
    mask_id: int,
    offset_x: int,
    offset_y: int,
) -> Optional[Tuple[List[List[float]], np.ndarray, float, float, List[float]]]:
    """Extract real polygon, local contour, area, equiv_diameter, and bbox from a Cellpose mask ID."""
    if mask_id <= 0 or mask_id > len(slices):
        return None
    slc = slices[mask_id - 1]
    if slc is None:
        return None
    ys_slc, xs_slc = slc
    local_mask = (masks[ys_slc, xs_slc] == mask_id).astype(np.uint8)
    area = float(local_mask.sum())
    if area < 25.0 or area > 4500.0:
        return None

    cnts, _ = cv2.findContours(local_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    if len(cnt) < 4:
        return None

    lx1 = int(xs_slc.start) + offset_x
    ly1 = int(ys_slc.start) + offset_y
    lx2 = int(xs_slc.stop) + offset_x
    ly2 = int(ys_slc.stop) + offset_y

    eps = max(0.8, 0.015 * cv2.arcLength(cnt, True))
    approx = cv2.approxPolyDP(cnt, eps, True)
    poly = [[float(p[0][0] + lx1), float(p[0][1] + ly1)] for p in approx]
    equiv_d = float(2.0 * math.sqrt(area / math.pi))
    bbox = [float(lx1), float(ly1), float(lx2), float(ly2)]
    return poly, cnt, area, equiv_d, bbox


def lookup_mask_id_near(masks: np.ndarray, lx: int, ly: int, max_r: int = 6) -> int:
    """Find Cellpose mask ID at (lx, ly) or nearest non-zero mask pixel within max_r."""
    mh, mw = masks.shape[:2]
    if 0 <= ly < mh and 0 <= lx < mw:
        mid = int(masks[ly, lx])
        if mid > 0:
            return mid
    best_id = 0
    best_d2 = max_r * max_r + 1
    y0, y1 = max(0, ly - max_r), min(mh, ly + max_r + 1)
    x0, x1 = max(0, lx - max_r), min(mw, lx + max_r + 1)
    patch = masks[y0:y1, x0:x1]
    nz_y, nz_x = np.where(patch > 0)
    if nz_y.size == 0:
        return 0
    dy = (nz_y + y0) - ly
    dx = (nz_x + x0) - lx
    d2 = dx * dx + dy * dy
    idx = int(np.argmin(d2))
    if int(d2[idx]) <= max_r * max_r:
        best_id = int(patch[nz_y[idx], nz_x[idx]])
    return best_id


def field_already_has_full_morphology(cells: List[Dict[str, Any]]) -> bool:
    """Check if a field (like FR1 Field 8) already has real shape/membrane labels."""
    in_roi = [c for c in cells if c.get("in_roi", True)]
    if not in_roi:
        return False
    tagged = sum(1 for c in in_roi if any(lbl in SHAPE_MEMBRANE_LABELS for lbl in c["labels"]))
    return tagged >= max(5, int(len(in_roi) * 0.10))


def process_replicate(rep_name: str) -> None:
    rep = db.get_replicate_by_name(rep_name)
    if not rep:
        print(f"[WARN] Replicate '{rep_name}' not found!")
        return

    fields = db.list_fields(rep["id"])
    print(f"\n==================== {rep_name} (id={rep['id']}, {len(fields)} fields) ====================")

    # First pass: collect field median diameters so single-cell fields (e.g. FR2 Field 2) get a valid replicate median_d
    field_medians: Dict[int, float] = {}
    field_prepared: Dict[int, Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], List[Dict[str, Any]], bool]] = {}

    for f in fields:
        t0 = time.perf_counter()
        existing = db.list_cells(f["id"])
        if not existing:
            continue

        already_labeled = field_already_has_full_morphology(existing)
        if already_labeled:
            # Keep every existing cell, contour, and label untouched; only backfill missing size_normal
            field_prepared[f["id"]] = (None, None, existing, [], True)
            print(f"  [{f['name']}] Already has morphology labels ({len(existing)} cells) -> will only backfill missing size_normal")
            continue

        img_bgr = cv2.imread(f["file_path"])
        if img_bgr is None:
            raise RuntimeError(f"Cannot read image: {f['file_path']}")

        gray_flat, clahe_img = preprocess_brightfield(img_bgr)
        masks, ox, oy = run_cellpose_masks_for_field(img_bgr, f.get("grid_roi"), existing)
        slices = find_objects(masks) if masks is not None else []

        # Measure median diameter from Cellpose hits first
        cp_hits: Dict[int, Tuple[List[List[float]], np.ndarray, float, float, List[float]]] = {}
        cp_diams: List[float] = []
        for idx, c in enumerate(existing):
            if masks is not None:
                lx = int(round(c["cx"] - ox))
                ly = int(round(c["cy"] - oy))
                mid = lookup_mask_id_near(masks, lx, ly, max_r=6)
                if mid > 0:
                    res = extract_contour_from_mask_id(masks, slices, mid, ox, oy)
                    if res is not None:
                        cp_hits[idx] = res
                        if c.get("in_roi", True):
                            cp_diams.append(res[3])

        est_diam = float(np.median(cp_diams)) if cp_diams else float(np.median([c["equiv_diameter_px"] for c in existing]))
        est_r = max(5.0, min(28.0, est_diam / 2.0))

        raw_cells: List[Dict[str, Any]] = []
        rim_hits = 0
        fallback_hits = 0
        for idx, c in enumerate(existing):
            if idx in cp_hits:
                poly, local_cnt, area, equiv_d, bbox = cp_hits[idx]
            else:
                refined = _refine_contour_from_point(gray_flat, c["cx"], c["cy"], est_r)
                if refined is not None:
                    poly, local_cnt, area, bbox, _ = refined
                    equiv_d = float(2.0 * math.sqrt(area / math.pi))
                    rim_hits += 1
                else:
                    ri = max(5, int(round(est_r)))
                    angles = np.linspace(0, 2 * math.pi, 16, endpoint=False)
                    local_cnt = np.array(
                        [[[int(round(ri + ri * math.cos(a))), int(round(ri + ri * math.sin(a)))]] for a in angles],
                        dtype=np.int32,
                    )
                    poly = c["polygon"]
                    bbox = [c["cx"] - est_r, c["cy"] - est_r, c["cx"] + est_r, c["cy"] + est_r]
                    area = float(math.pi * est_r * est_r)
                    equiv_d = float(2.0 * est_r)
                    fallback_hits += 1

            raw_cells.append(
                {
                    # STRICT: preserve exact original (cx, cy), in_roi, is_verified
                    "cx": float(c["cx"]),
                    "cy": float(c["cy"]),
                    "bbox": bbox,
                    "polygon": poly,
                    "area_px": float(area),
                    "equiv_diameter_px": float(equiv_d),
                    "local_contour": local_cnt,
                    "in_roi": bool(c["in_roi"]),
                    "is_verified": bool(c["is_verified"]),
                    "orig_labels": list(c["labels"]),
                }
            )

        in_roi_diams = [rc["equiv_diameter_px"] for rc in raw_cells if rc["in_roi"]]
        if len(in_roi_diams) >= 5:
            field_medians[f["id"]] = float(np.median(in_roi_diams))

        field_prepared[f["id"]] = (gray_flat, clahe_img, existing, raw_cells, False)
        dt = time.perf_counter() - t0
        print(
            f"  [{f['name']}] contours: cellpose={len(cp_hits)} rim={rim_hits} fallback={fallback_hits} "
            f"(median_d={est_diam:.1f}px, {dt:.2f}s)"
        )
        del img_bgr, masks, slices
        _cleanup_gpu()

    rep_median_d = float(np.median(list(field_medians.values()))) if field_medians else 20.0

    # Second pass: run RTX GPU MobileNetV3 + morphometry and merge labels non-destructively
    rep_totals_before = Counter()
    rep_totals_after = Counter()

    for f in fields:
        if f["id"] not in field_prepared:
            continue
        gray_flat, clahe_img, existing, raw_cells, already_labeled = field_prepared[f["id"]]
        before_counts = dict(f["counts"])
        before_total = int(f["total_rbcs"])
        for k, v in before_counts.items():
            rep_totals_before[k] += int(v)

        if already_labeled:
            # Only backfill size_normal where neither smaller_than_normal nor larger_than_normal is present
            updated_cells = []
            for c in existing:
                lbls = list(c["labels"])
                if not any(s in lbls for s in SIZE_LABELS):
                    lbls.append("size_normal")
                updated_cells.append(
                    {
                        "cx": c["cx"],
                        "cy": c["cy"],
                        "bbox": c["bbox"],
                        "polygon": c["polygon"],
                        "area_px": c["area_px"],
                        "equiv_diameter_px": c["equiv_diameter_px"],
                        "labels": lbls,
                        "scores": c["scores"],
                        "metrics": c["metrics"],
                        "is_verified": c["is_verified"],
                        "in_roi": c["in_roi"],
                    }
                )
            updated_field = db.save_field_analysis(
                field_id=f["id"],
                cells=updated_cells,
                median_diameter_px=f.get("median_diameter_px"),
                analysis_time_ms=int(f.get("analysis_time_ms") or 0),
                model_used=f.get("model_used") or "cellpose_sam_v2_gpu + mobilenetv3",
                fov=f.get("fov"),
                grid_roi=f.get("grid_roi"),
            )
        else:
            t0 = time.perf_counter()
            # If field has <5 in-ROI cells (e.g., FR2 Field 2 with 1 cell), scale using replicate median_d
            use_med = field_medians.get(f["id"], rep_median_d)

            cnn_probs = predict_crops_cnn(gray_flat, raw_cells)
            classified, calc_med = classify_cells_morphometry(
                cells=raw_cells,
                gray_flat=gray_flat,
                clahe_img=clahe_img,
                small_threshold=0.82,
                large_threshold=1.18,
                cnn_probs=cnn_probs,
                sensitivity="balanced",
            )

            # Recompute size labels cleanly against use_med if field had <5 cells
            final_cells: List[Dict[str, Any]] = []
            for orig, pred in zip(existing, classified):
                orig_labels = list(orig["labels"])
                orig_set = set(orig_labels)
                is_user_abnormal = any(l in db.ABNORMAL_TRAIT_IDS for l in orig_set)

                merged = list(orig_labels)  # NEVER remove any existing label!

                if is_user_abnormal:
                    # 1. Size variation (using exact measured equiv_diameter_px vs field/rep median)
                    if not any(s in orig_set for s in SIZE_LABELS):
                        sr = float(pred["equiv_diameter_px"]) / max(1.0, use_med)
                        if sr < 0.82:
                            merged.append("smaller_than_normal")
                        elif sr > 1.18:
                            merged.append("larger_than_normal")
                        else:
                            merged.append("size_normal")
                    # 2. Multi-label Cell Shape & Membrane Condition from GPU CNN + morphometry
                    for lbl in pred["labels"]:
                        if lbl in SHAPE_MEMBRANE_LABELS and lbl not in merged:
                            merged.append(lbl)
                else:
                    # User verified this cell as 'normal': preserve 'normal' and add 'size_normal' only
                    # so normal vs abnormal_cells counts stay 100% untouched!
                    if not any(s in orig_set for s in SIZE_LABELS):
                        merged.append("size_normal")

                final_cells.append(
                    {
                        "cx": orig["cx"],  # Exact original coordinate
                        "cy": orig["cy"],  # Exact original coordinate
                        "bbox": pred["bbox"],
                        "polygon": pred["polygon"],
                        "area_px": pred["area_px"],
                        "equiv_diameter_px": pred["equiv_diameter_px"],
                        "labels": merged,
                        "scores": pred["scores"],
                        "metrics": pred["metrics"],
                        "is_verified": orig["is_verified"],
                        "in_roi": orig["in_roi"],
                    }
                )

            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            updated_field = db.save_field_analysis(
                field_id=f["id"],
                cells=final_cells,
                median_diameter_px=round(use_med, 2),
                analysis_time_ms=elapsed_ms,
                model_used="cellpose_sam_v2_gpu + mobilenetv3_gpu",
                fov=f.get("fov"),
                grid_roi=f.get("grid_roi"),
            )
            del gray_flat, clahe_img, raw_cells, classified, final_cells
            gc.collect()

        after_counts = dict(updated_field["counts"])
        after_total = int(updated_field["total_rbcs"])
        for k, v in after_counts.items():
            rep_totals_after[k] += int(v)

        # STRICT ASSERTIONS: total_rbcs, normal, abnormal_cells MUST be 100% identical!
        assert after_total == before_total, f"Total RBCs changed on {f['name']}: {before_total} -> {after_total}"
        assert after_counts["normal"] == before_counts.get("normal", 0), (
            f"Normal count changed on {f['name']}: {before_counts.get('normal')} -> {after_counts['normal']}"
        )
        assert after_counts["abnormal_cells"] == before_counts.get("abnormal_cells", 0), (
            f"Abnormal count changed on {f['name']}: {before_counts.get('abnormal_cells')} -> {after_counts['abnormal_cells']}"
        )

        print(
            f"  [{f['name']}] OK total={after_total} (norm={after_counts['normal']}, abn={after_counts['abnormal_cells']}) | "
            f"Shape(T={after_counts['target_cell']},TD={after_counts['teardrop_cell']},P={after_counts['pencil_shape']}) | "
            f"Size(S={after_counts['smaller_than_normal']},N={after_counts['size_normal']},L={after_counts['larger_than_normal']}) | "
            f"Memb(B={after_counts['broken']},Sp={after_counts['spikey']},D={after_counts['damaged']})"
        )

    # Save updated replicate locally to saved_datasets/<RepName>/seed.json
    rep_fresh = db.get_replicate(rep["id"])
    fields_fresh = db.list_fields(rep["id"])
    cells_by_field = {ff["id"]: db.list_cells(ff["id"]) for ff in fields_fresh}
    save_res = build_replicate_seed_and_save_local(rep_fresh, fields_fresh, cells_by_field)
    print(f"  >> Saved local seed: {save_res['message']} ({save_res['fields_saved']} fields, {save_res['cells_saved']} RBCs)")
    print(
        f"  >> {rep_name} TOTALS: "
        f"Normal={rep_totals_after['normal']}, Abnormal={rep_totals_after['abnormal_cells']} | "
        f"Target={rep_totals_after['target_cell']}, Teardrop={rep_totals_after['teardrop_cell']}, Pencil={rep_totals_after['pencil_shape']} | "
        f"Small={rep_totals_after['smaller_than_normal']}, SizeNorm={rep_totals_after['size_normal']}, Large={rep_totals_after['larger_than_normal']} | "
        f"Broken={rep_totals_after['broken']}, Spikey={rep_totals_after['spikey']}, Damaged={rep_totals_after['damaged']}"
    )


def main() -> None:
    t_start = time.perf_counter()
    for rep_name in TARGET_REPLICATES:
        process_replicate(rep_name)
    print(f"\nALL DONE in {time.perf_counter() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
