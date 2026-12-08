"""
Robust Domain-Adaptive Local RTX GPU Relabeling for MR1, MR2, FR1, FR2.

Upgrades over v1:
- Resets starting labels cleanly from origin/data-sync (keeping extracted Cellpose-SAM contours).
- Dual-view (standard CLAHE + unsharp/p2-p98 contrast-stretched) 8x D4 dihedral TTA on CUDA FP16,
  closing the optics domain gap between soft-sepia MR1/MR2 and high-contrast FR1/FR2.
- Contrast-normalized brightfield morphometry (spikey rim serration, internal texture disruption,
  strict bullseye target_cell with solidity/circularity guard, teardrop taper, pencil elongation,
  broken fragment/notch, damaged membrane distortion).
- Strictly preserves grid_roi, cell (cx, cy), in_roi, total_rbcs, normal, and abnormal_cells counts
  (verified by assertions against origin/data-sync).
"""
import gc
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend"))
os.environ.pop("GITHUB_TOKEN", None)

from app import database as db
from app.cloud_sync import build_replicate_seed_and_save_local
from app.ml.classifier import CNN_CLASSES, _calibrate_prob, _load_cnn, _CNN_META
from app.ml.morphometry import _compute_spikey_score, _compute_taper_score, _smooth_contour
from app.ml.preprocess import preprocess_brightfield

TARGET_REPLICATES = ["MR1", "MR2", "FR1", "FR2"]
SIZE_LABELS = {"smaller_than_normal", "size_normal", "larger_than_normal"}


def norm_patch_u8(patch: np.ndarray) -> np.ndarray:
    """Robust per-patch p2..p98 linear contrast stretch to [0, 255]."""
    if patch.size == 0:
        return patch
    p2 = float(np.percentile(patch, 2))
    p98 = float(np.percentile(patch, 98))
    span = max(8.0, p98 - p2)
    out = np.clip((patch.astype(np.float32) - p2) * (255.0 / span), 0.0, 255.0)
    return out.astype(np.uint8)


def unsharp_norm_u8(patch: np.ndarray) -> np.ndarray:
    """Mild unsharp mask + p2..p98 stretch to bring soft-focus sepia crops to crisp brightfield parity."""
    if patch.size == 0:
        return patch
    blur = cv2.GaussianBlur(patch, (0, 0), 1.0)
    sharp = cv2.addWeighted(patch, 1.45, blur, -0.45, 0)
    return norm_patch_u8(sharp)


def predict_crops_gpu_8x_tta(
    gray_flat: np.ndarray,
    cells: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, float]], float]:
    """Run dual-view 8x D4 dihedral TTA on RTX GPU in FP16."""
    loaded = _load_cnn()
    if loaded is None:
        raise RuntimeError("Local MobileNetV3 CUDA model could not be loaded!")
    model, device = loaded
    from app.ml import classifier as clf_mod

    meta = clf_mod._CNN_META
    img_size = int(meta.get("img_size", 96))
    val_thrs = meta.get("val_thresholds") or {}
    h, w = gray_flat.shape[:2]
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))

    view_a_list = []
    view_b_list = []
    dyn_ranges = []

    for c in cells:
        x1, y1, x2, y2 = [int(v) for v in c["bbox"]]
        pad = max(6, int(max(x2 - x1, y2 - y1) * 0.30))
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = gray_flat[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            crop = np.zeros((img_size, img_size), dtype=np.uint8)
        dyn_ranges.append(float(np.percentile(crop, 95) - np.percentile(crop, 5)))

        va = clahe.apply(cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_AREA)).astype(np.float32) / 255.0
        vb_src = unsharp_norm_u8(crop)
        vb = clahe.apply(cv2.resize(vb_src, (img_size, img_size), interpolation=cv2.INTER_AREA)).astype(np.float32) / 255.0
        view_a_list.append(va)
        view_b_list.append(vb)

    med_dyn = float(np.median(dyn_ranges)) if dyn_ranges else 70.0
    # Softer optics (MR1/MR2) benefit strongly from domain-normalized View B
    w_b = 0.60 if med_dyn < 65.0 else 0.30
    w_a = 1.0 - w_b

    def _run_8x(arr_list: List[np.ndarray]) -> np.ndarray:
        t = torch.from_numpy(np.stack(arr_list)[:, None, :, :]).to(device)
        probs_chunks = []
        bs = 128
        with torch.no_grad():
            for i in range(0, len(t), bs):
                xb = t[i : i + bs]
                with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                    acc = torch.zeros((len(xb), len(CNN_CLASSES)), device=device, dtype=torch.float32)
                    for k_rot in range(4):
                        xr = torch.rot90(xb, k=k_rot, dims=[2, 3]) if k_rot else xb
                        acc += torch.sigmoid(model(xr)).float()
                        acc += torch.sigmoid(model(torch.flip(xr, dims=[3]))).float()
                    probs_chunks.append((acc / 8.0).cpu().numpy())
        return np.concatenate(probs_chunks, axis=0)

    pa = _run_8x(view_a_list)
    pb = _run_8x(view_b_list)
    blended = w_a * pa + w_b * pb

    out: List[Dict[str, float]] = []
    for row in blended:
        cal = {}
        for j, cls_name in enumerate(CNN_CLASSES):
            raw_p = float(row[j])
            thr = val_thrs.get(cls_name)
            cal[cls_name] = _calibrate_prob(raw_p, thr) if thr is not None else raw_p
        out.append(cal)
    return out, med_dyn


def compute_robust_target_score(patch_norm: np.ndarray, aspect_ratio: float, circularity: float, solidity: float) -> float:
    """Bullseye target cell score on contrast-normalized patch, guarded against crumpled/damaged cells."""
    if aspect_ratio > 1.65 or circularity < 0.72 or solidity < 0.86:
        return 0.0
    h, w = patch_norm.shape
    if h < 9 or w < 9:
        return 0.0
    cy, cx = h / 2.0, w / 2.0
    r_max = min(h, w) / 2.0
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(1.0, r_max)

    core = patch_norm[dist <= 0.30]
    mid_ring = patch_norm[(dist > 0.30) & (dist <= 0.68)]
    outer_rim = patch_norm[(dist > 0.68) & (dist <= 0.98)]
    if core.size < 2 or mid_ring.size < 6 or outer_rim.size < 6:
        return 0.0

    core_dark = float(np.percentile(core, 15))
    core_min = float(core.min())
    ring_bright = float(np.percentile(mid_ring, 80))
    ring_med = float(np.median(mid_ring))
    outer_dark = float(np.percentile(outer_rim, 25))

    if float(core.mean()) >= float(mid_ring.mean()) - 14.0:
        return 0.0
    dot_dip = ring_med - core_min
    core_contrast = ring_bright - core_dark
    rim_contrast = ring_bright - outer_dark
    if dot_dip < 32.0 or core_contrast < 32.0 or rim_contrast < 24.0:
        return 0.0

    score = min(dot_dip / 55.0, core_contrast / 58.0, rim_contrast / 45.0)
    return float(np.clip(score, 0.0, 1.0))


def compute_domain_adaptive_morphometry(
    cell: Dict[str, Any],
    gray_flat: np.ndarray,
    median_d: float,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute contrast-normalized morphometric scores & shape metrics for a single cell."""
    h, w = gray_flat.shape[:2]
    poly = cell.get("polygon") or []
    bx = cell["bbox"]
    ox, oy = int(bx[0]), int(bx[1])
    if len(poly) >= 3:
        cnt = np.array([[[int(round(p[0] - ox)), int(round(p[1] - oy))]] for p in poly], dtype=np.int32)
    else:
        r = max(5, int(round(cell["equiv_diameter_px"] / 2.0)))
        angles = np.linspace(0, 2 * math.pi, 16, endpoint=False)
        cnt = np.array([[[int(round(r + r * math.cos(a))), int(round(r + r * math.sin(a)))]] for a in angles], dtype=np.int32)

    smooth_cnt = _smooth_contour(cnt)
    area = max(1.0, float(cell["area_px"]))
    equiv_d = float(cell["equiv_diameter_px"])
    perim_raw = max(1.0, float(cv2.arcLength(cnt, True)))
    perim_smooth = max(1.0, float(cv2.arcLength(smooth_cnt, True)))
    circularity = float(np.clip((4.0 * math.pi * area) / (perim_smooth * perim_smooth), 0.0, 1.15))

    hull = cv2.convexHull(cnt)
    hull_area = max(1.0, float(cv2.contourArea(hull)))
    solidity = float(area / hull_area)

    if len(cnt) >= 5:
        (_, _), (ma, MA), _ = cv2.fitEllipse(cnt)
        minor_ax = max(1.0, min(ma, MA))
        major_ax = max(minor_ax, max(ma, MA))
        aspect_ratio = float(major_ax / minor_ax)
        eccentricity = float(math.sqrt(max(0.0, 1.0 - (minor_ax / major_ax) ** 2)))
    else:
        bw, bh = max(1.0, bx[2] - bx[0]), max(1.0, bx[3] - bx[1])
        aspect_ratio = float(max(bw, bh) / min(bw, bh))
        eccentricity = 0.0

    size_ratio = equiv_d / max(1.0, median_d)

    x1, y1, x2, y2 = [int(v) for v in bx]
    px1, py1 = max(0, x1 - 2), max(0, y1 - 2)
    px2, py2 = min(w, x2 + 2), min(h, y2 + 2)
    patch_raw = gray_flat[py1:py2, px1:px2]
    patch_norm = norm_patch_u8(patch_raw) if patch_raw.size > 0 else np.zeros((16, 16), dtype=np.uint8)

    # 1. Target cell (strict bullseye on flat-field gray — never stretch flat sepia noise into a fake dot!)
    target_score = compute_robust_target_score(patch_raw, aspect_ratio, circularity, solidity)

    # 2. Taper & Pencil / Teardrop
    taper_score = _compute_taper_score(smooth_cnt)
    pencil_score = (
        float(np.clip((aspect_ratio - 1.48) / 0.45, 0.0, 1.0))
        if (aspect_ratio >= 1.56 and taper_score < 0.38)
        else 0.0
    )
    teardrop_score = (
        float(np.clip((taper_score - 0.14) * 1.65, 0.0, 1.0))
        if (1.20 <= aspect_ratio <= 2.45 and taper_score >= 0.35)
        else 0.0
    )

    # 3. Spikey (contour defects + normalized rim jaggedness + bumpy surface texture)
    spikey_score = _compute_spikey_score(cnt, area, perim_raw, solidity)
    rim_jag = 0.0
    inner_roughness = 0.0
    if patch_norm.shape[0] >= 13 and patch_norm.shape[1] >= 13:
        ph, pw = patch_norm.shape
        cy_p, cx_p = ph / 2.0, pw / 2.0
        r_p = min(ph, pw) * 0.41
        rim_vals = []
        for k_ang in range(24):
            ang = (2.0 * math.pi * k_ang) / 24.0
            sx = int(round(cx_p + r_p * math.cos(ang)))
            sy = int(round(cy_p + r_p * math.sin(ang)))
            if 0 <= sx < pw and 0 <= sy < ph:
                rim_vals.append(float(patch_norm[sy, sx]))
        if len(rim_vals) >= 16:
            diffs = np.abs(np.diff(rim_vals + [rim_vals[0]]))
            rim_jag = float(np.mean(diffs))
            if rim_jag > 36.0:
                spikey_score = max(spikey_score, float(np.clip((rim_jag - 34.0) / 22.0, 0.0, 1.0)))

        # Interior texture roughness (catches knobby echinocytes / crumpled membranes)
        gx = cv2.Sobel(patch_norm, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch_norm, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx * gx + gy * gy)
        yy, xx = np.ogrid[:ph, :pw]
        dist = np.sqrt((xx - cx_p) ** 2 + (yy - cy_p) ** 2) / max(1.0, min(ph, pw) / 2.0)
        inner_g = grad_mag[dist <= 0.62]
        if inner_g.size >= 8:
            inner_roughness = float(np.mean(inner_g))
            if inner_roughness > 95.0 and solidity < 0.93:
                spikey_score = max(spikey_score, float(np.clip((inner_roughness - 85.0) / 55.0, 0.0, 0.85)))

    # 4. Broken (small irregular fragment or deep bite/notch)
    broken_score = 0.0
    if size_ratio < 0.76 and (circularity < 0.80 or solidity < 0.90):
        broken_score = float(np.clip(0.50 + (0.76 - size_ratio) * 1.3 + max(0.0, 0.90 - solidity) * 2.0, 0.0, 1.0))
    elif solidity < 0.81:
        broken_score = float(np.clip((0.86 - solidity) * 3.2, 0.0, 1.0))

    # 5. Damaged (distorted/crumpled membrane or strong internal disruption)
    damaged_score = 0.0
    if circularity < 0.78 and aspect_ratio < 1.65:
        damaged_score = float(np.clip((0.80 - circularity) * 2.6 + max(0.0, 0.91 - solidity) * 2.2, 0.0, 1.0))
    if inner_roughness > 105.0 and (circularity < 0.85 or solidity < 0.92):
        damaged_score = max(damaged_score, float(np.clip((inner_roughness - 95.0) / 50.0, 0.0, 0.85)))

    morph_scores = {
        "target_cell": round(target_score, 3),
        "teardrop_cell": round(teardrop_score, 3),
        "pencil_shape": round(pencil_score, 3),
        "broken": round(broken_score, 3),
        "spikey": round(spikey_score, 3),
        "damaged": round(damaged_score, 3),
    }
    metrics = {
        "size_ratio": round(size_ratio, 3),
        "circularity": round(circularity, 3),
        "solidity": round(solidity, 3),
        "aspect_ratio": round(aspect_ratio, 3),
        "eccentricity": round(eccentricity, 3),
        "taper_score": round(taper_score, 3),
        "rim_jag": round(rim_jag, 1),
        "inner_roughness": round(inner_roughness, 1),
    }
    return morph_scores, metrics


def process_replicate(rep_name: str) -> None:
    rep = db.get_replicate_by_name(rep_name)
    fields = db.list_fields(rep["id"])
    orig_raw = subprocess.check_output(["git", "show", f"origin/data-sync:saved_datasets/{rep_name}/seed.json"])
    orig_seed = json.loads(orig_raw.decode("utf-8"))
    orig_by_name = {f["name"]: f for f in orig_seed["fields"]}

    # Compute replicate median diameter for single-cell fields (e.g. FR2 Field 2)
    valid_meds = [f["median_diameter_px"] for f in fields if f.get("median_diameter_px") and f["total_rbcs"] >= 5]
    rep_med = float(np.median(valid_meds)) if valid_meds else 24.0

    rep_tot = Counter()
    print(f"\n==================== {rep_name} ====================")

    for f in fields:
        cells = db.list_cells(f["id"])
        orig_f = orig_by_name[f["name"]]
        orig_cells = orig_f["cells"]
        assert len(cells) == len(orig_cells), f"Cell count mismatch on {rep_name}/{f['name']}"

        if f["id"] == 78:
            # FR1 Field 8 already has full original labels; keep untouched + size_normal backfill
            updated_cells = []
            for c, oc in zip(cells, orig_cells):
                lbls = list(oc["labels"])
                if not any(s in lbls for s in SIZE_LABELS):
                    lbls.append("size_normal")
                updated_cells.append({
                    "cx": oc["cx"], "cy": oc["cy"], "bbox": c["bbox"], "polygon": c["polygon"],
                    "area_px": c["area_px"], "equiv_diameter_px": c["equiv_diameter_px"],
                    "labels": lbls, "scores": c["scores"], "metrics": c["metrics"],
                    "is_verified": oc.get("is_verified", False), "in_roi": oc.get("in_roi", True),
                })
            f_upd = db.save_field_analysis(
                field_id=f["id"], cells=updated_cells,
                median_diameter_px=f.get("median_diameter_px"),
                analysis_time_ms=int(f.get("analysis_time_ms") or 0),
                model_used=f.get("model_used") or "cellpose_sam_v2_gpu + mobilenetv3",
                fov=orig_f.get("fov"), grid_roi=orig_f.get("grid_roi"),
            )
        else:
            t0 = time.perf_counter()
            img_bgr = cv2.imread(f["file_path"])
            gray_flat, _ = preprocess_brightfield(img_bgr)
            in_roi_diams = [c["equiv_diameter_px"] for c in cells if c["in_roi"]]
            use_med = float(np.median(in_roi_diams)) if len(in_roi_diams) >= 5 else rep_med

            cnn_probs, med_dyn = predict_crops_gpu_8x_tta(gray_flat, cells)
            is_soft_optics = med_dyn < 65.0

            updated_cells = []
            for c, oc, cp in zip(cells, orig_cells, cnn_probs):
                orig_lbls = list(oc["labels"])
                orig_set = set(orig_lbls)
                is_user_abn = any(l in db.ABNORMAL_TRAIT_IDS for l in orig_set)

                morph_scores, metrics = compute_domain_adaptive_morphometry(c, gray_flat, use_med)

                # Fuse GPU CNN + contrast-normalized morphometry
                fused: Dict[str, float] = {}
                for k in CNN_CLASSES:
                    ms = morph_scores[k]
                    cs = float(cp[k])
                    if k == "pencil_shape":
                        fused[k] = round(max(0.55 * ms + 0.45 * cs, 0.85 * ms), 3)
                    elif k == "target_cell":
                        # Require real bullseye contrast (prevents flat sepia cells from false target hits)
                        if is_soft_optics and ms < 0.25 and cs < 0.85:
                            fused[k] = round(0.60 * ms + 0.40 * cs, 3)
                        else:
                            fused[k] = round(0.35 * ms + 0.65 * cs, 3)
                    elif k in ("spikey", "damaged", "broken"):
                        # Either strong morphometry OR strong CNN triggers (fixes the 0.65*cs ceiling!)
                        blend = 0.45 * ms + 0.55 * cs if is_soft_optics else 0.35 * ms + 0.65 * cs
                        fused[k] = round(max(blend, 0.90 * ms, 0.82 * cs), 3)
                    else:  # teardrop_cell
                        blend = 0.45 * ms + 0.55 * cs
                        fused[k] = round(max(blend, 0.85 * ms, 0.80 * cs), 3)

                merged = list(orig_lbls)
                if is_user_abn:
                    # 1. Size variation
                    if not any(s in orig_set for s in SIZE_LABELS):
                        sr = float(c["equiv_diameter_px"]) / max(1.0, use_med)
                        if sr < 0.82:
                            merged.append("smaller_than_normal")
                        elif sr > 1.18:
                            merged.append("larger_than_normal")
                        else:
                            merged.append("size_normal")
                    # 2. Multi-label Shape & Membrane (calibrated per class)
                    THRS = {
                        "target_cell": 0.52,
                        "teardrop_cell": 0.48,
                        "pencil_shape": 0.46,
                        "broken": 0.50,
                        "spikey": 0.46,
                        "damaged": 0.48,
                    }
                    for k, thr in THRS.items():
                        if fused[k] >= thr and k not in merged:
                            merged.append(k)
                else:
                    if not any(s in orig_set for s in SIZE_LABELS):
                        merged.append("size_normal")

                updated_cells.append({
                    "cx": float(oc["cx"]),
                    "cy": float(oc["cy"]),
                    "bbox": c["bbox"],
                    "polygon": c["polygon"],
                    "area_px": c["area_px"],
                    "equiv_diameter_px": c["equiv_diameter_px"],
                    "labels": merged,
                    "scores": fused,
                    "metrics": metrics,
                    "is_verified": bool(oc.get("is_verified", True)),
                    "in_roi": bool(oc.get("in_roi", True)),
                })

            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            f_upd = db.save_field_analysis(
                field_id=f["id"], cells=updated_cells,
                median_diameter_px=round(use_med, 2),
                analysis_time_ms=elapsed_ms,
                model_used="cellpose_sam_v2_gpu + mobilenetv3_8xtta_adaptive",
                fov=orig_f.get("fov"), grid_roi=orig_f.get("grid_roi"),
            )
            del img_bgr, gray_flat
            gc.collect()

        # Strict assertions against origin/data-sync
        orig_in_roi = [c for c in orig_cells if c.get("in_roi", True)]
        orig_counts = db.compute_counts_from_cells(orig_in_roi)
        assert f_upd["grid_roi"] == orig_f["grid_roi"]
        assert f_upd["total_rbcs"] == len(orig_in_roi)
        assert f_upd["counts"]["normal"] == orig_counts["normal"]
        assert f_upd["counts"]["abnormal_cells"] == orig_counts["abnormal_cells"]

        ct = f_upd["counts"]
        for k, v in ct.items():
            rep_tot[k] += int(v)
        rep_tot["total_rbcs"] += int(f_upd["total_rbcs"])
        print(
            f"  [{f_upd['name']:9s}] tot={f_upd['total_rbcs']:3d} (N={ct['normal']:2d},A={ct['abnormal_cells']:3d}) | "
            f"Shape(T={ct['target_cell']:2d},TD={ct['teardrop_cell']:2d},P={ct['pencil_shape']:2d}) | "
            f"Size(S={ct['smaller_than_normal']:2d},N={ct['size_normal']:3d},L={ct['larger_than_normal']:2d}) | "
            f"Memb(B={ct['broken']:2d},Sp={ct['spikey']:2d},D={ct['damaged']:2d})"
        )

    rep_fresh = db.get_replicate(rep["id"])
    fields_fresh = db.list_fields(rep["id"])
    cells_by_field = {ff["id"]: db.list_cells(ff["id"]) for ff in fields_fresh}
    build_replicate_seed_and_save_local(rep_fresh, fields_fresh, cells_by_field)
    print(
        f"  >> {rep_name} TOTAL: {rep_tot['total_rbcs']} (Norm={rep_tot['normal']}, Abn={rep_tot['abnormal_cells']}) | "
        f"Shape(T={rep_tot['target_cell']}, TD={rep_tot['teardrop_cell']}, P={rep_tot['pencil_shape']}) | "
        f"Size(S={rep_tot['smaller_than_normal']}, N={rep_tot['size_normal']}, L={rep_tot['larger_than_normal']}) | "
        f"Memb(B={rep_tot['broken']}, Sp={rep_tot['spikey']}, D={rep_tot['damaged']})"
    )


def render_audit_sheet() -> None:
    out_path = Path(r"C:\Users\Paulo\.gemini\antigravity\brain\4ee90fe3-cef7-4c36-a8e4-05929ec4ddf3\scratch\audit_abnormal_crops_v2.png")
    rows_img = []
    for rep_name in TARGET_REPLICATES:
        rep = db.get_replicate_by_name(rep_name)
        fields = db.list_fields(rep["id"])
        tiles = []
        for f in fields:
            if len(tiles) >= 12:
                break
            img = cv2.imread(f["file_path"])
            if img is None:
                continue
            h, w = img.shape[:2]
            for c in db.list_cells(f["id"]):
                if not c["in_roi"]:
                    continue
                lbls = set(c["labels"])
                if not any(l in db.ABNORMAL_TRAIT_IDS for l in lbls):
                    continue
                cx, cy = int(round(c["cx"])), int(round(c["cy"]))
                r = max(22, int(round(c["equiv_diameter_px"] * 1.1)))
                crop = img[max(0, cy - r) : min(h, cy + r), max(0, cx - r) : min(w, cx + r)]
                if crop.size == 0:
                    continue
                tile = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_CUBIC)
                short = [l[:3] for l in c["labels"] if l not in ("abnormal_cells", "normal")]
                txt = ",".join(short)[:18] if short else "NONE"
                cv2.rectangle(tile, (0, 76), (96, 96), (0, 0, 0), -1)
                cv2.putText(tile, txt, (2, 91), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 255, 255), 1, cv2.LINE_AA)
                tiles.append(tile)
                if len(tiles) >= 12:
                    break
        hdr = np.zeros((96, 60, 3), dtype=np.uint8)
        cv2.putText(hdr, rep_name, (6, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        while len(tiles) < 12:
            tiles.append(np.zeros((96, 96, 3), dtype=np.uint8))
        rows_img.append(np.hstack([hdr] + tiles))
    cv2.imwrite(str(out_path), np.vstack(rows_img))
    print(f"\nAudit sheet saved: {out_path}")


if __name__ == "__main__":
    t_all = time.perf_counter()
    for name in TARGET_REPLICATES:
        process_replicate(name)
    render_audit_sheet()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"\nDONE in {time.perf_counter() - t_all:.1f}s!")
