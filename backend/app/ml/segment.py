import gc
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import find_objects

from ..config import MODELS_DIR
from ..hardware import get_hardware_profile
from .preprocess import point_in_grid_roi

_CELLPOSE_MODEL = None
_CELLPOSE_MODE: Optional[str] = None
_ONNX_DETECTOR = None


def _get_onnx_detector():
    """Lazy-load the lightweight ~1.2 MB distilled TinyRBCUNet ONNX detector for CPU/cloud."""
    global _ONNX_DETECTOR
    if _ONNX_DETECTOR is not None:
        return _ONNX_DETECTOR
    model_path = MODELS_DIR / "rbc_detector.onnx"
    if not model_path.exists():
        return None
    try:
        import onnxruntime as ort

        hw = get_hardware_profile()
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = hw.onnx_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if hw.ram_total_gb <= 1.5:
            sess_opts.enable_cpu_mem_arena = False
            sess_opts.enable_mem_pattern = False
        _ONNX_DETECTOR = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        return _ONNX_DETECTOR
    except Exception:
        return None


def _refine_contour_from_point(
    gray_flat: np.ndarray,
    cx_full: float,
    cy_full: float,
    r: float,
) -> Optional[Tuple[List[List[float]], np.ndarray, float, List[float], Tuple[int, int]]]:
    """
    Trace the actual brightfield dark outer rim along 24 radial rays around (cx, cy, r)
    so WebGPU/ONNX point detections get real cell contours (teardrop, pencil, spikey, broken)
    instead of synthetic perfect circles.
    """
    h, w = gray_flat.shape[:2]
    n_rays = 24
    angles = np.linspace(0, 2 * math.pi, n_rays, endpoint=False)
    r_min = max(3.5, r * 0.52)
    r_max = min(42.0, r * 1.48)
    n_steps = max(8, int(round(r_max - r_min)) + 4)
    radii_grid = np.linspace(r_min, r_max, n_steps)

    # Check center brightness to verify valid brightfield patch
    ix0, iy0 = int(round(cx_full)), int(round(cy_full))
    if ix0 < 2 or iy0 < 2 or ix0 >= w - 2 or iy0 >= h - 2:
        return None
    inner_patch = gray_flat[max(0, iy0 - 2) : min(h, iy0 + 3), max(0, ix0 - 2) : min(w, ix0 + 3)]
    center_bright = float(np.percentile(inner_patch, 75))

    raw_radii = np.full(n_rays, r, dtype=np.float32)
    rim_drops = []
    for i, ang in enumerate(angles):
        ca, sa = math.cos(ang), math.sin(ang)
        xs = np.clip(np.round(cx_full + radii_grid * ca).astype(np.int32), 0, w - 1)
        ys = np.clip(np.round(cy_full + radii_grid * sa).astype(np.int32), 0, h - 1)
        vals = gray_flat[ys, xs].astype(np.float32)
        min_idx = int(np.argmin(vals))
        drop = center_bright - float(vals[min_idx])
        if drop >= 5.0:
            raw_radii[i] = float(radii_grid[min_idx])
            rim_drops.append(drop)

    if len(rim_drops) < 10:
        return None

    # Circular 3-tap median + light smoothing to reject single-ray neighbor hits while keeping shape
    padded = np.concatenate([raw_radii[-1:], raw_radii, raw_radii[:1]])
    med_r = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]], axis=0), axis=0)
    smooth_r = 0.25 * np.roll(med_r, -1) + 0.50 * med_r + 0.25 * np.roll(med_r, 1)

    poly = [[float(cx_full + smooth_r[i] * math.cos(angles[i])), float(cy_full + smooth_r[i] * math.sin(angles[i]))] for i in range(n_rays)]
    xs_p = [p[0] for p in poly]
    ys_p = [p[1] for p in poly]
    x1, y1, x2, y2 = min(xs_p), min(ys_p), max(xs_p), max(ys_p)
    ox, oy = int(math.floor(x1)), int(math.floor(y1))
    local_cnt = np.array([[[int(round(p[0] - ox)), int(round(p[1] - oy))]] for p in poly], dtype=np.int32)
    area = float(cv2.contourArea(local_cnt))
    if area < 16.0:
        return None
    bbox = [float(x1), float(y1), float(x2), float(y2)]
    return poly, local_cnt, area, bbox, (ox, oy)


def build_cells_from_points(
    points: List[Tuple[float, float, float]],
    grid_roi: Dict[str, Any],
    full_w: int,
    full_h: int,
    gray_flat: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Build full cell dicts (with rim-refined real contours when gray_flat is provided) from (cx, cy, r) detections."""
    cells: List[Dict[str, Any]] = []
    angles = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    for cx_full, cy_full, r in points:
        r = max(4.5, min(40.0, float(r)))
        refined = _refine_contour_from_point(gray_flat, cx_full, cy_full, r) if gray_flat is not None else None
        if refined is not None:
            poly, local_cnt, area, bbox, local_offset = refined
            equiv_d = float(2.0 * math.sqrt(area / math.pi))
        else:
            ri = max(5, int(round(r)))
            local_cnt = np.array(
                [[[int(round(ri + ri * math.cos(a))), int(round(ri + ri * math.sin(a)))]] for a in angles],
                dtype=np.int32,
            )
            poly = [[float(cx_full + r * math.cos(a)), float(cy_full + r * math.sin(a))] for a in angles]
            bbox = [float(cx_full - r), float(cy_full - r), float(cx_full + r), float(cy_full + r)]
            area = float(math.pi * r * r)
            equiv_d = float(2.0 * r)
            local_offset = (int(round(cx_full - ri)), int(round(cy_full - ri)))

        in_roi = point_in_grid_roi(cx_full, cy_full, (bbox[0], bbox[1], bbox[2], bbox[3]), grid_roi, full_w, full_h)
        cells.append(
            {
                "cx": float(cx_full),
                "cy": float(cy_full),
                "bbox": bbox,
                "polygon": poly,
                "area_px": area,
                "equiv_diameter_px": equiv_d,
                "local_contour": local_cnt,
                "local_offset": local_offset,
                "in_roi": in_roi,
            }
        )
    return cells


def _segment_onnx_rbc(
    img_bgr: np.ndarray,
    gray_flat: np.ndarray,
    grid_roi: Dict[str, Any],
    fov: Optional[Dict[str, float]],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> Optional[List[Dict[str, Any]]]:
    """Run the ~1.2 MB distilled TinyRBCUNet ONNX model on CPU (<250 ms, <40 MB RAM)."""
    sess = _get_onnx_detector()
    if sess is None:
        return None
    full_h, full_w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    crop = gray[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    if ch < 32 or cw < 32:
        return None

    inp = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    out = sess.run(None, {"input": inp[None, None, :, :]})[0][0]  # (2, 512, 512)
    heat = out[0]
    mask = (out[1] > 0.45).astype(np.uint8)

    peak_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    is_peak = (heat == cv2.dilate(heat, peak_k)) & (heat >= 0.32)
    pys, pxs = np.where(is_peak)
    if pys.size == 0:
        return []

    scores = heat[pys, pxs]
    order = np.argsort(-scores)
    dist_map = cv2.distanceTransform(mask, cv2.DIST_L2, 3)

    fov_cx = (fov["cx"] * full_w) if fov else (full_w / 2.0)
    fov_cy = (fov["cy"] * full_h) if fov else (full_h / 2.0)
    fov_r = (fov["r"] * min(full_w, full_h)) if fov else (min(full_w, full_h) * 0.49)

    sx = cw / 512.0
    sy = ch / 512.0
    scale_r = (sx + sy) / 2.0

    kept: List[Tuple[float, float, float]] = []
    for idx in order:
        py, px = int(pys[idx]), int(pxs[idx])
        cx_full = float(x1 + (px + 0.5) * sx)
        cy_full = float(y1 + (py + 0.5) * sy)
        if math.hypot(cx_full - fov_cx, cy_full - fov_cy) > fov_r * 0.98:
            continue
        r_512 = float(dist_map[py, px])
        r_full = max(6.0, min(26.0, (r_512 * 1.18 if r_512 >= 2.0 else 4.2) * scale_r))
        if any(math.hypot(cx_full - kx, cy_full - ky) < max(8.0, min(r_full, kr) * 1.25) for kx, ky, kr in kept):
            continue
        kept.append((cx_full, cy_full, r_full))

    return build_cells_from_points(kept, grid_roi, full_w, full_h, gray_flat=gray_flat)


def _get_cellpose_model():
    """
    Lazy-load Cellpose-SAM v2 (cpsam_v2) or Cellpose v3 cyto3 on CUDA RTX GPU.
    """
    global _CELLPOSE_MODEL, _CELLPOSE_MODE
    if _CELLPOSE_MODEL is not None:
        return _CELLPOSE_MODEL, _CELLPOSE_MODE
    try:
        import torch
        from cellpose import models

        use_gpu = torch.cuda.is_available()
        cp_dir = Path.home() / ".cellpose" / "models"
        if hasattr(models, "Cellpose"):
            _CELLPOSE_MODEL = models.Cellpose(gpu=use_gpu, model_type="cyto3")
            _CELLPOSE_MODE = "v3"
            return _CELLPOSE_MODEL, _CELLPOSE_MODE

        has_weights = cp_dir.exists() and any(
            p.is_file() and p.stat().st_size > 500_000_000 for p in cp_dir.glob("cpsam*")
        )
        if has_weights:
            _CELLPOSE_MODEL = models.CellposeModel(gpu=use_gpu)
            _CELLPOSE_MODE = "v4"
            return _CELLPOSE_MODEL, _CELLPOSE_MODE

        return None, None
    except Exception:
        return None, None


def _cleanup_gpu() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()


def _passes_rbc_rim_check(
    gray_flat: np.ndarray,
    local_mask: np.ndarray,
    x1: int,
    y1: int,
    bw: int,
    bh: int,
    used_cellpose: bool = True,
) -> bool:
    """
    Verify candidate is a real brightfield RBC (bright interior + dark outer rim)
    and NOT a dark scratch speck or empty flat background.
    """
    gh, gw = gray_flat.shape[:2]
    pad = 4
    py1, py2 = max(0, y1 - pad), min(gh, y1 + bh + pad)
    px1, px2 = max(0, x1 - pad), min(gw, x1 + bw + pad)
    padded_patch = gray_flat[py1:py2, px1:px2]
    if padded_patch.size == 0:
        return False

    padded_mask = np.zeros_like(padded_patch, dtype=np.uint8)
    oy, ox = y1 - py1, x1 - px1
    padded_mask[oy : oy + bh, ox : ox + bw] = local_mask

    outer_ring = cv2.subtract(
        cv2.dilate(padded_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1),
        cv2.erode(padded_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1),
    )
    interior_px = padded_patch[padded_mask > 0]
    if interior_px.size < 4:
        return False

    p85 = float(np.percentile(interior_px, 85))
    # Reject dark dust/scratch fragments while keeping softer-focus pale RBCs
    if p85 < (124.0 if used_cellpose else 128.0):
        return False

    cy_l = oy + bh / 2.0
    cx_l = ox + bw / 2.0
    ys, xs = np.where(outer_ring > 0)
    if ys.size < 8:
        return False

    vals = padded_patch[ys, xs]
    # Adaptive contrast threshold so soft-contrast brightfield photos (like MR2) work just as well on CPU as GPU
    min_drop = 7.0 if used_cellpose else 8.5
    max_rim = 179.0 if used_cellpose else 178.0
    req_quads = 2

    dark_quads = 0
    for q_mask in (ys < cy_l, ys >= cy_l, xs < cx_l, xs >= cx_l):
        q_vals = vals[q_mask]
        if q_vals.size >= 2:
            q_dark = float(np.percentile(q_vals, 25))
            if (p85 - q_dark) >= min_drop and q_dark <= max_rim:
                dark_quads += 1

    return dark_quads >= req_quads


def _hough_rescue_pale_rbcs(
    masks: np.ndarray,
    gray_flat: np.ndarray,
    clahe_roi: np.ndarray,
    existing_cells: List[Dict[str, Any]],
    med_d: float,
    grid_roi: Dict[str, Any],
    fov_cx: float,
    fov_cy: float,
    fov_r: float,
    offset_x: int,
    offset_y: int,
    full_w: int,
    full_h: int,
) -> List[Dict[str, Any]]:
    """
    Rescue pale / soft-focus circular RBCs inside the circular FOV that Cellpose missed.
    Strictly verified against BOTH interior brightness AND darker outer rim vs slide background.
    """
    rh, rw = gray_flat.shape[:2]
    dil_existing = cv2.dilate((masks > 0).astype(np.uint8), np.ones((7, 7), np.uint8))

    blur = cv2.GaussianBlur(clahe_roi, (5, 5), 1.2)
    min_r = max(5, int(round(med_d * 0.34)))
    max_r = max(min_r + 3, int(round(med_d * 0.58)))
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.0,
        minDist=max(10.0, med_d * 0.78),
        param1=70,
        param2=16,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is None:
        return []

    existing_pts = [(c["cx"], c["cy"]) for c in existing_cells]
    rescued: List[Dict[str, Any]] = []

    for x, y, r in circles[0]:
        xi, yi, ri = int(round(x)), int(round(y)), int(round(r))
        if xi < 0 or yi < 0 or xi >= rw or yi >= rh:
            continue
        if dil_existing[yi, xi]:
            continue

        cx_full = float(x + offset_x)
        cy_full = float(y + offset_y)
        # Strictly inside the circular microscope FOV (never in black corners!)
        if math.hypot(cx_full - fov_cx, cy_full - fov_cy) > fov_r * 0.96:
            continue
        if any(math.hypot(cx_full - ex, cy_full - ey) < med_d * 0.72 for ex, ey in existing_pts):
            continue

        pad = int(math.ceil(r * 1.6))
        x1, x2 = max(0, xi - pad), min(rw, xi + pad + 1)
        y1, y2 = max(0, yi - pad), min(rh, yi + pad + 1)
        patch = gray_flat[y1:y2, x1:x2].astype(np.float32)
        if patch.size < 25:
            continue

        yy, xx = np.mgrid[y1:y2, x1:x2]
        dist = np.hypot(xx - x, yy - y) / max(1.0, float(r))
        inner = patch[dist < 0.72]
        rim = patch[(dist >= 0.80) & (dist < 1.15)]
        bg = patch[(dist >= 1.30) & (dist < 1.60)]
        if inner.size < 6 or rim.size < 8 or bg.size < 8:
            continue

        rim_d = float(np.percentile(rim, 25))
        in_b = float(np.percentile(inner, 75))
        bg_m = float(np.median(bg))

        # Must be a true circular cell: bright interior, dark outer ring below BOTH interior and slide bg
        if (bg_m - rim_d) < 5.5 or (in_b - rim_d) < 8.5 or in_b < 140.0 or float(patch.mean()) < 115.0:
            continue

        # Build clean circular contour for the rescued cell
        angles = np.linspace(0, 2 * math.pi, 16, endpoint=False)
        local_cnt = np.array(
            [[[int(round(ri + ri * math.cos(a))), int(round(ri + ri * math.sin(a)))]] for a in angles],
            dtype=np.int32,
        )
        poly = [[float(cx_full + r * math.cos(a)), float(cy_full + r * math.sin(a))] for a in angles]
        area = float(math.pi * r * r)
        bbox = [float(cx_full - r), float(cy_full - r), float(cx_full + r), float(cy_full + r)]
        in_roi = point_in_grid_roi(cx_full, cy_full, (bbox[0], bbox[1], bbox[2], bbox[3]), grid_roi, full_w, full_h)

        existing_pts.append((cx_full, cy_full))
        rescued.append(
            {
                "cx": cx_full,
                "cy": cy_full,
                "bbox": bbox,
                "polygon": poly,
                "area_px": area,
                "equiv_diameter_px": float(2.0 * r),
                "local_contour": local_cnt,
                "local_offset": (int(cx_full - ri), int(cy_full - ri)),
                "in_roi": in_roi,
            }
        )

    return rescued


def _extract_cells_from_masks(
    masks: np.ndarray,
    gray_flat: np.ndarray,
    clahe_roi: np.ndarray,
    grid_roi: Dict[str, Any],
    fov: Optional[Dict[str, float]],
    min_area: float,
    max_area: float,
    offset_x: int = 0,
    offset_y: int = 0,
    full_w: int = 0,
    full_h: int = 0,
    used_cellpose: bool = False,
) -> List[Dict[str, Any]]:
    """Convert Cellpose/watershed masks into clean RBC detections + pale-cell Hough rescue."""
    cells: List[Dict[str, Any]] = []
    img_w = full_w or gray_flat.shape[1]
    img_h = full_h or gray_flat.shape[0]

    # Estimate median RBC diameter from raw masks to dynamically filter tiny scratch specks!
    raw_areas = np.bincount(masks.ravel())[1:]
    valid_areas = raw_areas[(raw_areas >= 80) & (raw_areas <= max_area)]
    med_d = float(2.0 * math.sqrt(np.median(valid_areas) / math.pi)) if valid_areas.size >= 5 else max(18.0, min(img_w, img_h) * 0.022)
    # Any speck smaller than 0.56 * median RBC diameter is glass-scratch noise (keeps microcytes >= 0.56x)
    dynamic_min_area = max(min_area, math.pi * ((med_d * 0.56) / 2.0) ** 2)

    fov_cx = (fov["cx"] * img_w) if fov else (img_w / 2.0)
    fov_cy = (fov["cy"] * img_h) if fov else (img_h / 2.0)
    fov_r = (fov["r"] * min(img_w, img_h)) if fov else (min(img_w, img_h) * 0.49)

    # Single-pass O(H*W) bounding slices via scipy.ndimage.find_objects (100x faster than repeated np.where!)
    slices = find_objects(masks)
    for obj_id, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        ys_slc, xs_slc = slc
        y1, y2_ex = int(ys_slc.start), int(ys_slc.stop)
        x1, x2_ex = int(xs_slc.start), int(xs_slc.stop)
        sub = masks[y1:y2_ex, x1:x2_ex] == obj_id
        area = float(np.count_nonzero(sub))
        if area < dynamic_min_area or area > max_area:
            continue

        bw = x2_ex - x1
        bh = y2_ex - y1
        x2 = x2_ex - 1
        y2 = y2_ex - 1

        short_side = min(bw, bh)
        long_side = max(bw, bh)
        if short_side < max(8, int(med_d * 0.35)):
            continue
        if long_side / max(1.0, float(short_side)) > 3.5:
            continue

        ly, lx = np.nonzero(sub)
        cx = float(lx.mean() + x1 + offset_x)
        cy = float(ly.mean() + y1 + offset_y)
        if math.hypot(cx - fov_cx, cy - fov_cy) > fov_r * 0.98:
            continue

        local_mask = sub.astype(np.uint8) * 255
        contours, _ = cv2.findContours(local_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        cnt_area = float(cv2.contourArea(cnt))
        if cnt_area < dynamic_min_area * 0.70:
            continue

        hull = cv2.convexHull(cnt)
        hull_area = max(1.0, float(cv2.contourArea(hull)))
        if (cnt_area / hull_area) < 0.60:
            continue

        if not _passes_rbc_rim_check(gray_flat, local_mask, x1, y1, bw, bh, used_cellpose=used_cellpose):
            continue

        epsilon = max(0.8, 0.015 * cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        poly = [[float(pt[0][0] + x1 + offset_x), float(pt[0][1] + y1 + offset_y)] for pt in approx]

        equiv_d = 2.0 * math.sqrt(area / math.pi)
        bbox = [float(x1 + offset_x), float(y1 + offset_y), float(x2 + offset_x), float(y2 + offset_y)]
        in_roi = point_in_grid_roi(cx, cy, (bbox[0], bbox[1], bbox[2], bbox[3]), grid_roi, img_w, img_h)

        cells.append(
            {
                "cx": cx,
                "cy": cy,
                "bbox": bbox,
                "polygon": poly,
                "area_px": area,
                "equiv_diameter_px": equiv_d,
                "local_contour": cnt,
                "local_offset": (x1 + offset_x, y1 + offset_y),
                "in_roi": in_roi,
            }
        )

    # Rescue pale / soft-focus circular RBCs strictly inside the circular FOV
    rescued = _hough_rescue_pale_rbcs(
        masks=masks,
        gray_flat=gray_flat,
        clahe_roi=clahe_roi,
        existing_cells=cells,
        med_d=med_d,
        grid_roi=grid_roi,
        fov_cx=fov_cx,
        fov_cy=fov_cy,
        fov_r=fov_r,
        offset_x=offset_x,
        offset_y=offset_y,
        full_w=img_w,
        full_h=img_h,
    )
    cells.extend(rescued)
    return cells


def _segment_brightfield_rbc(
    clahe_roi: np.ndarray,
    min_area: float,
    max_area: float,
) -> np.ndarray:
    """Fast scale-aware DoG-seeded brightfield watershed for CPU / cloud deployments."""
    img_min_dim = min(clahe_roi.shape[:2])
    s_small = max(2.2, img_min_dim * 0.0024)
    s_large = max(6.5, img_min_dim * 0.0078)
    g1 = cv2.GaussianBlur(clahe_roi.astype(np.float32), (0, 0), s_small)
    g2 = cv2.GaussianBlur(clahe_roi.astype(np.float32), (0, 0), s_large)
    dog = g1 - g2

    peak_d = max(11, int(round(img_min_dim * 0.0115)) | 1)
    peak_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (peak_d, peak_d))
    pos = dog[dog > 0]
    thresh = max(5.0, float(np.percentile(pos, 66)) if pos.size > 0 else 5.5)
    local_max = (dog == cv2.dilate(dog, peak_k)) & (dog >= thresh)

    body = (dog > 2.2).astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, k3, iterations=1)
    body = cv2.dilate(body, k3, iterations=2)

    peaks = (local_max & (body > 0)).astype(np.uint8) * 255
    num_markers, markers = cv2.connectedComponents(peaks)
    if num_markers <= 1:
        _, labels = cv2.connectedComponents(body)
        return labels.astype(np.int32)

    markers = markers + 1
    unknown = cv2.subtract(body, peaks)
    markers[unknown == 255] = 0

    bgr_ws = cv2.cvtColor(clahe_roi, cv2.COLOR_GRAY2BGR)
    cv2.watershed(bgr_ws, markers)
    return np.where(markers > 1, markers - 1, 0).astype(np.int32)


def segment_rbcs(
    img_bgr: np.ndarray,
    gray_flat: np.ndarray,
    clahe_img: np.ndarray,
    grid_roi: Dict[str, Any],
    fov: Optional[Dict[str, float]] = None,
    use_cellpose: bool = True,
    diameter_px: Optional[float] = None,
    min_area: float = 40.0,
    max_area: float = 4500.0,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Segment ALL RBCs across the circular microscope FOV using Cellpose-SAM v2 GPU +
    FOV-clamped Hough Ring Rescue for pale/soft-focus RBCs.
    """
    h, w = gray_flat.shape

    if fov:
        r_px = fov["r"] * min(w, h)
        x1 = max(0, int(fov["cx"] * w - r_px))
        y1 = max(0, int(fov["cy"] * h - r_px))
        x2 = min(w, int(fov["cx"] * w + r_px))
        y2 = min(h, int(fov["cy"] * h + r_px))
    else:
        x1, y1, x2, y2 = 0, 0, w, h

    roi_clahe = clahe_img[y1:y2, x1:x2]
    roi_flat = gray_flat[y1:y2, x1:x2]

    model_used = "brightfield_watershed"
    masks: Optional[np.ndarray] = None
    used_cellpose = False

    if use_cellpose:
        cp_model, cp_mode = _get_cellpose_model()
        if cp_model is not None:
            try:
                hw = get_hardware_profile()
                max_dim = float(hw.cellpose_max_dim)
                rh, rw = roi_clahe.shape
                scale = 1.0
                if max(rh, rw) > max_dim:
                    scale = max_dim / max(rh, rw)
                    inp = cv2.resize(roi_clahe, (int(rw * scale), int(rh * scale)), interpolation=cv2.INTER_AREA)
                else:
                    inp = roi_clahe

                est_diam = (diameter_px * scale) if diameter_px else max(16.0, min(34.0, min(w, h) * 0.024 * scale))
                if cp_mode == "v3":
                    cp_masks, _, _, _ = cp_model.eval(
                        inp, diameter=est_diam, channels=[0, 0], flow_threshold=0.6, cellprob_threshold=-1.0
                    )
                    model_used = "cellpose_cyto3_gpu"
                else:
                    out = cp_model.eval(inp, diameter=est_diam, flow_threshold=0.6, cellprob_threshold=-1.0)
                    cp_masks = out[0]
                    model_used = "cellpose_sam_v2_gpu"

                if scale != 1.0:
                    cp_masks = cv2.resize(cp_masks.astype(np.int32), (rw, rh), interpolation=cv2.INTER_NEAREST)
                masks = cp_masks.astype(np.int32)
                used_cellpose = True
            except Exception:
                masks = None
            finally:
                _cleanup_gpu()

    if masks is None or int(masks.max()) == 0:
        onnx_cells = _segment_onnx_rbc(img_bgr, gray_flat, grid_roi, fov, x1, y1, x2, y2)
        if onnx_cells is not None and len(onnx_cells) > 0:
            return onnx_cells, "tiny_rbc_unet_onnx"
        masks = _segment_brightfield_rbc(roi_clahe, min_area=min_area, max_area=max_area)
        model_used = "brightfield_watershed"
        used_cellpose = False

    cells = _extract_cells_from_masks(
        masks=masks,
        gray_flat=roi_flat,
        clahe_roi=roi_clahe,
        grid_roi=grid_roi,
        fov=fov,
        min_area=min_area,
        max_area=max_area,
        offset_x=x1,
        offset_y=y1,
        full_w=w,
        full_h=h,
        used_cellpose=used_cellpose,
    )
    return cells, model_used
