import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def _compute_target_score(patch_clahe: np.ndarray, aspect_ratio: float) -> float:
    """
    Target cells (codocytes) in unstained brightfield hemocytometer images appear as
    a round/oval cell with a distinct SMALL BLACK/DARK DOT in the center surrounded
    by a BRIGHT RING and a DARK OUTER RIM (bullseye pattern).
    """
    if aspect_ratio > 1.65:
        return 0.0
    h, w = patch_clahe.shape
    if h < 9 or w < 9:
        return 0.0

    cy, cx = h / 2.0, w / 2.0
    r_max = min(h, w) / 2.0
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(1.0, r_max)

    # Small inner core catches pinpoint dark center dots without bright-ring bleed
    core = patch_clahe[dist <= 0.30]
    mid_ring = patch_clahe[(dist > 0.30) & (dist <= 0.68)]
    outer_rim = patch_clahe[(dist > 0.68) & (dist <= 0.98)]

    if core.size < 2 or mid_ring.size < 6 or outer_rim.size < 6:
        return 0.0

    # Pinpoint dark dot check: 10th percentile & min of core vs bright ring
    core_dark = float(np.percentile(core, 15))
    core_min = float(core.min())
    ring_bright = float(np.percentile(mid_ring, 80))
    ring_med = float(np.median(mid_ring))
    outer_dark = float(np.percentile(outer_rim, 25))

    # 1. Center must contain a genuine dark dot relative to the surrounding bright ring
    dot_dip = ring_med - core_min
    core_contrast = ring_bright - core_dark
    rim_contrast = ring_bright - outer_dark

    # Strictly rule out bright-center normal RBCs (like Marker #299!)
    if float(core.mean()) >= float(mid_ring.mean()) - 10.0:
        return 0.0
    if dot_dip < 24.0 or core_contrast < 24.0 or rim_contrast < 18.0:
        return 0.0

    # 2. True Target Cells have a sharp dark pit right inside the bright ring
    score = min(dot_dip / 40.0, core_contrast / 42.0, rim_contrast / 34.0)
    return float(np.clip(score, 0.0, 1.0))


def _compute_taper_score(cnt: np.ndarray) -> float:
    """
    Teardrop cells (dacryocytes) are pear-shaped: rounded on one end and tapered
    to a point on the opposite end along the major axis.
    """
    if len(cnt) < 6:
        return 0.0
    pts = cnt.reshape(-1, 2).astype(np.float32)
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, np.argmax(eigvals)]
    minor = eigvecs[:, np.argmin(eigvals)]

    proj_maj = centered @ major
    proj_min = centered @ minor
    span = float(proj_maj.max() - proj_maj.min())
    if span < 6.0:
        return 0.0

    p_min = proj_maj.min()
    low_band = proj_min[proj_maj <= p_min + span * 0.33]
    high_band = proj_min[proj_maj >= p_min + span * 0.67]
    if low_band.size < 2 or high_band.size < 2:
        return 0.0

    w_low = float(low_band.max() - low_band.min())
    w_high = float(high_band.max() - high_band.min())
    big_w = max(w_low, w_high, 1.0)
    small_w = min(w_low, w_high)
    asymmetry = (big_w - small_w) / big_w
    return float(np.clip(asymmetry, 0.0, 1.0))


def _compute_spikey_score(cnt: np.ndarray, area: float, perimeter: float, solidity: float) -> float:
    """
    Spikey cells (echinocytes / acanthocytes) have serrated membranes:
    elevated perimeter-to-convex-perimeter ratio, radial variance, and multiple convexity defects.
    """
    hull_pts = cv2.convexHull(cnt)
    hull_perim = max(1.0, float(cv2.arcLength(hull_pts, True)))
    perim_ratio = perimeter / hull_perim

    pts = cnt.reshape(-1, 2).astype(np.float32)
    center = pts.mean(axis=0)
    radii = np.linalg.norm(pts - center, axis=1)
    radial_cv = float(radii.std() / max(1.0, radii.mean()))

    defect_count = 0
    try:
        hull_idx = cv2.convexHull(cnt, returnPoints=False)
        if hull_idx is not None and len(hull_idx) > 3:
            defects = cv2.convexityDefects(cnt, hull_idx)
            if defects is not None:
                eq_r = math.sqrt(max(1.0, area) / math.pi)
                for d in defects[:, 0, :]:
                    depth_px = d[3] / 256.0
                    if depth_px >= max(1.0, eq_r * 0.08):
                        defect_count += 1
    except Exception:
        pass

    score = 0.0
    if perim_ratio > 1.07:
        score += min(0.45, (perim_ratio - 1.07) * 2.8)
    if solidity < 0.92:
        score += min(0.35, (0.92 - solidity) * 2.6)
    if defect_count >= 3:
        score += min(0.45, defect_count * 0.09)
    if radial_cv > 0.12:
        score += min(0.25, (radial_cv - 0.12) * 1.6)
    return float(np.clip(score, 0.0, 1.0))


def _smooth_contour(cnt: np.ndarray) -> np.ndarray:
    """
    Lightly smooth discrete pixel contours using circular 3-point averaging so small 16-24 px
    RBC masks do not suffer from pixel-staircase perimeter inflation when computing circularity.
    """
    pts = cnt.reshape(-1, 2).astype(np.float32)
    if len(pts) < 8:
        return cnt
    smoothed = 0.25 * np.roll(pts, -1, axis=0) + 0.50 * pts + 0.25 * np.roll(pts, 1, axis=0)
    return smoothed.reshape(-1, 1, 2)


SENSITIVITY_OFFSETS: Dict[str, float] = {
    "strict": 0.08,
    "balanced": 0.0,
    "sensitive": -0.07,
}


def classify_cells_morphometry(
    cells: List[Dict[str, Any]],
    gray_flat: np.ndarray,
    clahe_img: Optional[np.ndarray] = None,
    small_threshold: float = 0.82,
    large_threshold: float = 1.18,
    cnn_probs: Optional[List[Dict[str, float]]] = None,
    sensitivity: str = "balanced",
) -> Tuple[List[Dict[str, Any]], Optional[float]]:
    """
    Compute exact Size Variation + multi-label Cell Shape & Membrane Condition
    using quantitative morphometry optionally blended with CNN probabilities.
    """
    if not cells:
        return [], None

    in_roi_diams = [c["equiv_diameter_px"] for c in cells if c.get("in_roi", True)]
    all_diams = in_roi_diams if in_roi_diams else [c["equiv_diameter_px"] for c in cells]
    median_d = float(np.median(all_diams)) if all_diams else 18.0

    # Use raw flat-field gray (NOT CLAHE) so artificial CLAHE noise doesn't trigger false Target/Spikey hits!
    intensity_src = gray_flat
    h, w = intensity_src.shape
    sens_delta = SENSITIVITY_OFFSETS.get((sensitivity or "balanced").lower(), 0.0)
    results: List[Dict[str, Any]] = []

    for idx, cell in enumerate(cells):
        cnt = cell["local_contour"]
        smooth_cnt = _smooth_contour(cnt)
        area = float(cell["area_px"])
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
            x1, y1, x2, y2 = cell["bbox"]
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            aspect_ratio = float(max(bw, bh) / min(bw, bh))
            eccentricity = 0.0

        x1, y1, x2, y2 = [int(v) for v in cell["bbox"]]
        px1, py1 = max(0, x1 - 1), max(0, y1 - 1)
        px2, py2 = min(w, x2 + 1), min(h, y2 + 1)
        patch = intensity_src[py1:py2, px1:px2]

        size_ratio = equiv_d / max(1.0, median_d)

        # Morphometric scores (0..1) — pure brightfield physics & geometry (stain-invariant!)
        target_score = _compute_target_score(patch, aspect_ratio)
        taper_score = _compute_taper_score(smooth_cnt)
        # Pencil shape (elliptocyte / cigar cell): elongated & symmetric (aspect_ratio >= 1.68)
        pencil_score = (
            float(np.clip((aspect_ratio - 1.54) / 0.52, 0.0, 1.0))
            if (aspect_ratio >= 1.66 and taper_score < 0.36)
            else 0.0
        )
        # Teardrop cell (dacryocyte): genuine pear asymmetry (tighter aspect >= 1.26 & taper >= 0.40 reduces false hits)
        teardrop_score = (
            float(np.clip((taper_score - 0.12) * 1.55, 0.0, 1.0))
            if (1.26 <= aspect_ratio <= 2.35 and taper_score >= 0.40)
            else 0.0
        )
        spikey_score = _compute_spikey_score(cnt, area, perim_raw, solidity)
        # Measure outer-rim intensity serration (catches real crenated/spikey cells without over-triggering on smooth discs)
        if patch.shape[0] >= 13 and patch.shape[1] >= 13:
            ph, pw = patch.shape
            cy_p, cx_p = ph / 2.0, pw / 2.0
            r_p = min(ph, pw) * 0.42
            rim_vals = []
            for k_ang in range(24):
                ang = (2.0 * math.pi * k_ang) / 24.0
                sx = int(round(cx_p + r_p * math.cos(ang)))
                sy = int(round(cy_p + r_p * math.sin(ang)))
                if 0 <= sx < pw and 0 <= sy < ph:
                    rim_vals.append(float(patch[sy, sx]))
            if len(rim_vals) >= 16:
                diffs = np.abs(np.diff(rim_vals + [rim_vals[0]]))
                rim_jag = float(np.mean(diffs))
                if rim_jag > 22.0:
                    spikey_score = max(spikey_score, float(np.clip((rim_jag - 20.0) / 14.0, 0.0, 1.0)))

        broken_score = 0.0
        if size_ratio < 0.70 and (circularity < 0.76 or solidity < 0.88):
            broken_score = float(np.clip(0.55 + (0.70 - size_ratio) + (0.88 - solidity), 0.0, 1.0))
        elif solidity < 0.76:
            broken_score = float(np.clip((0.82 - solidity) * 3.0, 0.0, 1.0))

        damaged_score = 0.0
        if circularity < 0.70 and aspect_ratio < 1.62:
            damaged_score = float(np.clip((0.73 - circularity) * 2.5 + max(0.0, 0.88 - solidity) * 1.8, 0.0, 1.0))

        scores: Dict[str, float] = {
            "target_cell": round(target_score, 3),
            "teardrop_cell": round(teardrop_score, 3),
            "pencil_shape": round(pencil_score, 3),
            "spikey": round(spikey_score, 3),
            "broken": round(broken_score, 3),
            "damaged": round(damaged_score, 3),
        }

        if cnn_probs is not None and idx < len(cnn_probs):
            cp = cnn_probs[idx]
            for k in list(scores.keys()):
                if k not in cp:
                    continue
                if k == "pencil_shape":
                    # Blend geometry + CNN evenly for Pencil Shape
                    scores[k] = round(0.55 * scores[k] + 0.45 * float(cp[k]), 3)
                else:
                    # 65% calibrated RTX-trained Brightfield CNN + 35% brightfield physics
                    scores[k] = round(0.35 * scores[k] + 0.65 * float(cp[k]), 3)

        labels: List[str] = []

        # 1. Size Variation
        if size_ratio < small_threshold:
            labels.append("smaller_than_normal")
        elif size_ratio > large_threshold:
            labels.append("larger_than_normal")
        else:
            labels.append("size_normal")

        # 2. Cell Shape (adjusted by sensitivity preset)
        if scores["target_cell"] >= (0.56 + sens_delta):
            labels.append("target_cell")
        if scores["teardrop_cell"] >= (0.50 + sens_delta):
            labels.append("teardrop_cell")
        if scores["pencil_shape"] >= (0.50 + sens_delta):
            labels.append("pencil_shape")

        # 3. Membrane Condition (adjusted by sensitivity preset)
        if scores["broken"] >= (0.54 + sens_delta):
            labels.append("broken")
        if scores["spikey"] >= (0.50 + sens_delta):
            labels.append("spikey")
        if scores["damaged"] >= (0.54 + sens_delta):
            labels.append("damaged")

        # 4. Baseline Normal
        abnormal_set = {"target_cell", "teardrop_cell", "pencil_shape", "broken", "spikey", "damaged"}
        if "size_normal" in labels and not any(lbl in abnormal_set for lbl in labels):
            labels.insert(0, "normal")

        metrics = {
            "size_ratio": round(size_ratio, 3),
            "circularity": round(circularity, 3),
            "solidity": round(solidity, 3),
            "aspect_ratio": round(aspect_ratio, 3),
            "eccentricity": round(eccentricity, 3),
            "taper_score": round(taper_score, 3),
        }

        results.append(
            {
                "cx": cell["cx"],
                "cy": cell["cy"],
                "bbox": cell["bbox"],
                "polygon": cell["polygon"],
                "area_px": cell["area_px"],
                "equiv_diameter_px": cell["equiv_diameter_px"],
                "labels": labels,
                "scores": scores,
                "metrics": metrics,
                "is_verified": bool(cell.get("is_verified", False)),
                "in_roi": cell["in_roi"],
            }
        )

    return results, round(median_d, 2)
