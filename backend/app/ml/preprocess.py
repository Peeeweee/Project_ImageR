import math
from typing import Any, Dict, Tuple

import cv2
import numpy as np


def detect_circular_fov(img_bgr: np.ndarray) -> Dict[str, float]:
    """Detect the circular microscope eyepiece field of view (normalized coordinates)."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Eyepiece border is dark; threshold lightly above black vignette
    blur = cv2.GaussianBlur(gray, (15, 15), 0)
    thresh_val = max(18, int(np.percentile(blur, 15) * 0.6 + 12))
    _, mask = cv2.threshold(blur, thresh_val, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"cx": 0.5, "cy": 0.5, "r": 0.48}

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.15 * w * h:
        return {"cx": 0.5, "cy": 0.5, "r": 0.48}

    (cx, cy), r = cv2.minEnclosingCircle(largest)
    # Inset slightly by 3% to avoid chromatic aberration right on the dark rim
    r_safe = max(min(r * 0.97, min(w, h) * 0.5), min(w, h) * 0.15)
    return {
        "cx": float(cx / w),
        "cy": float(cy / h),
        "r": float(r_safe / min(w, h)),
    }


def default_grid_roi(fov: Dict[str, float], width: int, height: int) -> Dict[str, Any]:
    """Suggest a centered NxN counting grid ROI inside the circular FOV."""
    min_dim = min(width, height)
    side_px = fov["r"] * min_dim * 1.10
    w_norm = min(0.85, side_px / width)
    h_norm = min(0.85, side_px / height)
    x_norm = max(0.02, min(1.0 - w_norm - 0.02, fov["cx"] - w_norm / 2.0))
    y_norm = max(0.02, min(1.0 - h_norm - 0.02, fov["cy"] - h_norm / 2.0))
    return {
        "x": round(float(x_norm), 4),
        "y": round(float(y_norm), 4),
        "width": round(float(w_norm), 4),
        "height": round(float(h_norm), 4),
        "angle_deg": 0.0,
        "l_rule": True,
    }


def preprocess_brightfield(img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalize uneven illumination (flat-field correction) and apply CLAHE
    for crisp unstained brightfield hemocytometer RBCs.
    Returns (gray_norm, clahe_enhanced).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    ksize = max(31, int(min(h, w) * 0.06) | 1)
    bg = cv2.GaussianBlur(gray, (ksize, ksize), 0)
    bg = np.clip(bg, 1.0, 255.0)

    # Flat-field ratio preserves cell contrast while removing lighting gradients
    flat = np.clip((gray / bg) * 180.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(flat)
    return flat, enhanced


def point_in_grid_roi(
    cx: float,
    cy: float,
    bbox: Tuple[float, float, float, float],
    grid_roi: Dict[str, Any],
    img_w: int,
    img_h: int,
) -> bool:
    """
    Check if a cell belongs inside the (possibly rotated) NxN grid ROI.
    Applies standard hemocytometer L-rule when grid_roi['l_rule'] is True:
    - Include cells touching top or left outer boundary
    - Exclude cells touching bottom or right outer boundary
    """
    rx = grid_roi["x"] * img_w
    ry = grid_roi["y"] * img_h
    rw = max(1.0, grid_roi["width"] * img_w)
    rh = max(1.0, grid_roi["height"] * img_h)
    angle_rad = -math.radians(float(grid_roi.get("angle_deg", 0.0)))

    center_x = rx + rw / 2.0
    center_y = ry + rh / 2.0

    def to_local(px: float, py: float) -> Tuple[float, float]:
        dx = px - center_x
        dy = py - center_y
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        lx = dx * cos_a - dy * sin_a + rw / 2.0
        ly = dx * sin_a + dy * cos_a + rh / 2.0
        return lx / rw, ly / rh

    u, v = to_local(cx, cy)
    l_rule = bool(grid_roi.get("l_rule", True))

    if not l_rule:
        return 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0

    x1, y1, x2, y2 = bbox
    corners = [
        to_local(x1, y1),
        to_local(x2, y1),
        to_local(x1, y2),
        to_local(x2, y2),
    ]
    u_min = min(c[0] for c in corners)
    u_max = max(c[0] for c in corners)
    v_min = min(c[1] for c in corners)
    v_max = max(c[1] for c in corners)

    # Completely outside
    if u_max < 0.0 or u_min > 1.0 or v_max < 0.0 or v_min > 1.0:
        return False

    # L-rule: exclude cells crossing bottom (v > 1) or right (u > 1) edge
    if u_max > 1.0 and u_min < 1.0:
        return False
    if v_max > 1.0 and v_min < 1.0:
        return False

    # Include cells strictly inside or touching top (v <= 0) / left (u <= 0)
    return 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 or (
        (u_min <= 0.0 <= u_max and 0.0 <= v <= 1.0)
        or (v_min <= 0.0 <= v_max and 0.0 <= u <= 1.0)
    )
