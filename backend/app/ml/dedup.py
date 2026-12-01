"""
3-Tier Microscopy Duplicate & Repositioned-Overlap Detector:
  Tier 1: Exact file match (SHA-256)
  Tier 2: Near-duplicate / re-compressed / brightness-shifted match (64-bit DCT pHash)
  Tier 3: Repositioned / shifted / rotated / zoomed overlapping microscope field
          (OpenCV SIFT keypoints masked inside circular eyepiece FOV + Lowe's ratio test
           + RANSAC Similarity Transform `estimateAffinePartial2D` + overlap % estimation)
"""
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .preprocess import detect_circular_fov

WORK_SIZE = 640


@dataclass
class FieldFingerprint:
    field_id: int
    replicate_id: int
    replicate_name: str
    field_name: str
    sha256: str
    phash: int
    kps: List[Tuple[float, float]]
    des: Optional[np.ndarray]
    fov_mask_area: float


_FP_CACHE: Dict[str, FieldFingerprint] = {}


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_phash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    med = float(np.median(dct[1:, 1:]))
    bits = (dct > med).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return val


def _hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def extract_fingerprint(
    file_path: str,
    field_id: int,
    replicate_id: int,
    replicate_name: str,
    field_name: str,
) -> Optional[FieldFingerprint]:
    p = Path(file_path)
    if not p.exists():
        return None
    stat = p.stat()
    cache_key = f"{p.resolve()}::{stat.st_mtime_ns}::{stat.st_size}"
    cached = _FP_CACHE.get(cache_key)
    if cached is not None:
        return FieldFingerprint(
            field_id=field_id,
            replicate_id=replicate_id,
            replicate_name=replicate_name,
            field_name=field_name,
            sha256=cached.sha256,
            phash=cached.phash,
            kps=cached.kps,
            des=cached.des,
            fov_mask_area=cached.fov_mask_area,
        )

    sha = _compute_sha256(p)
    img = cv2.imread(str(p))
    if img is None:
        return None

    h, w = img.shape[:2]
    fov = detect_circular_fov(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Resize to standard 640px max dimension for fast, consistent SIFT matching
    scale = WORK_SIZE / float(max(h, w))
    nw, nh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    g_small = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)

    # Local CLAHE boosts RBC morphology texture regardless of exposure/brightness differences
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(g_small)
    ph = _compute_phash(clahe)

    # Mask strictly inside the circular eyepiece FOV (r * 0.88) so black borders never create false keypoints
    mask = np.zeros((nh, nw), dtype=np.uint8)
    cx = int(round(fov["cx"] * nw))
    cy = int(round(fov["cy"] * nh))
    rad = max(16, int(round(fov["r"] * min(nw, nh) * 0.88)))
    cv2.circle(mask, (cx, cy), rad, 255, -1)

    sift = cv2.SIFT_create(nfeatures=900, contrastThreshold=0.025, edgeThreshold=12)
    kps_raw, des = sift.detectAndCompute(clahe, mask)
    kps = [(float(k.pt[0]), float(k.pt[1])) for k in (kps_raw or [])]

    fp = FieldFingerprint(
        field_id=field_id,
        replicate_id=replicate_id,
        replicate_name=replicate_name,
        field_name=field_name,
        sha256=sha,
        phash=ph,
        kps=kps,
        des=des,
        fov_mask_area=float(math.pi * rad * rad),
    )
    if len(_FP_CACHE) > 250:
        _FP_CACHE.clear()
    _FP_CACHE[cache_key] = fp
    return fp


def compare_fingerprints(a: FieldFingerprint, b: FieldFingerprint) -> Optional[Dict[str, Any]]:
    """
    Compare two microscope fields and return match details if they are:
      - exact_duplicate (SHA-256 identical)
      - near_duplicate (pHash Hamming <= 7)
      - repositioned_overlap (SIFT + RANSAC similarity transform with >= 18 geometric inliers)
    """
    # Tier 1: Exact file duplicate
    if a.sha256 == b.sha256:
        return {
            "match_type": "exact_duplicate",
            "confidence": 100,
            "overlap_pct": 100,
            "inliers": 999,
            "rotation_deg": 0.0,
            "shift_px": 0,
            "reason": "Exact duplicate file (identical SHA-256)",
        }

    # Tier 2: Perceptual near-duplicate (strict <= 3/64 to avoid false positives from identical circular eyepiece masks)
    hdist = _hamming64(a.phash, b.phash)
    if hdist <= 3:
        conf = max(92, 100 - hdist * 2)
        return {
            "match_type": "near_duplicate",
            "confidence": conf,
            "overlap_pct": conf,
            "inliers": 0,
            "rotation_deg": 0.0,
            "shift_px": 0,
            "reason": f"Near-duplicate image (visual hash distance {hdist}/64)",
        }

    # Tier 3: SIFT + Lowe's Ratio Test + RANSAC Similarity Transform (catches shifted, rotated & zoomed overlaps!)
    if a.des is None or b.des is None or len(a.kps) < 12 or len(b.kps) < 12:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = matcher.knnMatch(a.des, b.des, k=2)
    good = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.72 * n.distance:
                good.append(m)

    if len(good) < 14:
        return None

    src_pts = np.float32([a.kps[m.queryIdx] for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([b.kps[m.trainIdx] for m in good]).reshape(-1, 1, 2)

    # Similarity transform (translation + rotation + uniform scale): ideal for microscope stage repositioning!
    M, inlier_mask = cv2.estimateAffinePartial2D(
        src_pts,
        dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.5,
        maxIters=2000,
        confidence=0.995,
    )
    if M is None or inlier_mask is None:
        return None

    inliers = int(inlier_mask.sum())
    if inliers < 22:
        return None

    # Validate realistic microscope zoom/scale (0.65x to 1.55x)
    scale = math.hypot(float(M[0, 0]), float(M[0, 1]))
    if scale < 0.65 or scale > 1.55:
        return None

    # Ensure matched inliers span a real spatial spread (not clustered on a single dust speck!)
    inlier_pts = src_pts[inlier_mask.ravel() == 1].reshape(-1, 2)
    spread = float(np.hypot(np.ptp(inlier_pts[:, 0]), np.ptp(inlier_pts[:, 1])))
    if spread < 55.0:
        return None

    angle_deg = round(math.degrees(math.atan2(float(M[1, 0]), float(M[0, 0]))), 1)
    # Estimate center shift in 640px workspace coordinates
    cx, cy = WORK_SIZE / 2.0, WORK_SIZE / 2.0
    tx = float(M[0, 0] * cx + M[0, 1] * cy + M[0, 2] - cx)
    ty = float(M[1, 0] * cx + M[1, 1] * cy + M[1, 2] - cy)
    shift_px = int(round(math.hypot(tx, ty)))

    # Estimate circular FOV overlap % from center-to-center distance between two circles of radius R
    R = math.sqrt(max(1.0, a.fov_mask_area) / math.pi)
    d = float(shift_px)
    if d >= 2 * R:
        overlap_pct = max(15, min(40, int(round(inliers * 0.8))))
    elif d <= 1.0:
        overlap_pct = 98
    else:
        part = R * R * math.acos(max(-1.0, min(1.0, d / (2 * R))))
        tri = 0.5 * d * math.sqrt(max(0.0, 4 * R * R - d * d))
        inter = 2 * part - tri
        overlap_pct = int(round(max(10.0, min(99.0, (inter / (math.pi * R * R)) * 100.0))))

    confidence = min(99, 70 + inliers)
    parts = [f"~{overlap_pct}% overlapping specimen ({inliers} matched RBC landmarks)"]
    if abs(angle_deg) >= 2.0:
        parts.append(f"rotated {angle_deg:+.0f}°")
    if shift_px >= 10:
        parts.append(f"shifted {shift_px}px")

    return {
        "match_type": "repositioned_overlap",
        "confidence": confidence,
        "overlap_pct": overlap_pct,
        "inliers": inliers,
        "rotation_deg": angle_deg,
        "shift_px": shift_px,
        "reason": " • ".join(parts),
    }
