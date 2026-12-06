import gc
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from .. import database as db
from .classifier import predict_crops_cnn
from .morphometry import classify_cells_morphometry
from .preprocess import default_grid_roi, detect_circular_fov, preprocess_brightfield
from .segment import build_cells_from_points, segment_rbcs


def analyze_field(
    field_id: int,
    use_cellpose: bool = True,
    diameter_px: Optional[float] = None,
    small_threshold: float = 0.82,
    large_threshold: float = 1.18,
    min_cell_area_px: float = 35.0,
    max_cell_area_px: float = 4500.0,
    browser_detections: Optional[list] = None,
    browser_provider: Optional[str] = None,
    sensitivity: str = "balanced",
) -> Dict[str, Any]:
    """Run the full 2-stage RBC segmentation & multi-label morphology pipeline on a field."""
    t0 = time.perf_counter()
    field = db.get_field(field_id)
    if not field:
        raise ValueError(f"Field {field_id} not found")

    img_bgr = cv2.imread(field["file_path"])
    if img_bgr is None:
        raise ValueError(f"Could not read image at {field['file_path']}")

    h, w = img_bgr.shape[:2]
    fov = field.get("fov") or detect_circular_fov(img_bgr)
    grid_roi = field.get("grid_roi") or default_grid_roi(fov, w, h)

    gray_flat, clahe_img = preprocess_brightfield(img_bgr)

    if browser_detections is not None:
        pts = [(float(d["cx"]), float(d["cy"]), float(d.get("r", 10.0))) for d in browser_detections]
        raw_cells = build_cells_from_points(pts, grid_roi, w, h, gray_flat=gray_flat)
        prov = (browser_provider or "webgpu").lower()
        seg_model = f"browser_{prov}_unet"
    else:
        raw_cells, seg_model = segment_rbcs(
            img_bgr=img_bgr,
            gray_flat=gray_flat,
            clahe_img=clahe_img,
            grid_roi=grid_roi,
            fov=fov,
            use_cellpose=use_cellpose,
            diameter_px=diameter_px,
            min_area=min_cell_area_px,
            max_area=max_cell_area_px,
        )

    cnn_probs = predict_crops_cnn(gray_flat, raw_cells)
    classified_cells, median_d = classify_cells_morphometry(
        cells=raw_cells,
        gray_flat=gray_flat,
        clahe_img=clahe_img,
        small_threshold=small_threshold,
        large_threshold=large_threshold,
        cnn_probs=cnn_probs,
        sensitivity=sensitivity,
    )

    model_label = seg_model + (" + mobilenetv3" if cnn_probs is not None else " + morphometry")
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    updated_field = db.save_field_analysis(
        field_id=field_id,
        cells=classified_cells,
        median_diameter_px=median_d,
        analysis_time_ms=elapsed_ms,
        model_used=model_label,
        fov=fov,
        grid_roi=grid_roi,
    )
    cells_saved = db.list_cells(field_id)
    del img_bgr, gray_flat, clahe_img, raw_cells, classified_cells
    gc.collect()
    return {"field": updated_field, "cells": cells_saved}


def reclassify_field(
    field_id: int,
    small_threshold: float = 0.82,
    large_threshold: float = 1.18,
    sensitivity: str = "balanced",
    preserve_verified: bool = True,
) -> Dict[str, Any]:
    """
    Instantly re-run morphometry + CNN classification on existing segmented cells (<100 ms)
    without re-running Cellpose/ONNX segmentation. Preserves user-verified manual labels.
    """
    t0 = time.perf_counter()
    field = db.get_field(field_id)
    if not field:
        raise ValueError(f"Field {field_id} not found")

    existing = db.list_cells(field_id)
    if not existing:
        return {"field": field, "cells": []}

    img_bgr = cv2.imread(field["file_path"])
    if img_bgr is None:
        raise ValueError(f"Could not read image at {field['file_path']}")

    gray_flat, clahe_img = preprocess_brightfield(img_bgr)

    raw_cells: List[Dict[str, Any]] = []
    for c in existing:
        poly = c.get("polygon") or []
        bx = c["bbox"]
        ox, oy = int(bx[0]), int(bx[1])
        if len(poly) >= 3:
            local_cnt = np.array([[[int(round(p[0] - ox)), int(round(p[1] - oy))]] for p in poly], dtype=np.int32)
        else:
            r = max(5, int(round(c["equiv_diameter_px"] / 2.0)))
            angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            local_cnt = np.array(
                [[[int(round(r + r * np.cos(a))), int(round(r + r * np.sin(a)))]] for a in angles],
                dtype=np.int32,
            )
        raw_cells.append(
            {
                "cx": c["cx"],
                "cy": c["cy"],
                "bbox": c["bbox"],
                "polygon": poly,
                "area_px": c["area_px"],
                "equiv_diameter_px": c["equiv_diameter_px"],
                "local_contour": local_cnt,
                "in_roi": c["in_roi"],
                "is_verified": c["is_verified"],
                "orig_labels": c["labels"],
                "orig_scores": c["scores"],
                "orig_metrics": c["metrics"],
            }
        )

    cnn_probs = predict_crops_cnn(gray_flat, raw_cells)
    classified, median_d = classify_cells_morphometry(
        cells=raw_cells,
        gray_flat=gray_flat,
        clahe_img=clahe_img,
        small_threshold=small_threshold,
        large_threshold=large_threshold,
        cnn_probs=cnn_probs,
        sensitivity=sensitivity,
    )

    if preserve_verified:
        for orig, nxt in zip(raw_cells, classified):
            if orig["is_verified"]:
                nxt["labels"] = orig["orig_labels"]
                nxt["is_verified"] = True

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    updated_field = db.save_field_analysis(
        field_id=field_id,
        cells=classified,
        median_diameter_px=median_d,
        analysis_time_ms=elapsed_ms,
        model_used=field.get("model_used") or "reclassified",
        fov=field.get("fov"),
        grid_roi=field.get("grid_roi"),
    )
    del img_bgr, gray_flat, clahe_img, raw_cells, classified
    gc.collect()
    return {"field": updated_field, "cells": db.list_cells(field_id)}
