import time
from typing import Any, Dict, Optional

import cv2

from .. import database as db
from .classifier import predict_crops_cnn
from .morphometry import classify_cells_morphometry
from .preprocess import default_grid_roi, detect_circular_fov, preprocess_brightfield
from .segment import build_cells_from_points, segment_rbcs


def analyze_field(
    field_id: int,
    use_cellpose: bool = True,
    diameter_px: Optional[float] = None,
    small_threshold: float = 0.85,
    large_threshold: float = 1.15,
    min_cell_area_px: float = 35.0,
    max_cell_area_px: float = 4500.0,
    browser_detections: Optional[list] = None,
    browser_provider: Optional[str] = None,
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
        raw_cells = build_cells_from_points(pts, grid_roi, w, h)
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
    return {"field": updated_field, "cells": cells_saved}
