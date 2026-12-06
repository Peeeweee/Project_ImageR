import asyncio
import gc
import json
import uuid
from pathlib import Path
from typing import List, Optional

import cv2
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .. import database as db
from ..cloud_sync import schedule_background_sync
from ..config import CATEGORY_IDS, UPLOADS_DIR
from ..ml.classifier import finetune_on_verified_crops, get_training_stats, reset_local_model, save_verified_crop
from ..ml.dedup import compare_fingerprints, extract_fingerprint
from ..ml.pipeline import analyze_field, reclassify_field
from ..ml.preprocess import default_grid_roi, detect_circular_fov, point_in_grid_roi
from ..schemas import AnalyzeRequest, CellLabelUpdate, FieldGridUpdate, FieldRename, ReclassifyRequest

router = APIRouter(prefix="/api", tags=["fields"])


class ManualCellCreate(BaseModel):
    cx: float
    cy: float
    labels: List[str]
    radius_px: float = 10.0


class BulkCellDelete(BaseModel):
    cell_ids: List[int] = []
    clear_all: bool = False


class BulkCellRestore(BaseModel):
    cells: List[dict]


def _process_uploaded_batch(
    replicate_id: int,
    rep_name: str,
    rows: int,
    cols: int,
    start_idx: int,
    saved_files: List[tuple[str, Path]],
) -> tuple[List[dict], List[dict]]:
    """Run OpenCV decoding, FOV detection & same-replicate dedup in a worker thread (never blocks /api/health)."""
    created = []
    for orig_name, dest in saved_files:
        img = cv2.imread(str(dest))
        if img is None:
            dest.unlink(missing_ok=True)
            continue

        h, w = img.shape[:2]
        fov = detect_circular_fov(img)
        grid_roi = default_grid_roi(fov, w, h)
        field_name = f"Field {start_idx + len(created)}"
        del img

        f_rec = db.create_field(
            replicate_id=replicate_id,
            name=field_name,
            filename=orig_name,
            file_path=str(dest),
            width=w,
            height=h,
            grid_rows=rows,
            grid_cols=cols,
            grid_roi=grid_roi,
            fov=fov,
        )
        created.append(f_rec)

    # Fast same-replicate duplicate check (cross-replicate scan stays on the dedicated button to keep uploads fast)
    duplicates = []
    if created:
        db.touch_replicate(replicate_id)
        new_ids = {f["id"] for f in created}
        existing_fps = []
        for ef in db.list_fields(replicate_id):
            if ef["id"] in new_ids:
                continue
            fp = extract_fingerprint(ef["file_path"], ef["id"], replicate_id, rep_name, ef["name"])
            if fp:
                existing_fps.append(fp)

        new_fps = []
        for nf in created:
            fp = extract_fingerprint(nf["file_path"], nf["id"], replicate_id, rep_name, nf["name"])
            if not fp:
                continue
            for other in existing_fps + new_fps:
                m = compare_fingerprints(fp, other)
                if m:
                    duplicates.append(
                        {
                            "field_id": nf["id"],
                            "field_name": nf["name"],
                            "replicate_name": rep_name,
                            "matched_field_id": other.field_id,
                            "matched_field_name": other.field_name,
                            "matched_replicate_name": other.replicate_name,
                            "same_replicate": True,
                            **m,
                        }
                    )
                    break
            new_fps.append(fp)
    gc.collect()
    return created, duplicates


@router.post("/replicates/{replicate_id}/upload")
async def upload_fields(
    replicate_id: int,
    files: List[UploadFile] = File(...),
    grid_rows: Optional[int] = Form(None),
    grid_cols: Optional[int] = Form(None),
):
    rep = db.get_replicate(replicate_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Replicate not found")

    existing = db.list_fields(replicate_id)
    start_idx = len(existing) + 1
    rows = grid_rows or rep["grid_rows"]
    cols = grid_cols or rep["grid_cols"]

    rep_dir = UPLOADS_DIR / f"rep_{replicate_id}"
    rep_dir.mkdir(parents=True, exist_ok=True)

    saved_files: List[tuple[str, Path]] = []
    for offset, up in enumerate(files):
        orig_name = Path(up.filename or f"field_{start_idx + offset}.jpg").name
        ext = Path(orig_name).suffix.lower() or ".jpg"
        if ext not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
            continue

        dest = rep_dir / f"{uuid.uuid4().hex[:10]}_{orig_name}"
        content = await up.read()
        if not content:
            continue
        dest.write_bytes(content)
        saved_files.append((orig_name, dest))

    created, duplicates = await asyncio.to_thread(
        _process_uploaded_batch,
        replicate_id,
        rep["name"],
        rows,
        cols,
        start_idx,
        saved_files,
    )

    if created:
        schedule_background_sync(replicate_id, delay_sec=1.0)

    return {"uploaded": created, "count": len(created), "duplicates": duplicates}


@router.get("/fields/{field_id}")
def get_field_detail(field_id: int):
    f = db.get_field(field_id)
    if not f:
        raise HTTPException(status_code=404, detail="Field not found")
    cells = db.list_cells(field_id)
    return {"field": f, "cells": cells}


@router.get("/fields/{field_id}/image")
def get_field_image(field_id: int):
    f = db.get_field(field_id)
    if not f:
        raise HTTPException(status_code=404, detail="Field not found")
    p = Path(f["file_path"])
    if not p.exists():
        raise HTTPException(status_code=404, detail="Image file missing on disk")
    return FileResponse(str(p))


@router.delete("/fields/{field_id}")
def delete_field(field_id: int):
    f = db.get_field(field_id)
    if not f:
        raise HTTPException(status_code=404, detail="Field not found")
    rep_id = f["replicate_id"]
    Path(f["file_path"]).unlink(missing_ok=True)
    db.delete_field(field_id)
    schedule_background_sync(rep_id)
    return {"deleted": True}


@router.patch("/fields/{field_id}")
def rename_field(field_id: int, payload: FieldRename):
    updated = db.rename_field(field_id, payload.name)
    if not updated:
        raise HTTPException(status_code=404, detail="Field not found")
    schedule_background_sync(updated["replicate_id"])
    return {"field": updated}


def _recompute_field_roi_membership(field_id: int, grid_roi: dict) -> dict:
    """Dynamically re-evaluate which stored RBCs fall inside/outside the updated NxN grid."""
    f = db.get_field(field_id)
    if not f:
        return {}
    cells = db.list_cells(field_id)
    if not cells:
        return f

    w, h = f["width"], f["height"]
    in_roi_list = []
    with db.get_conn() as conn:
        for c in cells:
            bx = c["bbox"]
            inside = point_in_grid_roi(c["cx"], c["cy"], (bx[0], bx[1], bx[2], bx[3]), grid_roi, w, h)
            if inside != c["in_roi"]:
                conn.execute("UPDATE cells SET in_roi = ? WHERE id = ?", (int(inside), c["id"]))
            if inside:
                in_roi_list.append({"labels": c["labels"], "in_roi": True})
        counts = db.compute_counts_from_cells(in_roi_list)
        conn.execute(
            "UPDATE fields SET counts_json = ?, total_rbcs = ? WHERE id = ?",
            (json.dumps(counts), len(in_roi_list), field_id),
        )
    return db.get_field(field_id) or f


@router.put("/fields/{field_id}/grid")
def update_grid(field_id: int, payload: FieldGridUpdate):
    f = db.get_field(field_id)
    if not f:
        raise HTTPException(status_code=404, detail="Field not found")

    roi_dict = payload.grid_roi.model_dump()
    db.update_field_grid(field_id, payload.grid_rows, payload.grid_cols, roi_dict)
    updated = _recompute_field_roi_membership(field_id, roi_dict)

    if payload.apply_to_replicate:
        db.update_replicate(f["replicate_id"], grid_rows=payload.grid_rows, grid_cols=payload.grid_cols)
        for other in db.list_fields(f["replicate_id"]):
            if other["id"] != field_id:
                db.update_field_grid(other["id"], payload.grid_rows, payload.grid_cols, roi_dict)
                _recompute_field_roi_membership(other["id"], roi_dict)

    schedule_background_sync(f["replicate_id"])
    return {"field": updated, "cells": db.list_cells(field_id)}


@router.post("/fields/{field_id}/analyze")
def run_analysis(field_id: int, payload: AnalyzeRequest):
    try:
        result = analyze_field(
            field_id=field_id,
            use_cellpose=payload.use_cellpose,
            diameter_px=payload.diameter_px,
            small_threshold=payload.small_threshold,
            large_threshold=payload.large_threshold,
            min_cell_area_px=payload.min_cell_area_px,
            max_cell_area_px=payload.max_cell_area_px,
            browser_detections=[d.model_dump() for d in payload.browser_detections] if payload.browser_detections is not None else None,
            browser_provider=payload.browser_provider,
            sensitivity=payload.sensitivity,
        )
        if result and result.get("field"):
            schedule_background_sync(result["field"]["replicate_id"])
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")


@router.post("/fields/{field_id}/reclassify")
def run_reclassify(field_id: int, payload: ReclassifyRequest):
    """Instantly re-run morphometry/CNN thresholds on existing detections without re-segmenting."""
    try:
        res = reclassify_field(
            field_id=field_id,
            small_threshold=payload.small_threshold,
            large_threshold=payload.large_threshold,
            sensitivity=payload.sensitivity,
            preserve_verified=payload.preserve_verified,
        )
        if res and res.get("field"):
            schedule_background_sync(res["field"]["replicate_id"])
        return res
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reclassify failed: {e}")


@router.post("/replicates/{replicate_id}/analyze-all")
def run_batch_analysis(replicate_id: int, payload: AnalyzeRequest):
    rep = db.get_replicate(replicate_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Replicate not found")

    fields = db.list_fields(replicate_id)
    results = []
    for f in fields:
        res = analyze_field(
            field_id=f["id"],
            use_cellpose=payload.use_cellpose,
            diameter_px=payload.diameter_px,
            small_threshold=payload.small_threshold,
            large_threshold=payload.large_threshold,
            min_cell_area_px=payload.min_cell_area_px,
            max_cell_area_px=payload.max_cell_area_px,
        )
        results.append(res["field"])
    schedule_background_sync(replicate_id)
    return {"fields": results, "count": len(results)}


@router.patch("/cells/{cell_id}")
def update_cell(cell_id: int, payload: CellLabelUpdate):
    updated = db.update_cell_labels(cell_id, payload.labels, payload.is_verified)
    if not updated:
        raise HTTPException(status_code=404, detail="Cell not found")

    if payload.save_training_crop:
        field = db.get_field(updated["field_id"])
        if field:
            img = cv2.imread(field["file_path"])
            if img is not None:
                save_verified_crop(img, updated["bbox"], updated["labels"], field["id"], cell_id)

    field_now = db.get_field(updated["field_id"])
    if field_now:
        schedule_background_sync(field_now["replicate_id"])
    return {"cell": updated, "field": field_now}


@router.post("/fields/{field_id}/cells")
def add_manual_cell(field_id: int, payload: ManualCellCreate):
    """ImageJ-style manual point marker placement directly on the canvas."""
    f = db.get_field(field_id)
    if not f:
        raise HTTPException(status_code=404, detail="Field not found")

    r = max(4.0, float(payload.radius_px))
    cx, cy = float(payload.cx), float(payload.cy)
    bbox = [cx - r, cy - r, cx + r, cy + r]
    poly = [
        [cx - r, cy],
        [cx, cy - r],
        [cx + r, cy],
        [cx, cy + r],
    ]
    clean_labels = [l for l in dict.fromkeys(payload.labels) if l in CATEGORY_IDS]
    if not clean_labels:
        clean_labels = ["normal", "size_normal"]

    grid_roi = f.get("grid_roi")
    in_roi = True
    if grid_roi:
        in_roi = point_in_grid_roi(cx, cy, (bbox[0], bbox[1], bbox[2], bbox[3]), grid_roi, f["width"], f["height"])

    existing = db.list_cells(field_id)
    next_idx = (max((c["cell_index"] for c in existing), default=0)) + 1

    with db.get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO cells (
                field_id, cell_index, cx, cy, bbox_json, polygon_json,
                area_px, equiv_diameter_px, labels_json, scores_json,
                metrics_json, is_verified, in_roi
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                field_id,
                next_idx,
                cx,
                cy,
                json.dumps(bbox),
                json.dumps(poly),
                float(3.14159 * r * r),
                float(2.0 * r),
                json.dumps(clean_labels),
                json.dumps({}),
                json.dumps({"manual_marker": True}),
                int(in_roi),
            ),
        )
        new_id = cur.lastrowid

    # Trigger count refresh & save training crop
    updated_cell = db.update_cell_labels(new_id, clean_labels, is_verified=True)
    img = cv2.imread(f["file_path"])
    if img is not None and updated_cell:
        save_verified_crop(img, bbox, clean_labels, field_id, new_id)

    schedule_background_sync(f["replicate_id"])
    return {"cell": updated_cell, "field": db.get_field(field_id)}


@router.delete("/cells/{cell_id}")
def delete_cell(cell_id: int):
    with db.get_conn() as conn:
        row = conn.execute("SELECT field_id FROM cells WHERE id = ?", (cell_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Cell not found")
        field_id = row["field_id"]
        conn.execute("DELETE FROM cells WHERE id = ?", (cell_id,))
        all_rows = conn.execute("SELECT labels_json, in_roi FROM cells WHERE field_id = ?", (field_id,)).fetchall()
        in_roi_cells = [
            {"labels": json.loads(r["labels_json"]), "in_roi": bool(r["in_roi"])}
            for r in all_rows
            if r["in_roi"]
        ]
        counts = db.compute_counts_from_cells(in_roi_cells)
        next_status = "analyzed" if len(in_roi_cells) > 0 else "uploaded"
        conn.execute(
            "UPDATE fields SET counts_json = ?, total_rbcs = ?, status = ? WHERE id = ?",
            (json.dumps(counts), len(in_roi_cells), next_status, field_id),
        )
    f_after = db.get_field(field_id)
    if f_after:
        db.touch_replicate(f_after["replicate_id"])
        schedule_background_sync(f_after["replicate_id"])
    return {"deleted": True, "field": f_after}


@router.post("/fields/{field_id}/delete-cells")
def bulk_delete_field_cells(field_id: int, payload: BulkCellDelete):
    """Atomically delete specific cell IDs (or ALL cells when clear_all=True) from THIS field only."""
    f = db.get_field(field_id)
    if not f:
        raise HTTPException(status_code=404, detail="Field not found")
    ids = [int(cid) for cid in payload.cell_ids]
    deleted_count = 0
    with db.get_conn() as conn:
        if payload.clear_all:
            cur = conn.execute("DELETE FROM cells WHERE field_id = ?", (field_id,))
            deleted_count = cur.rowcount
        elif ids:
            placeholders = ",".join("?" for _ in ids)
            cur = conn.execute(
                f"DELETE FROM cells WHERE field_id = ? AND id IN ({placeholders})",
                [field_id, *ids],
            )
            deleted_count = cur.rowcount
        all_rows = conn.execute("SELECT labels_json, in_roi FROM cells WHERE field_id = ?", (field_id,)).fetchall()
        in_roi_cells = [
            {"labels": json.loads(r["labels_json"]), "in_roi": bool(r["in_roi"])}
            for r in all_rows
            if r["in_roi"]
        ]
        counts = db.compute_counts_from_cells(in_roi_cells)
        next_status = "analyzed" if len(in_roi_cells) > 0 else "uploaded"
        conn.execute(
            "UPDATE fields SET counts_json = ?, total_rbcs = ?, status = ? WHERE id = ?",
            (json.dumps(counts), len(in_roi_cells), next_status, field_id),
        )
    db.touch_replicate(f["replicate_id"])
    schedule_background_sync(f["replicate_id"])
    return {"deleted_count": deleted_count, "field": db.get_field(field_id), "cells": db.list_cells(field_id)}


@router.post("/fields/{field_id}/restore-cells")
def restore_field_cells(field_id: int, payload: BulkCellRestore):
    """Restore a field's cells from an Undo snapshot (THIS field only)."""
    f = db.get_field(field_id)
    if not f:
        raise HTTPException(status_code=404, detail="Field not found")
    updated = db.save_field_analysis(
        field_id=field_id,
        cells=payload.cells,
        median_diameter_px=f.get("median_diameter_px"),
        analysis_time_ms=int(f.get("analysis_time_ms") or 0),
        model_used=str(f.get("model_used") or "undo_restore"),
        fov=f.get("fov"),
        grid_roi=f.get("grid_roi"),
    )
    schedule_background_sync(f["replicate_id"])
    return {"restored_count": len(payload.cells), "field": updated, "cells": db.list_cells(field_id)}


@router.get("/ml/stats")
def ml_training_stats():
    """Return verified training crop counts per class and local CNN status."""
    return get_training_stats()


@router.post("/ml/finetune")
def trigger_finetune():
    """1-click local RTX GPU fine-tuning on user-verified cell crops."""
    try:
        return finetune_on_verified_crops()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fine-tuning failed: {e}")


@router.post("/ml/reset")
def trigger_reset_model():
    """Reset local fine-tuned CNN back to clean brightfield physics."""
    return reset_local_model()
