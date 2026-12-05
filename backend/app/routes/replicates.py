import io
import json
import re
import threading
import zipfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from .. import database as db
from ..cloud_sync import (
    SERVER_BOOT_ID,
    build_replicate_seed_and_save_local,
    cancel_background_sync,
    delete_replicate_from_cloud,
    schedule_background_sync,
)
from ..config import UPLOADS_DIR
from ..ml.dedup import compare_fingerprints, extract_fingerprint
from ..schemas import ReplicateCreate, ReplicateUpdate

router = APIRouter(prefix="/api/replicates", tags=["replicates"])


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_")
    return cleaned or "replicate"


@router.get("")
def list_replicates():
    return {"replicates": db.list_replicates()}


@router.post("")
def create_replicate(payload: ReplicateCreate):
    rep = db.create_replicate(payload.name.strip(), payload.grid_rows, payload.grid_cols)
    return {"replicate": rep}


@router.post("/import-backup")
async def import_replicate_backup(file: UploadFile = File(...)):
    """Import & merge a replicate backup .zip without overwriting existing replicates."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty backup file")

    try:
        zf = zipfile.ZipFile(io.BytesIO(raw), "r")
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="Invalid .zip backup file")

    with zf:
        if "seed.json" not in zf.namelist():
            raise HTTPException(status_code=400, detail="Backup .zip is missing seed.json")
        try:
            data = json.loads(zf.read("seed.json").decode("utf-8"))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid seed.json: {e}")

        rep_meta = data.get("replicate") or {}
        base_name = str(rep_meta.get("name") or "Imported Replicate").strip() or "Imported Replicate"

        existing_names = {r["name"].strip().lower() for r in db.list_replicates()}
        final_name = base_name
        if final_name.lower() in existing_names:
            idx = 1
            while True:
                cand = f"{base_name} (Imported)" if idx == 1 else f"{base_name} (Imported {idx})"
                if cand.lower() not in existing_names:
                    final_name = cand
                    break
                idx += 1

        rep = db.create_replicate(
            final_name,
            int(rep_meta.get("grid_rows", 4)),
            int(rep_meta.get("grid_cols", 4)),
        )
        rep_upload_dir = UPLOADS_DIR / f"rep_{rep['id']}"
        rep_upload_dir.mkdir(parents=True, exist_ok=True)

        zip_members = set(zf.namelist())
        fields_imported = 0
        cells_imported = 0

        for idx, f_data in enumerate(data.get("fields", []), start=1):
            bundled_img = Path(str(f_data.get("bundled_image") or f_data.get("filename") or f"Field_{idx}.jpg")).name
            img_member = f"images/{bundled_img}"
            dst_img = rep_upload_dir / bundled_img
            if img_member in zip_members:
                dst_img.write_bytes(zf.read(img_member))

            f_rec = db.create_field(
                replicate_id=rep["id"],
                name=str(f_data.get("name") or f"Field {idx}"),
                filename=str(f_data.get("filename") or bundled_img),
                file_path=str(dst_img),
                width=int(f_data.get("width") or 0),
                height=int(f_data.get("height") or 0),
                grid_rows=int(f_data.get("grid_rows", rep["grid_rows"])),
                grid_cols=int(f_data.get("grid_cols", rep["grid_cols"])),
                grid_roi=f_data.get("grid_roi"),
                fov=f_data.get("fov"),
            )
            cells = f_data.get("cells") or []
            if cells:
                db.save_field_analysis(
                    field_id=f_rec["id"],
                    cells=cells,
                    median_diameter_px=f_data.get("median_diameter_px"),
                    analysis_time_ms=int(f_data.get("analysis_time_ms") or 0),
                    model_used=str(f_data.get("model_used") or "imported_backup"),
                    fov=f_data.get("fov"),
                    grid_roi=f_data.get("grid_roi"),
                )
                cells_imported += len(cells)
            fields_imported += 1

    return {
        "replicate": rep,
        "fields_imported": fields_imported,
        "cells_imported": cells_imported,
    }


@router.post("/restore-snapshot")
async def restore_replicate_snapshot(
    file: UploadFile = File(...),
    overwrite: bool = Form(True),
):
    """
    Restore a replicate snapshot (.zip from Browser Vault or Backup), overwriting the matching
    replicate in-place when `overwrite=True` so labmate progress survives server restarts
    without creating duplicate '(Imported)' copies.
    """
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty snapshot file")
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw), "r")
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="Invalid .zip snapshot file")

    with zf:
        if "seed.json" not in zf.namelist():
            raise HTTPException(status_code=400, detail="Snapshot .zip is missing seed.json")
        try:
            data = json.loads(zf.read("seed.json").decode("utf-8"))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid seed.json: {e}")

        rep_meta = data.get("replicate") or {}
        base_name = str(rep_meta.get("name") or "Restored Replicate").strip() or "Restored Replicate"
        seed_updated = str(rep_meta.get("updated_at") or "").strip() or None
        grid_rows = int(rep_meta.get("grid_rows", 4))
        grid_cols = int(rep_meta.get("grid_cols", 4))

        existing = db.get_replicate_by_name(base_name) if overwrite else None
        overwritten = False
        if existing is not None:
            overwritten = True
            rep = db.update_replicate(existing["id"], name=base_name, grid_rows=grid_rows, grid_cols=grid_cols)
            db.clear_replicate_fields(existing["id"])
        else:
            rep = db.create_replicate(base_name, grid_rows, grid_cols, updated_at=seed_updated)

        rep_upload_dir = UPLOADS_DIR / f"rep_{rep['id']}"
        rep_upload_dir.mkdir(parents=True, exist_ok=True)

        zip_members = set(zf.namelist())
        fields_imported = 0
        cells_imported = 0

        for idx, f_data in enumerate(data.get("fields", []), start=1):
            bundled_img = Path(str(f_data.get("bundled_image") or f_data.get("filename") or f"Field_{idx}.jpg")).name
            img_member = f"images/{bundled_img}"
            dst_img = rep_upload_dir / bundled_img
            if img_member in zip_members:
                dst_img.write_bytes(zf.read(img_member))

            f_rec = db.create_field(
                replicate_id=rep["id"],
                name=str(f_data.get("name") or f"Field {idx}"),
                filename=str(f_data.get("filename") or bundled_img),
                file_path=str(dst_img),
                width=int(f_data.get("width") or 0),
                height=int(f_data.get("height") or 0),
                grid_rows=int(f_data.get("grid_rows", rep["grid_rows"])),
                grid_cols=int(f_data.get("grid_cols", rep["grid_cols"])),
                grid_roi=f_data.get("grid_roi"),
                fov=f_data.get("fov"),
            )
            cells = f_data.get("cells") or []
            if cells:
                db.save_field_analysis(
                    field_id=f_rec["id"],
                    cells=cells,
                    median_diameter_px=f_data.get("median_diameter_px"),
                    analysis_time_ms=int(f_data.get("analysis_time_ms") or 0),
                    model_used=str(f_data.get("model_used") or "vault_restored"),
                    fov=f_data.get("fov"),
                    grid_roi=f_data.get("grid_roi"),
                )
                cells_imported += len(cells)
            fields_imported += 1

        if seed_updated:
            db.set_replicate_updated_at(rep["id"], seed_updated)
            rep = db.get_replicate(rep["id"]) or rep

    schedule_background_sync(rep["id"], delay_sec=1.0)
    return {
        "replicate": rep,
        "fields_imported": fields_imported,
        "cells_imported": cells_imported,
        "overwritten": overwritten,
    }


@router.post("/save-all-persistent")
def save_all_replicates_persistent():
    """Persistently save ALL replicates to saved_datasets/ + GitHub data-sync."""
    reps = db.list_replicates()
    results = []
    any_cloud = False
    for r in reps:
        cancel_background_sync(r["id"])
        db.touch_replicate(r["id"])
        rep = db.get_replicate(r["id"]) or r
        fields = db.list_fields(r["id"])
        cells_by_field = {f["id"]: db.list_cells(f["id"]) for f in fields}
        res = build_replicate_seed_and_save_local(rep, fields, cells_by_field)
        any_cloud = any_cloud or bool(res.get("cloud_synced"))
        results.append(res)
    return {
        "saved": True,
        "count": len(results),
        "cloud_synced": any_cloud,
        "server_boot_id": SERVER_BOOT_ID,
        "results": results,
    }


@router.get("/{replicate_id}/backup")
def backup_replicate(replicate_id: int):
    """Export a self-contained .zip backup (images + grid + all cell labels) for safe sharing/merging."""
    rep = db.get_replicate(replicate_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Replicate not found")

    fields = db.list_fields(replicate_id)
    seed_fields = []
    buf = io.BytesIO()

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        used_names = set()
        for idx, f in enumerate(fields, start=1):
            src_path = Path(f["file_path"])
            ext = src_path.suffix or ".jpg"
            base = _safe_filename(f["name"] or f"Field_{idx}")
            bundled_name = f"{base}{ext}"
            n = 2
            while bundled_name.lower() in used_names:
                bundled_name = f"{base}_{n}{ext}"
                n += 1
            used_names.add(bundled_name.lower())

            if src_path.exists():
                zf.write(src_path, arcname=f"images/{bundled_name}")

            cells = db.list_cells(f["id"])
            seed_cells = [
                {
                    "cx": c["cx"],
                    "cy": c["cy"],
                    "bbox": c["bbox"],
                    "polygon": c["polygon"],
                    "area_px": c["area_px"],
                    "equiv_diameter_px": c["equiv_diameter_px"],
                    "labels": c["labels"],
                    "scores": c["scores"],
                    "metrics": c["metrics"],
                    "is_verified": c["is_verified"],
                    "in_roi": c["in_roi"],
                }
                for c in cells
            ]
            seed_fields.append(
                {
                    "name": f["name"],
                    "filename": f["filename"],
                    "bundled_image": bundled_name,
                    "width": f["width"],
                    "height": f["height"],
                    "grid_rows": f["grid_rows"],
                    "grid_cols": f["grid_cols"],
                    "grid_roi": f["grid_roi"],
                    "fov": f["fov"],
                    "median_diameter_px": f["median_diameter_px"],
                    "analysis_time_ms": f["analysis_time_ms"],
                    "model_used": f["model_used"],
                    "cells": seed_cells,
                }
            )

        seed_payload = {
            "replicate": {
                "name": rep["name"],
                "grid_rows": rep["grid_rows"],
                "grid_cols": rep["grid_cols"],
                "updated_at": rep.get("updated_at") or rep.get("created_at"),
            },
            "fields": seed_fields,
        }
        zf.writestr("seed.json", json.dumps(seed_payload, indent=2))

    buf.seek(0)
    filename = f"{_safe_filename(rep['name'])}_backup.zip"
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/{replicate_id}")
def get_replicate(replicate_id: int):
    rep = db.get_replicate(replicate_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Replicate not found")
    fields = db.list_fields(replicate_id)
    return {"replicate": rep, "fields": fields}


@router.patch("/{replicate_id}")
def update_replicate(replicate_id: int, payload: ReplicateUpdate):
    old_rep = db.get_replicate(replicate_id)
    if not old_rep:
        raise HTTPException(status_code=404, detail="Replicate not found")
    rep = db.update_replicate(replicate_id, payload.name, payload.grid_rows, payload.grid_cols)
    if not rep:
        raise HTTPException(status_code=404, detail="Replicate not found")
    if payload.name and old_rep["name"].strip().lower() != rep["name"].strip().lower():
        old_name = old_rep["name"]
        threading.Thread(target=delete_replicate_from_cloud, args=(old_name,), daemon=True).start()
    schedule_background_sync(replicate_id)
    return {"replicate": rep}


@router.delete("/{replicate_id}")
def delete_replicate(replicate_id: int):
    rep = db.get_replicate(replicate_id)
    cancel_background_sync(replicate_id)
    ok = db.delete_replicate(replicate_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Replicate not found")
    if rep:
        threading.Thread(target=delete_replicate_from_cloud, args=(rep["name"],), daemon=True).start()
    return {"deleted": True}


@router.post("/{replicate_id}/save-persistent")
def save_replicate_persistent(replicate_id: int):
    """Persistently save replicate (images, grids, all cell labels) to saved_datasets/ + GitHub data-sync."""
    rep = db.get_replicate(replicate_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Replicate not found")
    cancel_background_sync(replicate_id)
    db.touch_replicate(replicate_id)
    rep = db.get_replicate(replicate_id) or rep
    fields = db.list_fields(replicate_id)
    cells_by_field = {f["id"]: db.list_cells(f["id"]) for f in fields}
    return build_replicate_seed_and_save_local(rep, fields, cells_by_field)


@router.get("/{replicate_id}/scan-duplicates")
def scan_replicate_duplicates(replicate_id: int, include_cross_replicate: bool = True):
    """Scan a replicate for exact duplicates, near-duplicates, and repositioned/overlapping microscope fields."""
    rep = db.get_replicate(replicate_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Replicate not found")

    target_fields = db.list_fields(replicate_id)
    target_fps = []
    for f in target_fields:
        fp = extract_fingerprint(f["file_path"], f["id"], replicate_id, rep["name"], f["name"])
        if fp:
            target_fps.append(fp)

    matches = []
    # 1. Within-replicate pairs
    for i in range(len(target_fps)):
        for j in range(i + 1, len(target_fps)):
            m = compare_fingerprints(target_fps[j], target_fps[i])
            if m:
                matches.append(
                    {
                        "field_id": target_fps[j].field_id,
                        "field_name": target_fps[j].field_name,
                        "replicate_name": rep["name"],
                        "matched_field_id": target_fps[i].field_id,
                        "matched_field_name": target_fps[i].field_name,
                        "matched_replicate_name": rep["name"],
                        "same_replicate": True,
                        **m,
                    }
                )

    # 2. Cross-replicate pairs (catches same specimen accidentally uploaded to another replicate!)
    if include_cross_replicate:
        for other_rep in db.list_replicates():
            if other_rep["id"] == replicate_id:
                continue
            other_fps = []
            for of in db.list_fields(other_rep["id"]):
                fp = extract_fingerprint(of["file_path"], of["id"], other_rep["id"], other_rep["name"], of["name"])
                if fp:
                    other_fps.append(fp)
            for tfp in target_fps:
                for ofp in other_fps:
                    m = compare_fingerprints(tfp, ofp)
                    if m:
                        matches.append(
                            {
                                "field_id": tfp.field_id,
                                "field_name": tfp.field_name,
                                "replicate_name": rep["name"],
                                "matched_field_id": ofp.field_id,
                                "matched_field_name": ofp.field_name,
                                "matched_replicate_name": other_rep["name"],
                                "same_replicate": False,
                                **m,
                            }
                        )

    return {
        "replicate_id": replicate_id,
        "fields_scanned": len(target_fps),
        "matches": matches,
    }
