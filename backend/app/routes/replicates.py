from fastapi import APIRouter, HTTPException

from .. import database as db
from ..schemas import ReplicateCreate, ReplicateUpdate

router = APIRouter(prefix="/api/replicates", tags=["replicates"])


@router.get("")
def list_replicates():
    return {"replicates": db.list_replicates()}


@router.post("")
def create_replicate(payload: ReplicateCreate):
    rep = db.create_replicate(payload.name.strip(), payload.grid_rows, payload.grid_cols)
    return {"replicate": rep}


@router.get("/{replicate_id}")
def get_replicate(replicate_id: int):
    rep = db.get_replicate(replicate_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Replicate not found")
    fields = db.list_fields(replicate_id)
    return {"replicate": rep, "fields": fields}


@router.patch("/{replicate_id}")
def update_replicate(replicate_id: int, payload: ReplicateUpdate):
    rep = db.update_replicate(replicate_id, payload.name, payload.grid_rows, payload.grid_cols)
    if not rep:
        raise HTTPException(status_code=404, detail="Replicate not found")
    return {"replicate": rep}


@router.delete("/{replicate_id}")
def delete_replicate(replicate_id: int):
    ok = db.delete_replicate(replicate_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Replicate not found")
    return {"deleted": True}
