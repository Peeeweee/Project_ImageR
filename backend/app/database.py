import json
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import BASE_DIR, CATEGORY_IDS, DB_PATH, SAVED_DATASETS_DIR, UPLOADS_DIR


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_conn():
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS replicates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                grid_rows INTEGER NOT NULL DEFAULT 4,
                grid_cols INTEGER NOT NULL DEFAULT 4,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS fields (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                replicate_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                grid_rows INTEGER NOT NULL DEFAULT 4,
                grid_cols INTEGER NOT NULL DEFAULT 4,
                grid_roi_json TEXT,
                fov_json TEXT,
                status TEXT NOT NULL DEFAULT 'uploaded',
                total_rbcs INTEGER NOT NULL DEFAULT 0,
                counts_json TEXT NOT NULL DEFAULT '{}',
                median_diameter_px REAL,
                analysis_time_ms INTEGER,
                model_used TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (replicate_id) REFERENCES replicates(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS cells (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                field_id INTEGER NOT NULL,
                cell_index INTEGER NOT NULL,
                cx REAL NOT NULL,
                cy REAL NOT NULL,
                bbox_json TEXT NOT NULL,
                polygon_json TEXT NOT NULL,
                area_px REAL NOT NULL,
                equiv_diameter_px REAL NOT NULL,
                labels_json TEXT NOT NULL,
                scores_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                is_verified INTEGER NOT NULL DEFAULT 0,
                in_roi INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY (field_id) REFERENCES fields(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_fields_replicate ON fields(replicate_id);
            CREATE INDEX IF NOT EXISTS idx_cells_field ON cells(field_id);

            CREATE TABLE IF NOT EXISTS deleted_seeds (
                name_lower TEXT PRIMARY KEY,
                deleted_at TEXT NOT NULL
            );
            """
        )
    try:
        from .cloud_sync import pull_cloud_datasets_to_local

        pull_cloud_datasets_to_local()
    except Exception:
        pass
    seed_bundled_datasets()
    backfill_missing_counts()


def backfill_missing_counts() -> None:
    """Ensure existing fields have up-to-date counts_json keys (e.g., abnormal_cells)."""
    with get_conn() as conn:
        rows = conn.execute("SELECT id, counts_json FROM fields").fetchall()
        for r in rows:
            try:
                cur = json.loads(r["counts_json"] or "{}")
            except Exception:
                cur = {}
            if "abnormal_cells" in cur:
                continue
            cell_rows = conn.execute(
                "SELECT labels_json, in_roi FROM cells WHERE field_id = ?",
                (r["id"],),
            ).fetchall()
            in_roi_cells = [
                {"labels": json.loads(c["labels_json"]), "in_roi": bool(c["in_roi"])}
                for c in cell_rows
                if c["in_roi"]
            ]
            new_counts = compute_counts_from_cells(in_roi_cells)
            conn.execute(
                "UPDATE fields SET counts_json = ? WHERE id = ?",
                (json.dumps(new_counts), r["id"]),
            )


def seed_bundled_datasets() -> None:
    """
    Deployment-safe auto-seeder: automatically restore any saved dataset bundles in
    saved_datasets/*/seed.json (like PauNami Replicates) if not already present in the DB.
    """
    saved_root = SAVED_DATASETS_DIR
    if not saved_root.exists():
        return

    with get_conn() as conn:
        existing_names = {
            r["name"].strip().lower()
            for r in conn.execute("SELECT name FROM replicates").fetchall()
        }
        deleted_names = {
            r["name_lower"].strip().lower()
            for r in conn.execute("SELECT name_lower FROM deleted_seeds").fetchall()
        }

    for seed_file in sorted(saved_root.glob("*/seed.json")):
        try:
            bundle_dir = seed_file.parent
            data = json.loads(seed_file.read_text(encoding="utf-8"))
            rep_meta = data["replicate"]
            rep_key = rep_meta["name"].strip().lower()
            if rep_key in existing_names or rep_key in deleted_names:
                continue
            rep = create_replicate(
                rep_meta["name"],
                int(rep_meta.get("grid_rows", 4)),
                int(rep_meta.get("grid_cols", 4)),
            )
            rep_upload_dir = UPLOADS_DIR / f"rep_{rep['id']}"
            rep_upload_dir.mkdir(parents=True, exist_ok=True)

            for f_data in data.get("fields", []):
                src_img = bundle_dir / "images" / f_data["bundled_image"]
                dst_img = rep_upload_dir / f_data["bundled_image"]
                if src_img.exists():
                    shutil.copy2(src_img, dst_img)

                f_rec = create_field(
                    replicate_id=rep["id"],
                    name=f_data["name"],
                    filename=f_data.get("filename", f_data["bundled_image"]),
                    file_path=str(dst_img),
                    width=int(f_data["width"]),
                    height=int(f_data["height"]),
                    grid_rows=int(f_data.get("grid_rows", 4)),
                    grid_cols=int(f_data.get("grid_cols", 4)),
                    grid_roi=f_data.get("grid_roi"),
                    fov=f_data.get("fov"),
                )
                if f_data.get("cells"):
                    save_field_analysis(
                        field_id=f_rec["id"],
                        cells=f_data["cells"],
                        median_diameter_px=f_data.get("median_diameter_px"),
                        analysis_time_ms=int(f_data.get("analysis_time_ms") or 0),
                        model_used=str(f_data.get("model_used") or "saved_seed"),
                        fov=f_data.get("fov"),
                        grid_roi=f_data.get("grid_roi"),
                    )
        except Exception:
            continue


ABNORMAL_TRAIT_IDS = {
    "abnormal_cells",
    "target_cell",
    "teardrop_cell",
    "pencil_shape",
    "smaller_than_normal",
    "larger_than_normal",
    "broken",
    "spikey",
    "damaged",
}


def compute_counts_from_cells(cells: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {cid: 0 for cid in CATEGORY_IDS}
    for cell in cells:
        if not cell.get("in_roi", 1):
            continue
        labels = set(cell.get("labels", []))
        is_abnormal = any(lbl in ABNORMAL_TRAIT_IDS for lbl in labels)
        for lbl in labels:
            if lbl in counts and lbl not in ("normal", "abnormal_cells"):
                counts[lbl] += 1
        # Strict 1 cell = 1 count: every in-ROI RBC is EITHER Abnormal OR Normal (Red Blood Cells)
        # so Red Blood Cells + Abnormal Cells ALWAYS equals Total RBCs in Field!
        if is_abnormal:
            counts["abnormal_cells"] += 1
        else:
            counts["normal"] += 1
    return counts


def create_replicate(name: str, grid_rows: int = 4, grid_cols: int = 4) -> Dict[str, Any]:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO replicates (name, grid_rows, grid_cols, created_at) VALUES (?, ?, ?, ?)",
            (name, grid_rows, grid_cols, _now()),
        )
        rep_id = cur.lastrowid
        row = conn.execute("SELECT * FROM replicates WHERE id = ?", (rep_id,)).fetchone()
        return dict(row)


def list_replicates() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT r.*,
                   COUNT(f.id) AS field_count,
                   SUM(CASE WHEN f.status = 'analyzed' THEN 1 ELSE 0 END) AS analyzed_count
            FROM replicates r
            LEFT JOIN fields f ON f.replicate_id = r.id
            GROUP BY r.id
            ORDER BY r.id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def get_replicate(rep_id: int) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM replicates WHERE id = ?", (rep_id,)).fetchone()
        return dict(row) if row else None


def update_replicate(rep_id: int, name: Optional[str] = None, grid_rows: Optional[int] = None, grid_cols: Optional[int] = None) -> Optional[Dict[str, Any]]:
    rep = get_replicate(rep_id)
    if not rep:
        return None
    new_name = name if name is not None else rep["name"]
    new_rows = grid_rows if grid_rows is not None else rep["grid_rows"]
    new_cols = grid_cols if grid_cols is not None else rep["grid_cols"]
    with get_conn() as conn:
        conn.execute(
            "UPDATE replicates SET name = ?, grid_rows = ?, grid_cols = ? WHERE id = ?",
            (new_name, new_rows, new_cols, rep_id),
        )
        row = conn.execute("SELECT * FROM replicates WHERE id = ?", (rep_id,)).fetchone()
        return dict(row)


def delete_replicate(rep_id: int) -> bool:
    with get_conn() as conn:
        row = conn.execute("SELECT name FROM replicates WHERE id = ?", (rep_id,)).fetchone()
        if row:
            name_lower = row["name"].strip().lower()
            conn.execute(
                "INSERT OR REPLACE INTO deleted_seeds (name_lower, deleted_at) VALUES (?, ?)",
                (name_lower, _now()),
            )
        cur = conn.execute("DELETE FROM replicates WHERE id = ?", (rep_id,))
        deleted = cur.rowcount > 0
    if deleted:
        rep_dir = UPLOADS_DIR / f"rep_{rep_id}"
        if rep_dir.exists():
            shutil.rmtree(rep_dir, ignore_errors=True)
    return deleted


def _row_to_field(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["grid_roi"] = json.loads(d.pop("grid_roi_json")) if d.get("grid_roi_json") else None
    d["fov"] = json.loads(d.pop("fov_json")) if d.get("fov_json") else None
    d["counts"] = json.loads(d.pop("counts_json") or "{}")
    return d


def create_field(
    replicate_id: int,
    name: str,
    filename: str,
    file_path: str,
    width: int,
    height: int,
    grid_rows: int = 4,
    grid_cols: int = 4,
    grid_roi: Optional[Dict[str, Any]] = None,
    fov: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO fields (
                replicate_id, name, filename, file_path, width, height,
                grid_rows, grid_cols, grid_roi_json, fov_json, status, counts_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'uploaded', ?, ?)
            """,
            (
                replicate_id,
                name,
                filename,
                file_path,
                width,
                height,
                grid_rows,
                grid_cols,
                json.dumps(grid_roi) if grid_roi else None,
                json.dumps(fov) if fov else None,
                json.dumps({cid: 0 for cid in CATEGORY_IDS}),
                _now(),
            ),
        )
        row = conn.execute("SELECT * FROM fields WHERE id = ?", (cur.lastrowid,)).fetchone()
        return _row_to_field(row)


def list_fields(replicate_id: int) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM fields WHERE replicate_id = ? ORDER BY id ASC",
            (replicate_id,),
        ).fetchall()
        return [_row_to_field(r) for r in rows]


def get_field(field_id: int) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM fields WHERE id = ?", (field_id,)).fetchone()
        return _row_to_field(row) if row else None


def delete_field(field_id: int) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM fields WHERE id = ?", (field_id,))
        return cur.rowcount > 0


def rename_field(field_id: int, name: str) -> Optional[Dict[str, Any]]:
    clean = name.strip()
    if not clean:
        return get_field(field_id)
    with get_conn() as conn:
        conn.execute("UPDATE fields SET name = ? WHERE id = ?", (clean, field_id))
        row = conn.execute("SELECT * FROM fields WHERE id = ?", (field_id,)).fetchone()
        return _row_to_field(row) if row else None


def update_field_grid(
    field_id: int,
    grid_rows: int,
    grid_cols: int,
    grid_roi: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        conn.execute(
            "UPDATE fields SET grid_rows = ?, grid_cols = ?, grid_roi_json = ? WHERE id = ?",
            (grid_rows, grid_cols, json.dumps(grid_roi), field_id),
        )
        row = conn.execute("SELECT * FROM fields WHERE id = ?", (field_id,)).fetchone()
        return _row_to_field(row) if row else None


def save_field_analysis(
    field_id: int,
    cells: List[Dict[str, Any]],
    median_diameter_px: Optional[float],
    analysis_time_ms: int,
    model_used: str,
    fov: Optional[Dict[str, Any]] = None,
    grid_roi: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    in_roi_cells = [c for c in cells if c.get("in_roi", True)]
    counts = compute_counts_from_cells(in_roi_cells)
    total_rbcs = len(in_roi_cells)

    with get_conn() as conn:
        conn.execute("DELETE FROM cells WHERE field_id = ?", (field_id,))
        for idx, c in enumerate(cells, start=1):
            conn.execute(
                """
                INSERT INTO cells (
                    field_id, cell_index, cx, cy, bbox_json, polygon_json,
                    area_px, equiv_diameter_px, labels_json, scores_json,
                    metrics_json, is_verified, in_roi
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    field_id,
                    idx,
                    float(c["cx"]),
                    float(c["cy"]),
                    json.dumps(c["bbox"]),
                    json.dumps(c["polygon"]),
                    float(c["area_px"]),
                    float(c["equiv_diameter_px"]),
                    json.dumps(c["labels"]),
                    json.dumps(c.get("scores", {})),
                    json.dumps(c.get("metrics", {})),
                    int(bool(c.get("is_verified", False))),
                    int(bool(c.get("in_roi", True))),
                ),
            )
        update_sql = """
            UPDATE fields
            SET status = 'analyzed',
                total_rbcs = ?,
                counts_json = ?,
                median_diameter_px = ?,
                analysis_time_ms = ?,
                model_used = ?
        """
        params: List[Any] = [total_rbcs, json.dumps(counts), median_diameter_px, analysis_time_ms, model_used]
        if fov is not None:
            update_sql += ", fov_json = ?"
            params.append(json.dumps(fov))
        if grid_roi is not None:
            update_sql += ", grid_roi_json = ?"
            params.append(json.dumps(grid_roi))
        update_sql += " WHERE id = ?"
        params.append(field_id)
        conn.execute(update_sql, params)
        row = conn.execute("SELECT * FROM fields WHERE id = ?", (field_id,)).fetchone()
        return _row_to_field(row)


def list_cells(field_id: int) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM cells WHERE field_id = ? ORDER BY cell_index ASC",
            (field_id,),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["bbox"] = json.loads(d.pop("bbox_json"))
            d["polygon"] = json.loads(d.pop("polygon_json"))
            d["labels"] = json.loads(d.pop("labels_json"))
            d["scores"] = json.loads(d.pop("scores_json"))
            d["metrics"] = json.loads(d.pop("metrics_json"))
            d["is_verified"] = bool(d["is_verified"])
            d["in_roi"] = bool(d["in_roi"])
            out.append(d)
        return out


def update_cell_labels(cell_id: int, labels: List[str], is_verified: bool = True) -> Optional[Dict[str, Any]]:
    clean_labels = [l for l in dict.fromkeys(labels) if l in CATEGORY_IDS]
    # Keep Normal and Abnormal mutually exclusive on a single cell
    if any(l in ABNORMAL_TRAIT_IDS for l in clean_labels):
        clean_labels = [l for l in clean_labels if l != "normal"]
    elif not clean_labels:
        clean_labels = ["normal", "size_normal"]
    with get_conn() as conn:
        row = conn.execute("SELECT field_id FROM cells WHERE id = ?", (cell_id,)).fetchone()
        if not row:
            return None
        field_id = row["field_id"]
        conn.execute(
            "UPDATE cells SET labels_json = ?, is_verified = ? WHERE id = ?",
            (json.dumps(clean_labels), int(is_verified), cell_id),
        )
        # Recompute field counts immediately
        all_rows = conn.execute("SELECT labels_json, in_roi FROM cells WHERE field_id = ?", (field_id,)).fetchall()
        in_roi_cells = [
            {"labels": json.loads(r["labels_json"]), "in_roi": bool(r["in_roi"])}
            for r in all_rows
            if r["in_roi"]
        ]
        counts = compute_counts_from_cells(in_roi_cells)
        conn.execute(
            "UPDATE fields SET counts_json = ?, total_rbcs = ?, status = CASE WHEN ? > 0 THEN 'analyzed' ELSE status END WHERE id = ?",
            (json.dumps(counts), len(in_roi_cells), len(in_roi_cells), field_id),
        )
        updated = conn.execute("SELECT * FROM cells WHERE id = ?", (cell_id,)).fetchone()
        d = dict(updated)
        d["bbox"] = json.loads(d.pop("bbox_json"))
        d["polygon"] = json.loads(d.pop("polygon_json"))
        d["labels"] = json.loads(d.pop("labels_json"))
        d["scores"] = json.loads(d.pop("scores_json"))
        d["metrics"] = json.loads(d.pop("metrics_json"))
        d["is_verified"] = bool(d["is_verified"])
        d["in_roi"] = bool(d["in_roi"])
        return d
