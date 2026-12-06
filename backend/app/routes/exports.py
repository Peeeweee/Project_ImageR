import csv
import io
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .. import database as db
from ..config import CATEGORIES, CATEGORY_IDS, CATEGORY_MAP, DEFAULT_COLORS
from ..schemas import ExportRequest

router = APIRouter(prefix="/api/export", tags=["export"])


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (34, 197, 94)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def _active_columns(req: ExportRequest) -> List[str]:
    if req.mode == "whole" or not req.selected_categories:
        return list(CATEGORY_IDS)
    return [c for c in CATEGORY_IDS if c in req.selected_categories]


def _cell_matches_filter(cell_labels: List[str], active_cols: List[str], filter_mode: str) -> bool:
    if not active_cols:
        return True
    s = set(cell_labels)
    abn_labels = {lbl for lbl in s if lbl in db.ABNORMAL_TRAIT_IDS}
    is_abnormal = len(abn_labels) > 0

    # If user explicitly filtered by size_normal alone (without other filters), match cells carrying size_normal
    if active_cols == ["size_normal"]:
        return "size_normal" in s

    if not is_abnormal:
        return ("normal" in active_cols) or ("size_normal" in active_cols and "size_normal" in s)

    abn_set = set(abn_labels)
    abn_set.add("abnormal_cells")
    if "size_normal" in s:
        abn_set.add("size_normal")
    checked = [c for c in active_cols if c != "normal"]
    if not checked:
        return False
    if filter_mode == "all":
        return all(c in abn_set for c in checked)
    return any(c in abn_set for c in checked)


def _export_xlsx(rep: Dict[str, Any], fields: List[Dict[str, Any]], req: ExportRequest) -> io.BytesIO:
    wb = Workbook()
    ws = wb.active
    ws.title = rep["name"][:31] or "Replicate"

    cols = _active_columns(req)
    total_cols = 1 + len(cols) + (1 if req.include_total else 0)

    thin = Side(border_style="thin", color="333333")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)

    # Title Row (REPLICATE 1)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=total_cols)
    title_cell = ws.cell(row=1, column=1, value=rep["name"].upper())
    title_cell.font = Font(name="Arial", size=12, bold=True)
    title_cell.alignment = center

    # Group Header Row (Row 2) + Column Header Row (Row 3)
    grid_label = f"Center {rep['grid_rows']}x{rep['grid_cols']} Field"
    ws.merge_cells(start_row=2, start_column=1, end_row=3, end_column=1)
    c1 = ws.cell(row=2, column=1, value=grid_label)
    c1.font = Font(name="Arial", size=10, bold=True)
    c1.alignment = center

    group_fills = {
        "baseline": PatternFill("solid", fgColor="F3F4F6"),
        "cell_shape": PatternFill("solid", fgColor="FF0000"),
        "size_variation": PatternFill("solid", fgColor="FFFF00"),
        "membrane_condition": PatternFill("solid", fgColor="002060"),
    }
    group_fonts = {
        "baseline": Font(name="Arial", size=10, bold=True, color="000000"),
        "cell_shape": Font(name="Arial", size=10, bold=True, color="FFFFFF"),
        "size_variation": Font(name="Arial", size=10, bold=True, color="000000"),
        "membrane_condition": Font(name="Arial", size=10, bold=True, color="FFFFFF"),
    }

    # Place columns and merge contiguous group headers
    col_idx = 2
    group_spans: List[Tuple[str, int, int]] = []
    for cid in cols:
        meta = CATEGORY_MAP[cid]
        grp = meta["group"]
        if group_spans and group_spans[-1][0] == grp:
            g_name, g_start, _ = group_spans[-1]
            group_spans[-1] = (g_name, g_start, col_idx)
        else:
            group_spans.append((grp, col_idx, col_idx))

        sub = ws.cell(row=3, column=col_idx, value=meta["label"])
        sub.font = Font(name="Arial", size=9, bold=True)
        sub.alignment = center
        sub.border = border
        col_idx += 1

    for grp, start_c, end_c in group_spans:
        if grp == "baseline" and start_c == end_c:
            ws.merge_cells(start_row=2, start_column=start_c, end_row=3, end_column=end_c)
            gcell = ws.cell(row=2, column=start_c, value="Red Blood Cells")
        else:
            if end_c > start_c:
                ws.merge_cells(start_row=2, start_column=start_c, end_row=2, end_column=end_c)
            glabel = next((c["group_label"] for c in CATEGORIES if c["group"] == grp), grp)
            gcell = ws.cell(row=2, column=start_c, value=glabel)
        gcell.fill = group_fills.get(grp, group_fills["baseline"])
        gcell.font = group_fonts.get(grp, group_fonts["baseline"])
        gcell.alignment = center

    if req.include_total:
        ws.merge_cells(start_row=2, start_column=col_idx, end_row=3, end_column=col_idx)
        tcell = ws.cell(row=2, column=col_idx, value="Total RBCs in Field")
        tcell.font = Font(name="Arial", size=10, bold=True)
        tcell.alignment = center

    # Apply borders to header rows 1..3
    for r in range(1, 4):
        for c in range(1, total_cols + 1):
            ws.cell(row=r, column=c).border = border

    # Field data rows
    row_num = 4
    col_totals = {cid: 0 for cid in cols}
    grand_total = 0

    for f in fields:
        counts = f.get("counts") or {}
        ws.cell(row=row_num, column=1, value=f["name"]).alignment = center
        ws.cell(row=row_num, column=1).border = border
        c_pos = 2
        for cid in cols:
            val = int(counts.get(cid, 0))
            col_totals[cid] += val
            cell = ws.cell(row=row_num, column=c_pos, value=val)
            cell.alignment = center
            cell.border = border
            c_pos += 1
        if req.include_total:
            tot = int(f.get("total_rbcs", 0))
            grand_total += tot
            cell = ws.cell(row=row_num, column=c_pos, value=tot)
            cell.alignment = center
            cell.border = border
        row_num += 1

    # Summary Total Row
    tot_lbl = ws.cell(row=row_num, column=1, value="TOTAL")
    tot_lbl.font = Font(name="Arial", size=10, bold=True)
    tot_lbl.alignment = center
    tot_lbl.border = border
    c_pos = 2
    for cid in cols:
        cell = ws.cell(row=row_num, column=c_pos, value=col_totals[cid])
        cell.font = Font(name="Arial", size=10, bold=True)
        cell.alignment = center
        cell.border = border
        c_pos += 1
    if req.include_total:
        cell = ws.cell(row=row_num, column=c_pos, value=grand_total)
        cell.font = Font(name="Arial", size=10, bold=True)
        cell.alignment = center
        cell.border = border

    # Multi-label counting explanation footnote
    grand_normal = sum(int((f.get("counts") or {}).get("normal", 0)) for f in fields)
    grand_unique_abn = max(0, grand_total - grand_normal)
    note_row = row_num + 2
    ws.merge_cells(start_row=note_row, start_column=1, end_row=note_row, end_column=total_cols)
    note_cell = ws.cell(
        row=note_row,
        column=1,
        value=(
            f"Note: Multi-label counting is used. A single RBC may have multiple abnormalities "
            f"(e.g., Target Cell + Spikey), so abnormal trait columns do not sum to Total RBCs in Field. "
            f"Unique cell breakdown: {grand_normal} Normal + {grand_unique_abn} Unique Abnormal = {grand_total} Total RBCs."
        ),
    )
    note_cell.font = Font(name="Arial", size=9, italic=True, color="4B5563")
    note_cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[note_row].height = 28

    ws.row_dimensions[1].height = 24
    ws.row_dimensions[2].height = 24
    ws.row_dimensions[3].height = 30
    ws.column_dimensions["A"].width = 18
    for i in range(2, total_cols + 1):
        ws.column_dimensions[get_column_letter(i)].width = 14

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf


def _set_docx_shading(cell, hex_fill: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_fill}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _export_docx(rep: Dict[str, Any], fields: List[Dict[str, Any]], req: ExportRequest) -> io.BytesIO:
    doc = Document()
    for section in doc.sections:
        section.orientation = 1  # Landscape for wide REPLICATE 1 table
        section.page_width, section.page_height = section.page_height, section.page_width
        section.left_margin = Inches(0.45)
        section.right_margin = Inches(0.45)

    cols = _active_columns(req)
    total_cols = 1 + len(cols) + (1 if req.include_total else 0)

    p = doc.add_paragraph()
    run = p.add_run(rep["name"].upper())
    run.bold = True
    run.font.size = Pt(13)

    table = doc.add_table(rows=2 + len(fields) + 1, cols=total_cols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    grid_label = f"Center {rep['grid_rows']}x{rep['grid_cols']} Field"
    table.cell(0, 0).merge(table.cell(1, 0)).text = grid_label

    group_colors = {
        "baseline": ("F3F4F6", RGBColor(0, 0, 0)),
        "cell_shape": ("FF0000", RGBColor(255, 255, 255)),
        "size_variation": ("FFFF00", RGBColor(0, 0, 0)),
        "membrane_condition": ("002060", RGBColor(255, 255, 255)),
    }

    group_spans: List[Tuple[str, int, int]] = []
    for idx, cid in enumerate(cols, start=1):
        meta = CATEGORY_MAP[cid]
        grp = meta["group"]
        if group_spans and group_spans[-1][0] == grp:
            g_name, g_start, _ = group_spans[-1]
            group_spans[-1] = (g_name, g_start, idx)
        else:
            group_spans.append((grp, idx, idx))
        table.cell(1, idx).text = meta["label"]

    for grp, s_idx, e_idx in group_spans:
        fill_hex, txt_rgb = group_colors.get(grp, ("F3F4F6", RGBColor(0, 0, 0)))
        if grp == "baseline" and s_idx == e_idx:
            cell = table.cell(0, s_idx).merge(table.cell(1, e_idx))
            cell.text = "Red Blood Cells"
        else:
            cell = table.cell(0, s_idx) if s_idx == e_idx else table.cell(0, s_idx).merge(table.cell(0, e_idx))
            cell.text = next((c["group_label"] for c in CATEGORIES if c["group"] == grp), grp)
        _set_docx_shading(cell, fill_hex)
        for para in cell.paragraphs:
            for r in para.runs:
                r.bold = True
                r.font.color.rgb = txt_rgb

    if req.include_total:
        tcell = table.cell(0, total_cols - 1).merge(table.cell(1, total_cols - 1))
        tcell.text = "Total RBCs in Field"

    col_totals = {cid: 0 for cid in cols}
    grand_total = 0

    for row_offset, f in enumerate(fields):
        r_idx = 2 + row_offset
        counts = f.get("counts") or {}
        table.cell(r_idx, 0).text = f["name"]
        for c_offset, cid in enumerate(cols, start=1):
            val = int(counts.get(cid, 0))
            col_totals[cid] += val
            table.cell(r_idx, c_offset).text = str(val)
        if req.include_total:
            tot = int(f.get("total_rbcs", 0))
            grand_total += tot
            table.cell(r_idx, total_cols - 1).text = str(tot)

    # Total row
    last_r = 2 + len(fields)
    table.cell(last_r, 0).text = "TOTAL"
    for c_offset, cid in enumerate(cols, start=1):
        table.cell(last_r, c_offset).text = str(col_totals[cid])
    if req.include_total:
        table.cell(last_r, total_cols - 1).text = str(grand_total)

    grand_normal = sum(int((f.get("counts") or {}).get("normal", 0)) for f in fields)
    grand_unique_abn = max(0, grand_total - grand_normal)
    note_p = doc.add_paragraph()
    note_run = note_p.add_run(
        f"Note: Multi-label counting is used. A single RBC may have multiple abnormalities "
        f"(e.g., Target Cell + Spikey), so abnormal trait columns do not sum to Total RBCs in Field. "
        f"Unique cell breakdown: {grand_normal} Normal + {grand_unique_abn} Unique Abnormal = {grand_total} Total RBCs."
    )
    note_run.italic = True
    note_run.font.size = Pt(8.5)
    note_run.font.color.rgb = RGBColor(75, 85, 99)

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf


def _export_csv(rep: Dict[str, Any], fields: List[Dict[str, Any]], req: ExportRequest) -> io.BytesIO:
    cols = _active_columns(req)
    sio = io.StringIO()
    writer = csv.writer(sio)
    header = [f"Center {rep['grid_rows']}x{rep['grid_cols']} Field"] + [CATEGORY_MAP[c]["label"] for c in cols]
    if req.include_total:
        header.append("Total RBCs in Field")
    writer.writerow(header)

    for f in fields:
        counts = f.get("counts") or {}
        row = [f["name"]] + [int(counts.get(c, 0)) for c in cols]
        if req.include_total:
            row.append(int(f.get("total_rbcs", 0)))
        writer.writerow(row)

    return io.BytesIO(sio.getvalue().encode("utf-8-sig"))


LABEL_PRIORITY = [
    "target_cell",
    "teardrop_cell",
    "pencil_shape",
    "broken",
    "spikey",
    "damaged",
    "smaller_than_normal",
    "larger_than_normal",
    "abnormal_cells",
    "normal",
    "size_normal",
]


def _pick_primary_label(labels: List[str], active_cols: List[str], selective: bool) -> str:
    expanded = set(labels)
    if any(lbl in db.ABNORMAL_TRAIT_IDS for lbl in expanded):
        expanded.add("abnormal_cells")
    pool = [l for l in expanded if l in active_cols] if selective else list(expanded)
    # In selective mode, if user explicitly filtered by specific traits (excluding "normal"),
    # never let "normal" override the chosen filter color.
    if selective and "size_normal" in pool and "normal" not in active_cols:
        return "size_normal"
    for p in LABEL_PRIORITY:
        if p in pool:
            return p
    return pool[0] if pool else "normal"


def _draw_dashed_line(img, pt1, pt2, color, thickness=2, dash_len=8):
    x1, y1 = pt1
    x2, y2 = pt2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1:
        return
    steps = int(dist // (dash_len * 2)) + 1
    for i in range(steps):
        t0 = (i * 2 * dash_len) / dist
        t1 = min(1.0, ((i * 2 + 1) * dash_len) / dist)
        if t0 >= 1.0:
            break
        p0 = (int(x1 + (x2 - x1) * t0), int(y1 + (y2 - y1) * t0))
        p1 = (int(x1 + (x2 - x1) * t1), int(y1 + (y2 - y1) * t1))
        cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)


def _render_annotated_image(field: Dict[str, Any], cells: List[Dict[str, Any]], req: ExportRequest) -> bytes:
    img = cv2.imread(field["file_path"])
    if img is None:
        return b""

    h, w = img.shape[:2]
    colors = {**DEFAULT_COLORS, **(req.colors or {})}
    active_cols = _active_columns(req)
    overlay = img.copy()
    scale = float(req.marker_scale or 1.0)
    # Match preview visual proportions cleanly on full-res microscope images
    res_factor = max(0.85, min(2.2, min(w, h) / 900.0)) * scale

    # Draw NxN counting grid ONLY if show_grid is True (matching live preview colors!)
    roi = field.get("grid_roi")
    if roi and req.show_grid:
        rx, ry = roi["x"] * w, roi["y"] * h
        rw, rh = roi["width"] * w, roi["height"] * h
        cx_g, cy_g = rx + rw / 2.0, ry + rh / 2.0
        ang = math.radians(float(roi.get("angle_deg", 0.0)))
        cos_a, sin_a = math.cos(ang), math.sin(ang)

        def rot(u: float, v: float) -> Tuple[int, int]:
            lx = (u - 0.5) * rw
            ly = (v - 0.5) * rh
            return (int(cx_g + lx * cos_a - ly * sin_a), int(cy_g + lx * sin_a + ly * cos_a))

        rows = max(1, int(field.get("grid_rows", 4)))
        cols = max(1, int(field.get("grid_cols", 4)))
        cyan = (248, 189, 56)  # #38bdf8 in BGR
        for r_i in range(1, rows):
            v = r_i / rows
            cv2.line(img, rot(0.0, v), rot(1.0, v), cyan, 1, cv2.LINE_AA)
        for c_i in range(1, cols):
            u = c_i / cols
            cv2.line(img, rot(u, 0.0), rot(u, 1.0), cyan, 1, cv2.LINE_AA)

        if roi.get("l_rule", True):
            green = (94, 197, 34)  # #22c55e in BGR
            red = (68, 68, 239)    # #ef4444 in BGR
            cv2.line(img, rot(0.0, 1.0), rot(0.0, 0.0), green, 3, cv2.LINE_AA)
            cv2.line(img, rot(0.0, 0.0), rot(1.0, 0.0), green, 3, cv2.LINE_AA)
            _draw_dashed_line(img, rot(1.0, 0.0), rot(1.0, 1.0), red, 3, dash_len=8)
            _draw_dashed_line(img, rot(1.0, 1.0), rot(0.0, 1.0), red, 3, dash_len=8)
        else:
            cv2.line(img, rot(0.0, 0.0), rot(1.0, 0.0), cyan, 2, cv2.LINE_AA)
            cv2.line(img, rot(1.0, 0.0), rot(1.0, 1.0), cyan, 2, cv2.LINE_AA)
            cv2.line(img, rot(1.0, 1.0), rot(0.0, 1.0), cyan, 2, cv2.LINE_AA)
            cv2.line(img, rot(0.0, 1.0), rot(0.0, 0.0), cyan, 2, cv2.LINE_AA)

    shown_idx = 0
    for cell in cells:
        if not cell.get("in_roi", True):
            continue
        labels = cell.get("labels", [])
        if req.mode == "selective" and not _cell_matches_filter(labels, active_cols, req.filter_mode):
            continue
        shown_idx += 1

        primary = _pick_primary_label(labels, active_cols, req.mode == "selective")
        bgr = _hex_to_bgr(colors.get(primary, "#22c55e"))
        cx, cy = int(cell["cx"]), int(cell["cy"])

        if req.overlay_style == "mask" and len(cell["polygon"]) >= 3:
            pts = np.array(cell["polygon"], dtype=np.int32)
            cv2.fillPoly(overlay, [pts], bgr)
            cv2.polylines(img, [pts], True, bgr, 1, cv2.LINE_AA)
        elif req.overlay_style == "outline" and len(cell["polygon"]) >= 3:
            pts = np.array(cell["polygon"], dtype=np.int32)
            cv2.polylines(img, [pts], True, bgr, 2, cv2.LINE_AA)
        elif req.overlay_style == "bbox":
            x1, y1, x2, y2 = [int(v) for v in cell["bbox"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), bgr, 2)
        elif req.overlay_style == "imagej_crosshair":
            arm = max(5, int(7.0 * res_factor))
            cv2.line(img, (cx - arm, cy), (cx + arm, cy), (0, 0, 0), 3, cv2.LINE_AA)
            cv2.line(img, (cx, cy - arm), (cx, cy + arm), (0, 0, 0), 3, cv2.LINE_AA)
            cv2.line(img, (cx - arm, cy), (cx + arm, cy), bgr, 1, cv2.LINE_AA)
            cv2.line(img, (cx, cy - arm), (cx, cy + arm), bgr, 1, cv2.LINE_AA)
        else:
            # Exact ImageJ Point Tool style matching live preview 1-to-1 with crisp filter color
            arm = max(4, int(6.5 * res_factor))
            dot_r = max(3, int(3.8 * res_factor))
            cv2.line(img, (cx - arm, cy), (cx + arm, cy), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(img, (cx, cy - arm), (cx, cy + arm), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), dot_r, bgr, -1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), dot_r, (0, 0, 0), 1, cv2.LINE_AA)

        if req.show_labels:
            num_txt = str(shown_idx if req.mode == "selective" else cell["cell_index"])
            fscale = 0.44 * res_factor
            tx = cx + int(5 * res_factor)
            ty = cy + int(11 * res_factor)
            cv2.putText(img, num_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fscale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, num_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fscale, bgr, 1, cv2.LINE_AA)

    if req.overlay_style == "mask":
        img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)

    # Compute physical px_per_um calibration BEFORE cropping so the scale bar stays 100% accurate!
    grid_roi = field.get("grid_roi")
    grid_cols = max(1, int(field.get("grid_cols", 4)))
    if grid_roi and grid_roi.get("width"):
        px_per_um = (float(grid_roi["width"]) * w) / (grid_cols * 50.0)
        if px_per_um <= 0.2 or px_per_um >= 50.0:
            px_per_um = 2.8
    else:
        px_per_um = 2.8

    # Apply non-destructive crop (Fit Grid or Custom Crop) while preserving markers & grid!
    if req.crop_mode == "grid_fit" and grid_roi:
        margin_x = float(grid_roi.get("width", 0.5)) * 0.12
        margin_y = float(grid_roi.get("height", 0.5)) * 0.12
        nx1 = max(0.0, float(grid_roi.get("x", 0.0)) - margin_x)
        ny1 = max(0.0, float(grid_roi.get("y", 0.0)) - margin_y)
        nx2 = min(1.0, float(grid_roi.get("x", 0.0)) + float(grid_roi.get("width", 1.0)) + margin_x)
        ny2 = min(1.0, float(grid_roi.get("y", 0.0)) + float(grid_roi.get("height", 1.0)) + margin_y)
        cx1, cy1, cx2, cy2 = int(round(nx1 * w)), int(round(ny1 * h)), int(round(nx2 * w)), int(round(ny2 * h))
        if cx2 - cx1 >= 40 and cy2 - cy1 >= 40:
            img = img[cy1:cy2, cx1:cx2].copy()
    elif req.crop_mode == "custom" and req.crop_rect:
        cr = req.crop_rect
        nx1 = max(0.0, min(0.95, float(cr.get("x", 0.0))))
        ny1 = max(0.0, min(0.95, float(cr.get("y", 0.0))))
        nw = max(0.05, min(1.0 - nx1, float(cr.get("width", 1.0))))
        nh = max(0.05, min(1.0 - ny1, float(cr.get("height", 1.0))))
        cx1, cy1 = int(round(nx1 * w)), int(round(ny1 * h))
        cx2, cy2 = int(round((nx1 + nw) * w)), int(round((ny1 + nh) * h))
        if cx2 - cx1 >= 40 and cy2 - cy1 >= 40:
            img = img[cy1:cy2, cx1:cx2].copy()

    # Burn clean publication-style calibrated µm scale bar into bottom-right of the (possibly cropped) PNG!
    if req.show_scale_bar:
        ch, cw = img.shape[:2]
        um_val = int(req.scale_bar_um) if float(req.scale_bar_um).is_integer() else round(float(req.scale_bar_um), 1)
        label = f"{um_val}um"
        bar_px = max(18, int(round(float(req.scale_bar_um) * px_per_um)))
        # Clamp bar width if user chose a huge µm value on a very tight crop
        max_bar_px = max(24, int(cw * 0.65))
        if bar_px > max_bar_px:
            bar_px = max_bar_px
        ref_dim = max(320, min(cw, ch))
        bar_h = max(3, int(round(ref_dim * 0.0055)))
        pad_x = max(14, int(round(cw * 0.032)))
        pad_y = max(14, int(round(ch * 0.032)))
        fscale = max(0.42, min(1.1, ref_dim / 1450.0))
        thickness = max(1, int(round(ref_dim / 650.0)))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fscale, thickness)

        bar_x1 = max(8, cw - bar_px - pad_x)
        bar_y1 = max(th + 10, ch - bar_h - pad_y)
        fg_bgr = _hex_to_bgr(req.scale_bar_color or "#ffffff")

        tx = max(4, min(cw - tw - 4, bar_x1 + (bar_px - tw) // 2))
        ty = bar_y1 - max(5, int(round(ch * 0.008)))
        # Subtle shadow for crisp legibility on bright or dark cropped backgrounds
        cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fscale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fscale, fg_bgr, thickness, cv2.LINE_AA)
        cv2.rectangle(img, (bar_x1 - 1, bar_y1 - 1), (bar_x1 + bar_px + 1, bar_y1 + bar_h + 1), (0, 0, 0), -1)
        cv2.rectangle(img, (bar_x1, bar_y1), (bar_x1 + bar_px, bar_y1 + bar_h), fg_bgr, -1)

    ok, encoded = cv2.imencode(".png", img)
    return encoded.tobytes() if ok else b""


def _safe_slug(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (name or "").strip()).strip("_")
    return cleaned or "replicate"


def _build_json_payload(rep: Dict[str, Any], fields: List[Dict[str, Any]], req: ExportRequest, include_cells: bool = False) -> Dict[str, Any]:
    cols = _active_columns(req)
    field_rows = []
    for f in fields:
        entry: Dict[str, Any] = {
            "name": f["name"],
            "filename": f["filename"],
            "grid_rows": f["grid_rows"],
            "grid_cols": f["grid_cols"],
            "total_rbcs": f["total_rbcs"] if req.include_total else None,
            "counts": {c: f["counts"].get(c, 0) for c in cols},
        }
        if include_cells:
            entry["cells"] = db.list_cells(f["id"])
        field_rows.append(entry)
    return {
        "replicate": rep,
        "mode": req.mode,
        "columns": cols,
        "fields": field_rows,
    }


def _export_multi_xlsx(reps_with_fields: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]], req: ExportRequest) -> io.BytesIO:
    wb = Workbook()
    overview = wb.active
    overview.title = "ALL_REPLICATES"
    cols = _active_columns(req)

    thin = Side(border_style="thin", color="333333")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)

    headers = ["Replicate", "Fields"] + [CATEGORY_MAP[c]["label"] for c in cols]
    if req.include_total:
        headers.append("Total RBCs")

    for c_idx, h in enumerate(headers, start=1):
        cell = overview.cell(row=1, column=c_idx, value=h)
        cell.font = Font(name="Arial", size=10, bold=True)
        cell.alignment = center
        cell.border = border

    grand_cols = {c: 0 for c in cols}
    grand_fields = 0
    grand_rbcs = 0
    row_i = 2

    used_sheet_names = {"ALL_REPLICATES"}
    for rep, fields in reps_with_fields:
        rep_cols = {c: sum(int((f.get("counts") or {}).get(c, 0)) for f in fields) for c in cols}
        rep_rbcs = sum(int(f.get("total_rbcs", 0)) for f in fields)
        grand_fields += len(fields)
        grand_rbcs += rep_rbcs
        for c in cols:
            grand_cols[c] += rep_cols[c]

        vals: List[Any] = [rep["name"], len(fields)] + [rep_cols[c] for c in cols]
        if req.include_total:
            vals.append(rep_rbcs)
        for c_idx, v in enumerate(vals, start=1):
            cell = overview.cell(row=row_i, column=c_idx, value=v)
            cell.alignment = center
            cell.border = border
        row_i += 1

        # Copy each replicate's formatted single-sheet workbook as a tab
        single_wb = Workbook()
        single_buf = _export_xlsx(rep, fields, req)
        from openpyxl import load_workbook
        src_wb = load_workbook(single_buf)
        src_ws = src_wb.active

        base_title = (rep["name"] or "Replicate")[:28].replace("/", "_").replace("\\", "_").replace(":", "_")
        sheet_title = base_title
        n = 2
        while sheet_title in used_sheet_names:
            sheet_title = f"{base_title[:24]}_{n}"
            n += 1
        used_sheet_names.add(sheet_title)

        dst_ws = wb.create_sheet(title=sheet_title)
        for r in range(1, src_ws.max_row + 1):
            for c_idx in range(1, src_ws.max_column + 1):
                sc = src_ws.cell(row=r, column=c_idx)
                dc = dst_ws.cell(row=r, column=c_idx, value=sc.value)
                if sc.has_style:
                    dc.font = sc.font.copy()
                    dc.fill = sc.fill.copy()
                    dc.border = sc.border.copy()
                    dc.alignment = sc.alignment.copy()
            if src_ws.row_dimensions[r].height:
                dst_ws.row_dimensions[r].height = src_ws.row_dimensions[r].height
        for mrange in src_ws.merged_cells.ranges:
            dst_ws.merge_cells(str(mrange))
        for col_letter, dim in src_ws.column_dimensions.items():
            if dim.width:
                dst_ws.column_dimensions[col_letter].width = dim.width

    # Grand total row on Overview sheet
    tot_vals: List[Any] = ["GRAND TOTAL", grand_fields] + [grand_cols[c] for c in cols]
    if req.include_total:
        tot_vals.append(grand_rbcs)
    for c_idx, v in enumerate(tot_vals, start=1):
        cell = overview.cell(row=row_i, column=c_idx, value=v)
        cell.font = Font(name="Arial", size=10, bold=True)
        cell.alignment = center
        cell.border = border

    overview.column_dimensions["A"].width = 24
    for i in range(2, len(headers) + 1):
        overview.column_dimensions[get_column_letter(i)].width = 14

    out = io.BytesIO()
    wb.save(out)
    out.seek(0)
    return out


@router.post("")
def export_report(req: ExportRequest):
    suffix = "whole" if req.mode == "whole" else "filtered"

    if req.all_replicates:
        all_reps = db.list_replicates()
        reps_with_fields = [(r, db.list_fields(r["id"])) for r in all_reps]
        reps_with_fields = [(r, flds) for r, flds in reps_with_fields if len(flds) > 0]
        if not reps_with_fields:
            raise HTTPException(status_code=400, detail="No fields available to export across replicates")

        if req.format == "xlsx":
            buf = _export_multi_xlsx(reps_with_fields, req)
            return StreamingResponse(
                buf,
                media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                headers={"Content-Disposition": f'attachment; filename="ALL_REPLICATES_{suffix}.xlsx"'},
            )
        if req.format == "json":
            payload = {
                "all_replicates": True,
                "mode": req.mode,
                "replicates": [_build_json_payload(r, flds, req, include_cells=True) for r, flds in reps_with_fields],
            }
            buf = io.BytesIO(json.dumps(payload, indent=2).encode("utf-8"))
            return StreamingResponse(
                buf,
                media_type="application/json",
                headers={"Content-Disposition": f'attachment; filename="ALL_REPLICATES_{suffix}.json"'},
            )
        if req.format == "csv":
            cols = _active_columns(req)
            sio = io.StringIO()
            writer = csv.writer(sio)
            header = ["Replicate", "Field"] + [CATEGORY_MAP[c]["label"] for c in cols]
            if req.include_total:
                header.append("Total RBCs in Field")
            writer.writerow(header)
            for r, flds in reps_with_fields:
                for f in flds:
                    counts = f.get("counts") or {}
                    row = [r["name"], f["name"]] + [int(counts.get(c, 0)) for c in cols]
                    if req.include_total:
                        row.append(int(f.get("total_rbcs", 0)))
                    writer.writerow(row)
            buf = io.BytesIO(sio.getvalue().encode("utf-8-sig"))
            return StreamingResponse(
                buf,
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="ALL_REPLICATES_{suffix}.csv"'},
            )
        if req.format == "docx":
            # Zip of per-replicate Word reports
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for r, flds in reps_with_fields:
                    r_slug = _safe_slug(r["name"])
                    zf.writestr(f"{r_slug}_{suffix}.docx", _export_docx(r, flds, req).getvalue())
            zip_buf.seek(0)
            return StreamingResponse(
                zip_buf,
                media_type="application/zip",
                headers={"Content-Disposition": f'attachment; filename="ALL_REPLICATES_{suffix}_docx.zip"'},
            )
        if req.format == "png_zip":
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for r, flds in reps_with_fields:
                    r_slug = _safe_slug(r["name"])
                    for f in flds:
                        cells = db.list_cells(f["id"])
                        png_bytes = _render_annotated_image(f, cells, req)
                        if png_bytes:
                            zf.writestr(f"{r_slug}/{_safe_slug(f['name'])}_{suffix}.png", png_bytes)
            zip_buf.seek(0)
            return StreamingResponse(
                zip_buf,
                media_type="application/zip",
                headers={"Content-Disposition": f'attachment; filename="ALL_REPLICATES_{suffix}_images.zip"'},
            )

        # full_bundle for ALL replicates: master Excel + per-replicate Excel, Word, CSV, JSON, Annotated PNGs & Original Images
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"ALL_REPLICATES_SUMMARY_{suffix}.xlsx", _export_multi_xlsx(reps_with_fields, req).getvalue())
            for r, flds in reps_with_fields:
                r_slug = _safe_slug(r["name"])
                zf.writestr(f"{r_slug}/{r_slug}_summary_{suffix}.xlsx", _export_xlsx(r, flds, req).getvalue())
                zf.writestr(f"{r_slug}/{r_slug}_report_{suffix}.docx", _export_docx(r, flds, req).getvalue())
                zf.writestr(f"{r_slug}/{r_slug}_counts_{suffix}.csv", _export_csv(r, flds, req).getvalue())
                zf.writestr(
                    f"{r_slug}/{r_slug}_data_{suffix}.json",
                    json.dumps(_build_json_payload(r, flds, req, include_cells=True), indent=2).encode("utf-8"),
                )
                for f in flds:
                    f_slug = _safe_slug(f["name"])
                    cells = db.list_cells(f["id"])
                    png_bytes = _render_annotated_image(f, cells, req)
                    if png_bytes:
                        zf.writestr(f"{r_slug}/annotated_images/{f_slug}_{suffix}.png", png_bytes)
                    orig_path = Path(f["file_path"])
                    if orig_path.exists():
                        zf.write(orig_path, arcname=f"{r_slug}/original_images/{f_slug}{orig_path.suffix or '.jpg'}")
        zip_buf.seek(0)
        return StreamingResponse(
            zip_buf,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="ALL_REPLICATES_COMPLETE_BUNDLE_{suffix}.zip"'},
        )

    rep = db.get_replicate(req.replicate_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Replicate not found")

    fields = db.list_fields(req.replicate_id)
    if req.field_ids:
        fset = set(req.field_ids)
        fields = [f for f in fields if f["id"] in fset]

    safe_name = _safe_slug(rep["name"])
    if req.field_ids and len(fields) == 1:
        safe_name = f"{safe_name}_{_safe_slug(fields[0]['name'])}"

    if req.format == "full_bundle":
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"{safe_name}_summary_{suffix}.xlsx", _export_xlsx(rep, fields, req).getvalue())
            zf.writestr(f"{safe_name}_report_{suffix}.docx", _export_docx(rep, fields, req).getvalue())
            zf.writestr(f"{safe_name}_counts_{suffix}.csv", _export_csv(rep, fields, req).getvalue())
            zf.writestr(
                f"{safe_name}_data_{suffix}.json",
                json.dumps(_build_json_payload(rep, fields, req, include_cells=True), indent=2).encode("utf-8"),
            )
            for f in fields:
                f_slug = _safe_slug(f["name"])
                cells = db.list_cells(f["id"])
                png_bytes = _render_annotated_image(f, cells, req)
                if png_bytes:
                    zf.writestr(f"annotated_images/{f_slug}_{suffix}.png", png_bytes)
                orig_path = Path(f["file_path"])
                if orig_path.exists():
                    zf.write(orig_path, arcname=f"original_images/{f_slug}{orig_path.suffix or '.jpg'}")
        zip_buf.seek(0)
        return StreamingResponse(
            zip_buf,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}_COMPLETE_BUNDLE_{suffix}.zip"'},
        )

    if req.format == "xlsx":
        buf = _export_xlsx(rep, fields, req)
        return StreamingResponse(
            buf,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}_{suffix}.xlsx"'},
        )
    if req.format == "docx":
        buf = _export_docx(rep, fields, req)
        return StreamingResponse(
            buf,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}_{suffix}.docx"'},
        )
    if req.format == "csv":
        buf = _export_csv(rep, fields, req)
        return StreamingResponse(
            buf,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}_{suffix}.csv"'},
        )
    if req.format == "json":
        payload = _build_json_payload(rep, fields, req, include_cells=True)
        buf = io.BytesIO(json.dumps(payload, indent=2).encode("utf-8"))
        return StreamingResponse(
            buf,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}_{suffix}.json"'},
        )

    # png_zip: annotated ImageJ-style images with chosen colors & active filters
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in fields:
            cells = db.list_cells(f["id"])
            png_bytes = _render_annotated_image(f, cells, req)
            if png_bytes:
                zf.writestr(f"{_safe_slug(f['name'])}_{suffix}.png", png_bytes)
    zip_buf.seek(0)
    return StreamingResponse(
        zip_buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_{suffix}_annotated.zip"'},
    )
