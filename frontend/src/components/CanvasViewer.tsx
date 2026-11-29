import React, { useEffect, useRef, useState } from "react";
import { Crosshair, Grid3X3, Lock, Maximize2, MousePointer2, PlusCircle, RotateCw, Save, Unlock, ZoomIn, ZoomOut } from "lucide-react";
import { api } from "../api";
import type { CanvasTool, CellItem, FieldItem, FilterMode, GridROI, OverlayStyle } from "../types";

interface Props {
  field: FieldItem | null;
  cells: CellItem[];
  categories: { id: string; label: string; default_color: string }[];
  colors: Record<string, string>;
  activeFilters: string[];
  filterMode: FilterMode;
  overlayStyle: OverlayStyle;
  markerScale: number;
  showLabels: boolean;
  showGrid: boolean;
  tool: CanvasTool;
  addMarkerLabels: string[];
  onToolChange: (t: CanvasTool) => void;
  onShowGridChange: (v: boolean) => void;
  onToggleAddMarkerLabel: (id: string) => void;
  onSetAddMarkerLabels: (ids: string[]) => void;
  onSaveGrid: (rows: number, cols: number, roi: GridROI, applyAll: boolean) => void;
  onSelectCell: (cell: CellItem) => void;
  onAddManualCell: (cx: number, cy: number) => void;
  onQuickDeleteCell: (cellId: number) => void;
  onQuickRelabelCell: (cellId: number, labels: string[]) => void;
}

const GRID_PRESETS = [
  { label: "2×2", r: 2, c: 2 },
  { label: "3×3", r: 3, c: 3 },
  { label: "4×4", r: 4, c: 4 },
  { label: "5×5", r: 5, c: 5 },
];

// Priority order when picking a single dead-center ImageJ marker color for a multi-label cell
const LABEL_PRIORITY = [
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
];

function pickPrimaryLabel(cellLabels: string[], activeFilters: string[]): string {
  const pool =
    activeFilters.length > 0 ? cellLabels.filter((l) => activeFilters.includes(l)) : cellLabels;
  for (const p of LABEL_PRIORITY) {
    if (pool.includes(p)) return p;
  }
  return pool[0] || "normal";
}

function pointInGridRoiLocal(cell: CellItem, roi: GridROI, imgW: number, imgH: number): boolean {
  const rx = roi.x * imgW;
  const ry = roi.y * imgH;
  const rw = Math.max(1, roi.width * imgW);
  const rh = Math.max(1, roi.height * imgH);
  const ang = (-roi.angle_deg * Math.PI) / 180;
  const gcx = rx + rw / 2;
  const gcy = ry + rh / 2;
  const cosA = Math.cos(ang);
  const sinA = Math.sin(ang);

  const toLocal = (px: number, py: number): [number, number] => {
    const dx = px - gcx;
    const dy = py - gcy;
    const lx = dx * cosA - dy * sinA + rw / 2;
    const ly = dx * sinA + dy * cosA + rh / 2;
    return [lx / rw, ly / rh];
  };

  const [u, v] = toLocal(cell.cx, cell.cy);
  if (!roi.l_rule) return u >= 0 && u <= 1 && v >= 0 && v <= 1;

  const [x1, y1, x2, y2] = cell.bbox;
  const corners = [toLocal(x1, y1), toLocal(x2, y1), toLocal(x1, y2), toLocal(x2, y2)];
  const uMin = Math.min(...corners.map((c) => c[0]));
  const uMax = Math.max(...corners.map((c) => c[0]));
  const vMin = Math.min(...corners.map((c) => c[1]));
  const vMax = Math.max(...corners.map((c) => c[1]));

  if (uMax < 0 || uMin > 1 || vMax < 0 || vMin > 1) return false;
  if (uMax > 1 && uMin < 1) return false;
  if (vMax > 1 && vMin < 1) return false;
  return (
    (u >= 0 && u <= 1 && v >= 0 && v <= 1) ||
    (uMin <= 0 && uMax >= 0 && v >= 0 && v <= 1) ||
    (vMin <= 0 && vMax >= 0 && u >= 0 && u <= 1)
  );
}

export const CanvasViewer: React.FC<Props> = ({
  field,
  cells,
  categories,
  colors,
  activeFilters,
  filterMode,
  overlayStyle,
  markerScale,
  showLabels,
  showGrid,
  tool,
  addMarkerLabels,
  onToolChange,
  onShowGridChange,
  onToggleAddMarkerLabel,
  onSetAddMarkerLabels,
  onSaveGrid,
  onSelectCell,
  onAddManualCell,
  onQuickDeleteCell,
  onQuickRelabelCell,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);

  const [imgLoaded, setImgLoaded] = useState(false);
  const [canvasTick, setCanvasTick] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [gridRows, setGridRows] = useState(4);
  const [gridCols, setGridCols] = useState(4);
  const [gridLocked, setGridLocked] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem("project_imager_grid_locked_v1") === "true";
    } catch {
      return false;
    }
  });
  const [roi, setRoi] = useState<GridROI>({
    x: 0.25,
    y: 0.25,
    width: 0.5,
    height: 0.5,
    angle_deg: 0,
    l_rule: true,
  });

  useEffect(() => {
    try {
      window.localStorage.setItem("project_imager_grid_locked_v1", String(gridLocked));
    } catch {}
  }, [gridLocked]);

  const toggleGridLock = () => {
    if (!gridLocked) {
      if (field) onSaveGrid(gridRows, gridCols, roi, false);
      if (tool === "grid") onToolChange("select");
      setGridLocked(true);
    } else {
      setGridLocked(false);
    }
  };

  const dragState = useRef<{
    mode: "none" | "pan" | "move_grid" | "resize_tl" | "resize_tr" | "resize_bl" | "resize_br";
    startX: number;
    startY: number;
    origPan: { x: number; y: number };
    origRoi: GridROI;
    dirtyGrid: boolean;
  }>({
    mode: "none",
    startX: 0,
    startY: 0,
    origPan: { x: 0, y: 0 },
    origRoi: roi,
    dirtyGrid: false,
  });

  // Redraw smoothly whenever any side/bottom panel is dragged or collapsed
  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const obs = new ResizeObserver(() => setCanvasTick((t) => t + 1));
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  useEffect(() => {
    if (!field) {
      imgRef.current = null;
      setImgLoaded(false);
      return;
    }
    setGridRows(field.grid_rows);
    setGridCols(field.grid_cols);
    if (field.grid_roi) setRoi(field.grid_roi);

    setImgLoaded(false);
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      imgRef.current = img;
      setImgLoaded(true);
      fitToView(img);
    };
    img.src = api.fieldImageUrl(field.id);
  }, [field?.id]);

  const fitToView = (img?: HTMLImageElement) => {
    const el = containerRef.current;
    const im = img || imgRef.current;
    if (!el || !im) return;
    const scale = Math.min((el.clientWidth - 24) / im.naturalWidth, (el.clientHeight - 24) / im.naturalHeight);
    setZoom(Math.max(0.15, Math.min(2, scale)));
    setPan({
      x: (el.clientWidth - im.naturalWidth * scale) / 2,
      y: (el.clientHeight - im.naturalHeight * scale) / 2,
    });
  };

  const cellMatches = (c: CellItem): boolean => {
    // Live adaptive inclusion/exclusion as the user moves, resizes, or rotates the NxN grid!
    const img = imgRef.current;
    const inside = img ? pointInGridRoiLocal(c, roi, img.naturalWidth, img.naturalHeight) : c.in_roi;
    if (!inside) return false;
    if (activeFilters.length === 0) return true;
    const set = new Set(c.labels);
    if (c.labels.some((l) => l !== "normal" && l !== "size_normal")) {
      set.add("abnormal_cells");
    }
    return filterMode === "all"
      ? activeFilters.every((f) => set.has(f))
      : activeFilters.some((f) => set.has(f));
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    const img = imgRef.current;
    if (!canvas || !container) return;

    const dpr = window.devicePixelRatio || 1;
    const cw = container.clientWidth;
    const ch = container.clientHeight;
    canvas.width = cw * dpr;
    canvas.height = ch * dpr;
    canvas.style.width = `${cw}px`;
    canvas.style.height = `${ch}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#020617";
    ctx.fillRect(0, 0, cw, ch);

    if (!img || !imgLoaded || !field) return;

    ctx.save();
    ctx.translate(pan.x, pan.y);
    ctx.scale(zoom, zoom);
    ctx.drawImage(img, 0, 0);

    const W = img.naturalWidth;
    const H = img.naturalHeight;

    // 1. Draw NxN Hemocytometer Counting Grid (can be toggled on/off with Show Grid checkbox!)
    if (showGrid || tool === "grid") {
      const rx = roi.x * W;
      const ry = roi.y * H;
      const rw = roi.width * W;
      const rh = roi.height * H;
      const gcx = rx + rw / 2;
      const gcy = ry + rh / 2;

      ctx.save();
      ctx.translate(gcx, gcy);
      ctx.rotate((roi.angle_deg * Math.PI) / 180);

      ctx.strokeStyle = tool === "grid" ? "#38bdf8" : "rgba(56, 189, 248, 0.72)";
      ctx.lineWidth = 1.6 / zoom;
      ctx.strokeRect(-rw / 2, -rh / 2, rw, rh);

      if (roi.l_rule) {
        ctx.lineWidth = 2.4 / zoom;
        ctx.strokeStyle = "#22c55e";
        ctx.beginPath();
        ctx.moveTo(-rw / 2, rh / 2);
        ctx.lineTo(-rw / 2, -rh / 2);
        ctx.lineTo(rw / 2, -rh / 2);
        ctx.stroke();

        ctx.strokeStyle = "rgba(239, 68, 68, 0.85)";
        ctx.setLineDash([5 / zoom, 4 / zoom]);
        ctx.beginPath();
        ctx.moveTo(rw / 2, -rh / 2);
        ctx.lineTo(rw / 2, rh / 2);
        ctx.lineTo(-rw / 2, rh / 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      ctx.lineWidth = 0.9 / zoom;
      ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
      for (let r = 1; r < gridRows; r++) {
        const y = -rh / 2 + (rh * r) / gridRows;
        ctx.beginPath();
        ctx.moveTo(-rw / 2, y);
        ctx.lineTo(rw / 2, y);
        ctx.stroke();
      }
      for (let c = 1; c < gridCols; c++) {
        const x = -rw / 2 + (rw * c) / gridCols;
        ctx.beginPath();
        ctx.moveTo(x, -rh / 2);
        ctx.lineTo(x, rh / 2);
        ctx.stroke();
      }

      if (tool === "grid" && !gridLocked) {
        const hs = 10 / zoom;
        ctx.fillStyle = "#38bdf8";
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.2 / zoom;
        for (const [hx, hy] of [
          [-rw / 2, -rh / 2],
          [rw / 2, -rh / 2],
          [-rw / 2, rh / 2],
          [rw / 2, rh / 2],
        ]) {
          ctx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs);
          ctx.strokeRect(hx - hs / 2, hy - hs / 2, hs, hs);
        }
      }
      ctx.restore();
    }

    // 2. Draw Cell Overlays — EXACT ImageJ Point Tool style (tiny crisp crosshair + dot dead-center on cell)
    const invZ = 1 / zoom;
    let shownIdx = 0;

    for (const cell of cells) {
      if (!cellMatches(cell)) continue;
      shownIdx += 1;
      const primary = pickPrimaryLabel(cell.labels, activeFilters);
      const hex = colors[primary] || "#ef4444";

      if (overlayStyle === "imagej_dot" || overlayStyle === "imagej_crosshair") {
        // Exact ImageJ style: tiny white crosshair (+) + tiny solid colored dot dead-center on (cx, cy)
        const arm = 5.5 * markerScale * invZ;
        const dotR = 2.4 * markerScale * invZ;

        ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
        ctx.lineWidth = 1.0 * invZ;
        ctx.beginPath();
        ctx.moveTo(cell.cx - arm, cell.cy);
        ctx.lineTo(cell.cx + arm, cell.cy);
        ctx.moveTo(cell.cx, cell.cy - arm);
        ctx.lineTo(cell.cx, cell.cy + arm);
        ctx.stroke();

        if (overlayStyle === "imagej_dot") {
          ctx.beginPath();
          ctx.arc(cell.cx, cell.cy, dotR, 0, Math.PI * 2);
          ctx.fillStyle = hex;
          ctx.fill();
          ctx.lineWidth = 0.8 * invZ;
          ctx.strokeStyle = "#000000";
          ctx.stroke();
        }
      } else if (overlayStyle === "outline" && cell.polygon.length >= 3) {
        ctx.beginPath();
        ctx.moveTo(cell.polygon[0][0], cell.polygon[0][1]);
        for (let i = 1; i < cell.polygon.length; i++) {
          ctx.lineTo(cell.polygon[i][0], cell.polygon[i][1]);
        }
        ctx.closePath();
        ctx.strokeStyle = hex;
        ctx.lineWidth = 1.4 * invZ;
        ctx.stroke();
      } else if (overlayStyle === "mask" && cell.polygon.length >= 3) {
        ctx.beginPath();
        ctx.moveTo(cell.polygon[0][0], cell.polygon[0][1]);
        for (let i = 1; i < cell.polygon.length; i++) {
          ctx.lineTo(cell.polygon[i][0], cell.polygon[i][1]);
        }
        ctx.closePath();
        ctx.fillStyle = `${hex}44`;
        ctx.fill();
        ctx.strokeStyle = hex;
        ctx.lineWidth = 1.1 * invZ;
        ctx.stroke();
      } else if (overlayStyle === "bbox") {
        const [x1, y1, x2, y2] = cell.bbox;
        ctx.strokeStyle = hex;
        ctx.lineWidth = 1.3 * invZ;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      }

      if (showLabels) {
        // Small, crisp ImageJ number tucked cleanly below-right of the crosshair
        const fontSize = Math.max(8, Math.round(9.5 * markerScale * invZ));
        ctx.font = `600 ${fontSize}px Arial, sans-serif`;
        const txt = String(activeFilters.length > 0 ? shownIdx : cell.cell_index);
        const tx = cell.cx + 4 * markerScale * invZ;
        const ty = cell.cy + 10 * markerScale * invZ;
        ctx.fillStyle = hex;
        ctx.fillText(txt, tx, ty);
      }
    }

    ctx.restore();
  }, [imgLoaded, canvasTick, field, cells, zoom, pan, roi, gridRows, gridCols, colors, activeFilters, filterMode, overlayStyle, markerScale, showLabels, showGrid, tool, gridLocked]);

  // Number-key hotkeys (1-9, 0) for ultra-fast Manual Label switching!
  useEffect(() => {
    if (tool !== "add_marker") return;
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      const idx = e.key === "0" ? 9 : Number(e.key) - 1;
      if (idx >= 0 && idx < categories.length) {
        onSetAddMarkerLabels([categories[idx].id]);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [tool, categories, onSetAddMarkerLabels]);

  const findNearestCell = (ix: number, iy: number): CellItem | null => {
    const hitRadius = Math.max(10, 14 / zoom);
    let nearest: CellItem | null = null;
    let bestDist = hitRadius;
    for (const c of cells) {
      if (!cellMatches(c)) continue;
      const d = Math.hypot(c.cx - ix, c.cy - iy);
      if (d < bestDist) {
        bestDist = d;
        nearest = c;
      }
    }
    return nearest;
  };

  const screenToImage = (clientX: number, clientY: number) => {
    const rect = canvasRef.current!.getBoundingClientRect();
    return {
      ix: (clientX - rect.left - pan.x) / zoom,
      iy: (clientY - rect.top - pan.y) / zoom,
    };
  };

  const handleContextMenu = (e: React.MouseEvent) => {
    e.preventDefault();
    if (!imgRef.current || !field) return;
    const { ix, iy } = screenToImage(e.clientX, e.clientY);
    const hit = findNearestCell(ix, iy);
    if (hit) {
      onQuickDeleteCell(hit.id);
    }
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    if (!imgRef.current || !field) return;
    if (e.button === 2) return; // handled by right-click delete
    const { ix, iy } = screenToImage(e.clientX, e.clientY);
    const W = imgRef.current.naturalWidth;
    const H = imgRef.current.naturalHeight;

    if (tool === "add_marker" && e.button === 0) {
      // Easy Manual Labeling: click existing marker to paint/relabel it, or click empty RBC to stamp new marker!
      const hit = findNearestCell(ix, iy);
      if (hit) {
        if (e.shiftKey) onSelectCell(hit);
        else onQuickRelabelCell(hit.id, addMarkerLabels.length ? addMarkerLabels : ["normal"]);
      } else {
        onAddManualCell(ix, iy);
      }
      return;
    }

    if (tool === "grid" && !gridLocked && e.button === 0) {
      const rx = roi.x * W;
      const ry = roi.y * H;
      const rw = roi.width * W;
      const rh = roi.height * H;
      const tol = 24 / zoom;
      const corners: [typeof dragState.current.mode, number, number][] = [
        ["resize_tl", rx, ry],
        ["resize_tr", rx + rw, ry],
        ["resize_bl", rx, ry + rh],
        ["resize_br", rx + rw, ry + rh],
      ];
      for (const [mode, cx, cy] of corners) {
        if (Math.hypot(ix - cx, iy - cy) < tol) {
          dragState.current = { mode, startX: ix, startY: iy, origPan: pan, origRoi: { ...roi }, dirtyGrid: false };
          return;
        }
      }
      if (ix >= rx && ix <= rx + rw && iy >= ry && iy <= ry + rh) {
        dragState.current = { mode: "move_grid", startX: ix, startY: iy, origPan: pan, origRoi: { ...roi }, dirtyGrid: false };
        return;
      }
    }

    if (tool === "select" && e.button === 0) {
      const nearest = findNearestCell(ix, iy);
      if (nearest) {
        onSelectCell(nearest);
        return;
      }
    }

    dragState.current = { mode: "pan", startX: e.clientX, startY: e.clientY, origPan: { ...pan }, origRoi: roi, dirtyGrid: false };
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    const st = dragState.current;
    if (st.mode === "none" || !imgRef.current) return;

    if (st.mode === "pan") {
      setPan({
        x: st.origPan.x + (e.clientX - st.startX),
        y: st.origPan.y + (e.clientY - st.startY),
      });
      return;
    }

    const { ix, iy } = screenToImage(e.clientX, e.clientY);
    const W = imgRef.current.naturalWidth;
    const H = imgRef.current.naturalHeight;
    const dx = (ix - st.startX) / W;
    const dy = (iy - st.startY) / H;
    st.dirtyGrid = true;

    if (st.mode === "move_grid") {
      setRoi({
        ...st.origRoi,
        x: Math.max(0, Math.min(1 - st.origRoi.width, st.origRoi.x + dx)),
        y: Math.max(0, Math.min(1 - st.origRoi.height, st.origRoi.y + dy)),
      });
    } else if (st.mode === "resize_br") {
      setRoi({
        ...st.origRoi,
        width: Math.max(0.06, Math.min(1 - st.origRoi.x, st.origRoi.width + dx)),
        height: Math.max(0.06, Math.min(1 - st.origRoi.y, st.origRoi.height + dy)),
      });
    } else if (st.mode === "resize_tl") {
      const nx = Math.max(0, Math.min(st.origRoi.x + st.origRoi.width - 0.06, st.origRoi.x + dx));
      const ny = Math.max(0, Math.min(st.origRoi.y + st.origRoi.height - 0.06, st.origRoi.y + dy));
      setRoi({
        ...st.origRoi,
        x: nx,
        y: ny,
        width: st.origRoi.x + st.origRoi.width - nx,
        height: st.origRoi.y + st.origRoi.height - ny,
      });
    } else if (st.mode === "resize_tr") {
      const ny = Math.max(0, Math.min(st.origRoi.y + st.origRoi.height - 0.06, st.origRoi.y + dy));
      setRoi({
        ...st.origRoi,
        y: ny,
        width: Math.max(0.06, Math.min(1 - st.origRoi.x, st.origRoi.width + dx)),
        height: st.origRoi.y + st.origRoi.height - ny,
      });
    } else if (st.mode === "resize_bl") {
      const nx = Math.max(0, Math.min(st.origRoi.x + st.origRoi.width - 0.06, st.origRoi.x + dx));
      setRoi({
        ...st.origRoi,
        x: nx,
        width: st.origRoi.x + st.origRoi.width - nx,
        height: Math.max(0.06, Math.min(1 - st.origRoi.y, st.origRoi.height + dy)),
      });
    }
  };

  const handleMouseUp = () => {
    const wasDirty = dragState.current.dirtyGrid;
    dragState.current.mode = "none";
    dragState.current.dirtyGrid = false;
    // Auto-save grid & dynamically update counts in DB/table the moment user finishes dragging/resizing!
    if (wasDirty && field) {
      onSaveGrid(gridRows, gridCols, roi, false);
    }
  };

  // Non-passive wheel listener for smooth zoom without browser console warnings
  const zoomPanRef = useRef({ zoom, pan });
  zoomPanRef.current = { zoom, pan };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const { zoom: curZ, pan: curP } = zoomPanRef.current;
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      const nextZoom = Math.max(0.15, Math.min(6, curZ * factor));
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      setPan({
        x: mx - ((mx - curP.x) * nextZoom) / curZ,
        y: my - ((my - curP.y) * nextZoom) / curZ,
      });
      setZoom(nextZoom);
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, []);

  return (
    <div className="flex-1 flex flex-col min-w-0 min-h-0 bg-slate-950">
      {/* Top Toolbar */}
      <div className="h-11 px-3 bg-slate-900 border-b border-slate-800 flex items-center justify-between gap-2 overflow-x-auto">
        <div className="flex items-center gap-1">
          <button
            onClick={() => onToolChange("select")}
            className={`px-2 py-1 rounded text-xs flex items-center gap-1 ${tool === "select" ? "bg-cyan-600 text-white" : "bg-slate-800 text-slate-300 hover:bg-slate-700"
              }`}
          >
            <MousePointer2 className="w-3.5 h-3.5" />
            Inspect
          </button>
          <button
            disabled={gridLocked}
            onClick={() => onToolChange("grid")}
            className={`px-2 py-1 rounded text-xs flex items-center gap-1 disabled:opacity-40 disabled:cursor-not-allowed ${tool === "grid" && !gridLocked ? "bg-cyan-600 text-white" : "bg-slate-800 text-slate-300 hover:bg-slate-700"
              }`}
            title={gridLocked ? "Unlock the grid first to move or resize it" : "Drag corners or inside grid to align"}
          >
            <Grid3X3 className="w-3.5 h-3.5" />
            Align Grid
          </button>
          <button
            onClick={() => onToolChange("add_marker")}
            className={`px-2 py-1 rounded text-xs flex items-center gap-1 ${tool === "add_marker" ? "bg-emerald-600 text-white font-semibold" : "bg-slate-800 text-slate-300 hover:bg-slate-700"
              }`}
            title="Easy Manual Label: Left-click to stamp/relabel, Right-click any marker to delete, Keys 1-9 switch class"
          >
            <PlusCircle className="w-3.5 h-3.5" />
            Manual Label
          </button>
          <label className="flex items-center gap-1 text-[11px] text-slate-300 ml-1 cursor-pointer select-none" title="Show or hide the counting grid overlay (also applies to image export)">
            <input
              type="checkbox"
              checked={showGrid}
              onChange={(e) => onShowGridChange(e.target.checked)}
              className="accent-cyan-500"
            />
            Show Grid
          </label>
        </div>

        {/* NxN Grid Controls */}
        <div className="flex items-center gap-1.5 text-xs">
          {GRID_PRESETS.map((p) => (
            <button
              key={p.label}
              disabled={gridLocked}
              onClick={() => {
                setGridRows(p.r);
                setGridCols(p.c);
                if (field) onSaveGrid(p.r, p.c, roi, false);
              }}
              className={`px-1.5 py-0.5 rounded border text-[11px] disabled:opacity-40 disabled:cursor-not-allowed ${gridRows === p.r && gridCols === p.c
                ? "bg-cyan-600/30 border-cyan-500 text-cyan-200"
                : "bg-slate-800 border-slate-700 text-slate-400 hover:text-white"
                }`}
            >
              {p.label}
            </button>
          ))}
          <input
            type="number"
            min={1}
            max={20}
            disabled={gridLocked}
            value={gridRows}
            onChange={(e) => {
              const v = Math.max(1, Math.min(20, Number(e.target.value) || 1));
              setGridRows(v);
              if (field) onSaveGrid(v, gridCols, roi, false);
            }}
            className="w-10 bg-slate-950 border border-slate-700 rounded px-1 py-0.5 text-center text-[11px] disabled:opacity-40"
          />
          <span className="text-slate-500">×</span>
          <input
            type="number"
            min={1}
            max={20}
            disabled={gridLocked}
            value={gridCols}
            onChange={(e) => {
              const v = Math.max(1, Math.min(20, Number(e.target.value) || 1));
              setGridCols(v);
              if (field) onSaveGrid(gridRows, v, roi, false);
            }}
            className="w-10 bg-slate-950 border border-slate-700 rounded px-1 py-0.5 text-center text-[11px] disabled:opacity-40"
          />
          <label className="flex items-center gap-1 text-[11px] text-slate-400 ml-1" title="Rotate grid (degrees)">
            <RotateCw className="w-3 h-3" />
            <input
              type="range"
              min={-25}
              max={25}
              step={0.5}
              disabled={gridLocked}
              value={roi.angle_deg}
              onChange={(e) => setRoi({ ...roi, angle_deg: Number(e.target.value) })}
              onMouseUp={(e) => {
                if (field) onSaveGrid(gridRows, gridCols, { ...roi, angle_deg: Number(e.currentTarget.value) }, false);
              }}
              onTouchEnd={(e) => {
                if (field) onSaveGrid(gridRows, gridCols, { ...roi, angle_deg: Number(e.currentTarget.value) }, false);
              }}
              className="w-14 accent-cyan-500 disabled:opacity-40"
            />
          </label>
          <label className="flex items-center gap-1 text-[11px] text-slate-400">
            <input
              type="checkbox"
              disabled={gridLocked}
              checked={roi.l_rule}
              onChange={(e) => {
                const nextRoi = { ...roi, l_rule: e.target.checked };
                setRoi(nextRoi);
                if (field) onSaveGrid(gridRows, gridCols, nextRoi, false);
              }}
              className="accent-emerald-500 disabled:opacity-40"
            />
            L-Rule
          </label>
          <button
            disabled={!field}
            onClick={toggleGridLock}
            className={`px-2 py-1 rounded text-[11px] font-medium border flex items-center gap-1 transition ${
              gridLocked
                ? "bg-amber-500/20 border-amber-400 text-amber-300 hover:bg-amber-500/30"
                : "bg-slate-800 border-slate-700 text-slate-300 hover:bg-slate-700"
            }`}
            title={gridLocked ? "Grid is locked in place — click to unlock" : "Save & lock grid position so it cannot be accidentally moved"}
          >
            {gridLocked ? <Lock className="w-3 h-3" /> : <Unlock className="w-3 h-3" />}
            {gridLocked ? "Locked" : "Lock Grid"}
          </button>
          <button
            disabled={!field}
            onClick={() => onSaveGrid(gridRows, gridCols, roi, false)}
            className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-[11px] text-cyan-300 border border-slate-700 flex items-center gap-1"
          >
            <Save className="w-3 h-3" />
            Save
          </button>
          <button
            disabled={!field}
            onClick={() => onSaveGrid(gridRows, gridCols, roi, true)}
            className="px-2 py-1 rounded bg-cyan-700 hover:bg-cyan-600 text-[11px] text-white"
          >
            Apply All
          </button>
        </div>

        {/* Zoom Controls */}
        <div className="flex items-center gap-1">
          <button onClick={() => setZoom((z) => Math.max(0.15, z * 0.85))} className="p-1 bg-slate-800 hover:bg-slate-700 rounded">
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <span className="text-[11px] w-10 text-center text-slate-400">{Math.round(zoom * 100)}%</span>
          <button onClick={() => setZoom((z) => Math.min(6, z * 1.15))} className="p-1 bg-slate-800 hover:bg-slate-700 rounded">
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button onClick={() => fitToView()} className="p-1 bg-slate-800 hover:bg-slate-700 rounded" title="Fit to screen">
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Easy Manual Labeling Quick-Bar (faster than ImageJ!) */}
      {tool === "add_marker" && (
        <div className="px-3 py-1.5 bg-emerald-950/80 border-b border-emerald-700/60 flex items-center gap-2 overflow-x-auto text-[11px]">
          <span className="font-bold text-emerald-300 shrink-0">Manual Stamp (Left-Click: Stamp/Paint • Right-Click: Delete):</span>
          {categories.map((cat, idx) => {
            const on = addMarkerLabels.includes(cat.id);
            const hex = colors[cat.id] || cat.default_color;
            const keyHint = idx < 9 ? String(idx + 1) : "0";
            return (
              <button
                key={cat.id}
                onClick={(e) => (e.ctrlKey || e.metaKey ? onToggleAddMarkerLabel(cat.id) : onSetAddMarkerLabels([cat.id]))}
                className={`px-2 py-0.5 rounded-full border flex items-center gap-1.5 shrink-0 transition ${on
                  ? "bg-slate-900 border-white text-white font-semibold shadow"
                  : "bg-slate-900/50 border-slate-700 text-slate-300 hover:border-slate-500"
                  }`}
                title="Click to select label (Ctrl+Click to multi-stamp). Hotkey: press number key."
              >
                <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: hex }} />
                <span>{cat.label}</span>
                <kbd className="text-[9px] text-slate-400 bg-slate-800 px-1 rounded">{keyHint}</kbd>
              </button>
            );
          })}
        </div>
      )}

      {/* Main Canvas Area */}
      <div
        ref={containerRef}
        className={`flex-1 relative overflow-hidden select-none ${tool === "add_marker" ? "cursor-crosshair" : tool === "grid" ? "cursor-move" : "cursor-grab"
          }`}
      >
        {!field && (
          <div className="absolute inset-0 flex flex-col items-center justify-center text-slate-500 text-sm gap-2">
            <Crosshair className="w-10 h-10 text-slate-700" />
            <div>Select or upload a microscope field to start counting RBCs</div>
          </div>
        )}
        <canvas
          ref={canvasRef}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
          onContextMenu={handleContextMenu}
        />
        {field && field.status === "analyzed" && (
          <div className="absolute bottom-2 left-2 bg-slate-900/90 border border-slate-700 rounded px-2.5 py-1 text-[11px] text-slate-300 flex items-center gap-3">
            <span>
              Total RBCs: <strong className="text-emerald-400">{field.total_rbcs}</strong>
            </span>
            <span>
              Engine: <strong className="text-cyan-300">{field.model_used}</strong>
            </span>
            {field.analysis_time_ms != null && <span>{field.analysis_time_ms} ms</span>}
          </div>
        )}
      </div>
    </div>
  );
};
