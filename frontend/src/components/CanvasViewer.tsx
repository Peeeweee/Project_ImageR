import React, { useEffect, useRef, useState } from "react";
import { Crop, Crosshair, EyeOff, Grid3X3, Loader2, Lock, Maximize2, MousePointer2, PlusCircle, RotateCw, Save, Unlock, ZoomIn, ZoomOut } from "lucide-react";
import { api } from "../api";
import type { CanvasTool, CellItem, CropMode, CropRect, FieldItem, FilterMode, GridROI, OverlayStyle, VerifiedFilter } from "../types";

interface Props {
  field: FieldItem | null;
  cells: CellItem[];
  categories: { id: string; label: string; default_color: string }[];
  colors: Record<string, string>;
  activeFilters: string[];
  filterMode: FilterMode;
  verifiedFilter?: VerifiedFilter;
  overlayStyle: OverlayStyle;
  markerScale: number;
  showLabels: boolean;
  showGrid: boolean;
  showScaleBar: boolean;
  scaleBarUm: number;
  scaleBarColor: string;
  pxPerUm?: number;
  cropMode: CropMode;
  cropRect: CropRect;
  tool: CanvasTool;
  addMarkerLabels: string[];
  onToolChange: (t: CanvasTool) => void;
  onCropModeChange: (m: CropMode) => void;
  onCropRectChange: (r: CropRect) => void;
  onShowGridChange: (v: boolean) => void;
  onToggleAddMarkerLabel: (id: string) => void;
  onSetAddMarkerLabels: (ids: string[]) => void;
  onSaveGrid: (rows: number, cols: number, roi: GridROI, applyAll: boolean) => void;
  onSavePersistent: (rows: number, cols: number, roi: GridROI) => void;
  savingPersistent: boolean;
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
  const expanded = new Set(cellLabels);
  if (cellLabels.some((l) => l !== "normal" && l !== "size_normal")) {
    expanded.add("abnormal_cells");
  }
  const pool =
    activeFilters.length > 0 ? Array.from(expanded).filter((l) => activeFilters.includes(l)) : Array.from(expanded);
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
  verifiedFilter = "all",
  overlayStyle,
  markerScale,
  showLabels,
  showGrid,
  showScaleBar,
  scaleBarUm,
  scaleBarColor,
  pxPerUm = 2.8,
  cropMode,
  cropRect,
  tool,
  addMarkerLabels,
  onToolChange,
  onCropModeChange,
  onCropRectChange,
  onShowGridChange,
  onToggleAddMarkerLabel,
  onSetAddMarkerLabels,
  onSaveGrid,
  onSavePersistent,
  savingPersistent,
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
  const [hoveredCell, setHoveredCell] = useState<{ cell: CellItem; x: number; y: number } | null>(null);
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
    mode:
      | "none"
      | "pan"
      | "move_grid"
      | "resize_tl"
      | "resize_tr"
      | "resize_bl"
      | "resize_br"
      | "move_crop"
      | "crop_tl"
      | "crop_tr"
      | "crop_bl"
      | "crop_br";
    startX: number;
    startY: number;
    origPan: { x: number; y: number };
    origRoi: GridROI;
    origCrop: CropRect;
    dirtyGrid: boolean;
  }>({
    mode: "none",
    startX: 0,
    startY: 0,
    origPan: { x: 0, y: 0 },
    origRoi: roi,
    origCrop: cropRect,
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
    if (verifiedFilter === "verified" && !c.is_verified) return false;
    if (verifiedFilter === "unverified" && c.is_verified) return false;
    // True layer-visibility checkboxes: unchecked = hidden, empty = hide all!
    if (activeFilters.length === 0) return false;

    const abnLabels = c.labels.filter((l) => l !== "normal" && l !== "size_normal");
    const isAbnormal = abnLabels.length > 0;
    if (!isAbnormal) {
      // Baseline / normal-only RBCs are shown iff "Total Red Blood Cells" ("normal") is checked
      return activeFilters.includes("normal");
    }

    const abnSet = new Set<string>([...abnLabels, "abnormal_cells"]);
    const checkedAbn = activeFilters.filter((f) => f !== "normal" && f !== "size_normal");
    if (checkedAbn.length === 0) return false;
    return filterMode === "all"
      ? checkedAbn.every((f) => abnSet.has(f))
      : checkedAbn.some((f) => abnSet.has(f));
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

    // 2. Draw Cell Overlays — EXACT ImageJ Point Tool style + multi-label halo + smart anti-clutter numbers
    const invZ = 1 / zoom;
    let shownIdx = 0;
    const drawnLabelScreenPts: [number, number][] = [];
    const declutterLabels = showLabels && zoom < 0.48 && cells.length > 40;

    for (const cell of cells) {
      if (!cellMatches(cell)) continue;
      shownIdx += 1;
      const primary = pickPrimaryLabel(cell.labels, activeFilters);
      const hex = colors[primary] || "#ef4444";
      const abnormalCount = cell.labels.filter((l) => l !== "normal" && l !== "size_normal").length;

      // Subtle outer halo for multi-label abnormal cells (2+ traits)
      if (abnormalCount >= 2 && (overlayStyle === "imagej_dot" || overlayStyle === "imagej_crosshair")) {
        ctx.beginPath();
        ctx.arc(cell.cx, cell.cy, 6.8 * markerScale * invZ, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(244, 114, 182, 0.78)";
        ctx.lineWidth = 1.1 * invZ;
        ctx.stroke();
      }

      // Highlight ring on hovered cell
      if (hoveredCell && hoveredCell.cell.id === cell.id) {
        const hr = Math.max(10 * invZ, (cell.equiv_diameter_px || 18) * 0.65);
        ctx.beginPath();
        ctx.arc(cell.cx, cell.cy, hr, 0, Math.PI * 2);
        ctx.strokeStyle = "#f472b6";
        ctx.lineWidth = 2.2 * invZ;
        ctx.stroke();
      }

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
        const sx = cell.cx * zoom + pan.x;
        const sy = cell.cy * zoom + pan.y;
        let skip = false;
        if (declutterLabels && (!hoveredCell || hoveredCell.cell.id !== cell.id)) {
          for (const [px, py] of drawnLabelScreenPts) {
            if (Math.hypot(sx - px, sy - py) < 20) {
              skip = true;
              break;
            }
          }
        }
        if (!skip) {
          drawnLabelScreenPts.push([sx, sy]);
          const fontSize = Math.max(8, Math.round(9.5 * markerScale * invZ));
          ctx.font = `600 ${fontSize}px Arial, sans-serif`;
          // Consistent sequential numbering (1..N) for visible markers — never jumps to stale DB indices like 135+
          const txt = String(shownIdx);
          const tx = cell.cx + 4 * markerScale * invZ;
          const ty = cell.cy + 10 * markerScale * invZ;
          ctx.lineWidth = 2.2 * invZ;
          ctx.strokeStyle = "rgba(0, 0, 0, 0.72)";
          ctx.strokeText(txt, tx, ty);
          ctx.fillStyle = hex;
          ctx.fillText(txt, tx, ty);
        }
      }
    }

    // Compute active crop rectangle in full-image pixel coords
    let cropX = 0;
    let cropY = 0;
    let cropW = W;
    let cropH = H;
    if (cropMode === "grid_fit") {
      const mx = roi.width * 0.12;
      const my = roi.height * 0.12;
      const nx1 = Math.max(0, roi.x - mx);
      const ny1 = Math.max(0, roi.y - my);
      const nx2 = Math.min(1, roi.x + roi.width + mx);
      const ny2 = Math.min(1, roi.y + roi.height + my);
      cropX = nx1 * W;
      cropY = ny1 * H;
      cropW = Math.max(40, (nx2 - nx1) * W);
      cropH = Math.max(40, (ny2 - ny1) * H);
    } else if (cropMode === "custom") {
      cropX = cropRect.x * W;
      cropY = cropRect.y * H;
      cropW = Math.max(40, cropRect.width * W);
      cropH = Math.max(40, cropRect.height * H);
    }

    // 2.5. Draw Non-Destructive Crop Mask & Interactive Handles
    if (cropMode !== "none") {
      ctx.save();
      ctx.fillStyle = "rgba(0, 0, 0, 0.58)";
      // Top, bottom, left, right dimmed bars outside crop box
      ctx.fillRect(0, 0, W, cropY);
      ctx.fillRect(0, cropY + cropH, W, H - (cropY + cropH));
      ctx.fillRect(0, cropY, cropX, cropH);
      ctx.fillRect(cropX + cropW, cropY, W - (cropX + cropW), cropH);

      ctx.strokeStyle = tool === "crop" ? "#22d3ee" : "rgba(34, 211, 238, 0.85)";
      ctx.lineWidth = 2.2 * invZ;
      ctx.setLineDash([8 * invZ, 5 * invZ]);
      ctx.strokeRect(cropX, cropY, cropW, cropH);
      ctx.setLineDash([]);

      if (tool === "crop" || cropMode === "custom") {
        const hs = 9 * invZ;
        ctx.fillStyle = "#22d3ee";
        ctx.strokeStyle = "#09090b";
        ctx.lineWidth = 1.5 * invZ;
        for (const [hx, hy] of [
          [cropX, cropY],
          [cropX + cropW, cropY],
          [cropX, cropY + cropH],
          [cropX + cropW, cropY + cropH],
        ]) {
          ctx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs);
          ctx.strokeRect(hx - hs / 2, hy - hs / 2, hs, hs);
        }
      }
      ctx.restore();
    }

    // 3. Draw Clean Publication-Style Scale Bar (µm) — reactive to active crop box & 100% calibrated!
    if (showScaleBar && img) {
      const gridWpx = roi.width * W;
      const gridUm = Math.max(1, gridCols) * 50.0; // ISO Improved Neubauer: 50 µm per sub-square
      const pxPerUmLocal = gridWpx > 10 ? gridWpx / gridUm : 2.8;
      const maxBarPx = Math.max(24, cropW * 0.65);
      const barPx = Math.min(maxBarPx, Math.max(18, scaleBarUm * pxPerUmLocal));
      const refDim = Math.max(320, Math.min(cropW, cropH));
      const barH = Math.max(3, refDim * 0.0055);
      const padX = Math.max(14, cropW * 0.032);
      const padY = Math.max(14, cropH * 0.032);
      const label = `${scaleBarUm}µm`;
      const fontPx = Math.max(12, Math.round(refDim * 0.02));

      const barX = cropX + Math.max(8, cropW - barPx - padX);
      const barY = cropY + Math.max(fontPx + 10, cropH - barH - padY);
      const fg = scaleBarColor || "#ffffff";

      ctx.font = `600 ${fontPx}px "Plus Jakarta Sans", Arial, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.lineWidth = Math.max(2, fontPx * 0.14);
      ctx.strokeStyle = "rgba(0,0,0,0.85)";
      const labelY = barY - Math.max(4, cropH * 0.006);
      ctx.strokeText(label, barX + barPx / 2, labelY);
      ctx.fillStyle = fg;
      ctx.fillText(label, barX + barPx / 2, labelY);

      ctx.fillStyle = "rgba(0,0,0,0.8)";
      ctx.fillRect(barX - 1, barY - 1, barPx + 2, barH + 2);
      ctx.fillStyle = fg;
      ctx.fillRect(barX, barY, barPx, barH);
      ctx.textAlign = "start";
      ctx.textBaseline = "alphabetic";
    }

    ctx.restore();
  }, [imgLoaded, canvasTick, field, cells, zoom, pan, roi, gridRows, gridCols, colors, activeFilters, filterMode, verifiedFilter, hoveredCell, overlayStyle, markerScale, showLabels, showGrid, showScaleBar, scaleBarUm, scaleBarColor, cropMode, cropRect, tool, gridLocked]);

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
    const hitRadius = tool === "add_marker" ? Math.max(14, 20 / zoom) : Math.max(10, 14 / zoom);
    const img = imgRef.current;
    let nearest: CellItem | null = null;
    let bestDist = hitRadius;
    for (const c of cells) {
      if (tool === "add_marker") {
        // In Manual Label mode, snap to ANY existing in-ROI cell (even if hidden by a filter)
        // so stamping an abnormal label relabels the cell instead of creating a duplicate!
        const inside = img ? pointInGridRoiLocal(c, roi, img.naturalWidth, img.naturalHeight) : c.in_roi;
        if (!inside) continue;
      } else if (!cellMatches(c)) {
        continue;
      }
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
      // Smart Multi-Label Manual Stamp:
      // - Click an existing RBC with an abnormal label -> ADDS that abnormal trait (and removes Normal) without duplicating the cell!
      // - Click an existing RBC with Normal (Red Blood Cells) -> resets that cell cleanly to Normal.
      // - Click an empty RBC -> stamps a brand-new marker.
      const hit = findNearestCell(ix, iy);
      if (hit) {
        if (e.shiftKey) {
          onSelectCell(hit);
        } else {
          const stamp = addMarkerLabels.length ? addMarkerLabels : ["normal"];
          const stampIsOnlyNormal = stamp.every((l) => l === "normal" || l === "size_normal");
          let nextLabels: string[];
          if (stampIsOnlyNormal) {
            nextLabels = Array.from(new Set(["normal", "size_normal"]));
          } else {
            // Merge new abnormal label(s) onto existing cell & remove "normal"
            const merged = new Set(hit.labels.filter((l) => l !== "normal"));
            for (const l of stamp) {
              if (l !== "normal") merged.add(l);
            }
            nextLabels = Array.from(merged);
          }
          onQuickRelabelCell(hit.id, nextLabels);
        }
      } else {
        onAddManualCell(ix, iy);
      }
      return;
    }

    if (tool === "crop" && e.button === 0) {
      const cx0 = cropRect.x * W;
      const cy0 = cropRect.y * H;
      const cw0 = cropRect.width * W;
      const ch0 = cropRect.height * H;
      const tol = 26 / zoom;
      const cropCorners: [typeof dragState.current.mode, number, number][] = [
        ["crop_tl", cx0, cy0],
        ["crop_tr", cx0 + cw0, cy0],
        ["crop_bl", cx0, cy0 + ch0],
        ["crop_br", cx0 + cw0, cy0 + ch0],
      ];
      for (const [mode, hx, hy] of cropCorners) {
        if (Math.hypot(ix - hx, iy - hy) < tol) {
          if (cropMode !== "custom") onCropModeChange("custom");
          dragState.current = { mode, startX: ix, startY: iy, origPan: pan, origRoi: { ...roi }, origCrop: { ...cropRect }, dirtyGrid: false };
          return;
        }
      }
      if (ix >= cx0 && ix <= cx0 + cw0 && iy >= cy0 && iy <= cy0 + ch0) {
        if (cropMode !== "custom") onCropModeChange("custom");
        dragState.current = { mode: "move_crop", startX: ix, startY: iy, origPan: pan, origRoi: { ...roi }, origCrop: { ...cropRect }, dirtyGrid: false };
        return;
      }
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
          dragState.current = { mode, startX: ix, startY: iy, origPan: pan, origRoi: { ...roi }, origCrop: { ...cropRect }, dirtyGrid: false };
          return;
        }
      }
      if (ix >= rx && ix <= rx + rw && iy >= ry && iy <= ry + rh) {
        dragState.current = { mode: "move_grid", startX: ix, startY: iy, origPan: pan, origRoi: { ...roi }, origCrop: { ...cropRect }, dirtyGrid: false };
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

    dragState.current = { mode: "pan", startX: e.clientX, startY: e.clientY, origPan: { ...pan }, origRoi: roi, origCrop: { ...cropRect }, dirtyGrid: false };
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    const st = dragState.current;
    if (st.mode === "none") {
      if (tool === "select" && imgRef.current && field && containerRef.current) {
        const { ix, iy } = screenToImage(e.clientX, e.clientY);
        const hit = findNearestCell(ix, iy);
        if (hit) {
          const rect = containerRef.current.getBoundingClientRect();
          setHoveredCell({ cell: hit, x: e.clientX - rect.left, y: e.clientY - rect.top });
        } else if (hoveredCell) {
          setHoveredCell(null);
        }
      } else if (hoveredCell) {
        setHoveredCell(null);
      }
      return;
    }
    if (!imgRef.current) return;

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

    if (st.mode.startsWith("crop_") || st.mode === "move_crop") {
      const oc = st.origCrop;
      if (st.mode === "move_crop") {
        onCropRectChange({
          ...oc,
          x: Math.max(0, Math.min(1 - oc.width, oc.x + dx)),
          y: Math.max(0, Math.min(1 - oc.height, oc.y + dy)),
        });
      } else if (st.mode === "crop_br") {
        onCropRectChange({
          ...oc,
          width: Math.max(0.1, Math.min(1 - oc.x, oc.width + dx)),
          height: Math.max(0.1, Math.min(1 - oc.y, oc.height + dy)),
        });
      } else if (st.mode === "crop_tl") {
        const nx = Math.max(0, Math.min(oc.x + oc.width - 0.1, oc.x + dx));
        const ny = Math.max(0, Math.min(oc.y + oc.height - 0.1, oc.y + dy));
        onCropRectChange({ x: nx, y: ny, width: oc.x + oc.width - nx, height: oc.y + oc.height - ny });
      } else if (st.mode === "crop_tr") {
        const ny = Math.max(0, Math.min(oc.y + oc.height - 0.1, oc.y + dy));
        onCropRectChange({
          x: oc.x,
          y: ny,
          width: Math.max(0.1, Math.min(1 - oc.x, oc.width + dx)),
          height: oc.y + oc.height - ny,
        });
      } else if (st.mode === "crop_bl") {
        const nx = Math.max(0, Math.min(oc.x + oc.width - 0.1, oc.x + dx));
        onCropRectChange({
          x: nx,
          y: oc.y,
          width: oc.x + oc.width - nx,
          height: Math.max(0.1, Math.min(1 - oc.y, oc.height + dy)),
        });
      }
      return;
    }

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
    <div className="flex-1 flex flex-col min-w-0 min-h-0 gap-2">
      {/* Floating HeroUI Curved Toolbar Dock */}
      <div className="px-3 py-1.5 hero-surface rounded-2xl flex items-center justify-between gap-2 overflow-x-auto shrink-0">
        <div className="flex items-center gap-1.5">
          <div className="flex items-center gap-0.5 pi-elevated p-0.5 rounded-full">
            <button
              onClick={() => onToolChange("select")}
              className={`px-2.5 py-1 rounded-full text-xs font-medium flex items-center gap-1.5 transition-all ${tool === "select" ? "pi-pill-active" : "pi-text-sub hover:pi-text hover:bg-[var(--surface-hover)]"
                }`}
            >
              <MousePointer2 className="w-3.5 h-3.5" />
              Inspect
            </button>
            <button
              disabled={gridLocked || !showGrid}
              onClick={() => onToolChange("grid")}
              className={`px-2.5 py-1 rounded-full text-xs font-medium flex items-center gap-1.5 disabled:opacity-40 disabled:cursor-not-allowed transition-all ${tool === "grid" && !gridLocked && showGrid ? "pi-pill-active" : "pi-text-sub hover:pi-text hover:bg-[var(--surface-hover)]"
                }`}
              title={!showGrid ? "Turn Grid On to align it" : gridLocked ? "Unlock the grid first to move or resize it" : "Drag corners or inside grid to align"}
            >
              <Grid3X3 className="w-3.5 h-3.5" />
              Align Grid
            </button>
            <button
              onClick={() => onToolChange("add_marker")}
              className={`px-2.5 py-1 rounded-full text-xs font-medium flex items-center gap-1.5 transition-all ${tool === "add_marker" ? "bg-emerald-500 text-white font-semibold shadow-sm" : "pi-text-sub hover:pi-text hover:bg-[var(--surface-hover)]"
                }`}
              title="Easy Manual Label: Left-click to stamp/relabel, Right-click any marker to delete, Keys 1-9 switch class"
            >
              <PlusCircle className="w-3.5 h-3.5" />
              Manual Label
            </button>
            <button
              onClick={() => {
                if (tool === "crop") {
                  onToolChange("select");
                } else {
                  if (cropMode === "none") onCropModeChange("custom");
                  onToolChange("crop");
                }
              }}
              className={`px-2.5 py-1 rounded-full text-xs font-medium flex items-center gap-1.5 transition-all ${tool === "crop" || cropMode !== "none" ? "bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-400/50 font-semibold" : "pi-text-sub hover:pi-text hover:bg-[var(--surface-hover)]"
                }`}
              title="Crop Image: Drag cyan corners to remove unnecessary borders (scale bar adapts automatically & applies to export!)"
            >
              <Crop className="w-3.5 h-3.5" />
              Crop
            </button>
          </div>
          <button
            onClick={() => {
              const next = !showGrid;
              onShowGridChange(next);
              if (!next && tool === "grid") onToolChange("select");
            }}
            className={`px-2.5 py-1 rounded-full text-[11px] font-medium flex items-center gap-1.5 transition-all ${
              showGrid
                ? "pi-pill-soft"
                : "pi-elevated pi-text-muted hover:pi-text"
            }`}
            title={showGrid ? "Remove / hide the counting grid overlay (also applies to exported images)" : "Show the counting grid overlay"}
          >
            {showGrid ? <Grid3X3 className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
            {showGrid ? "Grid: On" : "No Grid"}
          </button>
        </div>

        {/* NxN Grid Controls (cleanly hidden when Grid is removed) */}
        <div className="flex items-center gap-1.5 text-xs">
          {showGrid && (
            <>
              <div className="flex items-center gap-0.5 bg-white/[0.04] p-0.5 rounded-full border border-white/[0.07]">
                {GRID_PRESETS.map((p) => (
                  <button
                    key={p.label}
                    disabled={gridLocked}
                    onClick={() => {
                      setGridRows(p.r);
                      setGridCols(p.c);
                      if (field) onSaveGrid(p.r, p.c, roi, false);
                    }}
                    className={`px-2 py-0.5 rounded-full text-[11px] font-medium disabled:opacity-40 disabled:cursor-not-allowed transition-all ${gridRows === p.r && gridCols === p.c
                      ? "pi-pill-soft font-semibold"
                      : "pi-text-muted hover:pi-text"
                      }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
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
                className="w-10 bg-white/[0.04] border border-white/[0.08] rounded-full px-1 py-0.5 text-center text-[11px] font-mono disabled:opacity-40"
              />
              <span className="text-zinc-500">×</span>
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
                className="w-10 bg-white/[0.04] border border-white/[0.08] rounded-full px-1 py-0.5 text-center text-[11px] font-mono disabled:opacity-40"
              />
              <label className="flex items-center gap-1 text-[11px] text-zinc-400 ml-0.5" title="Rotate grid (degrees)">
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
                  className="w-14 accent-cyan-400 disabled:opacity-40"
                />
              </label>
              <label className="flex items-center gap-1 text-[11px] text-zinc-400 cursor-pointer">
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
                className={`px-2.5 py-1 rounded-full text-[11px] font-medium flex items-center gap-1 transition-all ${
                  gridLocked
                    ? "bg-amber-500/20 ring-1 ring-amber-400/50 text-amber-200 hover:bg-amber-500/30"
                    : "bg-white/[0.05] border border-white/[0.08] text-zinc-300 hover:bg-white/[0.1]"
                }`}
                title={gridLocked ? "Grid is locked in place — click to unlock" : "Save & lock grid position so it cannot be accidentally moved"}
              >
                {gridLocked ? <Lock className="w-3 h-3" /> : <Unlock className="w-3 h-3" />}
                {gridLocked ? "Locked" : "Lock"}
              </button>
              <button
                disabled={!field}
                onClick={() => onSaveGrid(gridRows, gridCols, roi, true)}
                className="px-2.5 py-1 rounded-full pi-pill-soft text-[11px] font-medium transition hover:opacity-90"
              >
                Apply All
              </button>
            </>
          )}
          <button
            disabled={!field || savingPersistent}
            onClick={() => onSavePersistent(gridRows, gridCols, roi)}
            className="px-2.5 py-1 rounded-full bg-emerald-500/20 hover:bg-emerald-500/30 ring-1 ring-emerald-400/40 disabled:opacity-40 text-[11px] font-semibold text-emerald-200 flex items-center gap-1 transition"
            title="Save grid + persistently rewrite & sync this replicate to Server, Browser Vault & GitHub Cloud (Ctrl+S)"
          >
            {savingPersistent ? <Loader2 className="w-3 h-3 animate-spin" /> : <Save className="w-3 h-3" />}
            {savingPersistent ? "Saving..." : "Save"}
          </button>
        </div>
      </div>

      {/* Floating Manual Labeling Pill Bar */}
      {tool === "add_marker" && (
        <div className="px-3.5 py-2 hero-surface rounded-2xl border-emerald-500/30 flex items-center gap-2 overflow-x-auto text-[11px] shrink-0">
          <span className="font-semibold text-emerald-300 shrink-0">Stamp Mode:</span>
          {categories.map((cat, idx) => {
            const on = addMarkerLabels.includes(cat.id);
            const hex = colors[cat.id] || cat.default_color;
            const keyHint = idx < 9 ? String(idx + 1) : "0";
            return (
              <button
                key={cat.id}
                onClick={(e) => (e.ctrlKey || e.metaKey ? onToggleAddMarkerLabel(cat.id) : onSetAddMarkerLabels([cat.id]))}
                className={`px-2.5 py-1 rounded-full flex items-center gap-1.5 shrink-0 transition-all ${on
                  ? "bg-white/[0.14] ring-1 ring-white/60 text-white font-semibold shadow-sm"
                  : "bg-white/[0.04] border border-white/[0.07] text-zinc-300 hover:bg-white/[0.08]"
                  }`}
                title="Click to select label (Ctrl+Click to multi-stamp). Hotkey: press number key."
              >
                <span className="w-2.5 h-2.5 rounded-full ring-1 ring-white/30" style={{ backgroundColor: hex }} />
                <span>{cat.id === "normal" ? "Total Red Blood Cells" : cat.label}</span>
                <kbd className="text-[9px] font-mono text-zinc-400 bg-black/30 px-1.5 py-0.2 rounded-full">{keyHint}</kbd>
              </button>
            );
          })}
        </div>
      )}

      {/* Curved Dot-Matrix Canvas Stage */}
      <div
        ref={containerRef}
        className={`flex-1 relative overflow-hidden select-none rounded-2xl canvas-dots border border-white/[0.08] shadow-inner ${tool === "add_marker" ? "cursor-crosshair" : tool === "grid" && !gridLocked ? "cursor-move" : "cursor-grab"
          }`}
      >
        {!field && (
          <div className="absolute inset-0 flex flex-col items-center justify-center text-zinc-500 text-sm gap-2.5">
            <div className="w-14 h-14 rounded-3xl bg-white/[0.03] border border-white/[0.07] flex items-center justify-center">
              <Crosshair className="w-7 h-7 text-zinc-600" />
            </div>
            <div className="font-medium text-zinc-400">Select or upload a microscope field to start counting RBCs</div>
          </div>
        )}
        <canvas
          ref={canvasRef}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={() => {
            handleMouseUp();
            setHoveredCell(null);
          }}
          onContextMenu={handleContextMenu}
        />

        {/* Floating Live Hover Inspector Tooltip */}
        {hoveredCell && (
          <div
            style={{
              left: Math.min((containerRef.current?.clientWidth || 400) - 210, Math.max(12, hoveredCell.x + 14)),
              top: Math.max(12, hoveredCell.y - 12),
            }}
            className="pointer-events-none absolute z-30 w-48 hero-surface rounded-2xl p-2.5 text-[11px] shadow-2xl pi-animate-in"
          >
            <div className="flex items-center justify-between gap-1 mb-1">
              <span className="font-bold pi-text font-mono">RBC #{hoveredCell.cell.cell_index}</span>
              <span className="font-mono pi-accent-text text-[10px]">
                Ø {(hoveredCell.cell.equiv_diameter_px / pxPerUm).toFixed(1)} µm
              </span>
            </div>
            <div className="flex flex-wrap gap-1">
              {hoveredCell.cell.labels.map((lbl) => {
                const cat = categories.find((c) => c.id === lbl);
                const hex = colors[lbl] || cat?.default_color || "#fff";
                const sc = hoveredCell.cell.scores[lbl];
                return (
                  <span
                    key={lbl}
                    className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full pi-elevated text-[10px] pi-text-sub"
                  >
                    <span className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: hex }} />
                    {lbl === "normal" ? "Normal" : cat?.label || lbl}
                    {sc !== undefined && <span className="font-mono pi-text-muted">{Math.round(sc * 100)}%</span>}
                  </span>
                );
              })}
            </div>
          </div>
        )}

        {/* Floating Bottom-Left Status Pill */}
        {field && (field.status === "analyzed" || field.total_rbcs > 0) && (
          <div className="absolute bottom-3 left-3 hero-surface rounded-full px-3.5 py-1.5 text-[11px] text-zinc-300 flex items-center gap-3">
            <span>
              Total RBCs: <strong className="text-emerald-300 font-mono">{field.total_rbcs}</strong>
            </span>
            {field.model_used && (
              <span className="text-zinc-500">
                • <span className="text-cyan-300 font-medium">{field.model_used}</span>
              </span>
            )}
            {field.analysis_time_ms != null && field.analysis_time_ms > 0 && (
              <span className="font-mono text-zinc-400">{field.analysis_time_ms} ms</span>
            )}
          </div>
        )}

        {/* Floating Bottom-Right Zoom Pill */}
        <div className="absolute bottom-3 right-3 hero-surface rounded-full p-1 flex items-center gap-0.5">
          <button
            onClick={() => setZoom((z) => Math.max(0.15, z * 0.85))}
            className="p-1.5 hover:bg-white/[0.08] rounded-full text-zinc-300 transition"
            title="Zoom out"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <span className="text-[11px] font-mono w-11 text-center text-zinc-300">{Math.round(zoom * 100)}%</span>
          <button
            onClick={() => setZoom((z) => Math.min(6, z * 1.15))}
            className="p-1.5 hover:bg-white/[0.08] rounded-full text-zinc-300 transition"
            title="Zoom in"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => fitToView()}
            className="p-1.5 hover:bg-white/[0.08] rounded-full text-zinc-300 transition"
            title="Fit to screen"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
};
