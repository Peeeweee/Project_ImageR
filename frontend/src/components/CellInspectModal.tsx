import React, { useEffect, useRef, useState } from "react";
import { Check, ChevronLeft, ChevronRight, Eye, Trash2, X } from "lucide-react";
import { api } from "../api";
import type { CategoryMeta, CellItem } from "../types";

interface Props {
  cell: CellItem;
  fieldId: number;
  categories: CategoryMeta[];
  colors: Record<string, string>;
  pxPerUm: number;
  onClose: () => void;
  onSave: (cellId: number, labels: string[]) => void;
  onDelete: (cellId: number) => void;
  onNavigate?: (dir: -1 | 1) => void;
  hasPrev?: boolean;
  hasNext?: boolean;
}

const SIZE_IDS = ["smaller_than_normal", "size_normal", "larger_than_normal"];

export const CellInspectModal: React.FC<Props> = ({
  cell,
  fieldId,
  categories,
  colors,
  pxPerUm,
  onClose,
  onSave,
  onDelete,
  onNavigate,
  hasPrev = false,
  hasNext = false,
}) => {
  const [selected, setSelected] = useState<string[]>(cell.labels);
  const [showContour, setShowContour] = useState(true);
  const cropCanvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    setSelected(cell.labels);
  }, [cell.id, cell.labels]);

  // Keyboard shortcuts: Left/Right arrows to step through cells, Enter to Save, Esc to Close
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      } else if (e.key === "ArrowLeft" && hasPrev && onNavigate) {
        e.preventDefault();
        onNavigate(-1);
      } else if (e.key === "ArrowRight" && hasNext && onNavigate) {
        e.preventDefault();
        onNavigate(1);
      } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        onSave(cell.id, selected);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [cell.id, selected, hasPrev, hasNext, onNavigate, onClose, onSave]);

  // Render live zoomed 144x144 cell crop preview directly from the field image
  useEffect(() => {
    const canvas = cropCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const size = 144;
      canvas.width = size;
      canvas.height = size;
      const [x1, y1, x2, y2] = cell.bbox;
      const bw = Math.max(12, x2 - x1);
      const bh = Math.max(12, y2 - y1);
      const half = Math.max(bw, bh) * 0.95;
      const sx = Math.max(0, cell.cx - half);
      const sy = Math.max(0, cell.cy - half);
      const sw = Math.min(img.naturalWidth - sx, half * 2);
      const sh = Math.min(img.naturalHeight - sy, half * 2);

      ctx.fillStyle = "#09090d";
      ctx.fillRect(0, 0, size, size);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(img, sx, sy, sw, sh, 0, 0, size, size);

      if (showContour && cell.polygon.length >= 3) {
        const scaleX = size / Math.max(1, sw);
        const scaleY = size / Math.max(1, sh);
        ctx.beginPath();
        ctx.moveTo((cell.polygon[0][0] - sx) * scaleX, (cell.polygon[0][1] - sy) * scaleY);
        for (let i = 1; i < cell.polygon.length; i++) {
          ctx.lineTo((cell.polygon[i][0] - sx) * scaleX, (cell.polygon[i][1] - sy) * scaleY);
        }
        ctx.closePath();
        ctx.strokeStyle = "#f472b6";
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      // Subtle crosshair at center
      const cxP = ((cell.cx - sx) / Math.max(1, sw)) * size;
      const cyP = ((cell.cy - sy) / Math.max(1, sh)) * size;
      ctx.strokeStyle = "rgba(255,255,255,0.65)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cxP - 6, cyP);
      ctx.lineTo(cxP + 6, cyP);
      ctx.moveTo(cxP, cyP - 6);
      ctx.lineTo(cxP, cyP + 6);
      ctx.stroke();
    };
    img.src = api.fieldImageUrl(fieldId);
  }, [cell, fieldId, showContour]);

  // Filter out virtual "abnormal_cells" summary category from manual toggles
  const editableCategories = categories.filter((c) => c.id !== "abnormal_cells");

  const toggle = (id: string) => {
    setSelected((prev) => {
      if (id === "normal") {
        return ["normal", "size_normal"];
      }
      // Make Size Variation mutually exclusive
      if (SIZE_IDS.includes(id)) {
        const withoutSizes = prev.filter((x) => !SIZE_IDS.includes(x) && x !== "normal");
        const next = [...withoutSizes, id];
        const hasAbnormal = next.some((l) => l !== "size_normal");
        if (!hasAbnormal) return ["normal", "size_normal"];
        return next;
      }
      if (prev.includes(id)) {
        const remaining = prev.filter((x) => x !== id);
        const hasAbnormal = remaining.some((l) => l !== "normal" && l !== "size_normal");
        if (!hasAbnormal) return ["normal", "size_normal"];
        return remaining;
      }
      // Adding any abnormal trait removes "normal"
      return [...prev.filter((x) => x !== "normal"), id];
    });
  };

  const isAbnormal = selected.some((l) => l !== "normal" && l !== "size_normal");

  return (
    <div
      className="fixed inset-0 z-50 bg-black/60 backdrop-blur-md flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        className="hero-surface hero-modal rounded-3xl w-full max-w-lg overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-5 py-3.5 border-b pi-border flex items-center justify-between gap-2">
          <div className="min-w-0">
            <h3 className="text-sm font-bold pi-text flex items-center gap-2">
              RBC Marker #{cell.cell_index}
              {cell.is_verified && (
                <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-500">
                  Verified
                </span>
              )}
              <span
                className={`text-[10px] font-semibold px-2 py-0.5 rounded-full ${
                  isAbnormal ? "pi-pill-soft" : "bg-emerald-500/15 text-emerald-500"
                }`}
              >
                {isAbnormal ? "Abnormal" : "Normal"}
              </span>
            </h3>
            <p className="text-[11px] pi-text-muted mt-0.5 font-mono">
              Ø <strong className="pi-accent-text">{(cell.equiv_diameter_px / pxPerUm).toFixed(1)} µm</strong> (
              {cell.equiv_diameter_px.toFixed(1)} px) • Area {(cell.area_px / (pxPerUm * pxPerUm)).toFixed(1)} µm²
            </p>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            {onNavigate && (
              <>
                <button
                  disabled={!hasPrev}
                  onClick={() => onNavigate(-1)}
                  className="p-1.5 rounded-full pi-elevated disabled:opacity-30 pi-text-sub hover:pi-text transition"
                  title="Previous cell (←)"
                >
                  <ChevronLeft className="w-3.5 h-3.5" />
                </button>
                <button
                  disabled={!hasNext}
                  onClick={() => onNavigate(1)}
                  className="p-1.5 rounded-full pi-elevated disabled:opacity-30 pi-text-sub hover:pi-text transition"
                  title="Next cell (→)"
                >
                  <ChevronRight className="w-3.5 h-3.5" />
                </button>
              </>
            )}
            <button onClick={onClose} className="p-1.5 rounded-full pi-text-muted hover:pi-text hover:bg-[var(--surface-hover)] transition">
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="p-5 space-y-4 max-h-[72vh] overflow-y-auto">
          {/* Zoomed Cell Crop Preview + Key Metrics */}
          <div className="flex items-center gap-4 p-3 rounded-2xl pi-elevated">
            <div className="relative shrink-0">
              <canvas
                ref={cropCanvasRef}
                width={144}
                height={144}
                className="w-28 h-28 rounded-xl border pi-border bg-black object-cover"
              />
              <button
                onClick={() => setShowContour((v) => !v)}
                className="absolute bottom-1.5 right-1.5 px-1.5 py-0.5 rounded-md bg-black/70 text-[9px] text-white flex items-center gap-1 hover:bg-black/90 transition"
                title="Toggle contour outline"
              >
                <Eye className="w-2.5 h-2.5" />
                {showContour ? "Contour" : "Raw"}
              </button>
            </div>
            <div className="flex-1 min-w-0 space-y-2">
              <div className="text-[11px] pi-text-muted">
                Assign <strong className="pi-text">multiple traits</strong> (Size Variation is mutually exclusive; counted once in Total RBCs):
              </div>
              {Object.keys(cell.metrics).length > 0 && (
                <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px]">
                  {Object.entries(cell.metrics).map(([k, v]) => (
                    <div key={k} className="truncate">
                      <span className="pi-text-muted">{k.replace("_", " ")}:</span>{" "}
                      <span className="pi-text font-mono font-medium">{String(v)}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            {editableCategories.map((cat) => {
              const active = selected.includes(cat.id);
              const score = cell.scores[cat.id];
              return (
                <button
                  key={cat.id}
                  onClick={() => toggle(cat.id)}
                  className={`flex items-center justify-between px-3 py-2 rounded-xl text-xs transition-all ${
                    active
                      ? "pi-pill-soft font-semibold"
                      : "pi-elevated pi-text-sub hover:bg-[var(--surface-hover)]"
                  }`}
                >
                  <span className="flex items-center gap-2 truncate">
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0 ring-1 ring-black/25"
                      style={{ backgroundColor: colors[cat.id] || cat.default_color }}
                    />
                    <span className="truncate">{cat.id === "normal" ? "Normal RBC" : cat.label}</span>
                  </span>
                  {score !== undefined && (
                    <span className="text-[10px] font-mono pi-text-muted">{Math.round(score * 100)}%</span>
                  )}
                </button>
              );
            })}
          </div>
        </div>

        <div className="px-5 py-3.5 border-t pi-border flex items-center justify-between gap-2" style={{ backgroundColor: "var(--surface-elevated)" }}>
          <button
            onClick={() => onDelete(cell.id)}
            className="px-3 py-1.5 rounded-full bg-red-500/15 hover:bg-red-500/25 text-xs font-medium text-red-400 flex items-center gap-1.5 transition"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Remove
          </button>
          <div className="flex items-center gap-2">
            {onNavigate && (
              <span className="hidden sm:inline-flex items-center gap-1 text-[10px] pi-text-muted mr-1">
                <kbd className="pi-kbd">←</kbd>
                <kbd className="pi-kbd">→</kbd>
              </span>
            )}
            <button onClick={onClose} className="px-3.5 py-1.5 rounded-full pi-elevated hover:bg-[var(--surface-hover)] text-xs font-medium pi-text-sub transition">
              Cancel
            </button>
            <button
              onClick={() => onSave(cell.id, selected)}
              className="px-4 py-1.5 rounded-full pi-accent-grad text-xs font-semibold flex items-center gap-1.5 transition-all active:scale-95"
            >
              <Check className="w-3.5 h-3.5" />
              Save & Verify
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
