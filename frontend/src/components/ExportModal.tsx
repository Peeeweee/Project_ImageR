import React, { useEffect, useState } from "react";
import { Download, Loader2, X } from "lucide-react";
import type { CategoryMeta, CropMode, CropRect, FilterMode, OverlayStyle } from "../types";

interface Props {
  replicateId: number;
  replicateName: string;
  activeFieldId: number | null;
  activeFieldName: string | null;
  totalFields: number;
  totalReplicates: number;
  categories: CategoryMeta[];
  colors: Record<string, string>;
  activeFilters: string[];
  filterMode: FilterMode;
  overlayStyle: OverlayStyle;
  showLabels: boolean;
  showGrid: boolean;
  cropMode: CropMode;
  cropRect: CropRect;
  onClose: () => void;
  onExport: (opts: {
    format: "xlsx" | "docx" | "csv" | "json" | "png_zip" | "full_bundle";
    mode: "whole" | "selective";
    selected_categories: string[];
    include_total: boolean;
    show_grid: boolean;
    crop_mode: CropMode;
    crop_rect?: CropRect;
    all_replicates: boolean;
    field_ids?: number[];
  }) => Promise<void>;
}

export const ExportModal: React.FC<Props> = ({
  replicateName,
  activeFieldId,
  activeFieldName,
  totalFields,
  totalReplicates,
  categories,
  colors,
  activeFilters,
  showGrid,
  cropMode,
  cropRect,
  onClose,
  onExport,
}) => {
  const [format, setFormat] = useState<"xlsx" | "docx" | "csv" | "json" | "png_zip" | "full_bundle">("full_bundle");
  const [targetScope, setTargetScope] = useState<"this_field" | "all_fields" | "all_replicates">("all_fields");
  const isPartialFilter = activeFilters.length > 0 && activeFilters.length < categories.length;
  const [mode, setMode] = useState<"whole" | "selective">(isPartialFilter ? "selective" : "whole");
  const [selected, setSelected] = useState<string[]>(
    isPartialFilter ? activeFilters : categories.map((c) => c.id)
  );
  const [includeTotal, setIncludeTotal] = useState(true);
  const [includeGrid, setIncludeGrid] = useState(showGrid);
  const [applyCrop, setApplyCrop] = useState(cropMode !== "none");
  const [busy, setBusy] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [exportErr, setExportErr] = useState<string | null>(null);

  useEffect(() => {
    if (!busy) {
      setElapsedSec(0);
      return;
    }
    const started = Date.now();
    const id = window.setInterval(() => {
      setElapsedSec(Math.floor((Date.now() - started) / 1000));
    }, 1000);
    return () => window.clearInterval(id);
  }, [busy]);

  const toggle = (id: string) =>
    setSelected((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));

  const run = async () => {
    setBusy(true);
    setExportErr(null);
    try {
      const effectiveCropMode: CropMode = applyCrop
        ? cropMode === "none"
          ? "grid_fit"
          : cropMode
        : "none";
      await onExport({
        format,
        mode,
        selected_categories: mode === "whole" ? categories.map((c) => c.id) : selected,
        include_total: includeTotal,
        show_grid: includeGrid,
        crop_mode: effectiveCropMode,
        crop_rect: effectiveCropMode === "custom" ? cropRect : undefined,
        all_replicates: targetScope === "all_replicates",
        field_ids: targetScope === "this_field" && activeFieldId ? [activeFieldId] : undefined,
      });
      onClose();
    } catch (e) {
      setExportErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  const titleLabel =
    targetScope === "this_field" && activeFieldName
      ? `${replicateName} • ${activeFieldName}`
      : targetScope === "all_replicates"
      ? `All Replicates (${totalReplicates})`
      : `${replicateName} • All Fields (${totalFields})`;

  return (
    <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-md flex items-center justify-center p-4" onClick={onClose}>
      <div
        className="hero-surface hero-modal rounded-3xl w-full max-w-lg overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-5 py-4 border-b border-white/[0.06] flex items-center justify-between">
          <h3 className="text-sm font-bold text-white truncate pr-2">Export — {titleLabel}</h3>
          <button onClick={onClose} className="p-1.5 rounded-full text-zinc-400 hover:text-white hover:bg-white/[0.08] transition">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4">
          {/* Fields / Replicate Scope */}
          <div>
            <label className="text-[11px] font-semibold uppercase tracking-wider pi-text-muted block mb-2">Fields to Export</label>
            <div className="grid grid-cols-3 gap-1.5 p-1 rounded-2xl pi-elevated">
              <button
                disabled={!activeFieldId}
                onClick={() => setTargetScope("this_field")}
                className={`py-2 px-2 rounded-xl text-xs font-medium truncate disabled:opacity-40 transition-all ${
                  targetScope === "this_field"
                    ? "pi-pill-soft font-semibold shadow-sm"
                    : "pi-text-muted hover:pi-text hover:bg-[var(--surface-hover)]"
                }`}
                title={activeFieldName ? `Export only ${activeFieldName}` : "Select a field first"}
              >
                This Field{activeFieldName ? ` (${activeFieldName})` : ""}
              </button>
              <button
                disabled={totalFields === 0}
                onClick={() => setTargetScope("all_fields")}
                className={`py-2 px-2 rounded-xl text-xs font-medium truncate disabled:opacity-40 transition-all ${
                  targetScope === "all_fields"
                    ? "bg-emerald-500/20 text-emerald-500 ring-1 ring-emerald-400/40 font-semibold shadow-sm"
                    : "pi-text-muted hover:pi-text hover:bg-[var(--surface-hover)]"
                }`}
                title={`Export all ${totalFields} fields in ${replicateName}`}
              >
                All Fields ({totalFields})
              </button>
              <button
                onClick={() => setTargetScope("all_replicates")}
                className={`py-2 px-2 rounded-xl text-xs font-medium truncate transition-all ${
                  targetScope === "all_replicates"
                    ? "pi-pill-soft font-semibold shadow-sm"
                    : "pi-text-muted hover:pi-text hover:bg-[var(--surface-hover)]"
                }`}
                title="Export all fields across all replicates"
              >
                All Replicates ({totalReplicates})
              </button>
            </div>
          </div>

          {/* Format */}
          <div>
            <label className="text-[11px] font-semibold uppercase tracking-wider pi-text-muted block mb-2">Export Format</label>
            <button
              onClick={() => setFormat("full_bundle")}
              className={`w-full mb-2 py-2.5 px-4 rounded-2xl text-xs font-semibold text-left flex items-center justify-between transition-all ${
                format === "full_bundle"
                  ? "pi-accent-grad"
                  : "pi-elevated pi-accent-text hover:bg-[var(--surface-hover)]"
              }`}
            >
              <span>Complete Bundle (.zip) — All Data + Images</span>
              <span className="text-[10px] opacity-85 font-normal">Excel • Word • CSV • JSON • PNGs</span>
            </button>
            <div className="grid grid-cols-5 gap-1.5">
              {(
                [
                  ["xlsx", "Excel"],
                  ["docx", "Word"],
                  ["csv", "CSV"],
                  ["json", "JSON"],
                  ["png_zip", "Images"],
                ] as const
              ).map(([id, lbl]) => (
                <button
                  key={id}
                  onClick={() => setFormat(id)}
                  className={`py-2 px-1 rounded-full text-[11px] font-medium transition-all ${
                    format === id
                      ? "pi-pill-active font-semibold"
                      : "pi-elevated pi-text-sub hover:bg-[var(--surface-hover)]"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          {/* Whole vs Selective */}
          <div>
            <label className="text-[11px] font-semibold uppercase tracking-wider pi-text-muted block mb-2">Columns</label>
            <div className="grid grid-cols-2 gap-1.5 p-1 rounded-2xl pi-elevated">
              <button
                onClick={() => setMode("whole")}
                className={`py-2 px-3 rounded-xl text-xs font-medium transition-all ${
                  mode === "whole"
                    ? "bg-emerald-500/20 text-emerald-500 ring-1 ring-emerald-400/40 font-semibold"
                    : "pi-text-muted hover:pi-text"
                }`}
              >
                Whole Report (All Columns)
              </button>
              <button
                onClick={() => setMode("selective")}
                className={`py-2 px-3 rounded-xl text-xs font-medium transition-all ${
                  mode === "selective"
                    ? "bg-amber-500/20 text-amber-500 ring-1 ring-amber-400/40 font-semibold"
                    : "pi-text-muted hover:pi-text"
                }`}
              >
                Selective (Choose Categories)
              </button>
            </div>
          </div>

          {mode === "selective" && (
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="pi-text-muted">Select categories to include:</span>
                <div className="space-x-2">
                  <button
                    onClick={() => setSelected(categories.map((c) => c.id))}
                    className="pi-accent-text hover:underline"
                  >
                    All
                  </button>
                  <button onClick={() => setSelected([])} className="pi-text-muted hover:underline">
                    None
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {categories.map((c) => (
                  <label
                    key={c.id}
                    className="flex items-center gap-2 px-3 py-1.5 rounded-xl pi-elevated text-xs pi-text-sub cursor-pointer hover:bg-[var(--surface-hover)] transition"
                  >
                    <input
                      type="checkbox"
                      checked={selected.includes(c.id)}
                      onChange={() => toggle(c.id)}
                      style={{ accentColor: colors[c.id] || c.default_color }}
                      className="rounded"
                    />
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0 ring-1 ring-white/25"
                      style={{ backgroundColor: colors[c.id] || c.default_color }}
                    />
                    <span className="truncate">{c.label}</span>
                  </label>
                ))}
              </div>
            </div>
          )}

          <div className="space-y-1.5">
            <label className="flex items-center gap-2 text-xs pi-text-sub cursor-pointer">
              <input
                type="checkbox"
                checked={includeTotal}
                onChange={(e) => setIncludeTotal(e.target.checked)}
                className="accent-emerald-500"
              />
              Include <strong>Total RBCs in Field</strong> column
            </label>
            <label className="flex items-center gap-2 text-xs pi-text-sub cursor-pointer">
              <input
                type="checkbox"
                checked={includeGrid}
                onChange={(e) => setIncludeGrid(e.target.checked)}
                className="accent-pink-500"
              />
              Include <strong>Counting Grid Overlay</strong> in exported images
              {!includeGrid && <span className="text-[10px] text-amber-400">(Grid hidden)</span>}
            </label>
            <label className="flex items-center gap-2 text-xs pi-text-sub cursor-pointer">
              <input
                type="checkbox"
                checked={applyCrop}
                onChange={(e) => setApplyCrop(e.target.checked)}
                className="accent-cyan-500"
              />
              Apply <strong>Image Crop</strong> in exported images
              <span className="text-[10px] text-cyan-300">
                ({applyCrop ? (cropMode === "custom" ? `Custom ${Math.round(cropRect.width * 100)}%×${Math.round(cropRect.height * 100)}%` : "Fit to Grid") : "Full Image"})
              </span>
            </label>
          </div>
          {busy && (
            <div className="p-3 rounded-2xl pi-elevated border border-pink-400/30 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="flex items-center gap-2 text-pink-200 font-medium">
                  <Loader2 className="w-3.5 h-3.5 animate-spin text-pink-400" />
                  {format === "png_zip" || format === "full_bundle"
                    ? "Rendering annotated PNGs & packaging .zip..."
                    : "Generating report file..."}
                </span>
                <span className="font-mono text-[11px] text-pink-300">
                  {elapsedSec > 0 ? `${elapsedSec}s` : "Starting..."}
                </span>
              </div>
              <div className="w-full h-2 rounded-full bg-white/10 overflow-hidden">
                <div className="h-full w-1/3 rounded-full bg-gradient-to-r from-pink-500 via-fuchsia-400 to-cyan-400 pi-progress-indeterminate" />
              </div>
              <div className="text-[10px] pi-text-muted">
                Please keep this window open — download will start automatically as soon as packaging finishes.
              </div>
            </div>
          )}

          {exportErr && (
            <div className="p-2.5 rounded-xl bg-rose-500/15 border border-rose-400/35 text-xs text-rose-200">
              Export failed: {exportErr}
            </div>
          )}
        </div>

        <div className="px-5 py-3.5 border-t pi-border flex justify-end gap-2" style={{ backgroundColor: "var(--surface-elevated)" }}>
          <button
            disabled={busy}
            onClick={onClose}
            className="px-4 py-1.5 rounded-full pi-elevated hover:bg-[var(--surface-hover)] disabled:opacity-40 text-xs font-medium pi-text-sub transition"
          >
            Cancel
          </button>
          <button
            disabled={busy}
            onClick={run}
            className="px-5 py-1.5 rounded-full pi-accent-grad disabled:opacity-60 text-xs font-semibold flex items-center gap-1.5 transition-all active:scale-95"
          >
            {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
            {busy ? `Generating... (${elapsedSec}s)` : "Download Export"}
          </button>
        </div>
      </div>
    </div>
  );
};
