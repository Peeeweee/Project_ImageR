import React from "react";
import { Filter, Palette, RefreshCw, RotateCcw, SlidersHorizontal, Sparkles, Trash2, Undo2 } from "lucide-react";
import type {
  CanvasTool,
  CategoryMeta,
  CropMode,
  CropRect,
  FilterMode,
  MLTrainingStats,
  OverlayStyle,
  SensitivityMode,
  VerifiedFilter,
} from "../types";

interface Props {
  categories: CategoryMeta[];
  colors: Record<string, string>;
  activeFilters: string[];
  filterMode: FilterMode;
  verifiedFilter: VerifiedFilter;
  overlayStyle: OverlayStyle;
  markerScale: number;
  showLabels: boolean;
  showScaleBar: boolean;
  scaleBarUm: number;
  scaleBarColor: string;
  pxPerUm: number;
  cropMode: CropMode;
  cropRect: CropRect;
  tool: CanvasTool;
  addMarkerLabels: string[];
  counts: Record<string, number>;
  visibleCount: number;
  totalCount: number;
  colorMode: "individual" | "group";
  finetuning: boolean;
  reclassifying: boolean;
  sensitivity: SensitivityMode;
  sizeTolerance: number;
  mlStats: MLTrainingStats | null;
  hasActiveFieldCells: boolean;
  onColorModeChange: (m: "individual" | "group") => void;
  onGroupColorChange: (group: string, hex: string) => void;
  onColorChange: (id: string, hex: string) => void;
  onResetColors: () => void;
  onToggleFilter: (id: string) => void;
  onOnlyFilter: (id: string) => void;
  onHideAll: () => void;
  onAbnormalOnly: () => void;
  onClearFilters: () => void;
  onFilterModeChange: (m: FilterMode) => void;
  onVerifiedFilterChange: (v: VerifiedFilter) => void;
  onOverlayStyleChange: (s: OverlayStyle) => void;
  onMarkerScaleChange: (s: number) => void;
  onShowLabelsChange: (v: boolean) => void;
  onShowScaleBarChange: (v: boolean) => void;
  onScaleBarUmChange: (um: number) => void;
  onScaleBarColorChange: (hex: string) => void;
  onCropModeChange: (m: CropMode) => void;
  onResetCrop: () => void;
  onToggleAddMarkerLabel: (id: string) => void;
  onSensitivityChange: (s: SensitivityMode) => void;
  onSizeToleranceChange: (tol: number) => void;
  onReclassify: () => void;
  onFinetune: () => void;
  onResetModel: () => void;
  canUndo: boolean;
  onRequestDeleteFiltered: () => void;
  onUndoCells: () => void;
}

const GROUPS = [
  { id: "baseline", title: "Baseline", badge: "pi-elevated pi-text-sub" },
  { id: "cell_shape", title: "Cell Shape", badge: "bg-rose-500/15 text-rose-500 ring-1 ring-rose-400/30" },
  { id: "size_variation", title: "Size Variation", badge: "bg-amber-400/15 text-amber-500 ring-1 ring-amber-400/30" },
  { id: "membrane_condition", title: "Membrane Condition", badge: "bg-blue-500/15 text-blue-500 ring-1 ring-blue-400/30" },
] as const;

export const ColorFilterPanel: React.FC<Props> = ({
  categories,
  colors,
  activeFilters,
  filterMode,
  verifiedFilter,
  overlayStyle,
  markerScale,
  showLabels,
  showScaleBar,
  scaleBarUm,
  scaleBarColor,
  pxPerUm,
  cropMode,
  cropRect,
  tool,
  addMarkerLabels,
  counts,
  visibleCount,
  totalCount,
  colorMode,
  finetuning,
  reclassifying,
  sensitivity,
  sizeTolerance,
  mlStats,
  hasActiveFieldCells,
  onColorModeChange,
  onGroupColorChange,
  onColorChange,
  onResetColors,
  onToggleFilter,
  onOnlyFilter,
  onHideAll,
  onAbnormalOnly,
  onClearFilters,
  onFilterModeChange,
  onVerifiedFilterChange,
  onOverlayStyleChange,
  onMarkerScaleChange,
  onShowLabelsChange,
  onShowScaleBarChange,
  onScaleBarUmChange,
  onScaleBarColorChange,
  onCropModeChange,
  onResetCrop,
  onToggleAddMarkerLabel,
  onSensitivityChange,
  onSizeToleranceChange,
  onReclassify,
  onFinetune,
  onResetModel,
  canUndo,
  onRequestDeleteFiltered,
  onUndoCells,
}) => {
  const isAllVisible = activeFilters.length >= categories.length && verifiedFilter === "all";
  const isNoneVisible = activeFilters.length === 0;
  const isFiltering = !isAllVisible;

  return (
    <aside className="w-full hero-surface rounded-2xl flex flex-col h-full overflow-y-auto p-3.5 space-y-4">
      {/* ImageJ Add Tool Active Bar */}
      {tool === "add_marker" && (
        <div className="p-3 rounded-2xl bg-emerald-500/10 border border-emerald-400/30 space-y-2 pi-animate-in">
          <div className="text-[11px] font-bold text-emerald-500">Manual Stamp — Labels to Apply:</div>
          <div className="flex flex-wrap gap-1">
            {categories
              .filter((c) => c.id !== "abnormal_cells")
              .map((cat) => {
                const on = addMarkerLabels.includes(cat.id);
                return (
                  <button
                    key={cat.id}
                    onClick={() => onToggleAddMarkerLabel(cat.id)}
                    className={`px-2 py-0.5 rounded-full text-[10px] transition-all ${
                      on
                        ? "bg-emerald-500 text-white font-semibold shadow-sm"
                        : "pi-elevated pi-text-muted hover:pi-text"
                    }`}
                  >
                    {cat.id === "normal" ? "Normal RBC" : cat.label}
                  </button>
                );
              })}
          </div>
        </div>
      )}

      {/* Marker Style & Size */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wider pi-text-muted flex items-center gap-1.5">
            <Palette className="w-3.5 h-3.5 pi-accent-text" />
            Marker Style
          </span>
          <button
            onClick={onResetColors}
            className="text-[11px] pi-text-muted hover:pi-text px-2 py-0.5 rounded-full hover:bg-[var(--surface-hover)] flex items-center gap-1 transition"
            title="Reset default colors"
          >
            <RotateCcw className="w-3 h-3" /> Reset
          </button>
        </div>

        <div className="grid grid-cols-5 gap-0.5 p-1 rounded-full pi-elevated">
          {(
            [
              ["imagej_dot", "ImageJ"],
              ["imagej_crosshair", "Cross"],
              ["outline", "Ring"],
              ["mask", "Mask"],
              ["bbox", "Box"],
            ] as [OverlayStyle, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              onClick={() => onOverlayStyleChange(id)}
              className={`py-1 px-1 rounded-full text-[10px] transition-all ${
                overlayStyle === id
                  ? "pi-pill-active font-semibold"
                  : "pi-text-muted hover:pi-text"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="flex items-center justify-between text-[11px] pi-text-sub">
          <span>Marker Size</span>
          <div className="flex gap-0.5 p-0.5 rounded-full pi-elevated">
            {[
              [0.75, "Tiny"],
              [1.0, "Normal"],
              [1.35, "Large"],
            ].map(([val, lbl]) => (
              <button
                key={String(lbl)}
                onClick={() => onMarkerScaleChange(Number(val))}
                className={`px-2.5 py-0.5 rounded-full text-[10px] transition-all ${
                  markerScale === val
                    ? "pi-pill-soft font-semibold"
                    : "pi-text-muted hover:pi-text"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <label className="flex items-center justify-between text-xs pi-text-sub cursor-pointer">
          <span>Show Numbers</span>
          <input
            type="checkbox"
            checked={showLabels}
            onChange={(e) => onShowLabelsChange(e.target.checked)}
            style={{ accentColor: "var(--accent)" }}
          />
        </label>

        {/* Auto-Calibrated Neubauer µm Scale Bar */}
        <div className="pt-2 border-t pi-border space-y-2">
          <div className="flex items-center justify-between text-xs pi-text-sub">
            <label
              className="flex items-center gap-2 cursor-pointer"
              title="Auto-calibrated from your Neubauer hemocytometer grid (50 µm per sub-square). Also burned permanently into exported PNG images!"
            >
              <span>Scale Bar (µm)</span>
            </label>
            <div className="flex items-center gap-2">
              {showScaleBar && (
                <input
                  type="color"
                  value={scaleBarColor}
                  onChange={(e) => onScaleBarColorChange(e.target.value)}
                  className="color-orb w-4 h-4"
                  title="Pick scale bar & text color"
                />
              )}
              <input
                type="checkbox"
                checked={showScaleBar}
                onChange={(e) => onShowScaleBarChange(e.target.checked)}
                style={{ accentColor: "var(--accent)" }}
                className="cursor-pointer"
              />
            </div>
          </div>
          {showScaleBar && (
            <>
              <div className="grid grid-cols-4 gap-0.5 p-0.5 rounded-full pi-elevated">
                {[10, 20, 50, 100].map((um) => (
                  <button
                    key={um}
                    onClick={() => onScaleBarUmChange(um)}
                    className={`py-0.5 rounded-full text-[10px] font-mono transition-all ${
                      scaleBarUm === um
                        ? "pi-pill-soft font-semibold"
                        : "pi-text-muted hover:pi-text"
                    }`}
                  >
                    {um} µm
                  </button>
                ))}
              </div>
              <div className="text-[10px] font-mono pi-text-muted flex items-center justify-between px-0.5">
                <span>Neubauer 50 µm/sq</span>
                <span className="pi-text-sub">{pxPerUm.toFixed(2)} px/µm</span>
              </div>
            </>
          )}
        </div>

        {/* Non-Destructive Image Crop (Preview + Export with Adaptive Scale Bar) */}
        <div className="pt-2 border-t pi-border space-y-2">
          <div className="flex items-center justify-between text-xs pi-text-sub">
            <span title="Crop out unnecessary microscope borders. Scale bar automatically adapts & stays calibrated in preview and exported PNGs!">
              Crop Image
            </span>
            {cropMode !== "none" && (
              <button
                onClick={onResetCrop}
                className="text-[10px] text-cyan-300 hover:underline font-medium"
                title="Reset crop back to Full Image"
              >
                Reset
              </button>
            )}
          </div>
          <div className="grid grid-cols-3 gap-0.5 p-0.5 rounded-full pi-elevated">
            {(
              [
                ["none", "Full"],
                ["grid_fit", "Fit Grid"],
                ["custom", "Custom"],
              ] as const
            ).map(([m, lbl]) => (
              <button
                key={m}
                onClick={() => onCropModeChange(m)}
                className={`py-0.5 rounded-full text-[10px] font-medium transition-all ${
                  cropMode === m
                    ? m === "none"
                      ? "pi-pill-soft font-semibold"
                      : "bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-400/50 font-semibold"
                    : "pi-text-muted hover:pi-text"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
          {cropMode !== "none" && (
            <div className="text-[10px] font-mono pi-text-muted flex items-center justify-between px-0.5">
              <span>{cropMode === "grid_fit" ? "Auto-fits 4×4 grid (+12%)" : "Drag cyan corners on canvas"}</span>
              {cropMode === "custom" && (
                <span className="text-cyan-300">
                  {Math.round(cropRect.width * 100)}%×{Math.round(cropRect.height * 100)}%
                </span>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Filter & Custom Colors Section */}
      <div className="space-y-2.5 border-t pi-border pt-3.5">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wider pi-text-muted flex items-center gap-1.5">
            <Filter className="w-3.5 h-3.5 text-amber-500" />
            Filter & Colors
          </span>
          <span className="text-[10px] font-mono px-2.5 py-0.5 rounded-full pi-pill-soft font-semibold">
            {visibleCount}/{totalCount}
          </span>
        </div>

        {/* Quick Layer Visibility Presets */}
        <div className="grid grid-cols-4 gap-1 text-[10px]">
          <button
            onClick={onClearFilters}
            className={`py-1.5 rounded-full font-medium transition-all ${
              isAllVisible ? "pi-pill-active" : "pi-elevated pi-text-sub hover:bg-[var(--surface-hover)]"
            }`}
            title="Show all categories on canvas"
          >
            Show All
          </button>
          <button
            onClick={onHideAll}
            className={`py-1.5 rounded-full font-medium transition-all ${
              isNoneVisible
                ? "pi-pill-active"
                : "pi-elevated pi-text-sub hover:bg-[var(--surface-hover)]"
            }`}
            title="Uncheck and hide all markers on canvas"
          >
            Hide All
          </button>
          <button
            onClick={onAbnormalOnly}
            className="py-1.5 rounded-full pi-elevated text-amber-500 hover:bg-amber-500/15 font-medium transition"
            title="Hide Total Red Blood Cells and show only Abnormal categories"
          >
            Abnormal
          </button>
          <button
            onClick={() => onFilterModeChange(filterMode === "any" ? "all" : "any")}
            className="py-1.5 rounded-full pi-elevated pi-text-sub hover:bg-[var(--surface-hover)] font-mono font-semibold transition"
            title="Switch between Match ANY (OR) and Match ALL (AND) for abnormal traits"
          >
            {filterMode.toUpperCase()}
          </button>
        </div>

        {/* Verification Audit Filter */}
        <div className="grid grid-cols-3 gap-0.5 p-0.5 rounded-full pi-elevated text-[10px]">
          {(
            [
              ["all", "All Cells"],
              ["verified", "Verified"],
              ["unverified", "Unverified"],
            ] as [VerifiedFilter, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              onClick={() => onVerifiedFilterChange(id)}
              className={`py-1 rounded-full font-medium transition-all ${
                verifiedFilter === id ? "pi-pill-soft font-semibold" : "pi-text-muted hover:pi-text"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {/* Delete Filtered Cells (this field only) + Undo */}
        <div className="grid grid-cols-2 gap-1.5 text-[11px]">
          <button
            disabled={visibleCount === 0}
            onClick={onRequestDeleteFiltered}
            className="flex items-center justify-center gap-1 py-1.5 px-2 rounded-full bg-red-500/15 hover:bg-red-500/25 disabled:opacity-35 text-red-400 border border-red-400/30 font-medium transition"
            title={
              isFiltering
                ? `Delete the ${visibleCount} filtered cell(s) in THIS field only (asks for confirmation first)`
                : `Delete all ${visibleCount} cell(s) in THIS field only (asks for confirmation first)`
            }
          >
            <Trash2 className="w-3 h-3" />
            {isFiltering ? `Delete (${visibleCount})` : `Clear All (${visibleCount})`}
          </button>
          <button
            disabled={!canUndo}
            onClick={onUndoCells}
            className="flex items-center justify-center gap-1 py-1.5 px-2 rounded-full pi-elevated hover:bg-[var(--surface-hover)] disabled:opacity-35 pi-accent-text font-medium transition"
            title="Undo last cell deletion or edit in this field (Ctrl+Z)"
          >
            <Undo2 className="w-3 h-3" />
            Undo
          </button>
        </div>

        {/* Color Mode Toggle: Group vs Individual */}
        <div className="flex items-center justify-between gap-1 text-[11px] pi-elevated p-1 rounded-full">
          <span className="pi-text-muted pl-2">Color Mode</span>
          <div className="flex gap-0.5">
            <button
              onClick={() => onColorModeChange("group")}
              className={`px-2.5 py-0.5 rounded-full font-medium transition-all ${
                colorMode === "group" ? "pi-pill-active" : "pi-text-muted hover:pi-text"
              }`}
              title="Color each morphology group together"
            >
              Group
            </button>
            <button
              onClick={() => onColorModeChange("individual")}
              className={`px-2.5 py-0.5 rounded-full font-medium transition-all ${
                colorMode === "individual" ? "pi-pill-active" : "pi-text-muted hover:pi-text"
              }`}
              title="Pick distinct individual colors per category"
            >
              Individual
            </button>
          </div>
        </div>

        {/* Category Groups with Circular Color Orbs & Pill Badges */}
        <div className="space-y-3">
          {GROUPS.map((g) => {
            const items = categories.filter((c) => c.group === g.id);
            if (!items.length) return null;
            const groupHex = colors[items[0].id] || items[0].default_color;
            return (
              <div key={g.id} className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <div className={`inline-block px-2.5 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wide ${g.badge}`}>
                    {g.title}
                  </div>
                  {colorMode === "group" && g.id !== "baseline" && (
                    <label className="flex items-center gap-1.5 text-[10px] pi-text-muted cursor-pointer">
                      <span>Group</span>
                      <input
                        type="color"
                        value={groupHex}
                        onChange={(e) => onGroupColorChange(g.id, e.target.value)}
                        className="color-orb w-4 h-4"
                        title={`Change color for all ${g.title} sub-categories`}
                      />
                    </label>
                  )}
                </div>
                {items.map((cat) => {
                  const isChecked = activeFilters.includes(cat.id);
                  const hex = colors[cat.id] || cat.default_color;
                  return (
                    <div
                      key={cat.id}
                      className={`group flex items-center justify-between gap-1.5 px-2.5 py-1.5 rounded-xl text-xs transition-all ${
                        isChecked
                          ? "pi-pill-soft font-medium"
                          : "pi-elevated pi-text-sub hover:bg-[var(--surface-hover)]"
                      }`}
                    >
                      <div className="flex items-center gap-2 min-w-0 flex-1">
                        <input
                          type="checkbox"
                          checked={isChecked}
                          onChange={() => onToggleFilter(cat.id)}
                          style={{ accentColor: "var(--accent)" }}
                          className="w-3.5 h-3.5 cursor-pointer shrink-0"
                          title={`Filter by ${cat.label}`}
                        />
                        <input
                          type="color"
                          value={hex}
                          onChange={(e) => onColorChange(cat.id, e.target.value)}
                          className="color-orb w-4 h-4 shrink-0"
                          title={`Pick custom color for ${cat.label}`}
                        />
                        <span
                          onClick={() => onToggleFilter(cat.id)}
                          className="truncate cursor-pointer select-none hover:pi-accent-text"
                          title={
                            cat.id === "normal"
                              ? "Uncheck to hide baseline Total RBC dots while labeling Abnormal & traits"
                              : `Toggle visibility of ${cat.label}`
                          }
                        >
                          {cat.id === "normal" ? "Total Red Blood Cells" : cat.label}
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <button
                          onClick={() => onOnlyFilter(cat.id)}
                          className="opacity-55 group-hover:opacity-100 px-2 py-0.5 rounded-full pi-elevated hover:bg-[var(--accent)] hover:text-white text-[10px] pi-text-sub transition"
                          title={`Show ONLY ${cat.id === "normal" ? "Total Red Blood Cells" : cat.label}`}
                        >
                          Only
                        </button>
                        <span className="font-mono text-[11px] font-semibold pi-text min-w-[26px] text-right">
                          {cat.id === "normal" ? totalCount : counts[cat.id] ?? 0}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            );
          })}
        </div>
      </div>

      {/* Instant Morphometry Calibration (No Re-Segmentation!) */}
      <div className="border-t pi-border pt-3.5 space-y-2.5">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wider pi-text-muted flex items-center gap-1.5">
            <SlidersHorizontal className="w-3.5 h-3.5 pi-accent-text" />
            Morphometry Tuning
          </span>
          <span className="text-[10px] font-mono pi-text-muted">±{Math.round(sizeTolerance * 100)}% size</span>
        </div>

        <div className="grid grid-cols-3 gap-0.5 p-0.5 rounded-full pi-elevated text-[10px]">
          {(
            [
              ["strict", "Strict"],
              ["balanced", "Balanced"],
              ["sensitive", "Sensitive"],
            ] as [SensitivityMode, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              onClick={() => onSensitivityChange(id)}
              className={`py-1 rounded-full font-medium transition-all ${
                sensitivity === id ? "pi-pill-active font-semibold" : "pi-text-muted hover:pi-text"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="flex items-center justify-between text-[11px] pi-text-sub">
          <span>Normal Size Band</span>
          <div className="flex gap-0.5 p-0.5 rounded-full pi-elevated">
            {[
              [0.14, "±14%"],
              [0.18, "±18%"],
              [0.24, "±24%"],
            ].map(([val, lbl]) => (
              <button
                key={String(lbl)}
                onClick={() => onSizeToleranceChange(Number(val))}
                className={`px-2 py-0.5 rounded-full text-[10px] font-mono transition-all ${
                  Math.abs(sizeTolerance - Number(val)) < 0.005
                    ? "pi-pill-soft font-semibold"
                    : "pi-text-muted hover:pi-text"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <button
          disabled={!hasActiveFieldCells || reclassifying}
          onClick={onReclassify}
          className="w-full py-1.5 px-3 rounded-full pi-elevated hover:bg-[var(--surface-hover)] disabled:opacity-40 text-[11px] font-semibold pi-accent-text flex items-center justify-center gap-1.5 transition"
          title="Instantly re-classify existing RBCs with these thresholds (<100 ms, preserves your verified cells)"
        >
          <RefreshCw className={`w-3 h-3 ${reclassifying ? "animate-spin" : ""}`} />
          {reclassifying ? "Re-classifying..." : "Apply Tuning Instantly"}
        </button>
      </div>

      {/* Local RTX GPU Fine-Tuning + Reset */}
      <div className="border-t pi-border pt-3.5 space-y-2">
        {mlStats && (
          <div className="flex items-center justify-between text-[10px] px-2.5 py-1.5 rounded-xl pi-elevated">
            <span className="pi-text-muted">
              Verified crops: <strong className="pi-text font-mono">{mlStats.total_verified}</strong>
            </span>
            <span
              className={`px-2 py-0.5 rounded-full font-semibold ${
                mlStats.cnn_active ? "bg-emerald-500/15 text-emerald-500" : "pi-pill-soft"
              }`}
            >
              {mlStats.cnn_active ? "CNN Active" : "Physics Mode"}
            </span>
          </div>
        )}
        <div className="flex gap-1.5">
          <button
            disabled={finetuning}
            onClick={onFinetune}
            className="flex-1 py-2 px-3 rounded-full pi-accent-grad disabled:opacity-50 text-xs font-semibold flex items-center justify-center gap-1.5 transition-all active:scale-95"
          >
            <Sparkles className="w-3.5 h-3.5" />
            {finetuning ? "Training..." : "Fine-Tune AI"}
          </button>
          <button
            disabled={finetuning}
            onClick={onResetModel}
            className="py-2 px-3 rounded-full pi-elevated hover:bg-[var(--surface-hover)] text-xs pi-text-sub hover:pi-text flex items-center gap-1 transition"
            title="Reset local fine-tuned CNN back to clean brightfield physics"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset
          </button>
        </div>
        <p className="text-[10px] pi-text-muted leading-relaxed">
          Verify balanced examples across classes before clicking Fine-Tune AI, or Reset anytime to return to pure brightfield physics.
        </p>
      </div>
    </aside>
  );
};
