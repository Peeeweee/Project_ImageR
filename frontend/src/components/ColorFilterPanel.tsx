import React from "react";
import { Filter, Palette, RotateCcw, Sparkles, Trash2, Undo2 } from "lucide-react";
import type { CanvasTool, CategoryMeta, FilterMode, OverlayStyle } from "../types";

interface Props {
  categories: CategoryMeta[];
  colors: Record<string, string>;
  activeFilters: string[];
  filterMode: FilterMode;
  overlayStyle: OverlayStyle;
  markerScale: number;
  showLabels: boolean;
  showScaleBar: boolean;
  scaleBarUm: number;
  scaleBarColor: string;
  pxPerUm: number;
  tool: CanvasTool;
  addMarkerLabels: string[];
  counts: Record<string, number>;
  visibleCount: number;
  totalCount: number;
  colorMode: "individual" | "group";
  finetuning: boolean;
  onColorModeChange: (m: "individual" | "group") => void;
  onGroupColorChange: (group: string, hex: string) => void;
  onColorChange: (id: string, hex: string) => void;
  onResetColors: () => void;
  onToggleFilter: (id: string) => void;
  onOnlyFilter: (id: string) => void;
  onAbnormalOnly: () => void;
  onClearFilters: () => void;
  onFilterModeChange: (m: FilterMode) => void;
  onOverlayStyleChange: (s: OverlayStyle) => void;
  onMarkerScaleChange: (s: number) => void;
  onShowLabelsChange: (v: boolean) => void;
  onShowScaleBarChange: (v: boolean) => void;
  onScaleBarUmChange: (um: number) => void;
  onScaleBarColorChange: (hex: string) => void;
  onToggleAddMarkerLabel: (id: string) => void;
  onFinetune: () => void;
  onResetModel: () => void;
  canUndo: boolean;
  onRequestDeleteFiltered: () => void;
  onUndoCells: () => void;
}

const GROUPS = [
  { id: "baseline", title: "Baseline", badge: "bg-white/[0.08] text-zinc-200 ring-1 ring-white/10" },
  { id: "cell_shape", title: "Cell Shape", badge: "bg-red-500/20 text-red-300 ring-1 ring-red-400/30" },
  { id: "size_variation", title: "Size Variation", badge: "bg-yellow-400/20 text-yellow-200 ring-1 ring-yellow-400/30" },
  { id: "membrane_condition", title: "Membrane Condition", badge: "bg-blue-500/20 text-blue-300 ring-1 ring-blue-400/30" },
] as const;

export const ColorFilterPanel: React.FC<Props> = ({
  categories,
  colors,
  activeFilters,
  filterMode,
  overlayStyle,
  markerScale,
  showLabels,
  showScaleBar,
  scaleBarUm,
  scaleBarColor,
  pxPerUm,
  tool,
  addMarkerLabels,
  counts,
  visibleCount,
  totalCount,
  colorMode,
  finetuning,
  onColorModeChange,
  onGroupColorChange,
  onColorChange,
  onResetColors,
  onToggleFilter,
  onOnlyFilter,
  onAbnormalOnly,
  onClearFilters,
  onFilterModeChange,
  onOverlayStyleChange,
  onMarkerScaleChange,
  onShowLabelsChange,
  onShowScaleBarChange,
  onScaleBarUmChange,
  onScaleBarColorChange,
  onToggleAddMarkerLabel,
  onFinetune,
  onResetModel,
  canUndo,
  onRequestDeleteFiltered,
  onUndoCells,
}) => {
  const isFiltering = activeFilters.length > 0;

  return (
    <aside className="w-full hero-surface rounded-2xl flex flex-col h-full overflow-y-auto p-3.5 space-y-4">
      {/* ImageJ Add Tool Active Bar (only shown when ImageJ Add tool is active) */}
      {tool === "add_marker" && (
        <div className="p-3 rounded-2xl bg-emerald-500/10 border border-emerald-400/30 space-y-2">
          <div className="text-[11px] font-bold text-emerald-300">Manual Stamp — Labels to Apply:</div>
          <div className="flex flex-wrap gap-1">
            {categories.map((cat) => {
              const on = addMarkerLabels.includes(cat.id);
              return (
                <button
                  key={cat.id}
                  onClick={() => onToggleAddMarkerLabel(cat.id)}
                  className={`px-2 py-0.5 rounded-full text-[10px] transition-all ${
                    on
                      ? "bg-emerald-500 text-white font-semibold shadow-sm"
                      : "bg-white/[0.04] border border-white/[0.08] text-zinc-400 hover:text-white"
                  }`}
                >
                  {cat.label}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* ImageJ Marker Style & Size */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
            <Palette className="w-3.5 h-3.5 text-cyan-400" />
            Marker Style
          </span>
          <button
            onClick={onResetColors}
            className="text-[11px] text-zinc-400 hover:text-white px-2 py-0.5 rounded-full hover:bg-white/[0.06] flex items-center gap-1 transition"
            title="Reset default colors"
          >
            <RotateCcw className="w-3 h-3" /> Reset
          </button>
        </div>

        <div className="grid grid-cols-5 gap-0.5 p-1 rounded-full bg-white/[0.04] border border-white/[0.07]">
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
                  ? "bg-cyan-500 text-white font-semibold shadow-sm"
                  : "text-zinc-400 hover:text-zinc-100"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="flex items-center justify-between text-[11px] text-zinc-300">
          <span>Marker Size</span>
          <div className="flex gap-0.5 p-0.5 rounded-full bg-white/[0.04] border border-white/[0.07]">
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
                    ? "bg-cyan-500/25 text-cyan-200 font-semibold ring-1 ring-cyan-400/40"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <label className="flex items-center justify-between text-xs text-zinc-300 cursor-pointer">
          <span>Show Numbers</span>
          <input
            type="checkbox"
            checked={showLabels}
            onChange={(e) => onShowLabelsChange(e.target.checked)}
            className="accent-cyan-500"
          />
        </label>

        {/* Auto-Calibrated Neubauer µm Scale Bar */}
        <div className="pt-2 border-t border-white/[0.06] space-y-2">
          <div className="flex items-center justify-between text-xs text-zinc-300">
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
                className="accent-cyan-500 cursor-pointer"
              />
            </div>
          </div>
          {showScaleBar && (
            <>
              <div className="grid grid-cols-4 gap-0.5 p-0.5 rounded-full bg-white/[0.04] border border-white/[0.07]">
                {[10, 20, 50, 100].map((um) => (
                  <button
                    key={um}
                    onClick={() => onScaleBarUmChange(um)}
                    className={`py-0.5 rounded-full text-[10px] font-mono transition-all ${
                      scaleBarUm === um
                        ? "bg-cyan-500/25 text-cyan-200 font-semibold ring-1 ring-cyan-400/40"
                        : "text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    {um} µm
                  </button>
                ))}
              </div>
              <div className="text-[10px] font-mono text-zinc-500 flex items-center justify-between px-0.5">
                <span>Neubauer 50 µm/sq</span>
                <span className="text-zinc-400">{pxPerUm.toFixed(2)} px/µm</span>
              </div>
            </>
          )}
        </div>
      </div>

      {/* Filter & Custom Colors Section */}
      <div className="space-y-2.5 border-t border-white/[0.06] pt-3.5">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
            <Filter className="w-3.5 h-3.5 text-amber-400" />
            Filter & Colors
          </span>
          <span className="text-[10px] font-mono px-2.5 py-0.5 rounded-full bg-cyan-500/15 text-cyan-300">
            {visibleCount}/{totalCount}
          </span>
        </div>

        {/* Quick Filter Presets */}
        <div className="grid grid-cols-3 gap-1 text-[11px]">
          <button
            onClick={onClearFilters}
            className={`py-1.5 rounded-full font-medium transition-all ${
              !isFiltering
                ? "bg-cyan-500 text-white shadow-sm shadow-cyan-500/25"
                : "bg-white/[0.04] border border-white/[0.07] text-zinc-300 hover:bg-white/[0.08]"
            }`}
          >
            Show All
          </button>
          <button
            onClick={onAbnormalOnly}
            className="py-1.5 rounded-full bg-white/[0.04] border border-white/[0.07] text-amber-300 hover:bg-amber-500/15 font-medium transition"
          >
            Abnormal
          </button>
          <button
            onClick={() => onFilterModeChange(filterMode === "any" ? "all" : "any")}
            className="py-1.5 rounded-full bg-white/[0.04] border border-white/[0.07] text-zinc-200 hover:bg-white/[0.08] font-medium transition"
            title="Switch between Match ANY (OR) and Match ALL (AND) when multiple filters are checked"
          >
            {filterMode.toUpperCase()}
          </button>
        </div>

        {/* Delete Filtered Cells (this field only) + Undo */}
        <div className="grid grid-cols-2 gap-1.5 text-[11px]">
          <button
            disabled={visibleCount === 0}
            onClick={onRequestDeleteFiltered}
            className="flex items-center justify-center gap-1 py-1.5 px-2 rounded-full bg-red-500/15 hover:bg-red-500/25 disabled:opacity-35 text-red-300 border border-red-400/30 font-medium transition"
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
            className="flex items-center justify-center gap-1 py-1.5 px-2 rounded-full bg-white/[0.05] hover:bg-cyan-500/20 disabled:opacity-35 text-cyan-200 border border-white/[0.08] hover:border-cyan-400/40 font-medium transition"
            title="Undo last cell deletion or edit in this field (Ctrl+Z)"
          >
            <Undo2 className="w-3 h-3" />
            Undo
          </button>
        </div>

        {/* Color Mode Toggle: Group vs Individual */}
        <div className="flex items-center justify-between gap-1 text-[11px] bg-white/[0.03] p-1 rounded-full border border-white/[0.07]">
          <span className="text-zinc-400 pl-2">Color Mode</span>
          <div className="flex gap-0.5">
            <button
              onClick={() => onColorModeChange("group")}
              className={`px-2.5 py-0.5 rounded-full font-medium transition-all ${
                colorMode === "group"
                  ? "bg-cyan-500 text-white shadow-sm"
                  : "text-zinc-400 hover:text-white"
              }`}
              title="Color each morphology group together"
            >
              Group
            </button>
            <button
              onClick={() => onColorModeChange("individual")}
              className={`px-2.5 py-0.5 rounded-full font-medium transition-all ${
                colorMode === "individual"
                  ? "bg-cyan-500 text-white shadow-sm"
                  : "text-zinc-400 hover:text-white"
              }`}
              title="Pick individual colors per category"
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
                    <label className="flex items-center gap-1.5 text-[10px] text-zinc-400 cursor-pointer">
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
                          ? "bg-cyan-500/15 ring-1 ring-cyan-400/50 text-white"
                          : "bg-white/[0.03] border border-white/[0.05] text-zinc-300 hover:bg-white/[0.06]"
                      }`}
                    >
                      <div className="flex items-center gap-2 min-w-0 flex-1">
                        <input
                          type="checkbox"
                          checked={isChecked}
                          onChange={() => onToggleFilter(cat.id)}
                          className="accent-cyan-500 w-3.5 h-3.5 cursor-pointer shrink-0"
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
                          className="truncate cursor-pointer select-none hover:text-cyan-200"
                        >
                          {cat.label}
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <button
                          onClick={() => onOnlyFilter(cat.id)}
                          className="opacity-55 group-hover:opacity-100 px-2 py-0.5 rounded-full bg-white/[0.06] hover:bg-cyan-500 text-[10px] text-zinc-300 hover:text-white transition"
                          title={`Show ONLY ${cat.label}`}
                        >
                          Only
                        </button>
                        <span className="font-mono text-[11px] font-semibold text-zinc-100 min-w-[26px] text-right">
                          {counts[cat.id] ?? 0}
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

      {/* Local RTX GPU Fine-Tuning + Reset */}
      <div className="border-t border-white/[0.06] pt-3.5 space-y-2">
        <div className="flex gap-1.5">
          <button
            disabled={finetuning}
            onClick={onFinetune}
            className="flex-1 py-2 px-3 rounded-full bg-gradient-to-r from-violet-500 to-cyan-500 hover:from-violet-400 hover:to-cyan-400 disabled:opacity-50 text-xs font-semibold text-white shadow-lg shadow-violet-500/20 flex items-center justify-center gap-1.5 transition-all active:scale-95"
          >
            <Sparkles className="w-3.5 h-3.5" />
            {finetuning ? "Training..." : "Fine-Tune AI"}
          </button>
          <button
            disabled={finetuning}
            onClick={onResetModel}
            className="py-2 px-3 rounded-full bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.08] text-xs text-zinc-300 hover:text-white flex items-center gap-1 transition"
            title="Reset local fine-tuned CNN back to clean brightfield physics"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset
          </button>
        </div>
        <p className="text-[10px] text-zinc-500 leading-relaxed">
          Verify balanced examples across classes before clicking Fine-Tune AI, or Reset anytime to return to pure brightfield physics.
        </p>
      </div>
    </aside>
  );
};
