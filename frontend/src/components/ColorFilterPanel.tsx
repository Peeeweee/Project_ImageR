import React from "react";
import { Filter, Palette, RotateCcw, Sparkles } from "lucide-react";
import type { CanvasTool, CategoryMeta, FilterMode, OverlayStyle } from "../types";

interface Props {
  categories: CategoryMeta[];
  colors: Record<string, string>;
  activeFilters: string[];
  filterMode: FilterMode;
  overlayStyle: OverlayStyle;
  markerScale: number;
  showLabels: boolean;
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
  onToggleAddMarkerLabel: (id: string) => void;
  onFinetune: () => void;
  onResetModel: () => void;
}

const GROUPS = [
  { id: "baseline", title: "Baseline", badge: "bg-slate-700 text-slate-200" },
  { id: "cell_shape", title: "Cell Shape", badge: "bg-red-600 text-white" },
  { id: "size_variation", title: "Size Variation", badge: "bg-yellow-400 text-slate-950" },
  { id: "membrane_condition", title: "Membrane Condition", badge: "bg-blue-700 text-white" },
] as const;

export const ColorFilterPanel: React.FC<Props> = ({
  categories,
  colors,
  activeFilters,
  filterMode,
  overlayStyle,
  markerScale,
  showLabels,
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
  onToggleAddMarkerLabel,
  onFinetune,
  onResetModel,
}) => {
  const isFiltering = activeFilters.length > 0;

  return (
    <aside className="w-full bg-slate-900 border-l border-slate-800 flex flex-col h-full overflow-y-auto p-3 space-y-3.5">
      {/* ImageJ Add Tool Active Bar (only shown when ImageJ Add tool is active) */}
      {tool === "add_marker" && (
        <div className="p-2.5 rounded-lg bg-emerald-950/50 border border-emerald-600/50 space-y-1.5">
          <div className="text-[11px] font-bold text-emerald-300">ImageJ Add Mode — Labels to Stamp:</div>
          <div className="flex flex-wrap gap-1">
            {categories.map((cat) => {
              const on = addMarkerLabels.includes(cat.id);
              return (
                <button
                  key={cat.id}
                  onClick={() => onToggleAddMarkerLabel(cat.id)}
                  className={`px-1.5 py-0.5 rounded text-[10px] border transition ${
                    on
                      ? "bg-emerald-600 border-emerald-400 text-white font-semibold"
                      : "bg-slate-900 border-slate-700 text-slate-400 hover:text-white"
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
      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
            <Palette className="w-3.5 h-3.5 text-cyan-400" />
            ImageJ Marker Style
          </span>
          <button
            onClick={onResetColors}
            className="text-[11px] text-slate-400 hover:text-white flex items-center gap-1"
            title="Reset default colors"
          >
            <RotateCcw className="w-3 h-3" /> Reset Colors
          </button>
        </div>

        <div className="grid grid-cols-5 gap-1">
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
              className={`py-1 px-1 rounded text-[10px] border ${
                overlayStyle === id
                  ? "bg-cyan-600 border-cyan-500 text-white font-semibold"
                  : "bg-slate-800 border-slate-700 text-slate-300 hover:bg-slate-700"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="flex items-center justify-between text-[11px] text-slate-300">
          <span>Marker Size:</span>
          <div className="flex gap-1">
            {[
              [0.75, "Tiny"],
              [1.0, "Normal"],
              [1.35, "Large"],
            ].map(([val, lbl]) => (
              <button
                key={String(lbl)}
                onClick={() => onMarkerScaleChange(Number(val))}
                className={`px-2 py-0.5 rounded border text-[10px] ${
                  markerScale === val
                    ? "bg-cyan-600/30 border-cyan-500 text-cyan-200 font-semibold"
                    : "bg-slate-800 border-slate-700 text-slate-400"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <label className="flex items-center justify-between text-xs text-slate-300">
          <span>Show Numbers</span>
          <input
            type="checkbox"
            checked={showLabels}
            onChange={(e) => onShowLabelsChange(e.target.checked)}
            className="accent-cyan-500"
          />
        </label>
      </div>

      {/* Redesigned Clear Filter & Custom Colors Section */}
      <div className="space-y-2 border-t border-slate-800 pt-3">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
            <Filter className="w-3.5 h-3.5 text-amber-400" />
            Filter & Colors
          </span>
          <span className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-slate-800 text-cyan-300">
            Showing {visibleCount}/{totalCount}
          </span>
        </div>

        {/* Quick Filter Presets */}
        <div className="grid grid-cols-3 gap-1 text-[11px]">
          <button
            onClick={onClearFilters}
            className={`py-1 rounded border font-medium ${
              !isFiltering
                ? "bg-cyan-600 border-cyan-500 text-white"
                : "bg-slate-800 border-slate-700 text-slate-300 hover:bg-slate-700"
            }`}
          >
            Show All
          </button>
          <button
            onClick={onAbnormalOnly}
            className="py-1 rounded border bg-slate-800 border-slate-700 text-amber-300 hover:bg-slate-700 font-medium"
          >
            Abnormal Only
          </button>
          <button
            onClick={() => onFilterModeChange(filterMode === "any" ? "all" : "any")}
            className="py-1 rounded border bg-slate-800 border-slate-700 text-slate-200 hover:bg-slate-700 font-medium"
            title="Switch between Match ANY (OR) and Match ALL (AND) when multiple filters are checked"
          >
            Mode: {filterMode.toUpperCase()}
          </button>
        </div>

        {/* Color Mode Toggle: Group (Red / Yellow / Blue) vs Individual Sub-Class */}
        <div className="flex items-center justify-between gap-1 text-[11px] bg-slate-950/70 p-1 rounded border border-slate-800">
          <span className="text-slate-400 pl-1">Color Mode:</span>
          <div className="flex gap-1">
            <button
              onClick={() => onColorModeChange("group")}
              className={`px-2 py-0.5 rounded font-medium transition ${
                colorMode === "group"
                  ? "bg-cyan-600 text-white"
                  : "bg-slate-800 text-slate-400 hover:text-white"
              }`}
              title="Color all 3 Cell Shape = Red, all 3 Size Variation = Yellow, all 3 Membrane Condition = Blue"
            >
              Group (R/Y/B)
            </button>
            <button
              onClick={() => onColorModeChange("individual")}
              className={`px-2 py-0.5 rounded font-medium transition ${
                colorMode === "individual"
                  ? "bg-cyan-600 text-white"
                  : "bg-slate-800 text-slate-400 hover:text-white"
              }`}
              title="Give every sub-category its own distinct color"
            >
              Individual
            </button>
          </div>
        </div>

        {/* Category Groups with Clear Filter Checkboxes, Color Pickers & 1-Click "Only" */}
        <div className="space-y-2.5">
          {GROUPS.map((g) => {
            const items = categories.filter((c) => c.group === g.id);
            if (!items.length) return null;
            const groupHex = colors[items[0].id] || items[0].default_color;
            return (
              <div key={g.id} className="space-y-1">
                <div className="flex items-center justify-between">
                  <div className={`inline-block px-2 py-0.5 rounded text-[10px] font-bold uppercase ${g.badge}`}>
                    {g.title}
                  </div>
                  {colorMode === "group" && (
                    <label className="flex items-center gap-1 text-[10px] text-slate-400 cursor-pointer">
                      <span>Group Color</span>
                      <input
                        type="color"
                        value={groupHex}
                        onChange={(e) => onGroupColorChange(g.id, e.target.value)}
                        className="w-4 h-4 rounded cursor-pointer bg-transparent border-0 p-0"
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
                      className={`group flex items-center justify-between gap-1.5 px-2 py-1.5 rounded border text-xs transition ${
                        isChecked
                          ? "bg-cyan-950/50 border-cyan-500 text-white"
                          : "bg-slate-950/70 border-slate-800 text-slate-300 hover:border-slate-700"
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
                          className="w-4 h-4 rounded cursor-pointer bg-transparent border-0 p-0 shrink-0"
                          title={`Pick custom color for ${cat.label}`}
                        />
                        <span
                          onClick={() => onToggleFilter(cat.id)}
                          className="truncate cursor-pointer select-none hover:text-cyan-300"
                        >
                          {cat.label}
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <button
                          onClick={() => onOnlyFilter(cat.id)}
                          className="opacity-60 group-hover:opacity-100 px-1.5 py-0.5 rounded bg-slate-800 hover:bg-cyan-600 text-[10px] text-slate-300 hover:text-white transition"
                          title={`Show ONLY ${cat.label}`}
                        >
                          Only
                        </button>
                        <span className="font-mono text-[11px] font-bold text-slate-100 min-w-[24px] text-right">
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
      <div className="border-t border-slate-800 pt-3 space-y-1.5">
        <div className="flex gap-1.5">
          <button
            disabled={finetuning}
            onClick={onFinetune}
            className="flex-1 py-2 px-2.5 rounded bg-gradient-to-r from-violet-600 to-cyan-600 hover:from-violet-500 hover:to-cyan-500 disabled:opacity-50 text-xs font-semibold text-white flex items-center justify-center gap-1.5"
          >
            <Sparkles className="w-3.5 h-3.5" />
            {finetuning ? "Training..." : "Fine-Tune AI"}
          </button>
          <button
            disabled={finetuning}
            onClick={onResetModel}
            className="py-2 px-2.5 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-300 hover:text-white flex items-center gap-1"
            title="Reset local fine-tuned CNN back to clean brightfield physics"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset
          </button>
        </div>
        <p className="text-[10px] text-slate-500">
          Verify balanced examples across classes before clicking Fine-Tune AI, or click Reset anytime to return to pure brightfield physics.
        </p>
      </div>
    </aside>
  );
};
