import React, { useState } from "react";
import { Download, X } from "lucide-react";
import type { CategoryMeta, FilterMode, OverlayStyle } from "../types";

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
  onClose: () => void;
  onExport: (opts: {
    format: "xlsx" | "docx" | "csv" | "json" | "png_zip" | "full_bundle";
    mode: "whole" | "selective";
    selected_categories: string[];
    include_total: boolean;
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
  activeFilters,
  onClose,
  onExport,
}) => {
  const [format, setFormat] = useState<"xlsx" | "docx" | "csv" | "json" | "png_zip" | "full_bundle">("full_bundle");
  const [targetScope, setTargetScope] = useState<"this_field" | "all_fields" | "all_replicates">("all_fields");
  const [mode, setMode] = useState<"whole" | "selective">(activeFilters.length > 0 ? "selective" : "whole");
  const [selected, setSelected] = useState<string[]>(
    activeFilters.length > 0 ? activeFilters : categories.map((c) => c.id)
  );
  const [includeTotal, setIncludeTotal] = useState(true);
  const [busy, setBusy] = useState(false);

  const toggle = (id: string) =>
    setSelected((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));

  const run = async () => {
    setBusy(true);
    try {
      await onExport({
        format,
        mode,
        selected_categories: mode === "whole" ? categories.map((c) => c.id) : selected,
        include_total: includeTotal,
        all_replicates: targetScope === "all_replicates",
        field_ids: targetScope === "this_field" && activeFieldId ? [activeFieldId] : undefined,
      });
      onClose();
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
            <label className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400 block mb-2">Fields to Export</label>
            <div className="grid grid-cols-3 gap-1.5 p-1 rounded-2xl bg-white/[0.03] border border-white/[0.06]">
              <button
                disabled={!activeFieldId}
                onClick={() => setTargetScope("this_field")}
                className={`py-2 px-2 rounded-xl text-xs font-medium truncate disabled:opacity-40 transition-all ${
                  targetScope === "this_field"
                    ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/40 shadow-sm"
                    : "text-zinc-400 hover:text-zinc-200 hover:bg-white/[0.04]"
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
                    ? "bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-400/40 shadow-sm"
                    : "text-zinc-400 hover:text-zinc-200 hover:bg-white/[0.04]"
                }`}
                title={`Export all ${totalFields} fields in ${replicateName}`}
              >
                All Fields ({totalFields})
              </button>
              <button
                onClick={() => setTargetScope("all_replicates")}
                className={`py-2 px-2 rounded-xl text-xs font-medium truncate transition-all ${
                  targetScope === "all_replicates"
                    ? "bg-indigo-500/20 text-indigo-200 ring-1 ring-indigo-400/40 shadow-sm"
                    : "text-zinc-400 hover:text-zinc-200 hover:bg-white/[0.04]"
                }`}
                title="Export all fields across all replicates"
              >
                All Replicates ({totalReplicates})
              </button>
            </div>
          </div>

          {/* Format */}
          <div>
            <label className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400 block mb-2">Export Format</label>
            <button
              onClick={() => setFormat("full_bundle")}
              className={`w-full mb-2 py-2.5 px-4 rounded-2xl text-xs font-semibold text-left flex items-center justify-between transition-all ${
                format === "full_bundle"
                  ? "bg-gradient-to-r from-emerald-500 to-teal-500 text-white shadow-lg shadow-emerald-500/20"
                  : "bg-white/[0.04] border border-white/[0.07] text-emerald-300 hover:bg-white/[0.08]"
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
                      ? "bg-cyan-500 text-white shadow-md shadow-cyan-500/25"
                      : "bg-white/[0.04] border border-white/[0.07] text-zinc-300 hover:bg-white/[0.08]"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          {/* Whole vs Selective */}
          <div>
            <label className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400 block mb-2">Columns</label>
            <div className="grid grid-cols-2 gap-1.5 p-1 rounded-2xl bg-white/[0.03] border border-white/[0.06]">
              <button
                onClick={() => setMode("whole")}
                className={`py-2 px-3 rounded-xl text-xs font-medium transition-all ${
                  mode === "whole"
                    ? "bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-400/40"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Whole Report (All Columns)
              </button>
              <button
                onClick={() => setMode("selective")}
                className={`py-2 px-3 rounded-xl text-xs font-medium transition-all ${
                  mode === "selective"
                    ? "bg-amber-500/20 text-amber-200 ring-1 ring-amber-400/40"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Selective (Choose Categories)
              </button>
            </div>
          </div>

          {mode === "selective" && (
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="text-zinc-400">Select categories to include:</span>
                <div className="space-x-2">
                  <button
                    onClick={() => setSelected(categories.map((c) => c.id))}
                    className="text-cyan-400 hover:underline"
                  >
                    All
                  </button>
                  <button onClick={() => setSelected([])} className="text-zinc-400 hover:underline">
                    None
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {categories.map((c) => (
                  <label
                    key={c.id}
                    className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-white/[0.04] border border-white/[0.06] text-xs text-zinc-200 cursor-pointer hover:bg-white/[0.07] transition"
                  >
                    <input
                      type="checkbox"
                      checked={selected.includes(c.id)}
                      onChange={() => toggle(c.id)}
                      className="accent-cyan-500 rounded"
                    />
                    {c.label}
                  </label>
                ))}
              </div>
            </div>
          )}

          <label className="flex items-center gap-2 text-xs text-zinc-300 cursor-pointer">
            <input
              type="checkbox"
              checked={includeTotal}
              onChange={(e) => setIncludeTotal(e.target.checked)}
              className="accent-emerald-500"
            />
            Include <strong>Total RBCs in Field</strong> column
          </label>
        </div>

        <div className="px-5 py-3.5 bg-white/[0.02] border-t border-white/[0.06] flex justify-end gap-2">
          <button
            onClick={onClose}
            className="px-4 py-1.5 rounded-full bg-white/[0.06] hover:bg-white/[0.12] text-xs font-medium text-zinc-200 transition"
          >
            Cancel
          </button>
          <button
            disabled={busy}
            onClick={run}
            className="px-5 py-1.5 rounded-full bg-gradient-to-r from-cyan-500 to-blue-500 hover:from-cyan-400 hover:to-blue-400 disabled:opacity-50 text-xs font-semibold text-white shadow-lg shadow-cyan-500/20 flex items-center gap-1.5 transition-all active:scale-95"
          >
            <Download className="w-3.5 h-3.5" />
            {busy ? "Generating..." : "Download Export"}
          </button>
        </div>
      </div>
    </div>
  );
};
