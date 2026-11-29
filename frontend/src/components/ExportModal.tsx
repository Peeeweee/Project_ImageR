import React, { useState } from "react";
import { Download, X } from "lucide-react";
import type { CategoryMeta, FilterMode, OverlayStyle } from "../types";

interface Props {
  replicateId: number;
  replicateName: string;
  categories: CategoryMeta[];
  colors: Record<string, string>;
  activeFilters: string[];
  filterMode: FilterMode;
  overlayStyle: OverlayStyle;
  showLabels: boolean;
  onClose: () => void;
  onExport: (opts: {
    format: "xlsx" | "docx" | "csv" | "json" | "png_zip";
    mode: "whole" | "selective";
    selected_categories: string[];
    include_total: boolean;
  }) => Promise<void>;
}

export const ExportModal: React.FC<Props> = ({
  replicateName,
  categories,
  activeFilters,
  onClose,
  onExport,
}) => {
  const [format, setFormat] = useState<"xlsx" | "docx" | "csv" | "json" | "png_zip">("xlsx");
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
      });
      onClose();
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/65 flex items-center justify-center p-4">
      <div className="bg-slate-900 border border-slate-700 rounded-xl w-full max-w-lg shadow-2xl overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
          <h3 className="text-sm font-bold text-white">Export — {replicateName}</h3>
          <button onClick={onClose} className="text-slate-400 hover:text-white">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-4">
          {/* Format */}
          <div>
            <label className="text-xs font-semibold text-slate-400 block mb-1.5">Export Format</label>
            <div className="grid grid-cols-5 gap-1.5">
              {(
                [
                  ["xlsx", "Excel (.xlsx)"],
                  ["docx", "Word (.docx)"],
                  ["csv", "CSV (.csv)"],
                  ["json", "JSON"],
                  ["png_zip", "Images (.zip)"],
                ] as const
              ).map(([id, lbl]) => (
                <button
                  key={id}
                  onClick={() => setFormat(id)}
                  className={`py-2 px-1 rounded border text-[11px] font-medium ${
                    format === id
                      ? "bg-cyan-600 border-cyan-500 text-white"
                      : "bg-slate-950 border-slate-800 text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          {/* Whole vs Selective */}
          <div>
            <label className="text-xs font-semibold text-slate-400 block mb-1.5">Scope</label>
            <div className="grid grid-cols-2 gap-2">
              <button
                onClick={() => setMode("whole")}
                className={`py-2 px-3 rounded border text-xs font-medium ${
                  mode === "whole"
                    ? "bg-emerald-600/25 border-emerald-500 text-emerald-200"
                    : "bg-slate-950 border-slate-800 text-slate-400"
                }`}
              >
                Export Whole Report (All Columns)
              </button>
              <button
                onClick={() => setMode("selective")}
                className={`py-2 px-3 rounded border text-xs font-medium ${
                  mode === "selective"
                    ? "bg-amber-600/25 border-amber-500 text-amber-200"
                    : "bg-slate-950 border-slate-800 text-slate-400"
                }`}
              >
                Selective Export (Choose Categories)
              </button>
            </div>
          </div>

          {mode === "selective" && (
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-400">Select categories to include:</span>
                <div className="space-x-2">
                  <button
                    onClick={() => setSelected(categories.map((c) => c.id))}
                    className="text-cyan-400 hover:underline"
                  >
                    All
                  </button>
                  <button onClick={() => setSelected([])} className="text-slate-400 hover:underline">
                    None
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {categories.map((c) => (
                  <label
                    key={c.id}
                    className="flex items-center gap-2 px-2 py-1.5 rounded bg-slate-950 border border-slate-800 text-xs text-slate-200 cursor-pointer"
                  >
                    <input
                      type="checkbox"
                      checked={selected.includes(c.id)}
                      onChange={() => toggle(c.id)}
                      className="accent-cyan-500"
                    />
                    {c.label}
                  </label>
                ))}
              </div>
            </div>
          )}

          <label className="flex items-center gap-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={includeTotal}
              onChange={(e) => setIncludeTotal(e.target.checked)}
              className="accent-emerald-500"
            />
            Include <strong>Total RBCs in Field</strong> column
          </label>
        </div>

        <div className="px-4 py-3 border-t border-slate-800 flex justify-end gap-2">
          <button onClick={onClose} className="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-xs text-slate-300">
            Cancel
          </button>
          <button
            disabled={busy}
            onClick={run}
            className="px-4 py-1.5 rounded bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-xs font-semibold text-white flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            {busy ? "Generating..." : "Download Export"}
          </button>
        </div>
      </div>
    </div>
  );
};
