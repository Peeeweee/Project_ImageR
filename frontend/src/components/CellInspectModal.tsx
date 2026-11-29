import React, { useState } from "react";
import { Check, Trash2, X } from "lucide-react";
import type { CategoryMeta, CellItem } from "../types";

interface Props {
  cell: CellItem;
  categories: CategoryMeta[];
  colors: Record<string, string>;
  onClose: () => void;
  onSave: (cellId: number, labels: string[]) => void;
  onDelete: (cellId: number) => void;
}

export const CellInspectModal: React.FC<Props> = ({
  cell,
  categories,
  colors,
  onClose,
  onSave,
  onDelete,
}) => {
  const [selected, setSelected] = useState<string[]>(cell.labels);

  const toggle = (id: string) => {
    setSelected((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/65 flex items-center justify-center p-4">
      <div className="bg-slate-900 border border-slate-700 rounded-xl w-full max-w-md shadow-2xl overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
          <div>
            <h3 className="text-sm font-bold text-white">
              RBC Marker #{cell.cell_index} {cell.is_verified && <span className="text-emerald-400 text-xs">(Verified)</span>}
            </h3>
            <p className="text-[11px] text-slate-400">
              Diameter: {cell.equiv_diameter_px.toFixed(1)} px • Area: {Math.round(cell.area_px)} px²
            </p>
          </div>
          <button onClick={onClose} className="text-slate-400 hover:text-white">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-3 max-h-[70vh] overflow-y-auto">
          <div className="text-xs text-slate-400">
            Assign <strong>multiple labels</strong> to this cell (counts in each matching column, counted once in Total RBCs):
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            {categories.map((cat) => {
              const active = selected.includes(cat.id);
              const score = cell.scores[cat.id];
              return (
                <button
                  key={cat.id}
                  onClick={() => toggle(cat.id)}
                  className={`flex items-center justify-between px-2.5 py-2 rounded border text-xs transition ${
                    active
                      ? "bg-slate-800 border-cyan-500 text-white font-semibold"
                      : "bg-slate-950 border-slate-800 text-slate-400 hover:bg-slate-800/60"
                  }`}
                >
                  <span className="flex items-center gap-2 truncate">
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0"
                      style={{ backgroundColor: colors[cat.id] || cat.default_color }}
                    />
                    <span className="truncate">{cat.label}</span>
                  </span>
                  {score !== undefined && (
                    <span className="text-[10px] font-mono text-slate-400">{Math.round(score * 100)}%</span>
                  )}
                </button>
              );
            })}
          </div>

          {Object.keys(cell.metrics).length > 0 && (
            <div className="bg-slate-950 border border-slate-800 rounded p-2.5 text-[11px] text-slate-400 grid grid-cols-3 gap-1">
              {Object.entries(cell.metrics).map(([k, v]) => (
                <div key={k}>
                  <span className="text-slate-500">{k}:</span>{" "}
                  <span className="text-slate-200 font-mono">{String(v)}</span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="px-4 py-3 border-t border-slate-800 flex items-center justify-between">
          <button
            onClick={() => onDelete(cell.id)}
            className="px-2.5 py-1.5 rounded bg-red-950/60 hover:bg-red-900/70 border border-red-800 text-xs text-red-300 flex items-center gap-1"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Remove Marker
          </button>
          <div className="flex gap-2">
            <button onClick={onClose} className="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-xs text-slate-300">
              Cancel
            </button>
            <button
              onClick={() => onSave(cell.id, selected)}
              className="px-3 py-1.5 rounded bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white flex items-center gap-1"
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
