import React, { useState } from "react";
import { Check, Trash2, X } from "lucide-react";
import type { CategoryMeta, CellItem } from "../types";

interface Props {
  cell: CellItem;
  categories: CategoryMeta[];
  colors: Record<string, string>;
  pxPerUm: number;
  onClose: () => void;
  onSave: (cellId: number, labels: string[]) => void;
  onDelete: (cellId: number) => void;
}

export const CellInspectModal: React.FC<Props> = ({
  cell,
  categories,
  colors,
  pxPerUm,
  onClose,
  onSave,
  onDelete,
}) => {
  const [selected, setSelected] = useState<string[]>(cell.labels);

  const toggle = (id: string) => {
    setSelected((prev) => {
      if (prev.includes(id)) {
        return prev.filter((x) => x !== id);
      }
      if (id === "normal") {
        // Selecting Normal (Red Blood Cells) clears abnormal traits on this cell
        return ["normal", ...(prev.includes("size_normal") ? ["size_normal"] : [])];
      }
      if (id !== "size_normal") {
        // Selecting any abnormal trait automatically removes Normal so 1 cell = 1 count
        return [...prev.filter((x) => x !== "normal"), id];
      }
      return [...prev, id];
    });
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-md flex items-center justify-center p-4" onClick={onClose}>
      <div
        className="hero-surface hero-modal rounded-3xl w-full max-w-md overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-5 py-4 border-b border-white/[0.06] flex items-center justify-between">
          <div>
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              RBC Marker #{cell.cell_index}
              {cell.is_verified && (
                <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300">
                  Verified
                </span>
              )}
            </h3>
            <p className="text-[11px] text-zinc-400 mt-0.5 font-mono">
              Ø <strong className="text-cyan-300">{(cell.equiv_diameter_px / pxPerUm).toFixed(1)} µm</strong> ({cell.equiv_diameter_px.toFixed(1)} px) • Area {(cell.area_px / (pxPerUm * pxPerUm)).toFixed(1)} µm²
            </p>
          </div>
          <button onClick={onClose} className="p-1.5 rounded-full text-zinc-400 hover:text-white hover:bg-white/[0.08] transition">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-3.5 max-h-[70vh] overflow-y-auto">
          <div className="text-xs text-zinc-400">
            Assign <strong className="text-zinc-200">multiple labels</strong> to this cell (counted once in Total RBCs):
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            {categories.map((cat) => {
              const active = selected.includes(cat.id);
              const score = cell.scores[cat.id];
              return (
                <button
                  key={cat.id}
                  onClick={() => toggle(cat.id)}
                  className={`flex items-center justify-between px-3 py-2 rounded-2xl text-xs transition-all ${
                    active
                      ? "bg-cyan-500/15 ring-1 ring-cyan-400/50 text-white font-semibold"
                      : "bg-white/[0.03] border border-white/[0.06] text-zinc-400 hover:bg-white/[0.07] hover:text-zinc-200"
                  }`}
                >
                  <span className="flex items-center gap-2 truncate">
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0 ring-1 ring-white/25"
                      style={{ backgroundColor: colors[cat.id] || cat.default_color }}
                    />
                    <span className="truncate">{cat.label}</span>
                  </span>
                  {score !== undefined && (
                    <span className="text-[10px] font-mono text-zinc-400">{Math.round(score * 100)}%</span>
                  )}
                </button>
              );
            })}
          </div>

          {Object.keys(cell.metrics).length > 0 && (
            <div className="bg-white/[0.03] border border-white/[0.06] rounded-2xl p-3 text-[11px] text-zinc-400 grid grid-cols-3 gap-1.5">
              {Object.entries(cell.metrics).map(([k, v]) => (
                <div key={k}>
                  <span className="text-zinc-500">{k}:</span>{" "}
                  <span className="text-zinc-200 font-mono">{String(v)}</span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="px-5 py-3.5 bg-white/[0.02] border-t border-white/[0.06] flex items-center justify-between">
          <button
            onClick={() => onDelete(cell.id)}
            className="px-3 py-1.5 rounded-full bg-red-500/15 hover:bg-red-500/25 text-xs font-medium text-red-300 flex items-center gap-1.5 transition"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Remove
          </button>
          <div className="flex gap-2">
            <button onClick={onClose} className="px-3.5 py-1.5 rounded-full bg-white/[0.06] hover:bg-white/[0.12] text-xs font-medium text-zinc-200 transition">
              Cancel
            </button>
            <button
              onClick={() => onSave(cell.id, selected)}
              className="px-4 py-1.5 rounded-full bg-emerald-500 hover:bg-emerald-400 text-xs font-semibold text-white shadow-lg shadow-emerald-500/20 flex items-center gap-1.5 transition-all active:scale-95"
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
