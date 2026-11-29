import React from "react";
import type { CategoryMeta, FieldItem, Replicate } from "../types";

interface Props {
  replicate: Replicate | null;
  fields: FieldItem[];
  categories: CategoryMeta[];
  activeFieldId: number | null;
  activeFilters: string[];
  onSelectField: (id: number) => void;
}

export const SummaryTable: React.FC<Props> = ({
  replicate,
  fields,
  categories,
  activeFieldId,
  activeFilters,
  onSelectField,
}) => {
  if (!replicate) return null;

  const visibleCats =
    activeFilters.length > 0 ? categories.filter((c) => activeFilters.includes(c.id)) : categories;

  const shapeCats = visibleCats.filter((c) => c.group === "cell_shape");
  const sizeCats = visibleCats.filter((c) => c.group === "size_variation");
  const memCats = visibleCats.filter((c) => c.group === "membrane_condition");
  const baseCats = visibleCats.filter((c) => c.group === "baseline");

  const ordered = [...baseCats, ...shapeCats, ...sizeCats, ...memCats];

  const colTotals: Record<string, number> = {};
  for (const c of ordered) colTotals[c.id] = 0;
  let grandTotal = 0;

  for (const f of fields) {
    grandTotal += f.total_rbcs || 0;
    for (const c of ordered) {
      colTotals[c.id] += f.counts?.[c.id] || 0;
    }
  }

  return (
    <div className="h-full w-full bg-slate-900 border-t border-slate-800 overflow-auto">
      <table className="w-full border-collapse text-xs text-center">
        <thead className="sticky top-0 z-10">
          <tr>
            <th
              colSpan={1 + ordered.length + 1}
              className="bg-slate-800 text-slate-100 font-bold py-1 border border-slate-700 tracking-wide"
            >
              {replicate.name.toUpperCase()} {activeFilters.length > 0 && "(FILTERED VIEW)"}
            </th>
          </tr>
          <tr>
            <th rowSpan={2} className="bg-slate-900 text-slate-200 px-2 py-1 border border-slate-700">
              Center {replicate.grid_rows}×{replicate.grid_cols} Field
            </th>
            {baseCats.map((c) => (
              <th key={c.id} rowSpan={2} className="bg-slate-800 text-slate-100 px-2 py-1 border border-slate-700">
                {c.label}
              </th>
            ))}
            {shapeCats.length > 0 && (
              <th colSpan={shapeCats.length} className="bg-red-600 text-white font-bold px-2 py-1 border border-slate-700">
                Cell Shape
              </th>
            )}
            {sizeCats.length > 0 && (
              <th colSpan={sizeCats.length} className="bg-yellow-400 text-slate-950 font-bold px-2 py-1 border border-slate-700">
                Size Variation
              </th>
            )}
            {memCats.length > 0 && (
              <th colSpan={memCats.length} className="bg-blue-800 text-white font-bold px-2 py-1 border border-slate-700">
                Membrane Condition
              </th>
            )}
            <th rowSpan={2} className="bg-slate-800 text-emerald-300 font-bold px-2 py-1 border border-slate-700">
              Total RBCs in Field
            </th>
          </tr>
          <tr>
            {[...shapeCats, ...sizeCats, ...memCats].map((c) => (
              <th key={c.id} className="bg-slate-900 text-slate-300 font-medium px-2 py-1 border border-slate-700">
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {fields.map((f) => (
            <tr
              key={f.id}
              onClick={() => onSelectField(f.id)}
              className={`cursor-pointer transition ${
                f.id === activeFieldId ? "bg-cyan-950/60 text-white" : "hover:bg-slate-800/50 text-slate-300"
              }`}
            >
              <td className="border border-slate-800 py-1 px-2 font-medium text-left">{f.name}</td>
              {ordered.map((c) => (
                <td key={c.id} className="border border-slate-800 py-1 px-2 font-mono">
                  {f.counts?.[c.id] ?? 0}
                </td>
              ))}
              <td className="border border-slate-800 py-1 px-2 font-mono font-bold text-emerald-400">
                {f.total_rbcs}
              </td>
            </tr>
          ))}
          {fields.length > 0 && (
            <tr className="bg-slate-800/90 font-bold text-white">
              <td className="border border-slate-700 py-1.5 px-2 text-left">TOTAL</td>
              {ordered.map((c) => (
                <td key={c.id} className="border border-slate-700 py-1.5 px-2 font-mono">
                  {colTotals[c.id]}
                </td>
              ))}
              <td className="border border-slate-700 py-1.5 px-2 font-mono text-emerald-300">{grandTotal}</td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
};
