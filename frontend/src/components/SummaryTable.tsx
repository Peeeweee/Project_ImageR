import React from "react";
import type { CategoryMeta, FieldItem, Replicate } from "../types";

interface Props {
  replicate: Replicate | null;
  fields: FieldItem[];
  categories: CategoryMeta[];
  activeFieldId: number | null;
  activeFilters: string[];
  onSelectField: (id: number) => void;
  onToggleFilter?: (id: string) => void;
}

export const SummaryTable: React.FC<Props> = ({
  replicate,
  fields,
  categories,
  activeFieldId,
  activeFilters,
  onSelectField,
  onToggleFilter,
}) => {
  if (!replicate) return null;

  // Dynamically show ONLY checked filter categories in the summary table
  // (hiding unchecked columns & empty group headers cleanly, while always keeping Total RBCs in Field).
  const visibleCats = categories.filter((c) => activeFilters.includes(c.id));

  const shapeCats = visibleCats.filter((c) => c.group === "cell_shape");
  const sizeCats = visibleCats.filter((c) => c.group === "size_variation");
  const memCats = visibleCats.filter((c) => c.group === "membrane_condition");
  const baseCats = visibleCats.filter((c) => c.group === "baseline");
  const hasGroupedCols = shapeCats.length + sizeCats.length + memCats.length > 0;

  const ordered = [...baseCats, ...shapeCats, ...sizeCats, ...memCats];

  const colTotals: Record<string, number> = {};
  for (const c of ordered) colTotals[c.id] = 0;
  let grandTotal = 0;
  let grandAbnormal = 0;

  for (const f of fields) {
    const fTotal = f.total_rbcs || 0;
    const fAbn = f.counts?.["abnormal_cells"] ?? Math.max(0, fTotal - (f.counts?.["normal"] || 0));
    const fNorm = Math.max(0, fTotal - fAbn);
    grandTotal += fTotal;
    grandAbnormal += fAbn;
    for (const c of ordered) {
      if (c.id === "normal") {
        colTotals[c.id] += fNorm;
      } else if (c.id === "abnormal_cells") {
        colTotals[c.id] += fAbn;
      } else {
        colTotals[c.id] += f.counts?.[c.id] || 0;
      }
    }
  }
  const grandNormal = Math.max(0, grandTotal - grandAbnormal);
  const grandUniqueAbnormal = grandAbnormal;
  const normalPct = grandTotal > 0 ? ((grandNormal / grandTotal) * 100).toFixed(1) : "0.0";
  const abnormalPct = grandTotal > 0 ? ((grandUniqueAbnormal / grandTotal) * 100).toFixed(1) : "0.0";
  const isFilteredView = activeFilters.length < categories.length;

  return (
    <div className="h-full w-full hero-surface rounded-2xl overflow-hidden flex flex-col">
      <div className="flex-1 overflow-auto">
        <table className="w-full border-separate border-spacing-0 text-xs text-center">
          <thead
            className="sticky top-0 z-20"
            style={{ backgroundColor: "var(--table-head-bg)" }}
          >
            <tr>
              <th
                colSpan={1 + ordered.length + 1}
                style={{ backgroundColor: "var(--table-head-bg)", borderColor: "var(--table-border)" }}
                className="pi-text font-bold py-1.5 border-b tracking-wide"
              >
                <span className="inline-flex items-center gap-2">
                  <span>{replicate.name.toUpperCase()}</span>
                  {isFilteredView && (
                    <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full pi-pill-soft">
                      FILTERED ({activeFilters.length}/{categories.length} COLUMNS)
                    </span>
                  )}
                </span>
              </th>
            </tr>
            <tr>
              <th
                rowSpan={hasGroupedCols ? 2 : 1}
                style={{ backgroundColor: "var(--table-head-bg)", borderColor: "var(--table-border)" }}
                className="pi-text px-2 py-1 border"
              >
                Center {replicate.grid_rows}×{replicate.grid_cols} Field
              </th>
              {baseCats.map((c) => {
                const isActive = activeFilters.includes(c.id);
                return (
                  <th
                    key={c.id}
                    rowSpan={hasGroupedCols ? 2 : 1}
                    onClick={() => onToggleFilter?.(c.id)}
                    style={{
                      backgroundColor: "var(--table-head-bg)",
                      backgroundImage: isActive
                        ? "linear-gradient(var(--table-row-active), var(--table-row-active))"
                        : undefined,
                      borderColor: "var(--table-border)",
                    }}
                    className={`pi-text px-2 py-1 border transition ${
                      onToggleFilter ? "cursor-pointer hover:opacity-80" : ""
                    }`}
                    title={
                      c.id === "normal"
                        ? "Normal RBCs = Total RBCs in Field − Abnormal Cells (click to toggle baseline dots on canvas)"
                        : "Abnormal Cells (click to toggle on canvas)"
                    }
                  >
                    {c.id === "normal" ? "Normal RBCs" : c.label}
                  </th>
                );
              })}
              {shapeCats.length > 0 && (
                <th
                  colSpan={shapeCats.length}
                  style={{ borderColor: "var(--table-border)" }}
                  className="bg-rose-600 text-white font-bold px-2 py-1 border"
                >
                  Cell Shape
                </th>
              )}
              {sizeCats.length > 0 && (
                <th
                  colSpan={sizeCats.length}
                  style={{ borderColor: "var(--table-border)" }}
                  className="bg-amber-400 text-slate-950 font-bold px-2 py-1 border"
                >
                  Size Variation
                </th>
              )}
              {memCats.length > 0 && (
                <th
                  colSpan={memCats.length}
                  style={{ borderColor: "var(--table-border)" }}
                  className="bg-blue-700 text-white font-bold px-2 py-1 border"
                >
                  Membrane Condition
                </th>
              )}
              <th
                rowSpan={hasGroupedCols ? 2 : 1}
                style={{ backgroundColor: "var(--table-head-bg)", borderColor: "var(--table-border)" }}
                className="text-emerald-500 font-bold px-2 py-1 border"
                title="Counts each unique RBC once (Normal RBCs + Abnormal Cells). Trait columns can overlap on the same cell."
              >
                Total RBCs in Field
              </th>
            </tr>
            {hasGroupedCols && (
              <tr>
                {[...shapeCats, ...sizeCats, ...memCats].map((c) => {
                  const isActive = activeFilters.includes(c.id);
                  return (
                    <th
                      key={c.id}
                      onClick={() => onToggleFilter?.(c.id)}
                      style={{
                        backgroundColor: "var(--table-head-bg)",
                        backgroundImage: isActive
                          ? "linear-gradient(var(--table-row-active), var(--table-row-active))"
                          : undefined,
                        borderColor: "var(--table-border)",
                      }}
                      className={`pi-text-sub font-medium px-2 py-1 border transition ${
                        onToggleFilter ? "cursor-pointer hover:opacity-80" : ""
                      }`}
                      title={`Click to filter canvas by ${c.label}`}
                    >
                      {c.label}
                    </th>
                  );
                })}
              </tr>
            )}
          </thead>
          <tbody>
            {fields.map((f) => {
              const fTotal = f.total_rbcs ?? 0;
              const fUniqueAbn = f.counts?.["abnormal_cells"] ?? Math.max(0, fTotal - (f.counts?.["normal"] ?? 0));
              const fNormal = Math.max(0, fTotal - fUniqueAbn);
              const isSelected = f.id === activeFieldId;
              return (
                <tr
                  key={f.id}
                  onClick={() => onSelectField(f.id)}
                  style={{
                    backgroundColor: isSelected ? "var(--table-row-active)" : undefined,
                  }}
                  className={`cursor-pointer transition ${
                    isSelected ? "pi-text font-medium" : "pi-text-sub hover:bg-[var(--table-row-hover)]"
                  }`}
                >
                  <td style={{ borderColor: "var(--table-border)" }} className="border py-1 px-2 font-medium text-left">
                    {f.name}
                  </td>
                  {ordered.map((c) => {
                    const val =
                      c.id === "normal"
                        ? fNormal
                        : c.id === "abnormal_cells"
                        ? fUniqueAbn
                        : f.counts?.[c.id] ?? 0;
                    return (
                      <td key={c.id} style={{ borderColor: "var(--table-border)" }} className="border py-1 px-2 font-mono">
                        {val}
                      </td>
                    );
                  })}
                  <td
                    style={{ borderColor: "var(--table-border)" }}
                    className="border py-1 px-2 font-mono font-bold text-emerald-500"
                    title={`${fTotal} Total RBCs = ${fNormal} Normal + ${fUniqueAbn} Abnormal`}
                  >
                    {fTotal}
                  </td>
                </tr>
              );
            })}
            {fields.length > 0 && (
              <tr
                style={{ backgroundColor: "var(--table-head-bg)" }}
                className="font-bold pi-text"
              >
                <td style={{ borderColor: "var(--table-border)" }} className="border py-1.5 px-2 text-left">
                  TOTAL
                </td>
                {ordered.map((c) => (
                  <td key={c.id} style={{ borderColor: "var(--table-border)" }} className="border py-1.5 px-2 font-mono">
                    {colTotals[c.id]}
                  </td>
                ))}
                <td
                  style={{ borderColor: "var(--table-border)" }}
                  className="border py-1.5 px-2 font-mono text-emerald-500"
                  title={`${grandTotal} Total RBCs = ${grandNormal} Normal + ${grandUniqueAbnormal} Abnormal`}
                >
                  {grandTotal}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {fields.length > 0 && (
        <div
          style={{ borderColor: "var(--table-border)", backgroundColor: "var(--surface-elevated)" }}
          className="px-3 py-1.5 text-[11px] pi-text-muted border-t flex flex-wrap items-center justify-between gap-2 shrink-0"
        >
          <span>
            <strong className="pi-text-sub">Multi-label note:</strong> Click any column header to filter canvas. One RBC can carry multiple traits.
          </span>
          <span className="font-mono pi-text-sub flex items-center gap-2 flex-wrap">
            <span className="px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-500 font-semibold">
              {grandNormal} Normal ({normalPct}%)
            </span>
            <span className="px-2 py-0.5 rounded-full pi-pill-soft font-semibold">
              {grandUniqueAbnormal} Abnormal ({abnormalPct}%)
            </span>
            <span className="pi-text font-bold">= {grandTotal} Total</span>
          </span>
        </div>
      )}
    </div>
  );
};
