import React, { useEffect, useRef, useState } from "react";
import { Cpu, Download, Microscope, PanelBottom, PanelLeft, PanelRight } from "lucide-react";
import { api } from "./api";
import { CanvasViewer } from "./components/CanvasViewer";
import { CellInspectModal } from "./components/CellInspectModal";
import { ColorFilterPanel } from "./components/ColorFilterPanel";
import { ExportModal } from "./components/ExportModal";
import { Sidebar } from "./components/Sidebar";
import { SummaryTable } from "./components/SummaryTable";
import type {
  CanvasTool,
  CategoryMeta,
  CellItem,
  FieldItem,
  FilterMode,
  GridROI,
  OverlayStyle,
  Replicate,
} from "./types";

const DEFAULT_CATEGORIES: CategoryMeta[] = [
  { id: "normal", label: "Red Blood Cells", group: "baseline", group_label: "Baseline", default_color: "#22c55e" },
  { id: "target_cell", label: "Target Cell", group: "cell_shape", group_label: "Cell Shape", default_color: "#ef4444" },
  { id: "teardrop_cell", label: "Teardrop Cell", group: "cell_shape", group_label: "Cell Shape", default_color: "#f97316" },
  { id: "pencil_shape", label: "Pencil Shape", group: "cell_shape", group_label: "Cell Shape", default_color: "#ec4899" },
  { id: "smaller_than_normal", label: "Smaller than Normal", group: "size_variation", group_label: "Size Variation", default_color: "#eab308" },
  { id: "size_normal", label: "Normal (Size)", group: "size_variation", group_label: "Size Variation", default_color: "#84cc16" },
  { id: "larger_than_normal", label: "Larger than normal", group: "size_variation", group_label: "Size Variation", default_color: "#f59e0b" },
  { id: "broken", label: "Broken", group: "membrane_condition", group_label: "Membrane Condition", default_color: "#3b82f6" },
  { id: "spikey", label: "Spikey", group: "membrane_condition", group_label: "Membrane Condition", default_color: "#6366f1" },
  { id: "damaged", label: "Damaged", group: "membrane_condition", group_label: "Membrane Condition", default_color: "#06b6d4" },
];

const GROUP_COLORS_MAP: Record<string, string> = {
  baseline: "#22c55e",
  cell_shape: "#ef4444",
  size_variation: "#eab308",
  membrane_condition: "#3b82f6",
};

const INITIAL_COLORS: Record<string, string> = Object.fromEntries(
  DEFAULT_CATEGORIES.map((c) => [c.id, c.default_color])
);

export default function App() {
  const [gpuLabel, setGpuLabel] = useState("Backend starting...");
  const [categories, setCategories] = useState<CategoryMeta[]>(DEFAULT_CATEGORIES);
  const [defaultColors, setDefaultColors] = useState<Record<string, string>>(INITIAL_COLORS);
  const [colors, setColors] = useState<Record<string, string>>(INITIAL_COLORS);
  const [colorMode, setColorMode] = useState<"individual" | "group">("individual");

  const [replicates, setReplicates] = useState<Replicate[]>([]);
  const [activeReplicate, setActiveReplicate] = useState<Replicate | null>(null);
  const [fields, setFields] = useState<FieldItem[]>([]);
  const [activeFieldId, setActiveFieldId] = useState<number | null>(null);
  const [cells, setCells] = useState<CellItem[]>([]);

  const [activeFilters, setActiveFilters] = useState<string[]>([]);
  const [filterMode, setFilterMode] = useState<FilterMode>("any");
  const [overlayStyle, setOverlayStyle] = useState<OverlayStyle>("imagej_dot");
  const [markerScale, setMarkerScale] = useState<number>(1.0);
  const [showLabels, setShowLabels] = useState(true);
  const [showGrid, setShowGrid] = useState(true);
  const [tool, setTool] = useState<CanvasTool>("select");
  const [addMarkerLabels, setAddMarkerLabels] = useState<string[]>(["normal", "size_normal"]);
  const [useCellpose, setUseCellpose] = useState(true);

  const [analyzing, setAnalyzing] = useState(false);
  const [batchProgress, setBatchProgress] = useState<string | null>(null);
  const [finetuning, setFinetuning] = useState(false);
  const [inspectCell, setInspectCell] = useState<CellItem | null>(null);
  const [showExport, setShowExport] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  // Resizable & collapsible panel state (Left, Right, Bottom)
  const [leftWidth, setLeftWidth] = useState(272);
  const [rightWidth, setRightWidth] = useState(320);
  const [bottomHeight, setBottomHeight] = useState(208);
  const [showLeft, setShowLeft] = useState(true);
  const [showRight, setShowRight] = useState(true);
  const [showBottom, setShowBottom] = useState(true);

  const startResize = (which: "left" | "right" | "bottom", e: React.MouseEvent) => {
    e.preventDefault();
    const startX = e.clientX;
    const startY = e.clientY;
    const origL = leftWidth;
    const origR = rightWidth;
    const origB = bottomHeight;

    const onMove = (ev: MouseEvent) => {
      if (which === "left") {
        setLeftWidth(Math.max(180, Math.min(520, origL + (ev.clientX - startX))));
      } else if (which === "right") {
        setRightWidth(Math.max(220, Math.min(540, origR - (ev.clientX - startX))));
      } else {
        setBottomHeight(Math.max(96, Math.min(520, origB - (ev.clientY - startY))));
      }
    };
    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      document.body.style.cursor = "";
    };
    document.body.style.cursor = which === "bottom" ? "row-resize" : "col-resize";
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const notify = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 3500);
  };

  const initRan = useRef(false);

  useEffect(() => {
    if (initRan.current) return;
    initRan.current = true;
    (async () => {
      try {
        const h = await api.health();
        setGpuLabel(h.gpu.cuda_available ? `CUDA: ${h.gpu.device_name}` : "CPU Mode");
        setCategories(h.categories);
        setDefaultColors(h.default_colors);
        setColors(h.default_colors);

        const { replicates: reps } = await api.listReplicates();
        if (reps.length === 0) {
          const { replicate } = await api.createReplicate("REPLICATE 1", 4, 4);
          setReplicates([{ ...replicate, field_count: 0 }]);
          setActiveReplicate(replicate);
        } else {
          setReplicates(reps);
          loadReplicate(reps[0].id);
        }
      } catch (e) {
        notify(`Backend offline: ${String(e)}`);
      }
    })();
  }, []);

  const loadReplicate = async (repId: number, selectFieldId?: number) => {
    const res = await api.getReplicate(repId);
    setActiveReplicate(res.replicate);
    setFields(res.fields);
    if (res.fields.length > 0) {
      const targetId =
        selectFieldId && res.fields.some((f) => f.id === selectFieldId)
          ? selectFieldId
          : res.fields[0].id;
      await loadField(targetId);
    } else {
      setActiveFieldId(null);
      setCells([]);
    }
  };

  const loadField = async (fieldId: number) => {
    setActiveFieldId(fieldId);
    try {
      const res = await api.getField(fieldId);
      setCells(res.cells);
      setFields((prev) => prev.map((f) => (f.id === fieldId ? res.field : f)));
    } catch {
      setActiveFieldId(null);
      setCells([]);
    }
  };

  const refreshReplicates = async () => {
    const { replicates: reps } = await api.listReplicates();
    setReplicates(reps);
  };

  const activeField = fields.find((f) => f.id === activeFieldId) || null;
  const inRoiCells = cells.filter((c) => c.in_roi);
  const visibleCount =
    activeFilters.length === 0
      ? inRoiCells.length
      : inRoiCells.filter((c) => {
          const s = new Set(c.labels);
          return filterMode === "all"
            ? activeFilters.every((f) => s.has(f))
            : activeFilters.some((f) => s.has(f));
        }).length;

  const handleCreateReplicate = async (name: string) => {
    const { replicate } = await api.createReplicate(name, 4, 4);
    await refreshReplicates();
    setActiveReplicate(replicate);
    setFields([]);
    setActiveFieldId(null);
    setCells([]);
  };

  const handleDeleteReplicate = async (id: number) => {
    try {
      await api.deleteReplicate(id);
    } catch {
      // Already deleted on server — resync list below
    }
    const { replicates: reps } = await api.listReplicates();
    if (reps.length > 0) {
      setReplicates(reps);
      loadReplicate(reps[0].id);
    } else {
      // Always keep a valid fresh REPLICATE 1 ready so uploads never fail!
      const { replicate } = await api.createReplicate("REPLICATE 1", 4, 4);
      setReplicates([{ ...replicate, field_count: 0 }]);
      setActiveReplicate(replicate);
      setFields([]);
      setActiveFieldId(null);
      setCells([]);
    }
    notify("Replicate removed");
  };

  const handleUploadFiles = async (files: File[]) => {
    setBatchProgress(`Uploading ${files.length} image(s)...`);
    try {
      let targetRep = activeReplicate;
      if (!targetRep) {
        const { replicate } = await api.createReplicate("REPLICATE 1", 4, 4);
        targetRep = replicate;
        setActiveReplicate(replicate);
      }
      let res;
      try {
        res = await api.uploadFields(targetRep.id, files, targetRep.grid_rows, targetRep.grid_cols);
      } catch (err) {
        // If activeReplicate was deleted/stale on server, auto-create a fresh replicate and upload cleanly!
        if (String(err).includes("Replicate not found")) {
          const { replicate } = await api.createReplicate("REPLICATE 1", 4, 4);
          targetRep = replicate;
          setActiveReplicate(replicate);
          res = await api.uploadFields(targetRep.id, files, targetRep.grid_rows, targetRep.grid_cols);
        } else {
          throw err;
        }
      }
      await refreshReplicates();
      const firstNewId = res.uploaded.length > 0 ? res.uploaded[0].id : undefined;
      await loadReplicate(targetRep.id, firstNewId);
      notify(`Uploaded ${res.count} field image(s)`);
    } catch (e) {
      notify(`Upload failed: ${String(e)}`);
    } finally {
      setBatchProgress(null);
    }
  };

  const handleDeleteField = async (id: number) => {
    // Instant optimistic UI removal so first click always responds immediately!
    const remaining = fields.filter((f) => f.id !== id);
    setFields(remaining);
    if (activeFieldId === id) {
      setActiveFieldId(remaining.length > 0 ? remaining[0].id : null);
      setCells([]);
    }
    try {
      await api.deleteField(id);
    } catch {
      // Already deleted on server — resync below
    }
    await refreshReplicates();
    if (activeReplicate) {
      await loadReplicate(activeReplicate.id);
    }
    notify("Field removed");
  };

  const handleSaveGrid = async (rows: number, cols: number, roi: GridROI, applyAll: boolean) => {
    if (!activeField) return;
    const res = await api.updateGrid(activeField.id, rows, cols, roi, applyAll);
    if (applyAll && activeReplicate) {
      await loadReplicate(activeReplicate.id);
      notify(`Applied ${rows}×${cols} grid & updated counts for all fields`);
    } else {
      setFields((prev) => prev.map((f) => (f.id === res.field.id ? res.field : f)));
      setCells(res.cells);
      notify(`Grid updated: ${res.field.total_rbcs} RBCs inside ${rows}×${cols}`);
    }
  };

  const handleAnalyzeCurrent = async () => {
    if (!activeField) return;
    setAnalyzing(true);
    setBatchProgress(`Analyzing ${activeField.name}...`);
    try {
      const res = await api.analyzeField(activeField.id, { use_cellpose: useCellpose });
      setFields((prev) => prev.map((f) => (f.id === res.field.id ? res.field : f)));
      setCells(res.cells);
      notify(`${res.field.name}: ${res.field.total_rbcs} RBCs (${res.field.analysis_time_ms} ms)`);
    } catch (e) {
      notify(`Analysis error: ${String(e)}`);
    } finally {
      setAnalyzing(false);
      setBatchProgress(null);
    }
  };

  const handleAnalyzeAll = async () => {
    if (!activeReplicate || fields.length === 0) return;
    setAnalyzing(true);
    try {
      for (let i = 0; i < fields.length; i++) {
        const f = fields[i];
        setBatchProgress(`Batch ${i + 1}/${fields.length}: ${f.name}...`);
        const res = await api.analyzeField(f.id, { use_cellpose: useCellpose });
        setFields((prev) => prev.map((item) => (item.id === res.field.id ? res.field : item)));
        if (f.id === activeFieldId) setCells(res.cells);
      }
      notify(`Batch complete: analyzed ${fields.length} fields`);
    } catch (e) {
      notify(`Batch error: ${String(e)}`);
    } finally {
      setAnalyzing(false);
      setBatchProgress(null);
    }
  };

  const handleSaveCell = async (cellId: number, labels: string[]) => {
    try {
      const res = await api.updateCell(cellId, labels, true);
      setCells((prev) => prev.map((c) => (c.id === cellId ? res.cell : c)));
      setFields((prev) => prev.map((f) => (f.id === res.field.id ? res.field : f)));
      setInspectCell(null);
      notify(`Saved marker #${res.cell.cell_index}`);
    } catch (e) {
      setInspectCell(null);
      if (activeFieldId) await loadField(activeFieldId);
      notify("Markers were refreshed from the server — please click the cell again to save.");
    }
  };

  const handleDeleteCell = async (cellId: number) => {
    try {
      const res = await api.deleteCell(cellId);
      setCells((prev) => prev.filter((c) => c.id !== cellId));
      setFields((prev) => prev.map((f) => (f.id === res.field.id ? res.field : f)));
      setInspectCell(null);
      notify("Removed marker");
    } catch (e) {
      setInspectCell(null);
      if (activeFieldId) await loadField(activeFieldId);
      notify("Markers were refreshed from the server.");
    }
  };

  const handleAddManualCell = async (cx: number, cy: number) => {
    if (!activeField) return;
    try {
      const res = await api.addManualCell(
        activeField.id,
        cx,
        cy,
        addMarkerLabels.length ? addMarkerLabels : ["normal", "size_normal"],
        (activeField.median_diameter_px || 18) / 2
      );
      setCells((prev) => [...prev, res.cell]);
      setFields((prev) => prev.map((f) => (f.id === res.field.id ? res.field : f)));
    } catch (e) {
      notify(`Failed to add marker: ${String(e)}`);
    }
  };

  const handleFinetune = async () => {
    setFinetuning(true);
    try {
      const res = await api.finetuneModel();
      if (res.status === "trained") {
        notify(`Model fine-tuned on ${res.sample_count} cells (${res.device}, loss ${res.final_loss})`);
      } else {
        notify(res.message || "Need more verified cells");
      }
    } catch (e) {
      notify(`Fine-tune error: ${String(e)}`);
    } finally {
      setFinetuning(false);
    }
  };

  const handleResetModel = async () => {
    try {
      const res = await api.resetModel();
      notify(res.message);
    } catch (e) {
      notify(`Reset error: ${String(e)}`);
    }
  };

  return (
    <div className="h-screen w-screen flex flex-col bg-slate-950 text-slate-100 overflow-hidden">
      {/* Header */}
      <header className="h-12 px-4 bg-slate-900 border-b border-slate-800 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2.5">
          <Microscope className="w-5 h-5 text-cyan-400" />
          <span className="font-bold text-sm tracking-tight">Project Imager</span>
          <span className="text-xs text-slate-500 hidden sm:inline">
            RBC Hemocytometer Detection • Multi-Label Morphology • ImageJ Counter
          </span>
        </div>

        <div className="flex items-center gap-2">
          {/* Quick Panel Show/Hide Toggles */}
          <div className="flex items-center gap-1 bg-slate-950/70 p-0.5 rounded border border-slate-800">
            <button
              onClick={() => setShowLeft((v) => !v)}
              className={`p-1 rounded transition ${showLeft ? "bg-cyan-600/30 text-cyan-300" : "text-slate-500 hover:text-slate-300"}`}
              title="Toggle Left Replicates & Fields Panel"
            >
              <PanelLeft className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => setShowBottom((v) => !v)}
              className={`p-1 rounded transition ${showBottom ? "bg-cyan-600/30 text-cyan-300" : "text-slate-500 hover:text-slate-300"}`}
              title="Toggle Bottom Replicate Summary Table"
            >
              <PanelBottom className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => setShowRight((v) => !v)}
              className={`p-1 rounded transition ${showRight ? "bg-cyan-600/30 text-cyan-300" : "text-slate-500 hover:text-slate-300"}`}
              title="Toggle Right Filter & Color Studio Panel"
            >
              <PanelRight className="w-3.5 h-3.5" />
            </button>
          </div>
          <span className="text-[11px] px-2 py-1 rounded bg-slate-800 border border-slate-700 text-cyan-300 flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5" />
            {gpuLabel}
          </span>
          <button
            disabled={!activeReplicate || fields.length === 0}
            onClick={() => setShowExport(true)}
            className="px-3 py-1.5 rounded bg-cyan-600 hover:bg-cyan-500 disabled:opacity-40 text-xs font-semibold text-white flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            Export
          </button>
        </div>
      </header>

      {/* Workspace Body with Draggable / Resizable Splitters */}
      <div className="flex-1 flex min-h-0">
        {showLeft && (
          <>
            <div style={{ width: leftWidth }} className="shrink-0 h-full overflow-hidden">
              <Sidebar
                replicates={replicates}
                activeReplicate={activeReplicate}
                fields={fields}
                activeFieldId={activeFieldId}
                analyzing={analyzing}
                batchProgress={batchProgress}
                useCellpose={useCellpose}
                onToggleCellpose={setUseCellpose}
                onSelectReplicate={loadReplicate}
                onCreateReplicate={handleCreateReplicate}
                onDeleteReplicate={handleDeleteReplicate}
                onUploadFiles={handleUploadFiles}
                onSelectField={loadField}
                onDeleteField={handleDeleteField}
                onAnalyzeCurrent={handleAnalyzeCurrent}
                onAnalyzeAll={handleAnalyzeAll}
              />
            </div>
            <div
              onMouseDown={(e) => startResize("left", e)}
              className="w-1.5 shrink-0 cursor-col-resize bg-slate-800/70 hover:bg-cyan-500/80 transition-colors"
              title="Drag to resize left panel"
            />
          </>
        )}

        <div className="flex-1 flex flex-col min-w-0 min-h-0">
          <CanvasViewer
            field={activeField}
            cells={cells}
            categories={categories}
            colors={colors}
            activeFilters={activeFilters}
            filterMode={filterMode}
            overlayStyle={overlayStyle}
            markerScale={markerScale}
            showLabels={showLabels}
            showGrid={showGrid}
            tool={tool}
            addMarkerLabels={addMarkerLabels}
            onToolChange={setTool}
            onShowGridChange={setShowGrid}
            onToggleAddMarkerLabel={(id) =>
              setAddMarkerLabels((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
            }
            onSetAddMarkerLabels={setAddMarkerLabels}
            onSaveGrid={handleSaveGrid}
            onSelectCell={setInspectCell}
            onAddManualCell={handleAddManualCell}
            onQuickDeleteCell={handleDeleteCell}
            onQuickRelabelCell={handleSaveCell}
          />
          {showBottom ? (
            <>
              <div
                onMouseDown={(e) => startResize("bottom", e)}
                className="h-1.5 shrink-0 cursor-row-resize bg-slate-800/70 hover:bg-cyan-500/80 transition-colors"
                title="Drag to resize summary table"
              />
              <div style={{ height: bottomHeight }} className="shrink-0 overflow-hidden">
                <SummaryTable
                  replicate={activeReplicate}
                  fields={fields}
                  categories={categories}
                  activeFieldId={activeFieldId}
                  activeFilters={activeFilters}
                  onSelectField={loadField}
                />
              </div>
            </>
          ) : (
            <button
              onClick={() => setShowBottom(true)}
              className="h-6 shrink-0 bg-slate-900 hover:bg-slate-800 border-t border-slate-800 text-[11px] text-cyan-300 font-medium flex items-center justify-center gap-1"
            >
              ▲ Show Summary Table
            </button>
          )}
        </div>

        {showRight && (
          <>
            <div
              onMouseDown={(e) => startResize("right", e)}
              className="w-1.5 shrink-0 cursor-col-resize bg-slate-800/70 hover:bg-cyan-500/80 transition-colors"
              title="Drag to resize right panel"
            />
            <div style={{ width: rightWidth }} className="shrink-0 h-full overflow-hidden">
              <ColorFilterPanel
                categories={categories}
                colors={colors}
                activeFilters={activeFilters}
                filterMode={filterMode}
                overlayStyle={overlayStyle}
                markerScale={markerScale}
                showLabels={showLabels}
                tool={tool}
                addMarkerLabels={addMarkerLabels}
                counts={activeField?.counts || {}}
                visibleCount={visibleCount}
                totalCount={inRoiCells.length}
                colorMode={colorMode}
                finetuning={finetuning}
                onColorModeChange={(mode) => {
                  setColorMode(mode);
                  if (mode === "group") {
                    const next: Record<string, string> = {};
                    for (const c of categories) {
                      next[c.id] = GROUP_COLORS_MAP[c.group] || c.default_color;
                    }
                    setColors(next);
                  } else {
                    setColors(defaultColors);
                  }
                }}
                onGroupColorChange={(group, hex) => {
                  setColors((prev) => {
                    const next = { ...prev };
                    for (const c of categories) {
                      if (c.group === group) next[c.id] = hex;
                    }
                    return next;
                  });
                }}
                onColorChange={(id, hex) => {
                  if (colorMode === "group") {
                    const cat = categories.find((c) => c.id === id);
                    if (cat) {
                      setColors((prev) => {
                        const next = { ...prev };
                        for (const c of categories) {
                          if (c.group === cat.group) next[c.id] = hex;
                        }
                        return next;
                      });
                      return;
                    }
                  }
                  setColors((prev) => ({ ...prev, [id]: hex }));
                }}
                onResetColors={() => {
                  setColorMode("individual");
                  setColors(defaultColors);
                }}
                onToggleFilter={(id) =>
                  setActiveFilters((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
                }
                onOnlyFilter={(id) => setActiveFilters([id])}
                onAbnormalOnly={() =>
                  setActiveFilters([
                    "target_cell",
                    "teardrop_cell",
                    "pencil_shape",
                    "smaller_than_normal",
                    "larger_than_normal",
                    "broken",
                    "spikey",
                    "damaged",
                  ])
                }
                onClearFilters={() => setActiveFilters([])}
                onFilterModeChange={setFilterMode}
                onOverlayStyleChange={setOverlayStyle}
                onMarkerScaleChange={setMarkerScale}
                onShowLabelsChange={setShowLabels}
                onToggleAddMarkerLabel={(id) =>
                  setAddMarkerLabels((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
                }
                onFinetune={handleFinetune}
                onResetModel={handleResetModel}
              />
            </div>
          </>
        )}
      </div>

      {inspectCell && (
        <CellInspectModal
          cell={inspectCell}
          categories={categories}
          colors={colors}
          onClose={() => setInspectCell(null)}
          onSave={handleSaveCell}
          onDelete={handleDeleteCell}
        />
      )}

      {showExport && activeReplicate && (
        <ExportModal
          replicateId={activeReplicate.id}
          replicateName={activeReplicate.name}
          categories={categories}
          colors={colors}
          activeFilters={activeFilters}
          filterMode={filterMode}
          overlayStyle={overlayStyle}
          showLabels={showLabels}
          onClose={() => setShowExport(false)}
          onExport={(opts) =>
            api.exportReport({
              replicate_id: activeReplicate.id,
              ...opts,
              colors,
              filter_mode: filterMode,
              overlay_style: overlayStyle,
              show_labels: showLabels,
              show_grid: showGrid,
              marker_scale: markerScale,
            })
          }
        />
      )}

      {toast && (
        <div className="fixed bottom-4 right-4 z-50 bg-slate-800 border border-cyan-500/60 text-cyan-100 text-xs px-3.5 py-2 rounded-lg shadow-xl">
          {toast}
        </div>
      )}
    </div>
  );
}
