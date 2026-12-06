import React, { useEffect, useRef, useState } from "react";
import { AlertTriangle, Check, Cloud, CloudOff, Cpu, Download, Loader2, Monitor, PanelBottom, PanelLeft, PanelRight, RefreshCw, Save, Undo2 } from "lucide-react";
import { api, type DuplicateMatch } from "./api";
import {
  deleteVaultSnapshot,
  listVaultSnapshots,
  normalizeReplicateKey,
  putVaultSnapshot,
  updateVaultBootId,
} from "./localVault";
import { detectBrowserGpuSupport, runBrowserRbcDetector } from "./ml/browserDetector";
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
  CropMode,
  CropRect,
  FieldItem,
  FilterMode,
  GridROI,
  MLTrainingStats,
  OverlayStyle,
  Replicate,
  SensitivityMode,
  ThemeMode,
  VerifiedFilter,
} from "./types";

const DEFAULT_CATEGORIES: CategoryMeta[] = [
  { id: "normal", label: "Total Red Blood Cells", group: "baseline", group_label: "Baseline", default_color: "#ffffff" },
  { id: "abnormal_cells", label: "Abnormal Cells", group: "baseline", group_label: "Baseline", default_color: "#ec4899" },
  { id: "target_cell", label: "Target Cell", group: "cell_shape", group_label: "Cell Shape", default_color: "#ef4444" },
  { id: "teardrop_cell", label: "Teardrop Cell", group: "cell_shape", group_label: "Cell Shape", default_color: "#f97316" },
  { id: "pencil_shape", label: "Pencil Shape", group: "cell_shape", group_label: "Cell Shape", default_color: "#f43f5e" },
  { id: "smaller_than_normal", label: "Smaller than Normal", group: "size_variation", group_label: "Size Variation", default_color: "#facc15" },
  { id: "size_normal", label: "Normal (Size)", group: "size_variation", group_label: "Size Variation", default_color: "#4ade80" },
  { id: "larger_than_normal", label: "Larger than normal", group: "size_variation", group_label: "Size Variation", default_color: "#fb923c" },
  { id: "broken", label: "Broken", group: "membrane_condition", group_label: "Membrane Condition", default_color: "#3b82f6" },
  { id: "spikey", label: "Spikey", group: "membrane_condition", group_label: "Membrane Condition", default_color: "#06b6d4" },
  { id: "damaged", label: "Damaged", group: "membrane_condition", group_label: "Membrane Condition", default_color: "#8b5cf6" },
];

const GROUP_COLORS_MAP: Record<string, string> = {
  baseline: "#ffffff",
  cell_shape: "#dc2626",
  size_variation: "#facc15",
  membrane_condition: "#2563eb",
};

const INDIVIDUAL_COLORS: Record<string, string> = Object.fromEntries(
  DEFAULT_CATEGORIES.map((c) => [c.id, c.default_color])
);

const INITIAL_COLORS: Record<string, string> = { ...INDIVIDUAL_COLORS };

const STORAGE_KEYS = {
  theme: "project_imager_theme_v1",
  colors: "project_imager_colors_v5",
  colorMode: "project_imager_color_mode_v1",
  overlayStyle: "project_imager_overlay_style_v1",
  markerScale: "project_imager_marker_scale_v1",
  showLabels: "project_imager_show_labels_v1",
  showGrid: "project_imager_show_grid_v1",
  showScaleBar: "project_imager_show_scale_bar_v1",
  scaleBarUm: "project_imager_scale_bar_um_v1",
  scaleBarColor: "project_imager_scale_bar_color_v1",
  sensitivity: "project_imager_sensitivity_v1",
  sizeTolerance: "project_imager_size_tol_v1",
  lastReplicateName: "project_imager_last_rep_v1",
  lastFieldName: "project_imager_last_field_v1",
} as const;

function loadStoredJson<T>(key: string, fallback: T): T {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

export default function App() {
  const [theme, setTheme] = useState<ThemeMode>(() =>
    loadStoredJson<ThemeMode>(STORAGE_KEYS.theme, "noir-pink")
  );
  const [gpuLabel, setGpuLabel] = useState("Backend starting...");
  const [hwTooltip, setHwTooltip] = useState("Auto-adapts to your PC's GPU VRAM, RAM, and CPU cores");
  const [categories, setCategories] = useState<CategoryMeta[]>(DEFAULT_CATEGORIES);
  const [, setDefaultColors] = useState<Record<string, string>>(INITIAL_COLORS);
  const [colors, setColors] = useState<Record<string, string>>(() => ({
    ...INITIAL_COLORS,
    ...loadStoredJson<Record<string, string>>(STORAGE_KEYS.colors, {}),
  }));
  const [colorMode, setColorMode] = useState<"individual" | "group">(() =>
    loadStoredJson<"individual" | "group">(STORAGE_KEYS.colorMode, "individual")
  );

  const [replicates, setReplicates] = useState<Replicate[]>([]);
  const [activeReplicate, setActiveReplicate] = useState<Replicate | null>(null);
  const [fields, setFields] = useState<FieldItem[]>([]);
  const [activeFieldId, setActiveFieldId] = useState<number | null>(null);
  const [cells, setCells] = useState<CellItem[]>([]);

  // Layer-visibility checkboxes: all categories start CHECKED (visible); uncheck any category to hide it!
  const [activeFilters, setActiveFilters] = useState<string[]>(() => DEFAULT_CATEGORIES.map((c) => c.id));
  const [filterMode, setFilterMode] = useState<FilterMode>("any");
  const [verifiedFilter, setVerifiedFilter] = useState<VerifiedFilter>("all");
  const [sensitivity, setSensitivity] = useState<SensitivityMode>(() =>
    loadStoredJson<SensitivityMode>(STORAGE_KEYS.sensitivity, "balanced")
  );
  const [sizeTolerance, setSizeTolerance] = useState<number>(() =>
    loadStoredJson<number>(STORAGE_KEYS.sizeTolerance, 0.18)
  );
  const [reclassifying, setReclassifying] = useState(false);
  const [mlStats, setMlStats] = useState<MLTrainingStats | null>(null);
  const [updatingApp, setUpdatingApp] = useState(false);
  const [updateAvailable, setUpdateAvailable] = useState<number>(0);
  const [overlayStyle, setOverlayStyle] = useState<OverlayStyle>(() =>
    loadStoredJson<OverlayStyle>(STORAGE_KEYS.overlayStyle, "imagej_dot")
  );
  const [markerScale, setMarkerScale] = useState<number>(() =>
    loadStoredJson<number>(STORAGE_KEYS.markerScale, 1.0)
  );
  const [showLabels, setShowLabels] = useState<boolean>(() =>
    loadStoredJson<boolean>(STORAGE_KEYS.showLabels, true)
  );
  const [showGrid, setShowGrid] = useState<boolean>(() =>
    loadStoredJson<boolean>(STORAGE_KEYS.showGrid, true)
  );
  const [showScaleBar, setShowScaleBar] = useState<boolean>(() =>
    loadStoredJson<boolean>(STORAGE_KEYS.showScaleBar, true)
  );
  const [scaleBarUm, setScaleBarUm] = useState<number>(() =>
    loadStoredJson<number>(STORAGE_KEYS.scaleBarUm, 10)
  );
  const [scaleBarColor, setScaleBarColor] = useState<string>(() =>
    loadStoredJson<string>(STORAGE_KEYS.scaleBarColor, "#ffffff")
  );
  const [cropMode, setCropMode] = useState<CropMode>("none");
  const [cropRect, setCropRect] = useState<CropRect>({ x: 0.15, y: 0.15, width: 0.7, height: 0.7 });
  const [tool, setTool] = useState<CanvasTool>("select");
  const [addMarkerLabels, setAddMarkerLabels] = useState<string[]>(["normal", "size_normal"]);
  const [useCellpose, setUseCellpose] = useState(true);
  const [useBrowserGpu, setUseBrowserGpu] = useState(false);
  const [browserGpuLabel, setBrowserGpuLabel] = useState("Checking...");

  const [analyzing, setAnalyzing] = useState(false);
  const [savingPersistent, setSavingPersistent] = useState(false);
  const [saveStatus, setSaveStatus] = useState<"idle" | "saving" | "saved" | "unsaved">("idle");
  const [lastSavedAt, setLastSavedAt] = useState<string | null>(null);
  const [cloudSyncEnabled, setCloudSyncEnabled] = useState<boolean>(false);
  const [restoringVault, setRestoringVault] = useState<boolean>(false);
  const serverBootIdRef = useRef<string>("unknown");
  const autoVaultTimerRef = useRef<number | null>(null);
  const lastVaultAtRef = useRef<number>(0);
  const [scanningDuplicates, setScanningDuplicates] = useState(false);
  const [duplicateMatches, setDuplicateMatches] = useState<DuplicateMatch[] | null>(null);
  const [batchProgress, setBatchProgress] = useState<string | null>(null);
  const [activityProgress, setActivityProgress] = useState<{ label: string; percent: number | null } | null>(null);
  const [activityElapsed, setActivityElapsed] = useState(0);
  const [bootLoading, setBootLoading] = useState(true);
  const [finetuning, setFinetuning] = useState(false);
  const [inspectCell, setInspectCell] = useState<CellItem | null>(null);
  const [showExport, setShowExport] = useState(false);
  const [pendingDelete, setPendingDelete] = useState<{
    type: "replicate" | "field" | "filtered_cells";
    id: number;
    name: string;
    confirmTarget: string;
    detail: string;
    cellIds?: number[];
    clearAll?: boolean;
  } | null>(null);
  const [deleteConfirmText, setDeleteConfirmText] = useState("");
  const [deleteConfirmChecked, setDeleteConfirmChecked] = useState(false);
  const [undoStack, setUndoStack] = useState<Record<number, CellItem[][]>>({});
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

  const persistColors = (next: Record<string, string>) => {
    try {
      window.localStorage.setItem(STORAGE_KEYS.colors, JSON.stringify(next));
    } catch {}
  };

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEYS.colorMode, JSON.stringify(colorMode));
    } catch {}
  }, [colorMode]);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEYS.overlayStyle, JSON.stringify(overlayStyle));
      window.localStorage.setItem(STORAGE_KEYS.markerScale, JSON.stringify(markerScale));
      window.localStorage.setItem(STORAGE_KEYS.showLabels, JSON.stringify(showLabels));
      window.localStorage.setItem(STORAGE_KEYS.showGrid, JSON.stringify(showGrid));
      window.localStorage.setItem(STORAGE_KEYS.showScaleBar, JSON.stringify(showScaleBar));
      window.localStorage.setItem(STORAGE_KEYS.scaleBarUm, JSON.stringify(scaleBarUm));
      window.localStorage.setItem(STORAGE_KEYS.scaleBarColor, JSON.stringify(scaleBarColor));
    } catch {}
  }, [overlayStyle, markerScale, showLabels, showGrid, showScaleBar, scaleBarUm, scaleBarColor]);

  // Apply 3-mode theme (Noir Pink / Blossom Light / System Default) to <html>
  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEYS.theme, JSON.stringify(theme));
    } catch {}
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const apply = () => {
      if (theme === "system") {
        document.documentElement.dataset.theme = mq.matches ? "system-dark" : "system-light";
      } else {
        document.documentElement.dataset.theme = theme;
      }
    };
    apply();
    mq.addEventListener("change", apply);
    return () => mq.removeEventListener("change", apply);
  }, [theme]);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEYS.sensitivity, JSON.stringify(sensitivity));
      window.localStorage.setItem(STORAGE_KEYS.sizeTolerance, JSON.stringify(sizeTolerance));
    } catch {}
  }, [sensitivity, sizeTolerance]);

  const refreshMlStats = async () => {
    try {
      const s = await api.mlStats();
      setMlStats(s);
    } catch {}
  };

  const snapshotReplicateToVault = async (
    repId: number,
    repName: string,
    overrideSavedAt?: string,
    silent = false
  ): Promise<boolean> => {
    try {
      const [det, blob] = await Promise.all([
        api.getReplicate(repId),
        api.fetchReplicateBackupBlob(repId),
      ]);
      const totalCells = det.fields.reduce((acc, f) => acc + (f.total_rbcs || 0), 0);
      const savedAt = overrideSavedAt || det.replicate.updated_at || new Date().toISOString();
      await putVaultSnapshot({
        nameKey: normalizeReplicateKey(det.replicate.name || repName),
        replicateName: det.replicate.name || repName,
        savedAt,
        serverBootId: serverBootIdRef.current,
        fieldCount: det.fields.length,
        totalCells,
        zipBlob: blob,
      });
      lastVaultAtRef.current = Date.now();
      if (!silent) {
        setSaveStatus("saved");
        setLastSavedAt(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }));
      }
      return true;
    } catch {
      return false;
    }
  };

  const scheduleAutoVaultSave = (rep?: Replicate | null) => {
    const target = rep || activeReplicate;
    if (!target) return;
    setSaveStatus("unsaved");
    if (autoVaultTimerRef.current !== null) {
      window.clearTimeout(autoVaultTimerRef.current);
    }
    const repId = target.id;
    const repName = target.name;
    autoVaultTimerRef.current = window.setTimeout(async () => {
      autoVaultTimerRef.current = null;
      if (cloudSyncEnabled) {
        // Fast cloud auto-save (~0.4s) without blocking on a 20MB zip download every click
        setSaveStatus("saving");
        try {
          const saved = await api.saveReplicatePersistent(repId);
          if (saved.server_boot_id) serverBootIdRef.current = saved.server_boot_id;
          setSaveStatus(saved.cloud_synced ? "saved" : "unsaved");
          if (saved.cloud_synced) {
            setLastSavedAt(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }));
          }
          // Silently refresh Browser Vault zip in the background at most every 30s
          if (Date.now() - lastVaultAtRef.current > 30000) {
            void snapshotReplicateToVault(repId, repName, saved.updated_at, true);
          }
        } catch {
          setSaveStatus("unsaved");
        }
      } else {
        setSaveStatus("saving");
        const ok = await snapshotReplicateToVault(repId, repName);
        if (!ok) {
          setSaveStatus("unsaved");
        }
      }
    }, 1800);
  };

  useEffect(() => {
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      if (savingPersistent || saveStatus === "saving") {
        e.preventDefault();
        e.returnValue = "";
      }
    };
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => window.removeEventListener("beforeunload", onBeforeUnload);
  }, [savingPersistent, saveStatus]);

  useEffect(() => {
    if (initRan.current) return;
    initRan.current = true;
    (async () => {
      setBootLoading(true);
      setActivityProgress({ label: "Connecting to server & loading datasets...", percent: 25 });
      try {
        const [h, gpuCap] = await Promise.all([api.health(), detectBrowserGpuSupport()]);
        setActivityProgress({ label: "Loading replicates...", percent: 60 });
        setBrowserGpuLabel(gpuCap.label);
        const bootId = h.persistence?.server_boot_id || "unknown";
        serverBootIdRef.current = bootId;
        setCloudSyncEnabled(Boolean(h.persistence?.cloud_sync_enabled));
        const hw = h.hardware;
        if (hw) {
          const ramTxt = `${hw.ram_total_gb}GB RAM`;
          setGpuLabel(
            h.gpu.cuda_available
              ? `${h.gpu.device_name.replace("NVIDIA GeForce ", "")} • ${ramTxt}`
              : `${hw.profile_label} • ${ramTxt}`
          );
          setHwTooltip(
            `Profile: ${hw.profile_label} | RAM: ${hw.ram_available_gb}/${hw.ram_total_gb} GB | CPU: ${hw.cpu_cores} cores | ` +
              (h.gpu.cuda_available ? `GPU: ${h.gpu.device_name} (${hw.vram_gb} GB VRAM) | ` : "") +
              `Cellpose max: ${hw.cellpose_max_dim}px | CNN batch: ${hw.cnn_batch_size} | ONNX threads: ${hw.onnx_threads}`
          );
          setUseCellpose(hw.recommend_cellpose);
          setUseBrowserGpu(hw.recommend_browser_gpu && (gpuCap.webgpu || gpuCap.webgl));
        } else {
          setGpuLabel(h.gpu.cuda_available ? `CUDA: ${h.gpu.device_name}` : `Cloud CPU • ${gpuCap.label}`);
          if (!h.gpu.cuda_available && (gpuCap.webgpu || gpuCap.webgl)) {
            setUseBrowserGpu(true);
          }
        }
        setCategories(h.categories);
        setDefaultColors(INDIVIDUAL_COLORS);
        // Keep distinct individual colors unless user saved custom overrides
        setColors((prev) => ({ ...INDIVIDUAL_COLORS, ...prev }));
        refreshMlStats();

        let { replicates: reps } = await api.listReplicates();

        // Auto-restore any labmate progress from Browser IndexedDB Vault if server restarted/wiped!
        const vaultSnaps = await listVaultSnapshots();
        if (vaultSnaps.length > 0) {
          const serverByKey = new Map(reps.map((r) => [normalizeReplicateKey(r.name), r]));
          const toRestore = vaultSnaps.filter((snap) => {
            const srv = serverByKey.get(snap.nameKey);
            if (!srv) return true; // Replicate was lost on server restart!
            if (snap.serverBootId === bootId) return false; // Same live server boot -> server is already current
            const srvUpdated = srv.updated_at || "";
            if (!srvUpdated) return true;
            return snap.savedAt > srvUpdated;
          });
          if (toRestore.length > 0) {
            setRestoringVault(true);
            const restoredNames: string[] = [];
            for (let ri = 0; ri < toRestore.length; ri++) {
              const snap = toRestore[ri];
              setActivityProgress({
                label: `Restoring ${snap.replicateName} (${ri + 1}/${toRestore.length})...`,
                percent: Math.round(((ri + 0.5) / toRestore.length) * 100),
              });
              try {
                await api.restoreReplicateSnapshot(snap.zipBlob, `${snap.replicateName}.zip`, true);
                await updateVaultBootId(snap.nameKey, bootId);
                restoredNames.push(snap.replicateName);
              } catch {
                // Continue restoring other replicates even if one fails
              }
            }
            setRestoringVault(false);
            if (restoredNames.length > 0) {
              const refreshed = await api.listReplicates();
              reps = refreshed.replicates;
              setSaveStatus("saved");
              notify(`Restored saved progress (${restoredNames.join(", ")}) automatically!`);
            }
          } else {
            // Keep vault boot IDs aligned with the current live server
            for (const snap of vaultSnaps) {
              if (snap.serverBootId !== bootId) {
                updateVaultBootId(snap.nameKey, bootId);
              }
            }
          }
        }

        if (reps.length === 0) {
          const { replicate } = await api.createReplicate("REPLICATE 1", 4, 4);
          setReplicates([{ ...replicate, field_count: 0 }]);
          setActiveReplicate(replicate);
        } else {
          setReplicates(reps);
          // Remember the exact replicate & field the labmate was working on before refresh!
          const lastRepName = loadStoredJson<string | null>(STORAGE_KEYS.lastReplicateName, null);
          const lastFieldName = loadStoredJson<string | null>(STORAGE_KEYS.lastFieldName, null);
          const matchedRep = lastRepName
            ? reps.find((r) => normalizeReplicateKey(r.name) === normalizeReplicateKey(lastRepName))
            : null;
          const targetRep = matchedRep || reps[0];
          await loadReplicate(targetRep.id, undefined, lastFieldName || undefined);
        }
      } catch (e) {
        notify(`Backend offline: ${String(e)}`);
      } finally {
        setBootLoading(false);
        setActivityProgress(null);
      }
    })();
  }, []);

  const loadReplicate = async (repId: number, selectFieldId?: number, selectFieldName?: string) => {
    const res = await api.getReplicate(repId);
    setActiveReplicate(res.replicate);
    setFields(res.fields);
    try {
      window.localStorage.setItem(STORAGE_KEYS.lastReplicateName, JSON.stringify(res.replicate.name));
    } catch {}
    if (res.fields.length > 0) {
      let targetId = res.fields[0].id;
      if (selectFieldId && res.fields.some((f) => f.id === selectFieldId)) {
        targetId = selectFieldId;
      } else if (selectFieldName) {
        const byName = res.fields.find((f) => f.name.trim().toLowerCase() === selectFieldName.trim().toLowerCase());
        if (byName) targetId = byName.id;
      }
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
      try {
        window.localStorage.setItem(STORAGE_KEYS.lastFieldName, JSON.stringify(res.field.name));
      } catch {}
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
  // Automatic Neubauer hemocytometer calibration: each 1x1 sub-square = 50 µm (4x4 = 200 µm)
  const pxPerUm = (() => {
    if (!activeField || !activeField.grid_roi) return 2.8;
    const gridWpx = activeField.grid_roi.width * activeField.width;
    const gridUm = Math.max(1, activeField.grid_cols) * 50.0;
    const val = gridWpx / gridUm;
    return val > 0.2 && val < 50 ? val : 2.8;
  })();
  const inRoiCells = cells.filter((c) => c.in_roi);
  const matchingInRoiCells = inRoiCells.filter((c) => {
    if (verifiedFilter === "verified" && !c.is_verified) return false;
    if (verifiedFilter === "unverified" && c.is_verified) return false;
    if (activeFilters.length === 0) return false;
    const abnLabels = c.labels.filter((l) => l !== "normal" && l !== "size_normal");
    const isAbnormal = abnLabels.length > 0;
    if (!isAbnormal) {
      return activeFilters.includes("normal");
    }
    const abnSet = new Set<string>([...abnLabels, "abnormal_cells"]);
    const checkedAbn = activeFilters.filter((f) => f !== "normal" && f !== "size_normal");
    if (checkedAbn.length === 0) return false;
    return filterMode === "all"
      ? checkedAbn.every((f) => abnSet.has(f))
      : checkedAbn.some((f) => abnSet.has(f));
  });
  const visibleCount = matchingInRoiCells.length;

  const pushUndoSnapshot = (fieldId: number, snapshot: CellItem[]) => {
    setUndoStack((prev) => {
      const list = prev[fieldId] || [];
      return { ...prev, [fieldId]: [...list.slice(-14), snapshot] };
    });
  };

  const handleUndoCells = async () => {
    if (!activeField) return;
    const stack = undoStack[activeField.id] || [];
    if (stack.length === 0) return;
    const prevSnapshot = stack[stack.length - 1];
    setUndoStack((prev) => ({ ...prev, [activeField.id]: stack.slice(0, -1) }));
    try {
      const res = await api.restoreCells(activeField.id, prevSnapshot);
      setCells(res.cells);
      setFields((prev) => prev.map((f) => (f.id === res.field.id ? res.field : f)));
      scheduleAutoVaultSave();
      notify(`Undid change — restored ${res.field.total_rbcs} RBCs in ${activeField.name}`);
    } catch (e) {
      notify(`Undo failed: ${String(e)}`);
    }
  };

  // Support Ctrl+Z (Undo) and Ctrl+S (Save Progress) keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        if (activeReplicate && !savingPersistent) {
          handleSaveCurrentReplicate();
        }
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !e.shiftKey) {
        if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
        if (activeField && (undoStack[activeField.id]?.length || 0) > 0) {
          e.preventDefault();
          handleUndoCells();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeField?.id, activeReplicate?.id, savingPersistent, undoStack]);

  const handleCreateReplicate = async (name: string) => {
    const { replicate } = await api.createReplicate(name, 4, 4);
    await refreshReplicates();
    setActiveReplicate(replicate);
    setFields([]);
    setActiveFieldId(null);
    setCells([]);
    try {
      window.localStorage.setItem(STORAGE_KEYS.lastReplicateName, JSON.stringify(replicate.name));
    } catch {}
    scheduleAutoVaultSave(replicate);
  };

  const handleRenameReplicate = async (id: number, name: string) => {
    try {
      const oldName = replicates.find((r) => r.id === id)?.name;
      const { replicate } = await api.renameReplicate(id, name);
      setReplicates((prev) => prev.map((r) => (r.id === id ? { ...r, name: replicate.name } : r)));
      if (activeReplicate?.id === id) {
        setActiveReplicate(replicate);
        try {
          window.localStorage.setItem(STORAGE_KEYS.lastReplicateName, JSON.stringify(replicate.name));
        } catch {}
      }
      if (oldName && normalizeReplicateKey(oldName) !== normalizeReplicateKey(replicate.name)) {
        await deleteVaultSnapshot(oldName);
      }
      scheduleAutoVaultSave(replicate);
      notify(`Renamed replicate to "${replicate.name}"`);
    } catch (e) {
      notify(`Rename failed: ${String(e)}`);
    }
  };

  const handleRenameField = async (id: number, name: string) => {
    try {
      const { field } = await api.renameField(id, name);
      setFields((prev) => prev.map((f) => (f.id === id ? field : f)));
      if (activeFieldId === id) {
        try {
          window.localStorage.setItem(STORAGE_KEYS.lastFieldName, JSON.stringify(field.name));
        } catch {}
      }
      scheduleAutoVaultSave();
      notify(`Renamed field to "${field.name}"`);
    } catch (e) {
      notify(`Rename failed: ${String(e)}`);
    }
  };

  const handleSaveCurrentReplicate = async () => {
    if (!activeReplicate) return;
    if (autoVaultTimerRef.current !== null) {
      window.clearTimeout(autoVaultTimerRef.current);
      autoVaultTimerRef.current = null;
    }
    setSavingPersistent(true);
    setSaveStatus("saving");
    try {
      const saved = await api.saveReplicatePersistent(activeReplicate.id);
      if (saved.server_boot_id) serverBootIdRef.current = saved.server_boot_id;
      await refreshReplicates();
      const cellsLabel = saved.cells_saved != null ? `, ${saved.cells_saved} RBCs` : "";
      if (saved.cloud_synced) {
        setSaveStatus("saved");
        setLastSavedAt(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }));
        notify(`Saved to Cloud (${saved.fields_saved} fields${cellsLabel})`);
        // Refresh Browser Vault backup silently in background so Save finishes in <1s!
        void snapshotReplicateToVault(activeReplicate.id, activeReplicate.name, saved.updated_at, true);
      } else {
        const vaultOk = await snapshotReplicateToVault(activeReplicate.id, activeReplicate.name, saved.updated_at);
        if (vaultOk) {
          setSaveStatus("saved");
          setLastSavedAt(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }));
          notify(`Saved to Server + Browser Vault (${saved.fields_saved} fields${cellsLabel}) — safe across refreshes!`);
        } else {
          setSaveStatus("unsaved");
          notify(saved.message);
        }
      }
    } catch (e) {
      setSaveStatus("unsaved");
      notify(`Save failed: ${String(e)}`);
    } finally {
      setSavingPersistent(false);
    }
  };

  const handleSavePersistent = async (rows: number, cols: number, roi: GridROI) => {
    if (!activeReplicate) return;
    if (autoVaultTimerRef.current !== null) {
      window.clearTimeout(autoVaultTimerRef.current);
      autoVaultTimerRef.current = null;
    }
    setSavingPersistent(true);
    setSaveStatus("saving");
    try {
      if (activeField) {
        const res = await api.updateGrid(activeField.id, rows, cols, roi, false);
        setFields((prev) => prev.map((f) => (f.id === res.field.id ? res.field : f)));
        setCells(res.cells);
      }
      const saved = await api.saveReplicatePersistent(activeReplicate.id);
      if (saved.server_boot_id) serverBootIdRef.current = saved.server_boot_id;
      await refreshReplicates();
      const cellsLabel = saved.cells_saved != null ? `, ${saved.cells_saved} RBCs` : "";
      if (saved.cloud_synced) {
        setSaveStatus("saved");
        setLastSavedAt(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }));
        notify(`Saved to Cloud (${saved.fields_saved} fields${cellsLabel})`);
        // Refresh Browser Vault backup silently in background so Save finishes in <1s!
        void snapshotReplicateToVault(activeReplicate.id, activeReplicate.name, saved.updated_at, true);
      } else {
        const vaultOk = await snapshotReplicateToVault(activeReplicate.id, activeReplicate.name, saved.updated_at);
        if (vaultOk) {
          setSaveStatus("saved");
          setLastSavedAt(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }));
          notify(`Saved to Server + Browser Vault (${saved.fields_saved} fields${cellsLabel}) — safe across refreshes!`);
        } else {
          setSaveStatus("unsaved");
          notify(saved.message);
        }
      }
    } catch (e) {
      setSaveStatus("unsaved");
      notify(`Save failed: ${String(e)}`);
    } finally {
      setSavingPersistent(false);
    }
  };

  const handleScanDuplicates = async () => {
    if (!activeReplicate) return;
    setScanningDuplicates(true);
    try {
      const res = await api.scanDuplicates(activeReplicate.id, true);
      if (res.matches.length === 0) {
        notify(`All ${res.fields_scanned} fields are unique — no duplicates or overlapping captures!`);
      } else {
        setDuplicateMatches(res.matches);
      }
    } catch (e) {
      notify(`Duplicate scan failed: ${String(e)}`);
    } finally {
      setScanningDuplicates(false);
    }
  };

  const handleRemoveDuplicateField = async (fieldId: number) => {
    await handleDeleteField(fieldId);
    setDuplicateMatches((prev) => {
      if (!prev) return null;
      const next = prev.filter((m) => m.field_id !== fieldId && m.matched_field_id !== fieldId);
      return next.length > 0 ? next : null;
    });
  };

  const requestDeleteReplicate = (id: number) => {
    const rep = replicates.find((r) => r.id === id);
    const fCount = rep?.field_count ?? 0;
    const repName = rep?.name || `Replicate #${id}`;
    setDeleteConfirmText("");
    setDeleteConfirmChecked(false);
    setPendingDelete({
      type: "replicate",
      id,
      name: repName,
      confirmTarget: repName,
      detail: `This will permanently delete this replicate and all ${fCount} field image(s) and labeled RBCs inside it. Tip: Click "Save .zip" first if you want a backup.`,
    });
  };

  const requestDeleteField = (id: number) => {
    const fld = fields.find((f) => f.id === id);
    const rbcCount = fld?.total_rbcs ?? 0;
    const fldName = fld?.name || `Field #${id}`;
    setDeleteConfirmText("");
    setDeleteConfirmChecked(false);
    setPendingDelete({
      type: "field",
      id,
      name: fldName,
      confirmTarget: fldName,
      detail: `This will permanently delete "${fldName}" along with its grid alignment and ${rbcCount} labeled RBC(s). This action cannot be undone.`,
    });
  };

  const requestDeleteFilteredCells = () => {
    if (!activeField || matchingInRoiCells.length === 0) return;
    const isAllVisible = activeFilters.length >= categories.length && verifiedFilter === "all";
    const filterNames = !isAllVisible
      ? activeFilters.map((id) => categories.find((c) => c.id === id)?.label || id).join(", ")
      : "All Cells";
    setDeleteConfirmText("");
    setDeleteConfirmChecked(false);
    setPendingDelete({
      type: "filtered_cells",
      id: activeField.id,
      name: `${activeField.name} — ${filterNames} (${matchingInRoiCells.length} cells)`,
      confirmTarget: "CLEAR",
      detail: `Are you sure you want to permanently delete ${matchingInRoiCells.length} labeled cell(s) matching "${filterNames}" in ${activeField.name}? Only THIS field will be modified (other fields in this replicate will NOT be touched).`,
      cellIds: matchingInRoiCells.map((c) => c.id),
      clearAll: isAllVisible,
    });
  };

  const confirmPendingDelete = async () => {
    if (!pendingDelete) return;
    const target = pendingDelete;
    setPendingDelete(null);
    if (target.type === "replicate") {
      await handleDeleteReplicate(target.id);
    } else if (target.type === "field") {
      await handleDeleteField(target.id);
    } else if (target.type === "filtered_cells" && target.cellIds) {
      pushUndoSnapshot(target.id, cells);
      try {
        const res = await api.bulkDeleteCells(target.id, target.cellIds, Boolean(target.clearAll));
        setCells(res.cells);
        setFields((prev) => prev.map((f) => (f.id === res.field.id ? res.field : f)));
        scheduleAutoVaultSave();
        notify(`Deleted ${res.deleted_count} cell(s) from ${activeField?.name || "field"} — click Undo to restore`);
      } catch (e) {
        notify(`Delete failed: ${String(e)}`);
      }
    }
  };

  const handleDeleteReplicate = async (id: number) => {
    const targetName = replicates.find((r) => r.id === id)?.name;
    try {
      await api.deleteReplicate(id);
    } catch {
      // Already deleted on server — resync list below
    }
    if (targetName) {
      await deleteVaultSnapshot(targetName);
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
    const validExts = new Set([".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]);
    const imageFiles = files
      .filter((f) => {
        const dot = f.name.lastIndexOf(".");
        return dot >= 0 && validExts.has(f.name.slice(dot).toLowerCase());
      })
      .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" }));

    if (imageFiles.length === 0) {
      notify("No supported image files found (.jpg, .png, .tif, .bmp, .webp)");
      return;
    }

    setBatchProgress(`Uploading 0/${imageFiles.length} image(s)...`);
    setActivityProgress({ label: `Uploading 0/${imageFiles.length} image(s)...`, percent: 5 });
    try {
      let targetRep = activeReplicate;
      if (!targetRep) {
        const { replicate } = await api.createReplicate("REPLICATE 1", 4, 4);
        targetRep = replicate;
        setActiveReplicate(replicate);
      }

      // Chunked upload (3 images per request) with automatic retry so large folders never timeout or OOM Render!
      const CHUNK_SIZE = 3;
      let totalUploaded = 0;
      let firstNewId: number | undefined;
      const allDuplicates: DuplicateMatch[] = [];

      for (let i = 0; i < imageFiles.length; i += CHUNK_SIZE) {
        const chunk = imageFiles.slice(i, i + CHUNK_SIZE);
        const end = Math.min(i + chunk.length, imageFiles.length);
        const pct = Math.min(82, Math.max(8, Math.round((i / imageFiles.length) * 80)));
        setBatchProgress(`Uploading ${i + 1}-${end} of ${imageFiles.length} image(s)...`);
        setActivityProgress({ label: `Uploading ${i + 1}-${end} of ${imageFiles.length} image(s)...`, percent: pct });

        let chunkRes = null;
        for (let attempt = 0; attempt < 2; attempt++) {
          try {
            chunkRes = await api.uploadFields(targetRep.id, chunk, targetRep.grid_rows, targetRep.grid_cols);
            break;
          } catch (err) {
            if (String(err).includes("Replicate not found")) {
              const { replicate } = await api.createReplicate("REPLICATE 1", 4, 4);
              targetRep = replicate;
              setActiveReplicate(replicate);
              continue;
            }
            if (attempt === 1) throw err;
            await new Promise((r) => window.setTimeout(r, 900));
          }
        }
        if (chunkRes) {
          totalUploaded += chunkRes.count;
          if (firstNewId === undefined && chunkRes.uploaded.length > 0) {
            firstNewId = chunkRes.uploaded[0].id;
          }
          if (chunkRes.duplicates?.length) {
            allDuplicates.push(...chunkRes.duplicates);
          }
        }
        const donePct = Math.min(85, Math.round((end / imageFiles.length) * 85));
        setActivityProgress({ label: `Uploaded ${end}/${imageFiles.length} image(s)...`, percent: donePct });
      }

      await refreshReplicates();
      await loadReplicate(targetRep.id, firstNewId);

      // Immediately persist uploaded folder/images atomically to GitHub Cloud so refresh never loses them!
      setBatchProgress(`Securing ${totalUploaded} image(s) to Cloud...`);
      setActivityProgress({ label: `Securing ${totalUploaded} image(s) to Cloud...`, percent: 92 });
      setSaveStatus("saving");
      try {
        const saved = await api.saveReplicatePersistent(targetRep.id);
        if (saved.server_boot_id) serverBootIdRef.current = saved.server_boot_id;
        if (saved.cloud_synced) {
          setSaveStatus("saved");
          setLastSavedAt(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }));
          setActivityProgress({ label: `Secured ${totalUploaded} image(s) to Cloud!`, percent: 100 });
          void snapshotReplicateToVault(targetRep.id, targetRep.name, saved.updated_at, true);
        } else {
          const vaultOk = await snapshotReplicateToVault(targetRep.id, targetRep.name, saved.updated_at);
          setSaveStatus(vaultOk ? "saved" : "unsaved");
        }
      } catch {
        setSaveStatus("unsaved");
      }

      if (allDuplicates.length > 0) {
        setDuplicateMatches(allDuplicates);
        notify(`Uploaded ${totalUploaded} image(s) — warning: ${allDuplicates.length} duplicate(s) detected!`);
      } else {
        notify(`Uploaded & secured ${totalUploaded} image(s) to Cloud!`);
      }
    } catch (e) {
      notify(`Upload failed: ${String(e)}`);
    } finally {
      setBatchProgress(null);
      setActivityProgress(null);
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
      scheduleAutoVaultSave(activeReplicate);
    }
    notify("Field removed");
  };

  const handleSaveGrid = async (rows: number, cols: number, roi: GridROI, applyAll: boolean) => {
    if (!activeField) return;
    const res = await api.updateGrid(activeField.id, rows, cols, roi, applyAll);
    if (applyAll && activeReplicate) {
      await loadReplicate(activeReplicate.id);
      scheduleAutoVaultSave(activeReplicate);
      notify(`Applied ${rows}×${cols} grid & updated counts for all fields`);
    } else {
      setFields((prev) => prev.map((f) => (f.id === res.field.id ? res.field : f)));
      setCells(res.cells);
      scheduleAutoVaultSave();
      notify(`Grid updated: ${res.field.total_rbcs} RBCs inside ${rows}×${cols}`);
    }
  };

  const analyzeOneField = async (targetField: FieldItem) => {
    const small_threshold = Number((1 - sizeTolerance).toFixed(2));
    const large_threshold = Number((1 + sizeTolerance).toFixed(2));
    if (useBrowserGpu) {
      try {
        const det = await runBrowserRbcDetector(api.fieldImageUrl(targetField.id), targetField.fov);
        return await api.analyzeField(targetField.id, {
          use_cellpose: false,
          browser_detections: det.detections,
          browser_provider: det.provider,
          small_threshold,
          large_threshold,
          sensitivity,
        });
      } catch {
        // Gracefully fall back to server ONNX / Cellpose if browser GPU fails
      }
    }
    return await api.analyzeField(targetField.id, {
      use_cellpose: useCellpose,
      small_threshold,
      large_threshold,
      sensitivity,
    });
  };

  const handleReclassify = async () => {
    if (!activeField || cells.length === 0) return;
    pushUndoSnapshot(activeField.id, cells);
    setReclassifying(true);
    try {
      const small_threshold = Number((1 - sizeTolerance).toFixed(2));
      const large_threshold = Number((1 + sizeTolerance).toFixed(2));
      const res = await api.reclassifyField(activeField.id, {
        small_threshold,
        large_threshold,
        sensitivity,
        preserve_verified: true,
      });
      setFields((prev) => prev.map((f) => (f.id === res.field.id ? res.field : f)));
      setCells(res.cells);
      scheduleAutoVaultSave();
      notify(
        `Re-classified (${sensitivity}, ±${Math.round(sizeTolerance * 100)}%) in ${res.field.analysis_time_ms} ms`
      );
    } catch (e) {
      notify(`Re-classify error: ${String(e)}`);
    } finally {
      setReclassifying(false);
    }
  };

  const handleAnalyzeCurrent = async () => {
    if (!activeField) return;
    setAnalyzing(true);
    setBatchProgress(
      useBrowserGpu ? `Running Your Device GPU on ${activeField.name}...` : `Analyzing ${activeField.name}...`
    );
    try {
      const res = await analyzeOneField(activeField);
      setFields((prev) => prev.map((f) => (f.id === res.field.id ? res.field : f)));
      setCells(res.cells);
      scheduleAutoVaultSave();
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
        const pct = Math.max(5, Math.round((i / fields.length) * 100));
        setBatchProgress(`Batch ${i + 1}/${fields.length}: ${f.name}...`);
        setActivityProgress({ label: `Analyzing ${i + 1}/${fields.length}: ${f.name}...`, percent: pct });
        const res = await analyzeOneField(f);
        setFields((prev) => prev.map((item) => (item.id === res.field.id ? res.field : item)));
        if (f.id === activeFieldId) setCells(res.cells);
        setActivityProgress({
          label: `Completed ${i + 1}/${fields.length}: ${f.name}`,
          percent: Math.round(((i + 1) / fields.length) * 100),
        });
      }
      scheduleAutoVaultSave(activeReplicate);
      notify(`Batch complete: analyzed ${fields.length} fields`);
    } catch (e) {
      notify(`Batch error: ${String(e)}`);
    } finally {
      setAnalyzing(false);
      setBatchProgress(null);
      setActivityProgress(null);
    }
  };

  const handleSaveCell = async (cellId: number, labels: string[]) => {
    try {
      const res = await api.updateCell(cellId, labels, true);
      setCells((prev) => prev.map((c) => (c.id === cellId ? res.cell : c)));
      setFields((prev) => prev.map((f) => (f.id === res.field.id ? res.field : f)));
      setInspectCell(null);
      refreshMlStats();
      scheduleAutoVaultSave();
      notify(`Saved marker #${res.cell.cell_index}`);
    } catch (e) {
      setInspectCell(null);
      if (activeFieldId) await loadField(activeFieldId);
      notify("Markers were refreshed from the server — please click the cell again to save.");
    }
  };

  const handleDeleteCell = async (cellId: number) => {
    if (activeField) pushUndoSnapshot(activeField.id, cells);
    try {
      const res = await api.deleteCell(cellId);
      setCells((prev) => prev.filter((c) => c.id !== cellId));
      setFields((prev) => prev.map((f) => (f.id === res.field.id ? res.field : f)));
      setInspectCell(null);
      scheduleAutoVaultSave();
      notify("Removed marker (Ctrl+Z to Undo)");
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
      scheduleAutoVaultSave();
    } catch (e) {
      notify(`Failed to add marker: ${String(e)}`);
    }
  };

  const handleFinetune = async () => {
    setFinetuning(true);
    try {
      const res = await api.finetuneModel();
      if (res.status === "trained") {
        refreshMlStats();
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
      refreshMlStats();
      notify(res.message);
    } catch (e) {
      notify(`Reset error: ${String(e)}`);
    }
  };

  const handleBackupReplicate = async (id: number) => {
    try {
      await api.downloadReplicateBackup(id);
      notify("Replicate backup (.zip) downloaded");
    } catch (e) {
      notify(`Backup failed: ${String(e)}`);
    }
  };

  const handleImportBackup = async (file: File) => {
    try {
      const res = await api.importReplicateBackup(file);
      await refreshReplicates();
      await loadReplicate(res.replicate.id);
      scheduleAutoVaultSave(res.replicate);
      notify(`Merged "${res.replicate.name}" (${res.fields_imported} fields, ${res.cells_imported} cells)`);
    } catch (e) {
      notify(`Import failed: ${String(e)}`);
    }
  };

  const handleCheckOrApplyUpdate = async () => {
    setUpdatingApp(true);
    try {
      const check = await api.checkUpdate();
      if (!check.ok) {
        notify(check.message || "Update check unavailable");
        return;
      }
      if (check.up_to_date) {
        setUpdateAvailable(0);
        notify(`Up to date (${check.local_sha || "latest"})`);
        return;
      }
      setUpdateAvailable(check.behind_count || 1);
      notify(`Pulling ${check.behind_count} update(s) from GitHub...`);
      const applied = await api.applyUpdate();
      if (applied.ok && applied.updated) {
        setUpdateAvailable(0);
        notify(applied.message);
        setTimeout(() => window.location.reload(), 1200);
      } else {
        notify(applied.message || "Already up to date");
      }
    } catch (e) {
      notify(`Update check failed: ${String(e)}`);
    } finally {
      setUpdatingApp(false);
    }
  };

  const activeGlobalProgress: { label: string; percent: number | null } | null =
    activityProgress ||
    (batchProgress
      ? { label: batchProgress, percent: null }
      : restoringVault
      ? { label: "Restoring saved progress from Browser Vault...", percent: null }
      : analyzing
      ? { label: `Analyzing ${activeField?.name || "field"}...`, percent: null }
      : savingPersistent || saveStatus === "saving"
      ? { label: cloudSyncEnabled ? "Syncing progress to GitHub Cloud..." : "Saving to Server & Browser Vault...", percent: null }
      : scanningDuplicates
      ? { label: "Scanning fields for duplicate or overlapping captures...", percent: null }
      : finetuning
      ? { label: "Fine-tuning AI classifier on verified cells...", percent: null }
      : bootLoading
      ? { label: "Loading workspace...", percent: null }
      : null);

  const isGlobalBusy = activeGlobalProgress !== null;
  useEffect(() => {
    if (!isGlobalBusy) {
      setActivityElapsed(0);
      return;
    }
    const started = Date.now();
    const id = window.setInterval(() => {
      setActivityElapsed(Math.floor((Date.now() - started) / 1000));
    }, 1000);
    return () => window.clearInterval(id);
  }, [isGlobalBusy]);

  return (
    <div className="h-screen w-screen flex flex-col p-2.5 gap-2.5 pi-text overflow-hidden">
      {/* Floating GitHub-Inspired Glass Header */}
      <header className="h-12 px-4 hero-surface rounded-2xl flex items-center justify-between shrink-0 gap-2">
        <div className="flex items-center gap-2.5 min-w-0">
          <img
            src="/favicon.svg"
            alt="Project Imager"
            className="w-7 h-7 rounded-xl shadow-md shrink-0"
          />
          <span className="font-bold text-sm tracking-tight pi-text">Project Imager</span>
          {activeReplicate && (
            <div className="hidden md:flex items-center gap-1.5 text-xs pi-text-muted pi-elevated px-2.5 py-1 rounded-full">
              <span className="pi-text font-medium truncate max-w-[160px]">{activeReplicate.name}</span>
              {activeField && (
                <>
                  <span className="pi-text-muted">/</span>
                  <span className="pi-accent-text font-semibold">{activeField.name}</span>
                </>
              )}
            </div>
          )}
        </div>

        <div className="flex items-center gap-2">
          {/* 5-Mode Theme Switcher: Black Pink | White Pink | Black | White | System */}
          <div
            className="flex items-center gap-0.5 pi-elevated p-0.5 rounded-full"
            title="Switch visual theme: Black Pink, White Pink, Black & White, White & Black, or System Default"
          >
            {(
              [
                { id: "noir-pink", label: "Black Pink", bg: "#09090d", fg: "#ec4899" },
                { id: "blossom-light", label: "White Pink", bg: "#ffffff", fg: "#db2777" },
                { id: "mono-dark", label: "Black", bg: "#09090b", fg: "#ffffff" },
                { id: "mono-light", label: "White", bg: "#ffffff", fg: "#18181b" },
              ] as const
            ).map((t) => (
              <button
                key={t.id}
                onClick={() => setTheme(t.id)}
                className={`px-2 py-1 rounded-full text-[11px] font-medium flex items-center gap-1.5 transition-all ${
                  theme === t.id ? "pi-pill-active" : "pi-text-muted hover:pi-text"
                }`}
                title={t.label}
              >
                <span
                  className="w-3 h-3 rounded-full shrink-0 ring-1 ring-black/25"
                  style={{ background: `linear-gradient(135deg, ${t.bg} 50%, ${t.fg} 50%)` }}
                />
                <span className="hidden xl:inline">{t.label}</span>
              </button>
            ))}
            <button
              onClick={() => setTheme("system")}
              className={`px-2 py-1 rounded-full text-[11px] font-medium flex items-center gap-1 transition-all ${
                theme === "system" ? "pi-pill-active" : "pi-text-muted hover:pi-text"
              }`}
              title="System Default"
            >
              <Monitor className="w-3 h-3" />
              <span className="hidden xl:inline">System</span>
            </button>
          </div>

          {/* Segmented Pill Panel Toggles */}
          <div className="flex items-center gap-0.5 pi-elevated p-0.5 rounded-full">
            <button
              onClick={() => setShowLeft((v) => !v)}
              className={`p-1.5 rounded-full transition-all ${showLeft ? "pi-pill-soft" : "pi-text-muted hover:pi-text"}`}
              title="Toggle Left Replicates & Fields Panel"
            >
              <PanelLeft className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => setShowBottom((v) => !v)}
              className={`p-1.5 rounded-full transition-all ${showBottom ? "pi-pill-soft" : "pi-text-muted hover:pi-text"}`}
              title="Toggle Bottom Replicate Summary Table"
            >
              <PanelBottom className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => setShowRight((v) => !v)}
              className={`p-1.5 rounded-full transition-all ${showRight ? "pi-pill-soft" : "pi-text-muted hover:pi-text"}`}
              title="Toggle Right Filter & Color Studio Panel"
            >
              <PanelRight className="w-3.5 h-3.5" />
            </button>
          </div>
          <span
            className="hidden xl:flex text-[11px] px-3 py-1.5 rounded-full pi-elevated pi-accent-text items-center gap-1.5 font-medium"
            title={hwTooltip}
          >
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
            <Cpu className="w-3 h-3 pi-accent-text" />
            {gpuLabel}
          </span>
          <button
            disabled={updatingApp}
            onClick={handleCheckOrApplyUpdate}
            className="relative p-1.5 rounded-full pi-elevated hover:bg-[var(--surface-hover)] disabled:opacity-40 pi-text-sub hover:pi-text transition"
            title="Check & fetch latest updates from GitHub"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${updatingApp ? "animate-spin" : ""}`} />
            {updateAvailable > 0 && (
              <span className="absolute -top-0.5 -right-0.5 w-2 h-2 rounded-full bg-emerald-400 ring-2 ring-[var(--surface-solid)]" />
            )}
          </button>
          <button
            disabled={!activeReplicate || savingPersistent || restoringVault}
            onClick={handleSaveCurrentReplicate}
            className={`px-3 py-1.5 rounded-full text-xs font-semibold flex items-center gap-1.5 transition-all active:scale-95 disabled:opacity-50 ${
              savingPersistent || saveStatus === "saving"
                ? "bg-amber-500/25 text-amber-200 ring-1 ring-amber-400/50"
                : saveStatus === "unsaved"
                ? "bg-emerald-500 text-white shadow-md shadow-emerald-500/25 hover:bg-emerald-400"
                : "bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-200 ring-1 ring-emerald-400/40"
            }`}
            title={
              cloudSyncEnabled
                ? `Save progress to Server, GitHub Cloud & Browser Vault (Ctrl+S)${lastSavedAt ? ` • Last saved ${lastSavedAt}` : ""}`
                : `Save progress to Server & Browser Vault so refreshes never lose work (Ctrl+S)${lastSavedAt ? ` • Last saved ${lastSavedAt}` : ""}`
            }
          >
            {savingPersistent || saveStatus === "saving" || restoringVault ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : saveStatus === "saved" ? (
              <Check className="w-3.5 h-3.5 text-emerald-300" />
            ) : (
              <Save className="w-3.5 h-3.5" />
            )}
            <span>
              {restoringVault
                ? "Restoring..."
                : savingPersistent || saveStatus === "saving"
                ? "Saving..."
                : saveStatus === "saved" && lastSavedAt
                ? `Saved ${lastSavedAt}`
                : "Save"}
            </span>
            {cloudSyncEnabled ? (
              <Cloud className="w-3 h-3 text-cyan-300 hidden sm:inline" />
            ) : (
              <CloudOff className="w-3 h-3 text-zinc-400 hidden sm:inline" />
            )}
          </button>
          <button
            disabled={replicates.length === 0}
            onClick={() => setShowExport(true)}
            className="px-3.5 py-1.5 rounded-full pi-accent-grad disabled:opacity-40 text-xs font-semibold flex items-center gap-1.5 transition-all active:scale-95"
          >
            <Download className="w-3.5 h-3.5" />
            Export
          </button>
        </div>
      </header>

      {/* Global Live Progress Bar — always shows real progress % & elapsed time for any loading/saving/uploading */}
      {activeGlobalProgress && (
        <div className="shrink-0 px-3 py-1.5 rounded-xl pi-surface border border-pink-400/25 flex items-center gap-3 shadow-md">
          <Loader2 className="w-3.5 h-3.5 animate-spin text-pink-400 shrink-0" />
          <div className="flex-1 min-w-0">
            <div className="flex items-center justify-between gap-2 text-[11px] font-medium mb-1">
              <span className="truncate text-zinc-100">{activeGlobalProgress.label}</span>
              <span className="shrink-0 font-mono text-pink-300">
                {activeGlobalProgress.percent !== null ? `${activeGlobalProgress.percent}%` : "Working..."}
                {activityElapsed > 0 ? ` • ${activityElapsed}s` : ""}
              </span>
            </div>
            <div className="w-full h-1.5 rounded-full bg-white/10 overflow-hidden">
              {activeGlobalProgress.percent !== null ? (
                <div
                  className="h-full rounded-full bg-gradient-to-r from-pink-500 via-fuchsia-400 to-cyan-400 transition-all duration-300 ease-out"
                  style={{ width: `${Math.max(4, Math.min(100, activeGlobalProgress.percent))}%` }}
                />
              ) : (
                <div className="h-full w-1/3 rounded-full bg-gradient-to-r from-pink-500 via-fuchsia-400 to-cyan-400 pi-progress-indeterminate" />
              )}
            </div>
          </div>
        </div>
      )}

      {/* Floating Islands Workspace Body */}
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
                useBrowserGpu={useBrowserGpu}
                browserGpuLabel={browserGpuLabel}
                onToggleBrowserGpu={setUseBrowserGpu}
                onSelectReplicate={loadReplicate}
                onCreateReplicate={handleCreateReplicate}
                onRenameReplicate={handleRenameReplicate}
                onDeleteReplicate={requestDeleteReplicate}
                onBackupReplicate={handleBackupReplicate}
                onImportBackup={handleImportBackup}
                onUploadFiles={handleUploadFiles}
                onSelectField={loadField}
                onRenameField={handleRenameField}
                onDeleteField={requestDeleteField}
                onAnalyzeCurrent={handleAnalyzeCurrent}
                onAnalyzeAll={handleAnalyzeAll}
                onScanDuplicates={handleScanDuplicates}
                scanningDuplicates={scanningDuplicates}
              />
            </div>
            <div
              onMouseDown={(e) => startResize("left", e)}
              className="group w-2.5 shrink-0 cursor-col-resize flex items-center justify-center"
              title="Drag to resize left panel"
            >
              <div className="w-1 h-10 rounded-full bg-white/10 group-hover:bg-cyan-400/80 group-hover:h-16 transition-all" />
            </div>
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
            verifiedFilter={verifiedFilter}
            overlayStyle={overlayStyle}
            markerScale={markerScale}
            showLabels={showLabels}
            showGrid={showGrid}
            showScaleBar={showScaleBar}
            scaleBarUm={scaleBarUm}
            scaleBarColor={scaleBarColor}
            pxPerUm={pxPerUm}
            cropMode={cropMode}
            cropRect={cropRect}
            tool={tool}
            addMarkerLabels={addMarkerLabels}
            onToolChange={setTool}
            onCropModeChange={(m) => {
              setCropMode(m);
              if (m === "custom") {
                if (activeField?.grid_roi) {
                  const r = activeField.grid_roi;
                  const mx = r.width * 0.15;
                  const my = r.height * 0.15;
                  const nx1 = Math.max(0, r.x - mx);
                  const ny1 = Math.max(0, r.y - my);
                  const nx2 = Math.min(1, r.x + r.width + mx);
                  const ny2 = Math.min(1, r.y + r.height + my);
                  setCropRect({ x: nx1, y: ny1, width: Math.max(0.15, nx2 - nx1), height: Math.max(0.15, ny2 - ny1) });
                }
                setTool("crop");
              } else if (tool === "crop") {
                setTool("select");
              }
            }}
            onCropRectChange={setCropRect}
            onShowGridChange={setShowGrid}
            onToggleAddMarkerLabel={(id) =>
              setAddMarkerLabels((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
            }
            onSetAddMarkerLabels={setAddMarkerLabels}
            onSaveGrid={handleSaveGrid}
            onSavePersistent={handleSavePersistent}
            savingPersistent={savingPersistent}
            onSelectCell={setInspectCell}
            onAddManualCell={handleAddManualCell}
            onQuickDeleteCell={handleDeleteCell}
            onQuickRelabelCell={handleSaveCell}
          />
          {showBottom ? (
            <>
              <div
                onMouseDown={(e) => startResize("bottom", e)}
                className="group h-2.5 shrink-0 cursor-row-resize flex items-center justify-center"
                title="Drag to resize summary table"
              >
                <div className="h-1 w-12 rounded-full bg-white/10 group-hover:bg-cyan-400/80 group-hover:w-20 transition-all" />
              </div>
              <div style={{ height: bottomHeight }} className="shrink-0 overflow-hidden">
                <SummaryTable
                  replicate={activeReplicate}
                  fields={fields}
                  categories={categories}
                  activeFieldId={activeFieldId}
                  activeFilters={activeFilters}
                  onSelectField={loadField}
                  onToggleFilter={(id) =>
                    setActiveFilters((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
                  }
                />
              </div>
            </>
          ) : (
            <button
              onClick={() => setShowBottom(true)}
              className="mt-2 h-7 shrink-0 hero-surface hover:bg-white/[0.06] rounded-full text-[11px] text-cyan-300 font-medium flex items-center justify-center gap-1.5 transition-all"
            >
              ▲ Show Summary Table
            </button>
          )}
        </div>

        {showRight && (
          <>
            <div
              onMouseDown={(e) => startResize("right", e)}
              className="group w-2.5 shrink-0 cursor-col-resize flex items-center justify-center"
              title="Drag to resize right panel"
            >
              <div className="w-1 h-10 rounded-full bg-white/10 group-hover:bg-cyan-400/80 group-hover:h-16 transition-all" />
            </div>
            <div style={{ width: rightWidth }} className="shrink-0 h-full overflow-hidden">
              <ColorFilterPanel
                categories={categories}
                colors={colors}
                activeFilters={activeFilters}
                filterMode={filterMode}
                verifiedFilter={verifiedFilter}
                overlayStyle={overlayStyle}
                markerScale={markerScale}
                showLabels={showLabels}
                showScaleBar={showScaleBar}
                scaleBarUm={scaleBarUm}
                scaleBarColor={scaleBarColor}
                pxPerUm={pxPerUm}
                cropMode={cropMode}
                cropRect={cropRect}
                tool={tool}
                addMarkerLabels={addMarkerLabels}
                counts={activeField?.counts || {}}
                visibleCount={visibleCount}
                totalCount={inRoiCells.length}
                colorMode={colorMode}
                finetuning={finetuning}
                reclassifying={reclassifying}
                sensitivity={sensitivity}
                sizeTolerance={sizeTolerance}
                mlStats={mlStats}
                hasActiveFieldCells={cells.length > 0}
                onColorModeChange={(mode) => {
                  setColorMode(mode);
                  if (mode === "group") {
                    setColors((prev) => {
                      const next = { ...prev };
                      for (const grp of ["cell_shape", "size_variation", "membrane_condition"]) {
                        const members = categories.filter((c) => c.group === grp);
                        if (!members.length) continue;
                        const grpColor = GROUP_COLORS_MAP[grp] || members[0].default_color;
                        for (const m of members) next[m.id] = grpColor;
                      }
                      persistColors(next);
                      return next;
                    });
                  } else {
                    setColors(() => {
                      const next = { ...INDIVIDUAL_COLORS };
                      persistColors(next);
                      return next;
                    });
                  }
                }}
                onGroupColorChange={(group, hex) => {
                  setColors((prev) => {
                    const next = { ...prev };
                    for (const c of categories) {
                      if (c.group === group) next[c.id] = hex;
                    }
                    persistColors(next);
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
                        persistColors(next);
                        return next;
                      });
                      return;
                    }
                  }
                  setColors((prev) => {
                    const next = { ...prev, [id]: hex };
                    persistColors(next);
                    return next;
                  });
                }}
                onResetColors={() => {
                  try {
                    window.localStorage.removeItem(STORAGE_KEYS.colors);
                  } catch {}
                  setColorMode("individual");
                  setColors({ ...INDIVIDUAL_COLORS });
                }}
                onToggleFilter={(id) =>
                  setActiveFilters((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
                }
                onOnlyFilter={(id) => setActiveFilters([id])}
                onHideAll={() => setActiveFilters([])}
                onAbnormalOnly={() =>
                  setActiveFilters([
                    "abnormal_cells",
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
                onClearFilters={() => {
                  setActiveFilters(categories.map((c) => c.id));
                  setVerifiedFilter("all");
                }}
                onFilterModeChange={setFilterMode}
                onVerifiedFilterChange={setVerifiedFilter}
                onOverlayStyleChange={setOverlayStyle}
                onMarkerScaleChange={setMarkerScale}
                onShowLabelsChange={setShowLabels}
                onShowScaleBarChange={setShowScaleBar}
                onScaleBarUmChange={setScaleBarUm}
                onScaleBarColorChange={setScaleBarColor}
                onCropModeChange={(m) => {
                  setCropMode(m);
                  if (m === "custom") {
                    if (activeField?.grid_roi) {
                      const r = activeField.grid_roi;
                      const mx = r.width * 0.15;
                      const my = r.height * 0.15;
                      const nx1 = Math.max(0, r.x - mx);
                      const ny1 = Math.max(0, r.y - my);
                      const nx2 = Math.min(1, r.x + r.width + mx);
                      const ny2 = Math.min(1, r.y + r.height + my);
                      setCropRect({ x: nx1, y: ny1, width: Math.max(0.15, nx2 - nx1), height: Math.max(0.15, ny2 - ny1) });
                    }
                    setTool("crop");
                  } else if (tool === "crop") {
                    setTool("select");
                  }
                }}
                onResetCrop={() => {
                  setCropMode("none");
                  if (tool === "crop") setTool("select");
                }}
                onToggleAddMarkerLabel={(id) =>
                  setAddMarkerLabels((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
                }
                onSensitivityChange={setSensitivity}
                onSizeToleranceChange={setSizeTolerance}
                onReclassify={handleReclassify}
                onFinetune={handleFinetune}
                onResetModel={handleResetModel}
                canUndo={Boolean(activeField && (undoStack[activeField.id]?.length || 0) > 0)}
                onRequestDeleteFiltered={requestDeleteFilteredCells}
                onUndoCells={handleUndoCells}
              />
            </div>
          </>
        )}
      </div>

      {inspectCell && activeField && (() => {
        const navList = matchingInRoiCells.length > 0 ? matchingInRoiCells : inRoiCells;
        const curIdx = navList.findIndex((c) => c.id === inspectCell.id);
        return (
          <CellInspectModal
            cell={inspectCell}
            fieldId={activeField.id}
            categories={categories}
            colors={colors}
            pxPerUm={pxPerUm}
            onClose={() => setInspectCell(null)}
            onSave={handleSaveCell}
            onDelete={handleDeleteCell}
            hasPrev={curIdx > 0}
            hasNext={curIdx >= 0 && curIdx < navList.length - 1}
            onNavigate={(dir) => {
              const nxt = navList[curIdx + dir];
              if (nxt) setInspectCell(nxt);
            }}
          />
        );
      })()}

      {showExport && activeReplicate && (
        <ExportModal
          replicateId={activeReplicate.id}
          replicateName={activeReplicate.name}
          activeFieldId={activeField?.id ?? null}
          activeFieldName={activeField?.name ?? null}
          totalFields={fields.length}
          totalReplicates={replicates.length}
          categories={categories}
          colors={colors}
          activeFilters={activeFilters}
          filterMode={filterMode}
          overlayStyle={overlayStyle}
          showLabels={showLabels}
          showGrid={showGrid}
          cropMode={cropMode}
          cropRect={cropRect}
          onClose={() => setShowExport(false)}
          onExport={(opts) =>
            api.exportReport({
              replicate_id: activeReplicate.id,
              ...opts,
              colors,
              filter_mode: filterMode,
              overlay_style: overlayStyle,
              show_labels: showLabels,
              show_grid: opts.show_grid,
              show_scale_bar: showScaleBar,
              scale_bar_um: scaleBarUm,
              scale_bar_color: scaleBarColor,
              marker_scale: markerScale,
              crop_mode: opts.crop_mode,
              crop_rect: opts.crop_rect,
            })
          }
        />
      )}

      {duplicateMatches && duplicateMatches.length > 0 && (
        <div
          className="fixed inset-0 z-50 bg-black/65 backdrop-blur-md flex items-center justify-center p-4"
          onClick={() => setDuplicateMatches(null)}
        >
          <div
            className="w-full max-w-2xl hero-surface hero-modal rounded-3xl overflow-hidden border border-amber-400/35"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-5 py-4 bg-amber-500/10 border-b border-white/[0.06] flex items-center justify-between gap-3">
              <div className="flex items-center gap-3">
                <div className="p-2 rounded-2xl bg-amber-500/20 text-amber-300">
                  <AlertTriangle className="w-4 h-4" />
                </div>
                <div>
                  <h3 className="text-sm font-bold text-amber-100">
                    Duplicate or Repositioned Specimen Detected ({duplicateMatches.length})
                  </h3>
                  <p className="text-[11px] text-amber-200/75">
                    Matched via SHA-256, perceptual hash, and SIFT + RANSAC RBC landmark geometry
                  </p>
                </div>
              </div>
              <button
                onClick={() => setDuplicateMatches(null)}
                className="px-3 py-1 rounded-full bg-white/[0.06] hover:bg-white/[0.12] text-xs text-zinc-200"
              >
                Close
              </button>
            </div>

            <div className="p-4 space-y-3 max-h-[65vh] overflow-y-auto">
              {duplicateMatches.map((m, idx) => (
                <div
                  key={`${m.field_id}-${m.matched_field_id}-${idx}`}
                  className="p-3 rounded-2xl bg-white/[0.03] border border-white/[0.07] space-y-2.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-xs">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10px] font-bold uppercase ${
                          m.match_type === "exact_duplicate"
                            ? "bg-red-500/20 text-red-300 ring-1 ring-red-400/40"
                            : m.match_type === "near_duplicate"
                            ? "bg-amber-500/20 text-amber-200 ring-1 ring-amber-400/40"
                            : "bg-purple-500/20 text-purple-200 ring-1 ring-purple-400/40"
                        }`}
                      >
                        {m.match_type === "exact_duplicate"
                          ? "Exact Duplicate"
                          : m.match_type === "near_duplicate"
                          ? "Near Duplicate"
                          : "Repositioned Overlap"}
                      </span>
                      <span className="text-zinc-200 font-semibold">
                        {m.replicate_name} / {m.field_name}
                      </span>
                      <span className="text-zinc-500">↔</span>
                      <span className="text-cyan-300 font-semibold">
                        {m.matched_replicate_name} / {m.matched_field_name}
                      </span>
                    </div>
                    <button
                      onClick={() => handleRemoveDuplicateField(m.field_id)}
                      className="px-3 py-1 rounded-full bg-red-500/20 hover:bg-red-500/35 text-red-200 text-[11px] font-semibold transition"
                    >
                      Remove {m.field_name}
                    </button>
                  </div>

                  <div className="text-[11px] text-zinc-400 font-mono">{m.reason}</div>

                  <div className="grid grid-cols-2 gap-2.5">
                    <div className="space-y-1">
                      <div className="text-[10px] text-zinc-400 truncate">
                        Flagged: <strong className="text-zinc-200">{m.replicate_name} / {m.field_name}</strong>
                      </div>
                      <img
                        src={api.fieldImageUrl(m.field_id)}
                        alt={m.field_name}
                        className="w-full h-32 object-cover rounded-xl border border-white/[0.08] bg-black"
                      />
                    </div>
                    <div className="space-y-1">
                      <div className="text-[10px] text-zinc-400 truncate">
                        Matches: <strong className="text-cyan-300">{m.matched_replicate_name} / {m.matched_field_name}</strong>
                      </div>
                      <img
                        src={api.fieldImageUrl(m.matched_field_id)}
                        alt={m.matched_field_name}
                        className="w-full h-32 object-cover rounded-xl border border-white/[0.08] bg-black"
                      />
                    </div>
                  </div>
                </div>
              ))}
            </div>

            <div className="px-5 py-3 bg-white/[0.02] border-t border-white/[0.06] flex justify-end gap-2">
              <button
                onClick={() => setDuplicateMatches(null)}
                className="px-4 py-1.5 rounded-full bg-white/[0.06] hover:bg-white/[0.12] text-xs font-medium text-zinc-200 transition"
              >
                Keep Remaining
              </button>
            </div>
          </div>
        </div>
      )}

      {pendingDelete && (() => {
        const needsTypedName = pendingDelete.type === "replicate" || pendingDelete.type === "field";
        const typedMatches =
          deleteConfirmText.trim().toLowerCase() === pendingDelete.confirmTarget.trim().toLowerCase();
        const canConfirmDelete = deleteConfirmChecked && (!needsTypedName || typedMatches);
        return (
          <div
            className="fixed inset-0 z-50 bg-black/65 backdrop-blur-md flex items-center justify-center p-4"
          >
            <div
              className="w-full max-w-md hero-surface hero-modal rounded-3xl overflow-hidden border border-red-500/40 shadow-2xl"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="px-5 py-4 bg-red-500/12 border-b pi-border flex items-center gap-3">
                <div className="p-2 rounded-2xl bg-red-500/20 text-red-400 shrink-0">
                  <AlertTriangle className="w-4 h-4" />
                </div>
                <div className="min-w-0">
                  <h3 className="text-sm font-bold text-red-400">
                    Confirm Permanent Deletion
                  </h3>
                  <p className="text-[11px] pi-text-muted font-medium truncate">
                    {pendingDelete.type === "replicate"
                      ? `Replicate: ${pendingDelete.name}`
                      : pendingDelete.type === "field"
                      ? `Field: ${pendingDelete.name}`
                      : pendingDelete.name}
                  </p>
                </div>
              </div>

              <div className="p-5 space-y-4">
                <p className="text-xs pi-text-sub leading-relaxed">
                  {pendingDelete.detail}
                </p>

                <label className="flex items-start gap-2.5 p-3 rounded-2xl pi-elevated cursor-pointer text-xs pi-text-sub hover:bg-[var(--surface-hover)] transition">
                  <input
                    type="checkbox"
                    checked={deleteConfirmChecked}
                    onChange={(e) => setDeleteConfirmChecked(e.target.checked)}
                    className="mt-0.5 accent-red-500 w-3.5 h-3.5 shrink-0 cursor-pointer"
                  />
                  <span>
                    I double-checked and understand this will <strong className="text-red-400">permanently delete</strong> this data.
                  </span>
                </label>

                {needsTypedName && (
                  <div className="space-y-1.5">
                    <label className="block text-[11px] pi-text-muted">
                      Type <kbd className="pi-kbd pi-text font-semibold">{pendingDelete.confirmTarget}</kbd> below to unlock deletion:
                    </label>
                    <input
                      autoFocus
                      type="text"
                      value={deleteConfirmText}
                      onChange={(e) => setDeleteConfirmText(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && canConfirmDelete) confirmPendingDelete();
                        if (e.key === "Escape") setPendingDelete(null);
                      }}
                      placeholder={pendingDelete.confirmTarget}
                      className="w-full pi-elevated rounded-xl px-3 py-2 text-xs pi-text font-mono focus:outline-none focus:border-red-500 transition"
                    />
                  </div>
                )}
              </div>

              <div className="px-5 py-3.5 border-t pi-border flex items-center justify-end gap-2" style={{ backgroundColor: "var(--surface-elevated)" }}>
                <button
                  onClick={() => setPendingDelete(null)}
                  className="px-4 py-1.5 rounded-full pi-elevated hover:bg-[var(--surface-hover)] text-xs font-medium pi-text-sub transition-all"
                >
                  Cancel
                </button>
                <button
                  disabled={!canConfirmDelete}
                  onClick={confirmPendingDelete}
                  className="px-4 py-1.5 rounded-full bg-red-500 hover:bg-red-600 disabled:opacity-35 disabled:cursor-not-allowed text-xs font-semibold text-white shadow-lg shadow-red-500/20 transition-all active:scale-95"
                >
                  Delete Permanently
                </button>
              </div>
            </div>
          </div>
        );
      })()}

      {toast && (
        <div className="fixed bottom-5 right-5 z-50 hero-surface hero-modal pi-pill-soft text-xs font-medium px-4 py-2.5 rounded-full shadow-2xl flex items-center gap-2.5">
          <span>{toast}</span>
          {activeField && (undoStack[activeField.id]?.length || 0) > 0 && toast.toLowerCase().includes("undo") && (
            <button
              onClick={handleUndoCells}
              className="px-2.5 py-0.5 rounded-full pi-pill-active text-[11px] font-semibold flex items-center gap-1 transition"
            >
              <Undo2 className="w-3 h-3" />
              Undo
            </button>
          )}
        </div>
      )}
    </div>
  );
}
