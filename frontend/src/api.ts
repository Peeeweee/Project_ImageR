import type { CategoryMeta, CellItem, CropMode, CropRect, FieldItem, FilterMode, GridROI, MLTrainingStats, OverlayStyle, Replicate, SensitivityMode } from "./types";

export interface DuplicateMatch {
  field_id: number;
  field_name: string;
  replicate_name: string;
  matched_field_id: number;
  matched_field_name: string;
  matched_replicate_name: string;
  same_replicate: boolean;
  match_type: "exact_duplicate" | "near_duplicate" | "repositioned_overlap";
  confidence: number;
  overlap_pct: number;
  inliers: number;
  rotation_deg: number;
  shift_px: number;
  reason: string;
}

const BASE = "/api";

async function req<T>(path: string, init?: RequestInit, timeoutMs = 45000): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${BASE}${path}`, {
      ...init,
      signal: init?.signal ?? controller.signal,
      cache: "no-store",
      headers: {
        "Cache-Control": "no-cache",
        Pragma: "no-cache",
        ...(init?.headers || {}),
      },
    });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(txt || `HTTP ${res.status}`);
    }
    return (await res.json()) as T;
  } finally {
    window.clearTimeout(timer);
  }
}

export const api = {
  health: () =>
    req<{
      status: string;
      gpu: { cuda_available: boolean; device_name: string; vram_gb?: number };
      hardware?: {
        profile_id: string;
        profile_label: string;
        vram_gb: number;
        ram_total_gb: number;
        ram_available_gb: number;
        cpu_cores: number;
        cellpose_max_dim: number;
        cnn_batch_size: number;
        onnx_threads: number;
        recommend_cellpose: boolean;
        recommend_browser_gpu: boolean;
      };
      persistence?: {
        cloud_sync_enabled: boolean;
        data_branch: string;
        server_boot_id: string;
      };
      categories: CategoryMeta[];
      default_colors: Record<string, string>;
    }>("/health"),

  listReplicates: () => req<{ replicates: Replicate[] }>("/replicates"),

  createReplicate: (name: string, grid_rows = 4, grid_cols = 4) =>
    req<{ replicate: Replicate }>("/replicates", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, grid_rows, grid_cols }),
    }),

  getReplicate: (id: number) =>
    req<{ replicate: Replicate; fields: FieldItem[] }>(`/replicates/${id}`),

  deleteReplicate: (id: number) =>
    req<{ deleted: boolean }>(`/replicates/${id}`, { method: "DELETE" }),

  renameReplicate: (id: number, name: string) =>
    req<{ replicate: Replicate }>(`/replicates/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),

  saveReplicatePersistent: async (id: number) => {
    const call = () =>
      req<{
        saved: boolean;
        replicate: string;
        fields_saved: number;
        cells_saved?: number;
        updated_at?: string;
        cloud_synced: boolean;
        server_boot_id?: string;
        message: string;
      }>(`/replicates/${id}/save-persistent`, { method: "POST" }, 30000);
    try {
      return await call();
    } catch {
      await new Promise((r) => window.setTimeout(r, 900));
      return await call();
    }
  },

  saveAllReplicatesPersistent: () =>
    req<{
      saved: boolean;
      count: number;
      cloud_synced: boolean;
      server_boot_id?: string;
      results: { replicate: string; fields_saved: number; cells_saved?: number; updated_at?: string; cloud_synced: boolean; message: string }[];
    }>("/replicates/save-all-persistent", { method: "POST" }),

  fetchReplicateBackupBlob: async (replicateId: number): Promise<Blob> => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 35000);
    try {
      const res = await fetch(`${BASE}/replicates/${replicateId}/backup`, {
        method: "GET",
        cache: "no-store",
        signal: controller.signal,
      });
      if (!res.ok) throw new Error(await res.text());
      return await res.blob();
    } finally {
      window.clearTimeout(timer);
    }
  },

  restoreReplicateSnapshot: async (blob: Blob, filename = "snapshot.zip", overwrite = true) => {
    const fd = new FormData();
    fd.append("file", blob, filename);
    fd.append("overwrite", overwrite ? "true" : "false");
    return req<{ replicate: Replicate; fields_imported: number; cells_imported: number; overwritten: boolean }>(
      "/replicates/restore-snapshot",
      { method: "POST", body: fd }
    );
  },

  scanDuplicates: (replicateId: number, includeCrossReplicate = true) =>
    req<{ replicate_id: number; fields_scanned: number; matches: DuplicateMatch[] }>(
      `/replicates/${replicateId}/scan-duplicates?include_cross_replicate=${includeCrossReplicate}`
    ),

  downloadReplicateBackup: async (replicateId: number) => {
    const res = await fetch(`${BASE}/replicates/${replicateId}/backup`, {
      method: "GET",
      cache: "no-store",
    });
    if (!res.ok) throw new Error(await res.text());
    const blob = await res.blob();
    const cd = res.headers.get("Content-Disposition") || "";
    const m = cd.match(/filename="([^"]+)"/);
    const filename = m ? m[1] : `replicate_${replicateId}_backup.zip`;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  },

  importReplicateBackup: async (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return req<{ replicate: Replicate; fields_imported: number; cells_imported: number }>(
      "/replicates/import-backup",
      { method: "POST", body: fd }
    );
  },

  uploadFields: async (replicateId: number, files: File[], gridRows: number, gridCols: number) => {
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    fd.append("grid_rows", String(gridRows));
    fd.append("grid_cols", String(gridCols));
    return req<{ uploaded: FieldItem[]; count: number; duplicates?: DuplicateMatch[] }>(`/replicates/${replicateId}/upload`, {
      method: "POST",
      body: fd,
    });
  },

  getField: (fieldId: number) =>
    req<{ field: FieldItem; cells: CellItem[] }>(`/fields/${fieldId}`),

  fieldImageUrl: (fieldId: number) => `${BASE}/fields/${fieldId}/image`,

  deleteField: (fieldId: number) =>
    req<{ deleted: boolean }>(`/fields/${fieldId}`, { method: "DELETE" }),

  renameField: (fieldId: number, name: string) =>
    req<{ field: FieldItem }>(`/fields/${fieldId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),

  updateGrid: (
    fieldId: number,
    grid_rows: number,
    grid_cols: number,
    grid_roi: GridROI,
    apply_to_replicate = false
  ) =>
    req<{ field: FieldItem; cells: CellItem[] }>(`/fields/${fieldId}/grid`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ grid_rows, grid_cols, grid_roi, apply_to_replicate }),
    }),

  analyzeField: (
    fieldId: number,
    opts: {
      use_cellpose?: boolean;
      diameter_px?: number | null;
      small_threshold?: number;
      large_threshold?: number;
      browser_detections?: { cx: number; cy: number; r: number }[];
      browser_provider?: string;
      sensitivity?: SensitivityMode;
    } = {}
  ) =>
    req<{ field: FieldItem; cells: CellItem[] }>(`/fields/${fieldId}/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(opts),
    }),

  reclassifyField: (
    fieldId: number,
    opts: {
      small_threshold?: number;
      large_threshold?: number;
      sensitivity?: SensitivityMode;
      preserve_verified?: boolean;
    } = {}
  ) =>
    req<{ field: FieldItem; cells: CellItem[] }>(`/fields/${fieldId}/reclassify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(opts),
    }),

  mlStats: () => req<MLTrainingStats>("/ml/stats"),

  checkUpdate: () =>
    req<{
      ok: boolean;
      up_to_date: boolean;
      behind_count?: number;
      local_sha?: string;
      remote_sha?: string;
      latest_message?: string;
      message?: string;
    }>("/system/check-update"),

  applyUpdate: () =>
    req<{ ok: boolean; updated: boolean; rebuilt?: boolean; local_sha?: string; message: string }>(
      "/system/apply-update",
      { method: "POST" }
    ),

  analyzeReplicateAll: (
    replicateId: number,
    opts: { use_cellpose?: boolean; small_threshold?: number; large_threshold?: number } = {}
  ) =>
    req<{ fields: FieldItem[]; count: number }>(`/replicates/${replicateId}/analyze-all`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(opts),
    }),

  updateCell: (cellId: number, labels: string[], is_verified = true) =>
    req<{ cell: CellItem; field: FieldItem }>(`/cells/${cellId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ labels, is_verified, save_training_crop: true }),
    }),

  addManualCell: (fieldId: number, cx: number, cy: number, labels: string[], radius_px = 10) =>
    req<{ cell: CellItem; field: FieldItem }>(`/fields/${fieldId}/cells`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cx, cy, labels, radius_px }),
    }),

  deleteCell: (cellId: number) =>
    req<{ deleted: boolean; field: FieldItem }>(`/cells/${cellId}`, { method: "DELETE" }),

  bulkDeleteCells: (fieldId: number, cell_ids: number[], clear_all = false) =>
    req<{ deleted_count: number; field: FieldItem; cells: CellItem[] }>(`/fields/${fieldId}/delete-cells`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cell_ids, clear_all }),
    }),

  restoreCells: (fieldId: number, cells: CellItem[]) =>
    req<{ restored_count: number; field: FieldItem; cells: CellItem[] }>(`/fields/${fieldId}/restore-cells`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cells }),
    }),

  finetuneModel: () =>
    req<{ status: string; sample_count: number; message?: string; final_loss?: number; device?: string }>(
      "/ml/finetune",
      { method: "POST" }
    ),

  resetModel: () =>
    req<{ status: string; message: string }>("/ml/reset", { method: "POST" }),

  exportReport: async (payload: {
    replicate_id: number;
    format: "xlsx" | "docx" | "csv" | "json" | "png_zip" | "full_bundle";
    mode: "whole" | "selective";
    selected_categories: string[];
    include_total: boolean;
    all_replicates?: boolean;
    field_ids?: number[];
    colors: Record<string, string>;
    filter_mode: FilterMode;
    overlay_style: OverlayStyle;
    show_labels: boolean;
    show_grid: boolean;
    show_scale_bar?: boolean;
    scale_bar_um?: number;
    scale_bar_color?: string;
    marker_scale: number;
    crop_mode?: CropMode;
    crop_rect?: CropRect | null;
  }) => {
    const res = await fetch(`${BASE}/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(await res.text());
    const blob = await res.blob();
    const cd = res.headers.get("Content-Disposition") || "";
    const m = cd.match(/filename="([^"]+)"/);
    const fallbackExt = payload.format === "png_zip" || payload.format === "full_bundle" ? "zip" : payload.format;
    const filename = m ? m[1] : `export.${fallbackExt}`;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  },
};
