export interface CategoryMeta {
  id: string;
  label: string;
  group: "baseline" | "cell_shape" | "size_variation" | "membrane_condition";
  group_label: string;
  default_color: string;
}

export interface GridROI {
  x: number;
  y: number;
  width: number;
  height: number;
  angle_deg: number;
  l_rule: boolean;
}

export interface FOVCircle {
  cx: number;
  cy: number;
  r: number;
}

export interface Replicate {
  id: number;
  name: string;
  grid_rows: number;
  grid_cols: number;
  created_at: string;
  updated_at?: string;
  field_count?: number;
  analyzed_count?: number;
  total_cells?: number;
}

export interface FieldItem {
  id: number;
  replicate_id: number;
  name: string;
  filename: string;
  width: number;
  height: number;
  grid_rows: number;
  grid_cols: number;
  grid_roi: GridROI | null;
  fov: FOVCircle | null;
  status: "uploaded" | "analyzed";
  total_rbcs: number;
  counts: Record<string, number>;
  median_diameter_px: number | null;
  analysis_time_ms: number | null;
  model_used: string | null;
  created_at: string;
}

export interface CellItem {
  id: number;
  field_id: number;
  cell_index: number;
  cx: number;
  cy: number;
  bbox: [number, number, number, number];
  polygon: [number, number][];
  area_px: number;
  equiv_diameter_px: number;
  labels: string[];
  scores: Record<string, number>;
  metrics: Record<string, number | boolean>;
  is_verified: boolean;
  in_roi: boolean;
}

export interface CropRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export type CropMode = "none" | "grid_fit" | "custom";
export type OverlayStyle = "imagej_dot" | "imagej_crosshair" | "outline" | "mask" | "bbox";
export type FilterMode = "any" | "all";
export type CanvasTool = "select" | "grid" | "add_marker" | "crop";
export type ThemeMode = "noir-pink" | "blossom-light" | "mono-dark" | "mono-light" | "system";
export type SensitivityMode = "strict" | "balanced" | "sensitive";
export type VerifiedFilter = "all" | "verified" | "unverified";

export interface MLTrainingStats {
  total_verified: number;
  normal_count: number;
  class_counts: Record<string, number>;
  cnn_active: boolean;
  model_meta: Record<string, unknown> | null;
}
