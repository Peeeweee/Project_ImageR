from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ReplicateCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    grid_rows: int = Field(4, ge=1, le=20)
    grid_cols: int = Field(4, ge=1, le=20)


class ReplicateUpdate(BaseModel):
    name: Optional[str] = None
    grid_rows: Optional[int] = Field(None, ge=1, le=20)
    grid_cols: Optional[int] = Field(None, ge=1, le=20)


class GridROI(BaseModel):
    x: float  # normalized [0..1] top-left x of grid box
    y: float  # normalized [0..1] top-left y of grid box
    width: float  # normalized [0..1]
    height: float  # normalized [0..1]
    angle_deg: float = 0.0  # rotation in degrees
    l_rule: bool = True  # hemocytometer L-rule (include top/left, exclude bottom/right)


class FieldRename(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)


class FieldGridUpdate(BaseModel):
    grid_rows: int = Field(4, ge=1, le=20)
    grid_cols: int = Field(4, ge=1, le=20)
    grid_roi: GridROI
    apply_to_replicate: bool = False


class BrowserDetection(BaseModel):
    cx: float
    cy: float
    r: float = 10.0


class AnalyzeRequest(BaseModel):
    use_cellpose: bool = True
    diameter_px: Optional[float] = None  # None = auto-estimate
    small_threshold: float = 0.82
    large_threshold: float = 1.18
    min_cell_area_px: float = 35.0
    max_cell_area_px: float = 4500.0
    browser_detections: Optional[List[BrowserDetection]] = None
    browser_provider: Optional[str] = None
    sensitivity: str = Field("balanced", pattern="^(strict|balanced|sensitive)$")


class ReclassifyRequest(BaseModel):
    small_threshold: float = Field(0.82, ge=0.55, le=0.95)
    large_threshold: float = Field(1.18, ge=1.05, le=1.60)
    sensitivity: str = Field("balanced", pattern="^(strict|balanced|sensitive)$")
    preserve_verified: bool = True


class CellLabelUpdate(BaseModel):
    labels: List[str]
    is_verified: bool = True
    save_training_crop: bool = True


class ExportRequest(BaseModel):
    replicate_id: int
    format: str = Field("xlsx", pattern="^(xlsx|docx|csv|json|png_zip|full_bundle)$")
    mode: str = Field("whole", pattern="^(whole|selective)$")
    selected_categories: List[str] = Field(default_factory=list)
    include_total: bool = True
    all_replicates: bool = False
    colors: Dict[str, str] = Field(default_factory=dict)
    filter_mode: str = Field("any", pattern="^(any|all)$")
    overlay_style: str = Field("imagej_dot", pattern="^(imagej_dot|imagej_crosshair|outline|mask|bbox)$")
    show_labels: bool = True
    show_grid: bool = True
    show_scale_bar: bool = True
    scale_bar_um: float = Field(10.0, ge=1.0, le=500.0)
    scale_bar_color: str = "#ffffff"
    marker_scale: float = Field(1.0, ge=0.4, le=2.5)
    crop_mode: str = Field("none", pattern="^(none|grid_fit|custom)$")
    crop_rect: Optional[Dict[str, float]] = None
    field_ids: Optional[List[int]] = None
