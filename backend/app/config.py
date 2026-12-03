from pathlib import Path
from typing import Dict, List

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
CROPS_DIR = DATA_DIR / "training_crops"
MODELS_DIR = DATA_DIR / "models"
EXPORTS_DIR = DATA_DIR / "exports"
DB_PATH = DATA_DIR / "project_imager.db"

for _d in (DATA_DIR, UPLOADS_DIR, CROPS_DIR, MODELS_DIR, EXPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Exact category definitions matching the REPLICATE 1 table
CATEGORIES: List[Dict[str, str]] = [
    {"id": "normal", "label": "Total Red Blood Cells", "group": "baseline", "group_label": "Baseline", "default_color": "#ffffff"},
    {"id": "abnormal_cells", "label": "Abnormal Cells", "group": "baseline", "group_label": "Baseline", "default_color": "#ec4899"},
    # Cell Shape (Red group)
    {"id": "target_cell", "label": "Target Cell", "group": "cell_shape", "group_label": "Cell Shape", "default_color": "#dc2626"},
    {"id": "teardrop_cell", "label": "Teardrop Cell", "group": "cell_shape", "group_label": "Cell Shape", "default_color": "#dc2626"},
    {"id": "pencil_shape", "label": "Pencil Shape", "group": "cell_shape", "group_label": "Cell Shape", "default_color": "#dc2626"},
    # Size Variation (Yellow group)
    {"id": "smaller_than_normal", "label": "Smaller than Normal", "group": "size_variation", "group_label": "Size Variation", "default_color": "#facc15"},
    {"id": "size_normal", "label": "Normal (Size)", "group": "size_variation", "group_label": "Size Variation", "default_color": "#facc15"},
    {"id": "larger_than_normal", "label": "Larger than normal", "group": "size_variation", "group_label": "Size Variation", "default_color": "#facc15"},
    # Membrane Condition (Blue group)
    {"id": "broken", "label": "Broken", "group": "membrane_condition", "group_label": "Membrane Condition", "default_color": "#2563eb"},
    {"id": "spikey", "label": "Spikey", "group": "membrane_condition", "group_label": "Membrane Condition", "default_color": "#2563eb"},
    {"id": "damaged", "label": "Damaged", "group": "membrane_condition", "group_label": "Membrane Condition", "default_color": "#2563eb"},
]

CATEGORY_IDS = [c["id"] for c in CATEGORIES]
CATEGORY_MAP = {c["id"]: c for c in CATEGORIES}
DEFAULT_COLORS = {c["id"]: c["default_color"] for c in CATEGORIES}
