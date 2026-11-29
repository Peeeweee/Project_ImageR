# Project Imager — RBC Hemocytometer Analyzer

Lightweight, GPU-accelerated Red Blood Cell (RBC) detection, multi-label morphology classification, ImageJ-style point counting, and report export system designed for unstained brightfield Neubauer hemocytometer microscopy.

## Features
- **Single, Multi-Image & Folder Batch Upload**: Organize microscope fields into replicates (`REPLICATE 1` -> `Field 1..N`).
- **Configurable `N×N` Counting Grid**: Presets for `2×2`, `3×3`, `4×4`, `5×5`, or custom `R×C`, with drag/resize/rotate alignment, **Apply All**, and standard hemocytometer **L-rule** boundary counting.
- **Two-Stage Hybrid AI Pipeline**:
  - **Stage 1**: GPU-accelerated `Cellpose cyto3` (with fast OpenCV brightfield watershed fallback) + glass-scratch/debris rejection.
  - **Stage 2**: Exact geometric `Size Variation` (`Smaller than Normal`, `Normal`, `Larger than normal`) + multi-label `Cell Shape` (`Target Cell`, `Teardrop Cell`, `Pencil Shape`) and `Membrane Condition` (`Broken`, `Spikey`, `Damaged`) via morphometry + lightweight `MobileNetV3` with **1-click local GPU fine-tuning**.
- **ImageJ-Style Labeling & Custom Color Studio**:
  - Crisp ImageJ dot / crosshair markers with cell numbers (plus Outline, Mask, and Box views).
  - Multi-label per cell: cells belonging to multiple classes display clustered color dots and increment each matching column while counting once toward `Total RBCs in Field`.
  - Custom hex color picker for every class + **ImageJ Add** click-to-drop manual markers + click-to-inspect/relabel modal.
- **Dynamic Filtering & Whole/Selective Export**:
  - Multi-category **Match ANY / Match ALL** filtering.
  - Export **Whole Report** (exact `REPLICATE 1` layout with Red/Yellow/Blue grouped headers) or **Selective Export** in `.xlsx`, `.docx`, `.csv`, `.json`, and color-annotated `.png` (`.zip`).

## Quick Start
Run `./start.ps1` from PowerShell, or manually:
1. Backend: `cd backend; .\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000`
2. Frontend: `cd frontend; npm run dev`
3. Open `http://localhost:5173`

## Optional: Pretrain on Chula-RBC-12 (GitHub / Kaggle / Zenodo)
```powershell
cd backend
.\.venv\Scripts\python.exe scripts\train_chula.py --data-dir "C:\path\to\Chula-RBC-12" --epochs 15
```
