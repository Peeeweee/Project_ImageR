from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import database as db
from .config import BASE_DIR, CATEGORIES, DEFAULT_COLORS
from .routes import exports, fields, replicates

app = FastAPI(
    title="Project Imager — RBC Hemocytometer Analyzer",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def no_cache_api_json(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api/") and not request.url.path.endswith("/image"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response

db.init_db()

app.include_router(replicates.router)
app.include_router(fields.router)
app.include_router(exports.router)


@app.get("/api/health")
def health():
    gpu_info = {"cuda_available": False, "device_name": "CPU"}
    try:
        import torch

        if torch.cuda.is_available():
            gpu_info = {
                "cuda_available": True,
                "device_name": torch.cuda.get_device_name(0),
            }
    except Exception:
        pass
    return {
        "status": "ok",
        "gpu": gpu_info,
        "categories": CATEGORIES,
        "default_colors": DEFAULT_COLORS,
    }


# Serve production React build when deployed (e.g., Hugging Face Spaces Docker)
_FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    _assets = _FRONTEND_DIST / "assets"
    if _assets.exists():
        app.mount("/assets", StaticFiles(directory=str(_assets)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        target = _FRONTEND_DIST / full_path
        if full_path and target.is_file():
            return FileResponse(str(target))
        return FileResponse(str(_FRONTEND_DIST / "index.html"))
