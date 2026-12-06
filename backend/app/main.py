import subprocess
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import database as db
from .cloud_sync import GITHUB_DATA_BRANCH, SERVER_BOOT_ID, is_cloud_sync_enabled
from .config import BASE_DIR, CATEGORIES, DEFAULT_COLORS, FRONTEND_DIST_DIR
from .hardware import get_hardware_profile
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
async def health():
    hw = get_hardware_profile()
    return {
        "status": "ok",
        "gpu": {
            "cuda_available": hw.cuda_available,
            "device_name": hw.device_name,
            "vram_gb": hw.vram_gb,
        },
        "hardware": hw.to_dict(),
        "persistence": {
            "cloud_sync_enabled": is_cloud_sync_enabled(),
            "data_branch": GITHUB_DATA_BRANCH,
            "server_boot_id": SERVER_BOOT_ID,
        },
        "categories": CATEGORIES,
        "default_colors": DEFAULT_COLORS,
    }


def _git_run(args: list[str], timeout: int = 20) -> tuple[int, str, str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


@app.get("/api/system/check-update")
def check_update():
    """Fetch latest GitHub origin/main metadata and report whether local desktop app is behind."""
    try:
        rc_fetch, _, err_fetch = _git_run(["fetch", "origin", "main", "--quiet"], timeout=25)
        if rc_fetch != 0:
            return {"ok": False, "up_to_date": True, "message": f"Could not reach GitHub: {err_fetch}"}
        _, local_sha, _ = _git_run(["rev-parse", "--short", "HEAD"])
        _, remote_sha, _ = _git_run(["rev-parse", "--short", "origin/main"])
        _, behind_str, _ = _git_run(["rev-list", "--count", "HEAD..origin/main"])
        _, latest_msg, _ = _git_run(["log", "-1", "--pretty=%s", "origin/main"])
        behind = int(behind_str or "0")
        return {
            "ok": True,
            "up_to_date": behind == 0,
            "behind_count": behind,
            "local_sha": local_sha,
            "remote_sha": remote_sha,
            "latest_message": latest_msg,
        }
    except Exception as e:
        return {"ok": False, "up_to_date": True, "message": str(e)}


@app.post("/api/system/apply-update")
def apply_update():
    """Pull latest updates & models from GitHub origin/main and rebuild frontend bundle if needed."""
    try:
        rc_pull, out_pull, err_pull = _git_run(["pull", "--ff-only", "origin", "main"], timeout=90)
        if rc_pull != 0:
            return {"ok": False, "updated": False, "message": f"Update pull failed: {err_pull or out_pull}"}
        updated = "Already up to date" not in out_pull
        rebuilt = False
        if updated and (BASE_DIR / "frontend" / "package.json").exists():
            proc_b = subprocess.run(
                "npm run build",
                cwd=str(BASE_DIR / "frontend"),
                shell=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            rebuilt = proc_b.returncode == 0
        _, new_sha, _ = _git_run(["rev-parse", "--short", "HEAD"])
        return {
            "ok": True,
            "updated": updated,
            "rebuilt": rebuilt,
            "local_sha": new_sha,
            "message": f"Updated to {new_sha}! Reloading app..." if updated else "Already on the latest version.",
        }
    except Exception as e:
        return {"ok": False, "updated": False, "message": str(e)}


# Serve production React build when deployed or bundled in offline standalone .exe
_FRONTEND_DIST = FRONTEND_DIST_DIR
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
