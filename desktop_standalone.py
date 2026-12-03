"""
Project Imager — Fully Offline Standalone Windows Desktop App Entrypoint.
Compiled via PyInstaller (--onedir --windowed) so ANY Windows PC can unzip and
double-click ProjectImager.exe with ZERO Python/Node setup and ZERO internet required!
Includes:
  - FastAPI backend + SQLite (auto-seeded with all saved replicates & progress)
  - 2.3 MB TinyRBCUNet ONNX detector + rim-traced morphometry + WebGPU acceleration
  - Automatic RAM / CPU / GPU hardware profiler
  - Native Windows Edge WebView2 desktop window
"""

import json
import os
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

# PyInstaller --windowed sets sys.stdout/sys.stderr to None, which crashes uvicorn's StreamHandler!
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

if not getattr(sys, "frozen", False):
    ROOT_DIR = Path(__file__).resolve().parent
    BACKEND_DIR = ROOT_DIR / "backend"
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))

import uvicorn
from app.main import app as fastapi_app


def _find_open_port(preferred: int = 8765) -> int:
    for port in (preferred, 8766, 8767, 8768, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return 8765


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _wait_for_server(url: str, timeout_s: float = 30.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with _LOCAL_OPENER.open(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.2)
    return False


def main() -> None:
    self_test = "--self-test" in sys.argv
    port = _find_open_port(8765)

    config = uvicorn.Config(
        fastapi_app,
        host="127.0.0.1",
        port=port,
        loop="asyncio",
        http="h11",
        ws="none",
        log_level="warning",
        log_config=None,
        access_log=False,
    )
    server = uvicorn.Server(config)
    srv_err: list[str] = []

    def _run_server() -> None:
        try:
            server.run()
        except Exception as exc:
            import traceback

            srv_err.append(traceback.format_exc() or str(exc))

    srv_thread = threading.Thread(target=_run_server, daemon=True)
    srv_thread.start()

    ready = _wait_for_server(f"http://127.0.0.1:{port}/api/health", timeout_s=30.0)

    if self_test:
        out = {"ready": ready, "port": port, "server_error": srv_err}
        if ready:
            with _LOCAL_OPENER.open(f"http://127.0.0.1:{port}/api/health", timeout=5) as r:
                out["health"] = json.loads(r.read().decode("utf-8"))
            with _LOCAL_OPENER.open(f"http://127.0.0.1:{port}/api/replicates", timeout=5) as r:
                out["replicates"] = json.loads(r.read().decode("utf-8"))
        out_path = Path(sys.executable).resolve().parent / "self_test_result.json"
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        server.should_exit = True
        srv_thread.join(timeout=2.0)
        os._exit(0)

    import webview

    webview.create_window(
        title="Project Imager — RBC Hemocytometer Studio (Offline)",
        url=f"http://127.0.0.1:{port}/",
        width=1440,
        height=900,
        min_size=(1024, 680),
        background_color="#07060a",
        text_select=True,
    )

    try:
        webview.start(gui="edgechromium", debug=False)
    except Exception:
        webview.start(debug=False)
    finally:
        server.should_exit = True
        srv_thread.join(timeout=2.0)
        os._exit(0)


if __name__ == "__main__":
    main()
