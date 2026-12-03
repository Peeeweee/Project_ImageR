"""
Project Imager — Native Windows Desktop Application (pywebview / Edge WebView2)
Runs the FastAPI + RTX CUDA / ONNX backend silently in-process on an open local port
and displays the built React UI inside a native desktop window (no browser chrome, no console).
"""

import os
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _find_open_port(preferred: int = 8765) -> int:
    for port in (preferred, 8766, 8767, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return 8765


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _wait_for_server(url: str, timeout_s: float = 25.0) -> bool:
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
    os.chdir(str(BACKEND_DIR))
    port = _find_open_port(8765)

    import uvicorn
    from app.main import app as fastapi_app

    config = uvicorn.Config(
        fastapi_app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)

    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    _wait_for_server(f"http://127.0.0.1:{port}/api/health", timeout_s=30.0)

    import webview

    webview.create_window(
        title="Project Imager — RBC Hemocytometer Studio",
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


if __name__ == "__main__":
    main()
