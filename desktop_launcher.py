"""
Lightweight Windows .exe launcher for Project Imager.
Silently launches desktop_app.py via pythonw.exe (zero console popup) using the local
RTX GPU Python environment so updates pulled from GitHub take effect immediately
without recompiling the .exe.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def _find_pythonw() -> str:
    # Prefer pythonw.exe from PATH or common Windows Python locations
    candidates = [
        shutil.which("pythonw"),
        shutil.which("pythonw.exe"),
        shutil.which("python"),
        shutil.which("python.exe"),
    ]
    for c in candidates:
        if c and Path(c).exists():
            # If we got python.exe, check sibling pythonw.exe for silent launch
            p = Path(c)
            pw = p.with_name("pythonw.exe")
            if pw.exists():
                return str(pw)
            return str(p)
    return "pythonw.exe"


def main() -> None:
    if getattr(sys, "frozen", False):
        app_root = Path(sys.executable).resolve().parent
    else:
        app_root = Path(__file__).resolve().parent

    script = app_root / "desktop_app.py"
    if not script.exists():
        # Fallback if exe was moved to a subfolder like dist/
        if (app_root.parent / "desktop_app.py").exists():
            app_root = app_root.parent
            script = app_root / "desktop_app.py"

    py = _find_pythonw()
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    subprocess.Popen(
        [py, str(script)],
        cwd=str(app_root),
        creationflags=creation_flags,
        env=os.environ.copy(),
    )


if __name__ == "__main__":
    main()
