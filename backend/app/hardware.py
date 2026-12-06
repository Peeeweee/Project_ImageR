"""
Automatic Hardware Profiler for Project Imager (Desktop .exe & Cloud).
Detects system RAM, CPU cores, and CUDA GPU VRAM at startup and computes safe,
optimal inference settings (Cellpose max dimension, CNN batch size, ONNX threads,
and recommended default toggles) so the app adapts cleanly to any PC from a 4 GB
RAM laptop to an RTX 3050 / 4090 workstation.
"""

import ctypes
import os
import platform
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Dict


@dataclass(frozen=True)
class HardwareProfile:
    profile_id: str  # high_gpu | balanced_gpu | low_vram_gpu | standard_cpu | low_ram_cpu
    profile_label: str
    cuda_available: bool
    device_name: str
    vram_gb: float
    ram_total_gb: float
    ram_available_gb: float
    cpu_cores: int
    cellpose_max_dim: int
    cnn_batch_size: int
    onnx_threads: int
    recommend_cellpose: bool
    recommend_browser_gpu: bool
    os_name: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _detect_cgroup_limit_gb() -> float:
    """Detect Docker/Render container memory limit via Linux cgroup v2 or v1."""
    gb = 1024.0 ** 3
    for path in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        try:
            if not os.path.exists(path):
                continue
            raw = open(path, "r", encoding="utf-8").read().strip()
            if not raw or raw == "max":
                continue
            val = int(raw)
            # Ignore effectively unlimited cgroup values (> 1 TB)
            if 0 < val < 1024 * (1024 ** 3):
                return round(val / gb, 2)
        except Exception:
            continue
    return 0.0


def _detect_ram_gb() -> tuple[float, float]:
    """Cross-platform RAM detection without requiring psutil (cgroup-aware for Docker/Render)."""
    try:
        if platform.system() == "Windows":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gb = 1024.0 ** 3
                return round(stat.ullTotalPhys / gb, 1), round(stat.ullAvailPhys / gb, 1)
        elif os.path.exists("/proc/meminfo"):
            info = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        info[parts[0].rstrip(":")] = float(parts[1])
            tot_kb = info.get("MemTotal", 0.0)
            avail_kb = info.get("MemAvailable", info.get("MemFree", 0.0))
            if tot_kb > 0:
                tot_gb = round(tot_kb / (1024.0 * 1024.0), 1)
                avail_gb = round(avail_kb / (1024.0 * 1024.0), 1)
                cgroup_gb = _detect_cgroup_limit_gb()
                if cgroup_gb > 0 and cgroup_gb < tot_gb:
                    tot_gb = cgroup_gb
                    avail_gb = min(avail_gb, cgroup_gb)
                return tot_gb, avail_gb
    except Exception:
        pass
    return 8.0, 4.0


def _detect_cuda(ram_total_gb: float = 8.0) -> tuple[bool, str, float]:
    # Never import heavy PyTorch on low-RAM cloud containers (e.g., Render 512 MB)
    if ram_total_gb <= 2.0:
        return False, "CPU", 0.0
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024.0 ** 3), 1)
            return True, str(props.name), vram_gb
    except Exception:
        pass
    return False, "CPU", 0.0


@lru_cache(maxsize=1)
def get_hardware_profile() -> HardwareProfile:
    ram_total, ram_avail = _detect_ram_gb()
    cores = max(1, os.cpu_count() or 2)
    cuda_ok, dev_name, vram_gb = _detect_cuda(ram_total)

    if cuda_ok:
        if vram_gb >= 8.0 and ram_total >= 14.0:
            return HardwareProfile(
                profile_id="high_gpu",
                profile_label="High GPU",
                cuda_available=True,
                device_name=dev_name,
                vram_gb=vram_gb,
                ram_total_gb=ram_total,
                ram_available_gb=ram_avail,
                cpu_cores=cores,
                cellpose_max_dim=1280,
                cnn_batch_size=128,
                onnx_threads=min(8, max(2, cores // 2)),
                recommend_cellpose=True,
                recommend_browser_gpu=False,
                os_name=platform.system(),
            )
        if vram_gb >= 4.0:
            return HardwareProfile(
                profile_id="balanced_gpu",
                profile_label="Balanced GPU",
                cuda_available=True,
                device_name=dev_name,
                vram_gb=vram_gb,
                ram_total_gb=ram_total,
                ram_available_gb=ram_avail,
                cpu_cores=cores,
                cellpose_max_dim=1024,
                cnn_batch_size=64,
                onnx_threads=min(6, max(2, cores // 2)),
                recommend_cellpose=True,
                recommend_browser_gpu=False,
                os_name=platform.system(),
            )
        return HardwareProfile(
            profile_id="low_vram_gpu",
            profile_label="Compact GPU",
            cuda_available=True,
            device_name=dev_name,
            vram_gb=vram_gb,
            ram_total_gb=ram_total,
            ram_available_gb=ram_avail,
            cpu_cores=cores,
            cellpose_max_dim=768,
            cnn_batch_size=32,
            onnx_threads=min(4, max(2, cores // 2)),
            recommend_cellpose=True,
            recommend_browser_gpu=False,
            os_name=platform.system(),
        )

    if ram_total >= 7.5:
        return HardwareProfile(
            profile_id="standard_cpu",
            profile_label="Adaptive CPU + WebGPU",
            cuda_available=False,
            device_name="CPU",
            vram_gb=0.0,
            ram_total_gb=ram_total,
            ram_available_gb=ram_avail,
            cpu_cores=cores,
            cellpose_max_dim=768,
            cnn_batch_size=32,
            onnx_threads=min(6, max(2, cores // 2)),
            recommend_cellpose=False,
            recommend_browser_gpu=True,
            os_name=platform.system(),
        )

    is_tiny_cloud = ram_total <= 1.5
    return HardwareProfile(
        profile_id="low_ram_cpu",
        profile_label="Cloud Low-RAM Safe Mode" if is_tiny_cloud else "Low-RAM Safe Mode",
        cuda_available=False,
        device_name="CPU",
        vram_gb=0.0,
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        cpu_cores=cores,
        cellpose_max_dim=512 if is_tiny_cloud else 640,
        cnn_batch_size=8 if is_tiny_cloud else 16,
        onnx_threads=1 if is_tiny_cloud else 2,
        recommend_cellpose=False,
        recommend_browser_gpu=True,
        os_name=platform.system(),
    )
