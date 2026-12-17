"""
HOTVER MOTION CONTROL - System Information Collector
Thu thập thông tin GPU, VRAM, RAM, ổ đĩa và trạng thái môi trường theo thời gian thực.
"""

from __future__ import annotations

import platform
import shutil
import sys
from dataclasses import dataclass
from typing import Dict

from config import BASE_DIR

try:
    import psutil
except ImportError:
    psutil = None

try:
    import torch
except ImportError:
    torch = None


@dataclass
class SystemMetrics:
    gpu_available: bool
    gpu_name: str
    vram_total_gb: float
    vram_used_gb: float
    vram_free_gb: float
    ram_total_gb: float
    ram_used_gb: float
    disk_total_gb: float
    disk_free_gb: float
    cuda_version: str
    torch_version: str
    python_version: str
    is_colab: bool


def is_running_in_colab() -> bool:
    """Kiểm tra ứng dụng có đang chạy trên Google Colab hay không."""
    return "google.colab" in sys.modules or "COLAB_GPU" in __import__("os").environ


def get_system_metrics() -> SystemMetrics:
    """Lấy thông số phần cứng hiện tại của hệ thống."""
    gpu_available = False
    gpu_name = "Không có GPU CUDA (CPU)"
    vram_total_gb = 0.0
    vram_used_gb = 0.0
    vram_free_gb = 0.0
    cuda_version = "N/A"
    torch_version = getattr(torch, "__version__", "Chưa cài đặt") if torch is not None else "Chưa cài đặt"

    if torch is not None and torch.cuda.is_available():
        try:
            gpu_available = True
            device_idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(device_idx)
            gpu_name = props.name
            vram_total_gb = props.total_memory / (1024 ** 3)
            free_bytes, total_bytes = torch.cuda.mem_get_info(device_idx)
            vram_free_gb = free_bytes / (1024 ** 3)
            vram_used_gb = (total_bytes - free_bytes) / (1024 ** 3)
            cuda_version = torch.version.cuda or "N/A"
        except Exception:
            pass

    ram_total_gb = 0.0
    ram_used_gb = 0.0
    if psutil is not None:
        vm = psutil.virtual_memory()
        ram_total_gb = vm.total / (1024 ** 3)
        ram_used_gb = vm.used / (1024 ** 3)

    disk_total_gb = 0.0
    disk_free_gb = 0.0
    try:
        usage = shutil.disk_usage(str(BASE_DIR))
        disk_total_gb = usage.total / (1024 ** 3)
        disk_free_gb = usage.free / (1024 ** 3)
    except OSError:
        pass

    return SystemMetrics(
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        vram_total_gb=round(vram_total_gb, 2),
        vram_used_gb=round(vram_used_gb, 2),
        vram_free_gb=round(vram_free_gb, 2),
        ram_total_gb=round(ram_total_gb, 2),
        ram_used_gb=round(ram_used_gb, 2),
        disk_total_gb=round(disk_total_gb, 2),
        disk_free_gb=round(disk_free_gb, 2),
        cuda_version=cuda_version,
        torch_version=torch_version,
        python_version=platform.python_version(),
        is_colab=is_running_in_colab(),
    )


def format_status_bar_html(model_status: str, system_status: str) -> str:
    """Tạo thanh trạng thái hệ thống dạng HTML cho giao diện Gradio."""
    m = get_system_metrics()
    vram_text = (
        f"{m.vram_used_gb:.1f} / {m.vram_total_gb:.1f} GB"
        if m.gpu_available
        else "0.0 / 0.0 GB"
    )
    ram_text = f"{m.ram_used_gb:.1f} / {m.ram_total_gb:.1f} GB" if m.ram_total_gb > 0 else "N/A"
    disk_text = f"Trống {m.disk_free_gb:.1f} / {m.disk_total_gb:.1f} GB"
    gpu_badge_cls = "badge-ok" if m.gpu_available else "badge-warn"
    sys_badge_cls = "badge-ok" if "Sẵn sàng" in system_status else "badge-active"

    return f"""
    <div class="hmc-status-bar">
      <div class="hmc-stat-item">
        <span class="hmc-stat-label">GPU</span>
        <span class="hmc-stat-value {gpu_badge_cls}">{m.gpu_name}</span>
      </div>
      <div class="hmc-stat-item">
        <span class="hmc-stat-label">VRAM (Đang dùng / Tổng)</span>
        <span class="hmc-stat-value">{vram_text}</span>
      </div>
      <div class="hmc-stat-item">
        <span class="hmc-stat-label">RAM</span>
        <span class="hmc-stat-value">{ram_text}</span>
      </div>
      <div class="hmc-stat-item">
        <span class="hmc-stat-label">Ổ đĩa</span>
        <span class="hmc-stat-value">{disk_text}</span>
      </div>
      <div class="hmc-stat-item">
        <span class="hmc-stat-label">Trạng thái Model</span>
        <span class="hmc-stat-value">{model_status}</span>
      </div>
      <div class="hmc-stat-item">
        <span class="hmc-stat-label">Hệ thống</span>
        <span class="hmc-stat-value {sys_badge_cls}">{system_status}</span>
      </div>
    </div>
    """


def check_environment_compatibility() -> Dict[str, str]:
    """Kiểm tra tính tương thích giữa Python, PyTorch, CUDA và các thư viện chính."""
    report: Dict[str, str] = {
        "python": platform.python_version(),
        "torch": "Chưa cài đặt",
        "cuda": "Không khả dụng",
        "diffusers": "Chưa cài đặt",
        "onnxruntime": "Chưa cài đặt",
        "cv2": "Chưa cài đặt",
        "ffmpeg": "Chưa cài đặt",
    }

    if torch is not None:
        report["torch"] = torch.__version__
        report["cuda"] = (
            f"CUDA {torch.version.cuda} ({torch.cuda.get_device_name(0)})"
            if torch.cuda.is_available()
            else "Không có GPU CUDA"
        )

    for pkg in ("diffusers", "onnxruntime", "cv2"):
        try:
            mod = __import__(pkg)
            report[pkg] = getattr(mod, "__version__", "Đã cài đặt")
        except ImportError:
            pass

    if shutil.which("ffmpeg"):
        report["ffmpeg"] = "Sẵn sàng"

    return report
