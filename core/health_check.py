"""
HOTVER MOTION CONTROL - System Health Check Module
Kiểm tra toàn diện 24 hạng mục: Python, PyTorch, TorchVision, CUDA, GPU, VRAM, RAM, Ổ đĩa,
NumPy, OpenCV, Diffusers, Transformers, Accelerate, Gradio, ONNX Runtime, ONNX CUDA Provider,
FFmpeg, HF Token, quyền truy cập gated model, các checkpoint model, khả năng ghi file & encode video.
Trả về trạng thái PASS / WARNING / FAIL kèm hướng dẫn xử lý rõ ràng.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from config import (
    MODELS_DIR,
    OUTPUTS_DIR,
    SUPPORTED_PYTHON_MAX_EXCLUSIVE,
    SUPPORTED_PYTHON_MIN,
    TEMP_DIR,
)
from utils.logger import get_logger
from utils.system_info import get_system_metrics

logger = get_logger("health_check")


@dataclass
class HealthCheckItem:
    name: str
    status: str  # "PASS" | "WARNING" | "FAIL"
    detail: str
    required: bool = True


@dataclass
class HealthCheckReport:
    items: List[HealthCheckItem] = field(default_factory=list)

    @property
    def passed_count(self) -> int:
        return sum(1 for i in self.items if i.status == "PASS")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.items if i.status == "WARNING")

    @property
    def failed_count(self) -> int:
        return sum(1 for i in self.items if i.status == "FAIL")

    @property
    def required_failures(self) -> List[HealthCheckItem]:
        return [i for i in self.items if i.required and i.status == "FAIL"]

    @property
    def can_generate(self) -> bool:
        return len(self.required_failures) == 0

    @property
    def overall_status(self) -> str:
        if not self.can_generate:
            return "FAIL"
        if self.warning_count > 0:
            return "WARNING"
        return "PASS"

    def to_markdown(self) -> str:
        icon = {"PASS": "✅", "WARNING": "⚠️", "FAIL": "❌"}
        lines = [
            f"### Trạng thái hệ thống: **{self.overall_status}** "
            f"(PASS: {self.passed_count} | WARNING: {self.warning_count} | FAIL: {self.failed_count})",
            "",
            "| Hạng mục | Trạng thái | Bắt buộc | Chi tiết |",
            "| :--- | :---: | :---: | :--- |",
        ]
        for item in self.items:
            req_str = "Có" if item.required else "Tùy chọn"
            lines.append(
                f"| {item.name} | {icon.get(item.status, '')} {item.status} | {req_str} | {item.detail} |"
            )
        return "\n".join(lines)

    def to_console_text(self) -> str:
        lines = [
            f"=== HOTVER MOTION CONTROL — SYSTEM HEALTH CHECK ({self.overall_status}) ===",
            f"PASS: {self.passed_count} | WARNING: {self.warning_count} | FAIL: {self.failed_count}",
        ]
        for item in self.items:
            tag = "[BẮT BUỘC]" if item.required else "[TÙY CHỌN]"
            lines.append(f"  [{item.status:<7}] {tag} {item.name}: {item.detail}")
        return "\n".join(lines)


def _check_package(pkg_name: str, import_name: Optional[str] = None, required: bool = True) -> HealthCheckItem:
    mod_name = import_name or pkg_name
    try:
        mod = __import__(mod_name)
        ver = getattr(mod, "__version__", "Đã cài đặt")
        return HealthCheckItem(pkg_name, "PASS", f"Phiên bản {ver}", required=required)
    except Exception as exc:
        return HealthCheckItem(
            pkg_name,
            "FAIL" if required else "WARNING",
            f"Không thể import `{mod_name}`: {exc}",
            required=required,
        )


def run_system_health_check(
    check_remote_hf: bool = False,
    hf_token: Optional[str] = None,
    require_gpu: bool = True,
    models_dir: Path = MODELS_DIR,
) -> HealthCheckReport:
    """
    Chạy kiểm tra toàn diện hệ thống.
    - `check_remote_hf=True`: gửi yêu cầu nhẹ tới Hugging Face kiểm tra quyền truy cập gated model SVD XT 1.1.
    - `require_gpu=True`: đánh dấu FAIL nếu không có GPU CUDA (chặn tạo video trên CPU).
    """
    report = HealthCheckReport()

    # 1. Phiên bản Python
    py_ver = sys.version_info[:3]
    py_str = f"{py_ver[0]}.{py_ver[1]}.{py_ver[2]}"
    if SUPPORTED_PYTHON_MIN <= py_ver[:2] < SUPPORTED_PYTHON_MAX_EXCLUSIVE:
        report.items.append(HealthCheckItem("Python", "PASS", f"Python {py_str} (tương thích)", required=True))
    elif py_ver[:2] >= SUPPORTED_PYTHON_MAX_EXCLUSIVE:
        report.items.append(
            HealthCheckItem(
                "Python",
                "WARNING",
                f"Python {py_str} (Python 3.13+ có thể thiếu wheel cho decord/onnxruntime/numpy<2.1; khuyên dùng Python 3.12 trên Colab).",
                required=False,
            )
        )
    else:
        report.items.append(
            HealthCheckItem("Python", "FAIL", f"Python {py_str} quá cũ (yêu cầu >= 3.10).", required=True)
        )

    # 2-3. PyTorch & TorchVision
    report.items.append(_check_package("PyTorch", "torch", required=True))
    report.items.append(_check_package("TorchVision", "torchvision", required=True))

    # 4-8. CUDA, GPU, VRAM, RAM, Ổ đĩa
    m = get_system_metrics()
    if m.gpu_available:
        report.items.append(HealthCheckItem("CUDA", "PASS", f"CUDA {m.cuda_version}", required=require_gpu))
        report.items.append(HealthCheckItem("GPU", "PASS", m.gpu_name, required=require_gpu))
        vram_status = "PASS" if m.vram_total_gb >= 12.0 else "WARNING"
        report.items.append(
            HealthCheckItem(
                "VRAM",
                vram_status,
                f"Đang dùng {m.vram_used_gb:.1f} / Tổng {m.vram_total_gb:.1f} GB (Trống {m.vram_free_gb:.1f} GB)",
                required=require_gpu,
            )
        )
    else:
        status_no_gpu = "FAIL" if require_gpu else "WARNING"
        report.items.append(HealthCheckItem("CUDA", status_no_gpu, "CUDA không khả dụng", required=require_gpu))
        report.items.append(
            HealthCheckItem("GPU", status_no_gpu, "Không phát hiện GPU NVIDIA (cần T4/L4/A100)", required=require_gpu)
        )
        report.items.append(HealthCheckItem("VRAM", status_no_gpu, "0.0 GB", required=require_gpu))

    ram_status = "PASS" if m.ram_total_gb >= 10.0 else "WARNING"
    report.items.append(
        HealthCheckItem("RAM", ram_status, f"Đang dùng {m.ram_used_gb:.1f} / Tổng {m.ram_total_gb:.1f} GB", required=False)
    )
    disk_status = "PASS" if m.disk_free_gb >= 10.0 else ("WARNING" if m.disk_free_gb >= 3.0 else "FAIL")
    report.items.append(
        HealthCheckItem(
            "Ổ đĩa",
            disk_status,
            f"Trống {m.disk_free_gb:.1f} / Tổng {m.disk_total_gb:.1f} GB",
            required=True,
        )
    )

    # 9-14. Các thư viện AI & Web cốt lõi
    report.items.append(_check_package("NumPy", "numpy", required=True))
    report.items.append(_check_package("OpenCV", "cv2", required=True))
    report.items.append(_check_package("Diffusers", "diffusers", required=True))
    report.items.append(_check_package("Transformers", "transformers", required=True))
    report.items.append(_check_package("Accelerate", "accelerate", required=True))
    report.items.append(_check_package("Gradio", "gradio", required=True))

    # 15-16. ONNX Runtime & CUDA Provider
    ort_item = _check_package("ONNX Runtime", "onnxruntime", required=True)
    report.items.append(ort_item)
    if ort_item.status == "PASS":
        try:
            import onnxruntime as ort

            providers = ort.get_available_providers()
            if "CUDAExecutionProvider" in providers:
                report.items.append(
                    HealthCheckItem("ONNX CUDA Provider", "PASS", f"Providers: {', '.join(providers)}", required=False)
                )
            else:
                report.items.append(
                    HealthCheckItem(
                        "ONNX CUDA Provider",
                        "WARNING",
                        f"Chỉ có {', '.join(providers)} (DWPose sẽ chạy trên CPU, chậm hơn GPU).",
                        required=False,
                    )
                )
        except Exception as exc:
            report.items.append(HealthCheckItem("ONNX CUDA Provider", "WARNING", str(exc), required=False))
    else:
        report.items.append(HealthCheckItem("ONNX CUDA Provider", "FAIL", "Thiếu onnxruntime", required=False))

    # 17. FFmpeg
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        report.items.append(HealthCheckItem("FFmpeg", "PASS", f"Sẵn sàng ({ffmpeg_bin})", required=True))
    else:
        report.items.append(
            HealthCheckItem("FFmpeg", "FAIL", "Không tìm thấy ffmpeg trong PATH (cần cho MP4/âm thanh).", required=True)
        )

    # 18-22. Model Checkpoints, HF Token & Quyền truy cập gated model
    from core.model_loader import ModelLoader

    loader = ModelLoader(models_dir=models_dir)
    dwpose_ok = loader.is_dwpose_ready()
    mm_ok = loader.is_mimicmotion_ckpt_ready()
    svd_ok = loader.is_svd_ready()

    resolved_token, token_source = loader.get_hf_token_with_source(hf_token)
    if resolved_token:
        report.items.append(
            HealthCheckItem(
                "Hugging Face Token",
                "PASS",
                f"Đã tự động nhận từ {token_source} (ẩn giá trị vì bảo mật).",
                required=False,
            )
        )
    elif svd_ok:
        report.items.append(
            HealthCheckItem(
                "Hugging Face Token",
                "PASS",
                "Không bắt buộc (SVD XT 1.1 đã có sẵn đầy đủ trong cache).",
                required=False,
            )
        )
    else:
        report.items.append(
            HealthCheckItem(
                "Hugging Face Token",
                "WARNING",
                "Chưa thiết lập HF_TOKEN (cần Token để tải lần đầu base model SVD XT 1.1).",
                required=False,
            )
        )

    if check_remote_hf and not svd_ok:
        ok_access, access_msg = loader.verify_gated_model_access(hf_token=resolved_token)
        report.items.append(
            HealthCheckItem(
                "Quyền truy cập model (SVD XT 1.1)",
                "PASS" if ok_access else "FAIL",
                access_msg,
                required=False,
            )
        )
    else:
        report.items.append(
            HealthCheckItem(
                "Quyền truy cập model (SVD XT 1.1)",
                "PASS" if svd_ok else "WARNING",
                "SVD XT 1.1 đã có trong cache cục bộ." if svd_ok else "Chưa kiểm tra trực tuyến (sẽ kiểm tra khi tải).",
                required=False,
            )
        )

    report.items.append(
        HealthCheckItem(
            "DWPose checkpoint",
            "PASS" if dwpose_ok else "WARNING",
            f"Sẵn sàng tại {loader.dwpose_dir}" if dwpose_ok else "Chưa tải (sẽ tự tải khi chạy).",
            required=False,
        )
    )
    report.items.append(
        HealthCheckItem(
            "MimicMotion checkpoint",
            "PASS" if mm_ok else "WARNING",
            f"Sẵn sàng tại {loader.mimicmotion_dir}" if mm_ok else "Chưa tải (sẽ tự tải khi chạy).",
            required=False,
        )
    )
    report.items.append(
        HealthCheckItem(
            "SVD XT 1.1",
            "PASS" if svd_ok else "WARNING",
            f"Sẵn sàng tại {loader.svd_dir}" if svd_ok else "Chưa tải (sẽ tự tải khi chạy).",
            required=False,
        )
    )

    # 23. Khả năng ghi file (models, outputs, temp)
    try:
        for target_dir in (models_dir, OUTPUTS_DIR, TEMP_DIR):
            target_dir.mkdir(parents=True, exist_ok=True)
            probe = target_dir / ".hotver_write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
        report.items.append(
            HealthCheckItem("Khả năng ghi file", "PASS", f"Ghi/xóa thành công tại {OUTPUTS_DIR} & {TEMP_DIR}", required=True)
        )
    except Exception as exc:
        report.items.append(HealthCheckItem("Khả năng ghi file", "FAIL", f"Không có quyền ghi file: {exc}", required=True))

    # 24. Khả năng đọc và encode video MP4
    try:
        import numpy as np
        from core.video_processor import save_frames_to_mp4, verify_mp4_playable

        with tempfile.TemporaryDirectory() as td:
            sample_frames = [np.full((64, 64, 3), i * 40, dtype=np.uint8) for i in range(4)]
            out_test = Path(td) / "health_test.mp4"
            save_frames_to_mp4(sample_frames, out_test, fps=12)
            ok_play, play_msg = verify_mp4_playable(out_test)
            if ok_play:
                report.items.append(
                    HealthCheckItem("Đọc & Encode video MP4", "PASS", play_msg, required=True)
                )
            else:
                report.items.append(
                    HealthCheckItem("Đọc & Encode video MP4", "FAIL", play_msg, required=True)
                )
    except Exception as exc:
        report.items.append(
            HealthCheckItem("Đọc & Encode video MP4", "FAIL", f"Lỗi encode/đọc thử nghiệm: {exc}", required=True)
        )

    return report
