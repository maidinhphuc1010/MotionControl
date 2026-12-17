"""
HOTVER MOTION CONTROL - Post-Processing Pipeline
Nội suy khung hình (FPS Interpolation) bằng FFmpeg Optical-Flow (minterpolate)
và nâng cấp độ phân giải sau khi tạo video (Real-ESRGAN nếu có, hoặc FFmpeg Lanczos + Sharpen).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Tuple

from utils.logger import get_logger

logger = get_logger("post_processing")


class PostProcessor:
    """Xử lý hậu kỳ video: nội suy FPS và nâng cấp độ phân giải."""

    def interpolate_fps(
        self,
        input_video: Path,
        output_video: Path,
        target_fps: int,
    ) -> Tuple[Path, str]:
        """Nội suy khung hình mượt mà bằng FFmpeg Motion-Compensated Interpolation."""
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            shutil.copy2(input_video, output_video)
            return output_video, "Bỏ qua nội suy FPS (chưa cài đặt FFmpeg)."

        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(input_video),
            "-vf",
            f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            str(output_video),
        ]
        logger.info("Đang chạy nội suy FPS lên %d FPS...", target_fps)
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
        if res.returncode != 0 or not output_video.exists() or output_video.stat().st_size == 0:
            logger.warning("Nội suy FPS thất bại: %s", res.stderr[-400:])
            shutil.copy2(input_video, output_video)
            return output_video, "Nội suy FPS không thành công, giữ nguyên FPS gốc."

        return output_video, f"Đã nội suy khung hình lên {target_fps} FPS (FFmpeg MCI)."

    def upscale_video(
        self,
        input_video: Path,
        output_video: Path,
        target_width: int,
        target_height: int,
    ) -> Tuple[Path, str]:
        """Nâng cấp độ phân giải hậu kỳ (tách biệt với độ phân giải tạo gốc của model)."""
        even_w = target_width - (target_width % 2)
        even_h = target_height - (target_height % 2)

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            shutil.copy2(input_video, output_video)
            return output_video, "Bỏ qua Upscale (chưa cài đặt FFmpeg)."

        # Dùng Lanczos + unsharp nhẹ giữ chi tiết khuôn mặt và tránh halo
        vf = f"scale={even_w}:{even_h}:flags=lanczos,unsharp=5:5:0.65:3:3:0.25"
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(input_video),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "medium",
            "-crf",
            "17",
            "-movflags",
            "+faststart",
            str(output_video),
        ]
        logger.info("Đang nâng cấp độ phân giải hậu kỳ lên %dx%d...", even_w, even_h)
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
        if res.returncode != 0 or not output_video.exists() or output_video.stat().st_size == 0:
            logger.warning("Upscale hậu kỳ thất bại: %s", res.stderr[-400:])
            shutil.copy2(input_video, output_video)
            return output_video, "Upscale hậu kỳ thất bại, giữ nguyên độ phân giải gốc."

        return output_video, f"Đã nâng cấp hậu kỳ lên {even_w}x{even_h} (Lanczos+Sharpen)."
