"""
HOTVER MOTION CONTROL - Video & Image Processor
Kiểm tra tính hợp lệ ảnh/video, tiền xử lý ảnh nhân vật, chuẩn hóa FPS/kích thước video mẫu,
trích xuất âm thanh và xuất MP4 chuẩn H.264.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from config import (
    MAX_IMAGE_SIZE_MB,
    MAX_VIDEO_DURATION_SEC,
    MAX_VIDEO_SIZE_MB,
    MIN_IMAGE_DIM,
    MIN_VIDEO_DURATION_SEC,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
)
from utils.logger import get_logger

logger = get_logger("video_processor")


class MediaValidationError(ValueError):
    """Lỗi dữ liệu ảnh hoặc video đầu vào không hợp lệ."""


@dataclass
class VideoMetadata:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    has_audio: bool


def validate_image_file(image_path: str | Path) -> Tuple[Path, Tuple[int, int]]:
    """Kiểm tra file ảnh nhân vật có tồn tại, đúng định dạng và hợp lệ hay không."""
    if not image_path:
        raise MediaValidationError("Vui lòng tải lên ảnh nhân vật trước khi tiếp tục.")

    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise MediaValidationError(f"Không tìm thấy file ảnh: {path.name}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        raise MediaValidationError(
            f"Định dạng ảnh '{ext}' không được hỗ trợ. Vui lòng dùng JPG, JPEG, PNG hoặc WEBP."
        )

    size_mb = path.stat().st_size / (1024 ** 2)
    if size_mb <= 0:
        raise MediaValidationError("File ảnh bị rỗng (0 byte).")
    if size_mb > MAX_IMAGE_SIZE_MB:
        raise MediaValidationError(
            f"Kích thước ảnh ({size_mb:.1f} MB) vượt quá giới hạn cho phép ({MAX_IMAGE_SIZE_MB} MB)."
        )

    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            w, h = img.size
    except Exception as exc:
        raise MediaValidationError(f"File ảnh bị hỏng hoặc không thể đọc được: {exc}") from exc

    if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
        raise MediaValidationError(
            f"Độ phân giải ảnh quá nhỏ ({w}x{h}). Yêu cầu tối thiểu {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM} px."
        )

    return path, (w, h)


def _probe_has_audio(video_path: Path) -> bool:
    """Kiểm tra video có stream âm thanh hay không bằng ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        return "audio" in res.stdout.lower()
    except Exception:
        return False


def validate_video_file(video_path: str | Path) -> VideoMetadata:
    """Kiểm tra file video chuyển động tham chiếu."""
    if not video_path:
        raise MediaValidationError("Vui lòng tải lên video chuyển động tham chiếu.")

    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise MediaValidationError(f"Không tìm thấy file video: {path.name}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        raise MediaValidationError(
            f"Định dạng video '{ext}' không được hỗ trợ. Vui lòng dùng MP4, MOV hoặc WEBM."
        )

    size_mb = path.stat().st_size / (1024 ** 2)
    if size_mb <= 0:
        raise MediaValidationError("File video bị rỗng (0 byte).")
    if size_mb > MAX_VIDEO_SIZE_MB:
        raise MediaValidationError(
            f"Kích thước video ({size_mb:.1f} MB) vượt quá giới hạn ({MAX_VIDEO_SIZE_MB} MB)."
        )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise MediaValidationError("Không thể mở file video. Video có thể bị hỏng hoặc codec không được hỗ trợ.")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Kiểm tra thực tế có đọc được frame đầu tiên không
        ok, frame = cap.read()
        if not ok or frame is None:
            raise MediaValidationError("Không thể giải mã khung hình từ video đầu vào.")

        if fps <= 0.1 or fps > 240:
            fps = 24.0

        # Nếu container (như WEBM) không báo frame_count, đếm thủ công với giới hạn an toàn
        if frame_count <= 0:
            count = 1
            while count < int(MAX_VIDEO_DURATION_SEC * fps) + 60:
                ret, _ = cap.read()
                if not ret:
                    break
                count += 1
            frame_count = count

        duration_sec = frame_count / fps
    finally:
        cap.release()

    if width < 64 or height < 64:
        raise MediaValidationError(f"Độ phân giải video quá nhỏ ({width}x{height}).")

    if duration_sec < MIN_VIDEO_DURATION_SEC:
        raise MediaValidationError(
            f"Video quá ngắn ({duration_sec:.2f} giây). Yêu cầu tối thiểu {MIN_VIDEO_DURATION_SEC} giây."
        )

    if duration_sec > MAX_VIDEO_DURATION_SEC:
        raise MediaValidationError(
            f"Video dài {duration_sec:.1f} giây, vượt quá giới hạn tối đa {MAX_VIDEO_DURATION_SEC:.0f} giây. "
            "Vui lòng cắt ngắn video mẫu trước khi tải lên."
        )

    has_audio = _probe_has_audio(path)
    return VideoMetadata(
        path=path,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_sec=duration_sec,
        has_audio=has_audio,
    )


def preprocess_reference_image(
    image_path: str | Path,
    target_width: int,
    target_height: int,
) -> Image.Image:
    """
    Tiền xử lý ảnh nhân vật về đúng (target_width, target_height) theo tỷ lệ khung hình,
    giữ nguyên tỷ lệ nhân vật (cover crop căn giữa ở phần trên để bảo toàn khuôn mặt/đầu).
    """
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        src_w, src_h = img.size

        target_ratio = target_width / target_height
        src_ratio = src_w / src_h

        if src_ratio > target_ratio:
            # Ảnh rộng hơn khung mục tiêu -> resize theo chiều cao, crop ngang căn giữa
            new_h = target_height
            new_w = int(round(src_w * (new_h / src_h)))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            left = (new_w - target_width) // 2
            img = img.crop((left, 0, left + target_width, target_height))
        else:
            # Ảnh cao hơn khung mục tiêu -> resize theo chiều rộng, crop dọc ưu tiên giữ phần trên (đầu/mặt)
            new_w = target_width
            new_h = int(round(src_h * (new_w / src_w)))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            top = int((new_h - target_height) * 0.2)
            top = max(0, min(top, new_h - target_height))
            img = img.crop((0, top, target_width, top + target_height))

        return img


def extract_normalized_video_frames(
    video_path: str | Path,
    target_width: int,
    target_height: int,
    target_fps: int,
    max_duration_sec: float,
) -> Tuple[List[np.ndarray], float]:
    """
    Đọc video mẫu, chuẩn hóa về target_fps, cắt theo max_duration_sec và resize giữ tỷ lệ (letterbox/crop).
    Trả về danh sách frame RGB uint8 và thời lượng thực tế (giây).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise MediaValidationError(f"Không thể mở video: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if src_fps <= 0.1 or src_fps > 240:
        src_fps = 24.0

    max_output_frames = max(2, int(round(max_duration_sec * target_fps)))
    frames_rgb: List[np.ndarray] = []

    try:
        src_frames: List[np.ndarray] = []
        max_src_frames = int(round((max_duration_sec + 1.0) * src_fps))
        while len(src_frames) < max_src_frames:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            src_frames.append(frame_bgr)
    finally:
        cap.release()

    if not src_frames:
        raise MediaValidationError("Không đọc được khung hình nào từ video tham chiếu.")

    actual_duration = min(len(src_frames) / src_fps, max_duration_sec)
    target_count = max(2, min(max_output_frames, int(round(actual_duration * target_fps))))

    # Lấy mẫu khung hình đều theo thời gian thực để chuẩn hóa FPS chính xác
    indices = np.linspace(0, len(src_frames) - 1, num=target_count)
    for idx in indices:
        frame_bgr = src_frames[int(round(idx))]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = _resize_cover_rgb(frame_rgb, target_width, target_height)
        frames_rgb.append(resized)

    return frames_rgb, target_count / float(target_fps)


def _resize_cover_rgb(frame_rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    src_ratio = w / h
    target_ratio = target_w / target_h

    if src_ratio > target_ratio:
        new_h = target_h
        new_w = max(target_w, int(round(w * (new_h / h))))
        interp = cv2.INTER_AREA if new_h < h else cv2.INTER_CUBIC
        resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=interp)
        left = (new_w - target_w) // 2
        return resized[:, left : left + target_w]
    else:
        new_w = target_w
        new_h = max(target_h, int(round(h * (new_w / w))))
        interp = cv2.INTER_AREA if new_w < w else cv2.INTER_CUBIC
        resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=interp)
        top = int((new_h - target_h) * 0.25)
        top = max(0, min(top, new_h - target_h))
        return resized[top : top + target_h, :]


def save_frames_to_mp4(
    frames_rgb: List[np.ndarray],
    output_path: str | Path,
    fps: float,
) -> Path:
    """Xuất danh sách frame RGB sang MP4 chuẩn H.264 (tương thích mọi trình duyệt và Gradio)."""
    if not frames_rgb:
        raise RuntimeError("Danh sách khung hình rỗng, không thể xuất video MP4.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb[0].shape[:2]

    # Bảo đảm kích thước chẵn cho H.264 yuv420p
    even_w = w - (w % 2)
    even_h = h - (h % 2)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{even_w}x{even_h}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "-",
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
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            assert proc.stdin is not None
            for frame in frames_rgb:
                if frame.shape[1] != even_w or frame.shape[0] != even_h:
                    frame = cv2.resize(frame, (even_w, even_h), interpolation=cv2.INTER_AREA)
                proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            proc.stdin.close()
            _, stderr = proc.communicate(timeout=300)
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg xuất MP4 thất bại: {stderr.decode('utf-8', errors='ignore')[-500:]}")
            return out_path
        except Exception:
            proc.kill()
            raise

    # Fallback OpenCV VideoWriter nếu hệ thống chưa có ffmpeg
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (even_w, even_h))
    if not writer.isOpened():
        raise RuntimeError("Không thể khởi tạo bộ mã hóa video MP4 (cần cài đặt ffmpeg).")
    try:
        for frame in frames_rgb:
            if frame.shape[1] != even_w or frame.shape[0] != even_h:
                frame = cv2.resize(frame, (even_w, even_h), interpolation=cv2.INTER_AREA)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()

    return out_path


def mux_audio_from_source(
    video_path: str | Path,
    source_video_with_audio: str | Path,
    output_path: str | Path,
    duration_sec: float,
) -> Tuple[Path, bool, str]:
    """
    Ghép âm thanh từ video mẫu gốc vào video kết quả bằng FFmpeg.
    Trả về (đường dẫn file kết quả, thành công hay không, thông báo).
    """
    video_path = Path(video_path)
    source_path = Path(source_video_with_audio)
    out_path = Path(output_path)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        shutil.copy2(video_path, out_path)
        return out_path, False, "FFmpeg chưa được cài đặt — bỏ qua bước ghép âm thanh."

    if not _probe_has_audio(source_path):
        shutil.copy2(video_path, out_path)
        return out_path, False, "Video tham chiếu gốc không có âm thanh."

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(source_path),
        "-t",
        f"{duration_sec:.3f}",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if res.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        logger.warning("Ghép âm thanh thất bại: %s", res.stderr[-400:])
        shutil.copy2(video_path, out_path)
        return out_path, False, "Không thể ghép âm thanh từ video gốc; đã giữ nguyên video không âm thanh."

    return out_path, True, "Đã ghép âm thanh từ video mẫu thành công."
