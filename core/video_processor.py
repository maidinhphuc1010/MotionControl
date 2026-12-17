"""
HOTVER MOTION CONTROL - Video & Image Processor
Kiểm tra tính hợp lệ ảnh/video, tiền xử lý ảnh nhân vật, chuẩn hóa FPS/kích thước video mẫu,
trích xuất âm thanh và xuất MP4 chuẩn H.264 (yuv420p) + AAC an toàn vòng đời subprocess FFmpeg.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from config import (
    MAX_IMAGE_SIZE_MB,
    MAX_VIDEO_DURATION_SEC,
    MAX_VIDEO_SIZE_MB,
    MIN_IMAGE_DIM,
    MIN_OUTPUT_DURATION_SEC,
    MIN_VIDEO_DURATION_SEC,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
)
from utils.logger import get_logger

logger = get_logger("video_processor")


class MediaValidationError(ValueError):
    """Lỗi dữ liệu ảnh hoặc video đầu vào không hợp lệ."""


class FFmpegEncodeError(RuntimeError):
    """Lỗi trong quá trình mã hóa hoặc ghép âm thanh bằng FFmpeg."""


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


def probe_video_duration_and_fps(video_path: str | Path) -> Dict[str, float]:
    """
    Đọc thời lượng thực tế (giây), FPS và độ phân giải của video bằng FFprobe
    (fallback OpenCV nếu máy chưa có ffprobe).
    """
    path = Path(video_path)
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,duration,nb_frames:format=duration",
            "-of",
            "json",
            str(path),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
            if res.returncode == 0 and res.stdout.strip():
                data = json.loads(res.stdout)
                streams = data.get("streams") or []
                fmt = data.get("format") or {}
                if streams:
                    s0 = streams[0]
                    w = float(s0.get("width") or 0)
                    h = float(s0.get("height") or 0)
                    rate_str = s0.get("avg_frame_rate") or s0.get("r_frame_rate") or "0/1"
                    fps = 0.0
                    if "/" in str(rate_str):
                        num, den = str(rate_str).split("/", 1)
                        if float(den) > 0:
                            fps = float(num) / float(den)
                    else:
                        fps = float(rate_str or 0.0)
                    dur_val = s0.get("duration") or fmt.get("duration")
                    duration = float(dur_val) if dur_val not in (None, "N/A", "") else 0.0
                    nb_frames = float(s0.get("nb_frames") or 0)
                    if duration <= 0 and nb_frames > 0 and fps > 0:
                        duration = nb_frames / fps
                    if duration > 0 and w > 0 and h > 0:
                        return {
                            "width": w,
                            "height": h,
                            "fps": round(fps, 3),
                            "duration_sec": round(duration, 3),
                            "nb_frames": nb_frames if nb_frames > 0 else round(duration * fps),
                            "source": 1.0,  # 1.0 = ffprobe
                        }
        except Exception as exc:
            logger.warning("FFprobe không đọc được metadata cho %s: %s", path.name, exc)

    cap = cv2.VideoCapture(str(path))
    try:
        w = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = (n_frames / fps) if (fps > 0 and n_frames > 0) else 0.0
        return {
            "width": w,
            "height": h,
            "fps": round(fps, 3),
            "duration_sec": round(duration, 3),
            "nb_frames": n_frames,
            "source": 0.0,  # 0.0 = opencv
        }
    finally:
        cap.release()


def resolve_target_duration(
    video_meta: VideoMetadata,
    requested_duration_sec: float,
    use_reference_duration: bool = False,
) -> float:
    """
    Xác định và kiểm tra thời lượng mục tiêu của video đầu ra (>= 10 giây).
    - Nếu video tham chiếu ngắn hơn thời lượng yêu cầu -> báo lỗi rõ ràng, KHÔNG tự động lặp chuyển động.
    - Nếu chọn 'Theo thời lượng video tham chiếu' nhưng video mẫu < 10 giây -> báo lỗi rõ ràng.
    """
    if use_reference_duration:
        if video_meta.duration_sec + 0.1 < MIN_OUTPUT_DURATION_SEC:
            raise MediaValidationError(
                f"Video tham chiếu chỉ dài {video_meta.duration_sec:.1f} giây, ngắn hơn mức tối thiểu "
                f"{MIN_OUTPUT_DURATION_SEC:.0f} giây. Vui lòng tải lên video chuyển động dài tối thiểu "
                f"{MIN_OUTPUT_DURATION_SEC:.0f} giây (hệ thống không tự động lặp chuyển động)."
            )
        return min(video_meta.duration_sec, MAX_VIDEO_DURATION_SEC)

    if requested_duration_sec < MIN_OUTPUT_DURATION_SEC:
        raise MediaValidationError(
            f"Thời lượng yêu cầu ({requested_duration_sec:.1f}s) nhỏ hơn mức tối thiểu "
            f"{MIN_OUTPUT_DURATION_SEC:.0f} giây. Vui lòng chọn từ 10s trở lên (10s, 15s, 20s, 30s, 60s)."
        )

    if video_meta.duration_sec + 0.15 < requested_duration_sec:
        raise MediaValidationError(
            f"Video chuyển động tham chiếu chỉ dài {video_meta.duration_sec:.1f} giây, ngắn hơn thời lượng "
            f"bạn yêu cầu ({requested_duration_sec:.0f} giây). Hệ thống không tự động lặp chuyển động để tránh "
            "giật khung hình. Vui lòng tải lên video tham chiếu dài hơn hoặc chọn tùy chọn 'Theo thời lượng video tham chiếu' (nếu >= 10s)."
        )

    return float(requested_duration_sec)


def verify_mp4_playable(
    video_path: str | Path,
    min_expected_duration_sec: Optional[float] = None,
) -> Tuple[bool, str]:
    """
    Kiểm tra file MP4 đã xuất có tồn tại, dung lượng hợp lệ, giải mã được frame
    và (nếu có min_expected_duration_sec) xác minh thời lượng thực tế bằng FFprobe không bị ngắn hơn yêu cầu.
    """
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        return False, f"File video không tồn tại: {path}"
    size = path.stat().st_size
    if size < 256:
        return False, f"File video quá nhỏ hoặc bị hỏng ({size} bytes)."

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False, "OpenCV không thể mở file MP4 sau khi xuất."
    try:
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            return False, "Không thể giải mã khung hình đầu tiên từ file MP4 kết quả."
        h, w = frame.shape[:2]
    finally:
        cap.release()

    probe = probe_video_duration_and_fps(path)
    actual_dur = probe["duration_sec"]
    actual_fps = probe["fps"]
    n_frames = int(probe["nb_frames"])
    probe_tag = "FFprobe" if probe["source"] >= 1.0 else "OpenCV"

    if min_expected_duration_sec is not None and min_expected_duration_sec > 0:
        # Cho phép sai số làm tròn tối đa 1.5 frame (~0.13s ở 12 FPS)
        tolerance = max(0.2, 1.5 / max(actual_fps, 12.0))
        if actual_dur + tolerance < min_expected_duration_sec:
            return (
                False,
                f"Video đầu ra ({actual_dur:.2f}s theo {probe_tag}) ngắn hơn thời lượng yêu cầu "
                f"({min_expected_duration_sec:.2f}s). Không báo hoàn thành khi video bị thiếu thời lượng.",
            )

    return (
        True,
        f"MP4 hợp lệ ({probe_tag}: {w}x{h}, {actual_dur:.2f}s, {actual_fps:.2f} FPS, {n_frames} frames, {size / 1024:.1f} KB).",
    )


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

        ok, frame = cap.read()
        if not ok or frame is None:
            raise MediaValidationError("Không thể giải mã khung hình từ video đầu vào.")

        if fps <= 0.1 or fps > 240:
            fps = 24.0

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
            new_h = target_height
            new_w = int(round(src_w * (new_h / src_h)))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            left = (new_w - target_width) // 2
            img = img.crop((left, 0, left + target_width, target_height))
        else:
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
    Đọc video mẫu, chuẩn hóa về target_fps, cắt theo max_duration_sec và resize giữ tỷ lệ.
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


def _terminate_process_safely(proc: subprocess.Popen) -> None:
    """Dừng và giải phóng subprocess FFmpeg an toàn, tránh tiến trình zombie hoặc rò rỉ file descriptor."""
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(proc, stream_name, None)
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
            setattr(proc, stream_name, None)
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    except Exception:
        pass


def save_frames_to_mp4(
    frames_rgb: List[np.ndarray],
    output_path: str | Path,
    fps: float,
    cancel_check: Optional[Callable[[], bool]] = None,
    timeout_sec: int = 300,
) -> Path:
    """
    Xuất danh sách frame RGB sang MP4 chuẩn H.264 (yuv420p, +faststart).
    Quản lý vòng đời stdin/stderr an toàn (tránh ValueError: flush of closed file & deadlock).
    """
    if not frames_rgb:
        raise FFmpegEncodeError("Danh sách khung hình rỗng, không thể xuất video MP4.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb[0].shape[:2]

    # Bảo đảm kích thước chẵn cho H.264 yuv420p
    even_w = w - (w % 2)
    even_h = h - (h % 2)
    if even_w < 2 or even_h < 2:
        raise FFmpegEncodeError(f"Kích thước khung hình không hợp lệ để encode MP4: {w}x{h}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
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
        # stdout=DEVNULL tránh deadlock khi buffer stdout đầy; chỉ lấy stderr với loglevel=error
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        broken_pipe = False
        try:
            assert proc.stdin is not None
            for frame in frames_rgb:
                if cancel_check and cancel_check():
                    _terminate_process_safely(proc)
                    raise InterruptedError("Tác vụ đã bị hủy trong quá trình encode video MP4.")
                if frame.shape[1] != even_w or frame.shape[0] != even_h:
                    frame = cv2.resize(frame, (even_w, even_h), interpolation=cv2.INTER_AREA)
                try:
                    proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
                except BrokenPipeError:
                    broken_pipe = True
                    break

            # QUAN TRỌNG: Đóng stdin VÀ gán proc.stdin = None trước khi gọi communicate()
            # để tránh hoàn toàn lỗi `ValueError: flush of closed file` trên Python 3.11/3.12+
            if proc.stdin is not None:
                try:
                    proc.stdin.flush()
                except (BrokenPipeError, OSError, ValueError):
                    pass
                try:
                    proc.stdin.close()
                except (BrokenPipeError, OSError, ValueError):
                    pass
                proc.stdin = None

            _, stderr_bytes = proc.communicate(timeout=timeout_sec)
            stderr_text = (stderr_bytes or b"").decode("utf-8", errors="ignore").strip()

            if proc.returncode != 0 or broken_pipe:
                raise FFmpegEncodeError(
                    f"FFmpeg xuất MP4 thất bại (mã thoát={proc.returncode}): {stderr_text[-600:] or 'Broken pipe'}"
                )
        except subprocess.TimeoutExpired as exc:
            _terminate_process_safely(proc)
            raise FFmpegEncodeError(f"FFmpeg encode vượt quá thời gian cho phép ({timeout_sec}s).") from exc
        except InterruptedError:
            _terminate_process_safely(proc)
            raise
        except FFmpegEncodeError:
            _terminate_process_safely(proc)
            raise
        except Exception as exc:
            _terminate_process_safely(proc)
            raise FFmpegEncodeError(f"Lỗi không xác định khi chạy FFmpeg encode: {exc}") from exc
    else:
        # Fallback OpenCV VideoWriter chỉ khi máy chưa cài FFmpeg
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (even_w, even_h))
        if not writer.isOpened():
            raise FFmpegEncodeError("Không thể khởi tạo bộ mã hóa video MP4 (vui lòng cài đặt ffmpeg).")
        try:
            for frame in frames_rgb:
                if cancel_check and cancel_check():
                    raise InterruptedError("Tác vụ đã bị hủy trong quá trình xuất video.")
                if frame.shape[1] != even_w or frame.shape[0] != even_h:
                    frame = cv2.resize(frame, (even_w, even_h), interpolation=cv2.INTER_AREA)
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()

    # Xác minh file MP4 kết quả thực sự tồn tại và phát được
    ok_mp4, verify_msg = verify_mp4_playable(out_path)
    if not ok_mp4:
        raise FFmpegEncodeError(f"File MP4 sau khi encode không hợp lệ: {verify_msg}")

    return out_path


def mux_audio_from_source(
    video_path: str | Path,
    source_video_with_audio: str | Path,
    output_path: str | Path,
    duration_sec: float,
) -> Tuple[Path, bool, str]:
    """
    Ghép âm thanh từ video mẫu gốc vào video kết quả bằng FFmpeg (AAC 192k + faststart).
    Trả về (đường dẫn file kết quả, thành công hay không, thông báo).
    """
    video_path = Path(video_path)
    source_path = Path(source_video_with_audio)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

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
        "-loglevel",
        "error",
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
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    except subprocess.TimeoutExpired:
        shutil.copy2(video_path, out_path)
        return out_path, False, "Ghép âm thanh quá thời gian; đã giữ nguyên video không âm thanh."

    ok_mp4, _ = verify_mp4_playable(out_path)
    if res.returncode != 0 or not ok_mp4:
        logger.warning("Ghép âm thanh thất bại (code=%s): %s", res.returncode, res.stderr[-400:])
        shutil.copy2(video_path, out_path)
        return out_path, False, "Không thể ghép âm thanh từ video gốc; đã giữ nguyên video không âm thanh."

    return out_path, True, "Đã ghép âm thanh AAC từ video mẫu thành công."
