"""
HOTVER MOTION CONTROL - Central Configuration
Quản lý toàn bộ cấu hình model, chế độ tạo video, giới hạn VRAM và đường dẫn hệ thống.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ==============================================================================
# CẤU HÌNH HUGGING FACE MẶC ĐỊNH (TẮT XET TRƯỚC KHI IMPORT HUGGINGFACE_HUB)
# ==============================================================================
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

# ==============================================================================
# ĐƯỜNG DẪN DỰ ÁN & GOOGLE DRIVE CACHE
# ==============================================================================
REPO_GITHUB_URL = "https://github.com/maidinhphuc1010/MotionControl.git"
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("HOTVER_MODELS_DIR", BASE_DIR / "models"))
INPUTS_DIR = BASE_DIR / "inputs"
OUTPUTS_DIR = Path(os.environ.get("HOTVER_OUTPUTS_DIR", BASE_DIR / "outputs"))
TEMP_DIR = BASE_DIR / "temp"
THIRD_PARTY_DIR = BASE_DIR / "third_party"
MIMICMOTION_REPO_DIR = THIRD_PARTY_DIR / "MimicMotion"
WAN_REPO_DIR = THIRD_PARTY_DIR / "Wan2.2"

for _d in (MODELS_DIR, INPUTS_DIR, OUTPUTS_DIR, TEMP_DIR, THIRD_PARTY_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# ĐỊNH DẠNG HỖ TRỢ & GIỚI HẠN AN TOÀN
# ==============================================================================
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}
MAX_IMAGE_SIZE_MB = 30
MAX_VIDEO_SIZE_MB = 500
MAX_VIDEO_DURATION_SEC = 120.0
MIN_VIDEO_DURATION_SEC = 0.5
MIN_OUTPUT_DURATION_SEC = 10.0
DEFAULT_OUTPUT_DURATION_SEC = 10.0
MIN_IMAGE_DIM = 128

# Phiên bản Python được hỗ trợ chính thức cho pipeline Colab
SUPPORTED_PYTHON_MIN = (3, 10)
SUPPORTED_PYTHON_MAX_EXCLUSIVE = (3, 13)  # Python 3.10 - 3.12 (3.13 chưa tương thích đầy đủ wheel)

# ==============================================================================
# CẤU HÌNH MODEL MÃ NGUỒN MỞ (CHỈ DÙNG REPO & CHECKPOINT THỰC TẾ)
# ==============================================================================
DWPOSE_HF_REPO = "yzd-v/DWPose"
DWPOSE_DETECTOR_FILENAME = "yolox_l.onnx"
DWPOSE_POSE_FILENAME = "dw-ll_ucoco_384.onnx"

MIMICMOTION_HF_REPO = "tencent/MimicMotion"
MIMICMOTION_CKPT_FILENAME = "MimicMotion_1-1.pth"
MIMICMOTION_BASE_SVD_REPO = "stabilityai/stable-video-diffusion-img2vid-xt-1-1"
MIMICMOTION_GITHUB_URL = "https://github.com/Tencent/MimicMotion.git"

WAN_ANIMATE_HF_REPO = "Wan-AI/Wan2.2-Animate-14B"
WAN_GITHUB_URL = "https://github.com/Wan-Video/Wan2.2.git"

# Dung lượng ổ đĩa tối thiểu (GB) trước khi tải từng nhóm model
MIN_DISK_GB_DWPOSE = 1.0
MIN_DISK_GB_MIMICMOTION = 12.0
MIN_DISK_GB_WAN = 38.0


@dataclass(frozen=True)
class EngineSpec:
    """Thông số kỹ thuật của từng engine Motion Control."""

    id: str
    name: str
    description: str
    min_vram_gb: float
    recommended_vram_gb: float
    license_name: str
    requires_hf_token: bool
    supports_pose_preview: bool
    supports_motion_strength: bool
    supports_guidance_scale: bool
    supports_negative_prompt: bool
    default_guidance_scale: float
    guidance_range: Tuple[float, float]
    default_motion_strength: float
    motion_strength_range: Tuple[float, float]
    default_steps: int
    steps_range: Tuple[int, int]
    supported_native_resolutions: List[str]
    max_chunk_frames_t4: int


ENGINE_SPECS: Dict[str, EngineSpec] = {
    "mimicmotion": EngineSpec(
        id="mimicmotion",
        name="MimicMotion v1.1 + DWPose (Khuyên dùng cho Colab T4 16GB)",
        description=(
            "Engine Motion Transfer mã nguồn mở của Tencent kết hợp DWPose toàn thân "
            "(cơ thể, tay, chân, đầu, bàn tay). Tối ưu cho NVIDIA T4 16GB với FP16, "
            "CPU/VAE offload và xử lý video dài theo từng đoạn chồng lấn."
        ),
        min_vram_gb=12.0,
        recommended_vram_gb=16.0,
        license_name="Tencent MimicMotion License + Stability AI Community License",
        requires_hf_token=True,
        supports_pose_preview=True,
        supports_motion_strength=True,
        supports_guidance_scale=True,
        supports_negative_prompt=False,
        default_guidance_scale=2.0,
        guidance_range=(1.0, 5.0),
        default_motion_strength=0.05,
        motion_strength_range=(0.0, 0.3),
        default_steps=18,
        steps_range=(10, 50),
        supported_native_resolutions=["480p", "576p"],
        max_chunk_frames_t4=32,
    ),
    "wan_animate": EngineSpec(
        id="wan_animate",
        name="Wan2.2-Animate-14B (Chế độ GPU cao cấp >= 24GB VRAM)",
        description=(
            "Model DiT 14B mã nguồn mở (Apache 2.0) của Wan-AI cho chất lượng điện ảnh, "
            "giữ nhận diện khuôn mặt và chuyển động tự nhiên cao. Yêu cầu GPU Colab A100 "
            "(40GB/80GB) hoặc GPU >= 24GB VRAM có hỗ trợ BF16 & Group Offload."
        ),
        min_vram_gb=24.0,
        recommended_vram_gb=40.0,
        license_name="Apache 2.0",
        requires_hf_token=False,
        supports_pose_preview=True,
        supports_motion_strength=False,
        supports_guidance_scale=True,
        supports_negative_prompt=False,
        default_guidance_scale=1.0,
        guidance_range=(1.0, 5.0),
        default_motion_strength=0.0,
        motion_strength_range=(0.0, 0.0),
        default_steps=20,
        steps_range=(10, 40),
        supported_native_resolutions=["480p", "720p"],
        max_chunk_frames_t4=0,
    ),
}

# ==============================================================================
# CÁC CHẾ ĐỘ TẠO VIDEO (FAST / BALANCED / HIGH QUALITY)
# ==============================================================================
@dataclass(frozen=True)
class GenerationPreset:
    key: str
    label: str
    description: str
    native_resolution: str
    upscale_enabled: bool
    upscale_target: str
    fps: int
    interpolate_enabled: bool
    interpolate_target_fps: int
    duration_sec: int
    inference_steps: int
    guidance_scale: float
    motion_strength: float
    tile_size: int
    tile_overlap: int
    decode_chunk_size: int
    min_vram_gb: float


PRESETS: Dict[str, GenerationPreset] = {
    "fast": GenerationPreset(
        key="fast",
        label="FAST MODE — GPU T4 16GB (Mặc định 10s, 480p, 12 FPS)",
        description="Ưu tiên ổn định và tiết kiệm VRAM trên GPU Colab T4 16GB (10 giây, 480p, 12 FPS, 16 steps, tắt upscale/nội suy).",
        native_resolution="480p",
        upscale_enabled=False,
        upscale_target="720p",
        fps=12,
        interpolate_enabled=False,
        interpolate_target_fps=24,
        duration_sec=10,
        inference_steps=16,
        guidance_scale=2.0,
        motion_strength=0.05,
        tile_size=16,
        tile_overlap=4,
        decode_chunk_size=4,
        min_vram_gb=12.0,
    ),
    "balanced": GenerationPreset(
        key="balanced",
        label="BALANCED MODE — Cân bằng chất lượng & tốc độ (10–30s)",
        description="Cân bằng chất lượng nhận diện nhân vật và chuyển động ổn định (10–30 giây, 480p–576p, 16 FPS, 24 steps).",
        native_resolution="576p",
        upscale_enabled=False,
        upscale_target="720p",
        fps=16,
        interpolate_enabled=False,
        interpolate_target_fps=24,
        duration_sec=15,
        inference_steps=24,
        guidance_scale=2.0,
        motion_strength=0.05,
        tile_size=24,
        tile_overlap=6,
        decode_chunk_size=4,
        min_vram_gb=14.0,
    ),
    "high_quality": GenerationPreset(
        key="high_quality",
        label="HIGH QUALITY MODE — Chất lượng cao 10–60s (Ưu tiên L4 / A100)",
        description="Hỗ trợ 10–60 giây, nội suy 24–30 FPS và nâng cấp hậu kỳ 720p/1080p (ưu tiên GPU L4 24GB hoặc A100 40GB+).",
        native_resolution="576p",
        upscale_enabled=True,
        upscale_target="1080p",
        fps=16,
        interpolate_enabled=True,
        interpolate_target_fps=30,
        duration_sec=20,
        inference_steps=30,
        guidance_scale=2.5,
        motion_strength=0.04,
        tile_size=48,
        tile_overlap=8,
        decode_chunk_size=6,
        min_vram_gb=20.0,
    ),
}

# ==============================================================================
# BẢNG ĐỘ PHÂN GIẢI (BỘI SỐ CỦA 64 CHO SVD/DIFFUSION)
# ==============================================================================
ASPECT_RATIO_RESOLUTIONS: Dict[str, Dict[str, Tuple[int, int]]] = {
    "9:16": {
        "480p": (448, 768),
        "576p": (576, 1024),
        "720p": (704, 1280),
        "1080p": (1080, 1920),
    },
    "16:9": {
        "480p": (768, 448),
        "576p": (1024, 576),
        "720p": (1280, 704),
        "1080p": (1920, 1080),
    },
    "1:1": {
        "480p": (512, 512),
        "576p": (576, 576),
        "720p": (768, 768),
        "1080p": (1080, 1080),
    },
}

AVAILABLE_ASPECT_RATIOS = ["9:16", "16:9", "1:1"]
AVAILABLE_NATIVE_RESOLUTIONS = ["480p", "576p", "720p"]
AVAILABLE_UPSCALE_RESOLUTIONS = ["720p", "1080p"]
AVAILABLE_FPS = [12, 16, 24, 30]
AVAILABLE_DURATIONS = [10, 15, 20, 30, 60]
DURATION_UI_CHOICES = [
    ("10 giây (Mặc định)", "10"),
    ("15 giây", "15"),
    ("20 giây", "20"),
    ("30 giây", "30"),
    ("60 giây", "60"),
    ("Theo thời lượng video tham chiếu (>= 10s)", "match_ref"),
]


def get_resolution_dims(aspect_ratio: str, resolution_label: str) -> Tuple[int, int]:
    """Trả về (width, height) tương ứng với tỷ lệ khung hình và nhãn độ phân giải."""
    ratio_map = ASPECT_RATIO_RESOLUTIONS.get(aspect_ratio, ASPECT_RATIO_RESOLUTIONS["9:16"])
    return ratio_map.get(resolution_label, ratio_map["480p"])


@dataclass
class GenerationConfig:
    """Cấu hình đầy đủ cho một tác vụ tạo video Motion Control."""

    image_path: str
    video_path: str
    engine_id: str = "mimicmotion"
    preset_key: str = "fast"
    aspect_ratio: str = "9:16"
    native_resolution: str = "480p"
    fps: int = 12
    duration_sec: float = 10.0
    use_reference_duration: bool = False
    seed: int = -1
    motion_strength: float = 0.05
    inference_steps: int = 16
    guidance_scale: float = 2.0
    keep_audio: bool = True
    interpolate_fps: bool = False
    target_fps: int = 24
    upscale_enabled: bool = False
    upscale_resolution: str = "720p"
    hf_token: Optional[str] = field(default=None, repr=False)
    tile_size: int = 16
    tile_overlap: int = 4
    decode_chunk_size: int = 4
    extra: Dict[str, object] = field(default_factory=dict)

    def native_dims(self) -> Tuple[int, int]:
        return get_resolution_dims(self.aspect_ratio, self.native_resolution)

    def upscale_dims(self) -> Tuple[int, int]:
        return get_resolution_dims(self.aspect_ratio, self.upscale_resolution)
