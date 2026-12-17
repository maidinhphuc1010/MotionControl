"""
HOTVER MOTION CONTROL - GPU & VRAM Manager
Quản lý tự động GPU CUDA, chọn kiểu dữ liệu FP16/BF16, tối ưu VRAM cho Google Colab (T4/L4/A100)
và xử lý lỗi CUDA Out of Memory an toàn.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from config import ENGINE_SPECS, GenerationConfig
from utils.logger import get_logger
from utils.system_info import get_system_metrics

logger = get_logger("gpu_manager")

try:
    import torch
except ImportError:
    torch = None


class InsufficientVRAMError(RuntimeError):
    """Lỗi khi GPU không có đủ VRAM cho cấu hình đã chọn."""


class NoGPUError(RuntimeError):
    """Lỗi khi hệ thống không có GPU CUDA khả dụng."""


@dataclass
class GPUProfile:
    available: bool
    device_name: str
    total_vram_gb: float
    free_vram_gb: float
    tier: str  # "none" | "low" (<12GB) | "t4" (12-18GB) | "mid" (18-32GB) | "high" (>=32GB)
    dtype_name: str  # "float32" | "float16" | "bfloat16"
    use_cpu_offload: bool
    use_vae_cpu_offload: bool
    use_vae_tiling: bool
    use_attention_slicing: bool
    recommended_preset: str
    recommended_tile_size: int
    recommended_decode_chunk: int


class GPUManager:
    """Bộ điều phối tài nguyên GPU/VRAM tự động cho Google Colab và máy cục bộ."""

    def detect_profile(self) -> GPUProfile:
        metrics = get_system_metrics()
        if not metrics.gpu_available or torch is None:
            return GPUProfile(
                available=False,
                device_name="CPU (Không có GPU CUDA)",
                total_vram_gb=0.0,
                free_vram_gb=0.0,
                tier="none",
                dtype_name="float32",
                use_cpu_offload=True,
                use_vae_cpu_offload=True,
                use_vae_tiling=True,
                use_attention_slicing=True,
                recommended_preset="fast",
                recommended_tile_size=16,
                recommended_decode_chunk=2,
            )

        vram = metrics.vram_total_gb
        supports_bf16 = False
        try:
            supports_bf16 = bool(torch.cuda.is_bf16_supported())
        except Exception:
            supports_bf16 = False

        # T4 (Turing sm_75) không hỗ trợ native BF16 nhanh -> dùng FP16.
        # L4 / A100 / H100 (Ampere/Ada/Hopper) hỗ trợ BF16 tốt.
        name_upper = metrics.gpu_name.upper()
        if "T4" in name_upper or "V100" in name_upper or "P100" in name_upper:
            dtype_name = "float16"
        else:
            dtype_name = "bfloat16" if supports_bf16 else "float16"

        if vram < 12.0:
            return GPUProfile(
                available=True,
                device_name=metrics.gpu_name,
                total_vram_gb=vram,
                free_vram_gb=metrics.vram_free_gb,
                tier="low",
                dtype_name=dtype_name,
                use_cpu_offload=True,
                use_vae_cpu_offload=True,
                use_vae_tiling=True,
                use_attention_slicing=True,
                recommended_preset="fast",
                recommended_tile_size=16,
                recommended_decode_chunk=2,
            )
        if vram <= 18.0:
            # NVIDIA T4 15-16GB (Colab Free) / V100 16GB
            return GPUProfile(
                available=True,
                device_name=metrics.gpu_name,
                total_vram_gb=vram,
                free_vram_gb=metrics.vram_free_gb,
                tier="t4",
                dtype_name=dtype_name,
                use_cpu_offload=True,
                use_vae_cpu_offload=True,
                use_vae_tiling=True,
                use_attention_slicing=True,
                recommended_preset="fast",
                recommended_tile_size=16,
                recommended_decode_chunk=4,
            )
        if vram < 32.0:
            # NVIDIA L4 24GB / RTX 3090 / RTX 4090 24GB
            return GPUProfile(
                available=True,
                device_name=metrics.gpu_name,
                total_vram_gb=vram,
                free_vram_gb=metrics.vram_free_gb,
                tier="mid",
                dtype_name=dtype_name,
                use_cpu_offload=True,
                use_vae_cpu_offload=False,
                use_vae_tiling=True,
                use_attention_slicing=False,
                recommended_preset="balanced",
                recommended_tile_size=32,
                recommended_decode_chunk=6,
            )
        # NVIDIA A100 40GB/80GB / H100
        return GPUProfile(
            available=True,
            device_name=metrics.gpu_name,
            total_vram_gb=vram,
            free_vram_gb=metrics.vram_free_gb,
            tier="high",
            dtype_name=dtype_name,
            use_cpu_offload=False,
            use_vae_cpu_offload=False,
            use_vae_tiling=True,
            use_attention_slicing=False,
            recommended_preset="high_quality",
            recommended_tile_size=48,
            recommended_decode_chunk=8,
        )

    def get_torch_dtype(self, profile: Optional[GPUProfile] = None):
        if torch is None:
            return None
        p = profile or self.detect_profile()
        if p.dtype_name == "bfloat16":
            return torch.bfloat16
        if p.dtype_name == "float16":
            return torch.float16
        return torch.float32

    def get_device(self) -> str:
        if torch is not None and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def validate_config_for_gpu(self, cfg: GenerationConfig) -> Tuple[bool, str]:
        """
        Kiểm tra GPU có đủ đáp ứng engine & cấu hình người dùng chọn hay không.
        Không crash ứng dụng — trả về cảnh báo rõ ràng và đề xuất hạ cấu hình.
        """
        profile = self.detect_profile()
        spec = ENGINE_SPECS.get(cfg.engine_id)
        if spec is None:
            return False, f"Engine '{cfg.engine_id}' không hợp lệ."

        if not profile.available:
            return (
                False,
                "Không phát hiện GPU CUDA. Model AI tạo video Motion Control yêu cầu GPU NVIDIA "
                "(khuyên dùng Google Colab GPU T4 16GB trở lên). Vui lòng bật GPU trong "
                "Google Colab: Runtime -> Change runtime type -> T4 GPU / L4 / A100.",
            )

        if profile.total_vram_gb < spec.min_vram_gb:
            suggestion = (
                "Vui lòng chuyển sang engine 'MimicMotion v1.1 + DWPose' và chế độ FAST MODE (480p, 12 FPS, 10 giây)."
                if cfg.engine_id == "wan_animate"
                else "Vui lòng chọn FAST MODE (480p, 12 FPS, 10 giây — giữ nguyên thời lượng, giảm độ phân giải/FPS) hoặc chuyển sang GPU Colab T4/L4/A100."
            )
            return (
                False,
                f"GPU hiện tại ({profile.device_name} — {profile.total_vram_gb:.1f} GB VRAM) "
                f"không đủ mức tối thiểu {spec.min_vram_gb:.0f} GB cho {spec.name}. {suggestion}",
            )

        # Cảnh báo nếu chạy cấu hình quá nặng trên T4 15-16GB
        if profile.tier == "t4":
            if cfg.native_resolution == "720p":
                return (
                    False,
                    f"GPU {profile.device_name} ({profile.total_vram_gb:.1f} GB VRAM) dễ bị tràn bộ nhớ (CUDA OOM) "
                    "khi tạo video gốc ở 720p. Đề xuất: giữ Độ phân giải tạo gốc 480p hoặc 576p và bật "
                    "'Nâng cấp độ phân giải (Upscale)' lên 720p/1080p ở bước hậu kỳ.",
                )

        return True, f"GPU {profile.device_name} ({profile.total_vram_gb:.1f} GB VRAM, {profile.dtype_name}) sẵn sàng."

    def apply_pipeline_optimizations(self, pipeline: Any, profile: Optional[GPUProfile] = None) -> None:
        """Áp dụng tối ưu hóa VRAM cho Diffusers / MimicMotion pipeline."""
        p = profile or self.detect_profile()
        if not p.available:
            return

        # 1. Attention optimization (xFormers hoặc attention slicing)
        if p.use_attention_slicing and hasattr(pipeline, "enable_attention_slicing"):
            try:
                pipeline.enable_attention_slicing("auto")
                logger.info("Đã bật Attention Slicing.")
            except Exception as exc:
                logger.warning("Không thể bật Attention Slicing: %s", exc)

        if hasattr(pipeline, "enable_xformers_memory_efficient_attention"):
            try:
                pipeline.enable_xformers_memory_efficient_attention()
                logger.info("Đã bật xFormers Memory Efficient Attention.")
            except Exception:
                logger.info("xFormers không khả dụng, sử dụng PyTorch SDPA mặc định.")

        # 2. VAE Slicing & Tiling
        vae = getattr(pipeline, "vae", None)
        if vae is not None:
            if hasattr(vae, "enable_slicing"):
                try:
                    vae.enable_slicing()
                    logger.info("Đã bật VAE Slicing.")
                except Exception:
                    pass
            if p.use_vae_tiling and hasattr(vae, "enable_tiling"):
                try:
                    vae.enable_tiling()
                    logger.info("Đã bật VAE Tiling.")
                except Exception:
                    pass

        # 3. Model CPU Offload cho GPU <= 24GB
        if p.use_cpu_offload and hasattr(pipeline, "enable_model_cpu_offload"):
            try:
                pipeline.enable_model_cpu_offload()
                logger.info("Đã bật Model CPU Offload để tiết kiệm VRAM.")
            except Exception as exc:
                logger.warning("enable_model_cpu_offload không khả dụng cho pipeline này: %s", exc)

    def clear_vram(self) -> None:
        """Giải phóng bộ nhớ RAM và CUDA Cache an toàn."""
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception:
                pass
        logger.info("Đã giải phóng CUDA Cache và bộ nhớ đệm.")

    def compute_optimal_window_params(
        self,
        profile: GPUProfile,
        num_frames: int,
        requested_tile_size: int,
        requested_overlap: int,
        requested_decode_chunk: int,
    ) -> Tuple[int, int, int, Optional[str]]:
        """
        Tính toán cửa sổ Temporal Context Window / Sliding Window (tile_size, tile_overlap)
        và VAE decode chunking phù hợp với VRAM thực tế.
        KHÔNG BAO GIỜ cắt ngắn số frame / thời lượng video khi VRAM thấp — chỉ thu gọn cửa sổ xử lý.
        """
        max_tile = profile.recommended_tile_size if profile.tier in ("low", "t4") else requested_tile_size
        tile_size = max(8, min(requested_tile_size, max_tile, num_frames))
        # Giữ tỷ lệ chồng lấn 25%–33% (tối thiểu 4 frame khi video dài > tile_size) để giữ nhất quán khuôn mặt & chuyển động
        min_overlap = 4 if num_frames > tile_size else 2
        max_overlap = max(min_overlap, tile_size // 3)
        tile_overlap = max(min_overlap, min(requested_overlap, max_overlap))
        if tile_overlap >= tile_size:
            tile_overlap = max(2, tile_size // 4)

        decode_chunk = max(2, min(requested_decode_chunk, profile.recommended_decode_chunk))
        if profile.tier in ("low", "t4") and num_frames >= 120:
            # Video >= 10s trên T4 15-16GB: giữ decode_chunk nhỏ (2-4) để tránh OOM ở bước VAE decode
            decode_chunk = min(decode_chunk, 4)

        note: Optional[str] = None
        if tile_size < requested_tile_size or decode_chunk < requested_decode_chunk:
            note = (
                f"Đã tối ưu cửa sổ trượt cho {profile.device_name}: "
                f"Temporal Window={tile_size} frames, Overlap={tile_overlap} frames, "
                f"VAE Decode Chunk={decode_chunk} (giữ nguyên toàn bộ {num_frames} frames)."
            )
            logger.info(note)
        return tile_size, tile_overlap, decode_chunk, note

    @staticmethod
    def format_oom_message(exc: Exception, cfg: GenerationConfig) -> str:
        """
        Tạo thông báo hướng dẫn khi xảy ra lỗi CUDA Out of Memory.
        Ưu tiên giảm độ phân giải, FPS hoặc kích thước cửa sổ xử lý thay vì cắt ngắn thời lượng video.
        """
        return (
            "Lỗi thiếu bộ nhớ GPU (CUDA Out of Memory).\n"
            f"Cấu hình hiện tại: Engine={cfg.engine_id}, Độ phân giải gốc={cfg.native_resolution}, "
            f"FPS={cfg.fps}, Thời lượng={cfg.duration_sec}s, Window={cfg.tile_size}.\n"
            "Đề xuất khắc phục (giữ nguyên thời lượng video >= 10 giây):\n"
            "1. Giảm Độ phân giải tạo gốc xuống 480p (và bật Upscale hậu kỳ nếu cần 720p/1080p).\n"
            "2. Giảm FPS tạo gốc xuống 12 FPS (và bật Nội suy FPS hậu kỳ nếu cần 24/30 FPS).\n"
            "3. Chọn FAST MODE để thu gọn Temporal Context Window (16 frames) và VAE Decode Chunk.\n"
            "4. Giảm Inference Steps xuống 15-18 hoặc chuyển sang GPU L4 (24GB) / A100 (40GB+).\n"
            f"Chi tiết kỹ thuật: {exc}"
        )

    @staticmethod
    def is_oom_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return (
            "out of memory" in msg
            or "cuda error: out of memory" in msg
            or "cublas_status_alloc_failed" in msg
        )
