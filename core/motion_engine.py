"""
HOTVER MOTION CONTROL - Motion Control Inference Engine
Pipeline AI inference thực tế cho MimicMotion v1.1 + DWPose (Colab T4 16GB)
và Wan2.2-Animate-14B (GPU >= 24GB VRAM).
Có mã lỗi riêng cho từng giai đoạn, kiểm tra tensor shape/dtype/device,
xác minh file MP4 đầu ra hợp lệ và không che giấu lỗi.
"""

from __future__ import annotations

import inspect
import random
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional

import numpy as np
from PIL import Image

from config import GenerationConfig, OUTPUTS_DIR, TEMP_DIR
from core.gpu_manager import GPUManager, GPUProfile
from core.health_check import run_system_health_check
from core.model_loader import ModelLoader
from core.post_processing import PostProcessor
from core.pose_extractor import DWPoseExtractor, PoseDetectionError, render_pose_preview_video
from core.video_processor import (
    FFmpegEncodeError,
    MediaValidationError,
    extract_normalized_video_frames,
    mux_audio_from_source,
    preprocess_reference_image,
    probe_video_duration_and_fps,
    resolve_target_duration,
    save_frames_to_mp4,
    validate_image_file,
    validate_video_file,
    verify_mp4_playable,
)
from utils.logger import get_logger, redact_secrets

logger = get_logger("motion_engine")

try:
    import torch
except ImportError:
    torch = None


ProgressCallback = Callable[[float, str], None]
CancelCheck = Callable[[], bool]


class PipelineStageError(RuntimeError):
    """Lỗi có gắn mã giai đoạn cụ thể để dễ chẩn đoán trên Colab và UI."""

    def __init__(self, code: str, stage: str, message: str):
        self.code = code
        self.stage = stage
        self.clean_message = redact_secrets(message)
        super().__init__(f"[{code}] ({stage}) {self.clean_message}")


@dataclass
class GenerationResult:
    output_video_path: Path
    pose_preview_path: Optional[Path]
    elapsed_sec: float
    native_resolution_str: str
    final_resolution_str: str
    native_fps: int
    final_fps: int
    seed_used: int
    engine_id: str
    audio_muxed: bool
    frames_generated: int
    actual_duration_sec: float
    notes: str


class MotionControlEngine:
    """Bộ điều phối pipeline thực tế 20 bước của HOTVER MOTION CONTROL."""

    def __init__(
        self,
        gpu_manager: Optional[GPUManager] = None,
        model_loader: Optional[ModelLoader] = None,
        post_processor: Optional[PostProcessor] = None,
    ):
        self.gpu_manager = gpu_manager or GPUManager()
        self.model_loader = model_loader or ModelLoader()
        self.post_processor = post_processor or PostProcessor()

        self._dwpose: Optional[DWPoseExtractor] = None
        self._active_engine_id: Optional[str] = None
        self._active_pipeline: Any = None
        self.model_status: str = self.model_loader.get_cache_status_summary()

    def _check_cancel(self, cancel_check: Optional[CancelCheck]) -> None:
        if cancel_check and cancel_check():
            raise InterruptedError("Tác vụ đã bị hủy theo yêu cầu người dùng.")

    def _get_dwpose(self, progress_cb: Optional[ProgressCallback] = None) -> DWPoseExtractor:
        if self._dwpose is None:
            det_path, pose_path = self.model_loader.ensure_dwpose_weights(
                progress_cb=lambda msg: progress_cb(0.08, msg) if progress_cb else None
            )
            self._dwpose = DWPoseExtractor(det_path, pose_path)
            self.model_status = self.model_loader.get_cache_status_summary()
        return self._dwpose

    def unload_active_pipeline(self) -> None:
        """Giải phóng toàn bộ model đang giữ trong VRAM (không giữ đồng thời nhiều model nặng)."""
        if self._active_pipeline is not None:
            del self._active_pipeline
            self._active_pipeline = None
            self._active_engine_id = None
        self.gpu_manager.clear_vram()

    def unload_dwpose(self) -> None:
        """Giải phóng phiên ONNX DWPose trước khi nạp diffusion model trên GPU T4 15GB."""
        if self._dwpose is not None:
            del self._dwpose
            self._dwpose = None
            self.gpu_manager.clear_vram()

    def preview_pose_skeleton(
        self,
        image_path: str,
        video_path: str,
        aspect_ratio: str = "9:16",
        native_resolution: str = "480p",
        fps: int = 12,
        duration_sec: int = 5,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> Path:
        """Tạo video xem trước Pose Skeleton (DWPose) trước khi chạy model tạo video chính thức."""
        if progress_cb:
            progress_cb(0.05, "Đang kiểm tra ảnh nhân vật và video tham chiếu...")
        validate_image_file(image_path)
        validate_video_file(video_path)

        from config import get_resolution_dims

        w, h = get_resolution_dims(aspect_ratio, native_resolution)
        ref_img = preprocess_reference_image(image_path, w, h)
        frames_rgb, _ = extract_normalized_video_frames(video_path, w, h, fps, float(duration_sec))

        dwpose = self._get_dwpose(progress_cb)
        skeleton_frames, _ = dwpose.extract_sequence_and_align(
            ref_img,
            frames_rgb,
            progress_cb=lambda frac, msg: progress_cb(0.15 + frac * 0.75, msg) if progress_cb else None,
        )

        out_path = TEMP_DIR / f"pose_preview_{uuid.uuid4().hex[:8]}.mp4"
        if progress_cb:
            progress_cb(0.95, "Đang xuất video xem trước Pose Skeleton...")
        render_pose_preview_video(skeleton_frames, out_path, fps=fps)
        if progress_cb:
            progress_cb(1.0, "Hoàn tất video xem trước Pose Skeleton.")
        return out_path

    def _load_mimicmotion_pipeline(
        self,
        profile: GPUProfile,
        hf_token: Optional[str],
        progress_cb: Optional[ProgressCallback],
    ) -> Any:
        if self._active_engine_id == "mimicmotion" and self._active_pipeline is not None:
            return self._active_pipeline

        # Giải phóng DWPose ONNX trên T4 để tối đa VRAM cho MimicMotion
        if profile.tier in ("low", "t4"):
            self.unload_dwpose()
        self.unload_active_pipeline()

        self.model_loader.ensure_mimicmotion_repo(
            progress_cb=lambda msg: progress_cb(0.28, msg) if progress_cb else None
        )
        svd_dir, ckpt_path = self.model_loader.ensure_mimicmotion_weights(
            hf_token=hf_token,
            progress_cb=lambda msg: progress_cb(0.32, msg) if progress_cb else None,
        )

        if torch is None:
            raise PipelineStageError("E07_MODEL_LOAD", "Nạp model", "PyTorch chưa được cài đặt.")

        try:
            from omegaconf import OmegaConf
            from mimicmotion.utils.loader import create_pipeline
        except ImportError as exc:
            raise PipelineStageError(
                "E07_MODEL_LOAD",
                "Nạp MimicMotion",
                f"Thiếu dependency của Tencent/MimicMotion (omegaconf/diffusers/einops/decord). Chi tiết: {exc}",
            ) from exc

        if progress_cb:
            progress_cb(0.36, f"Đang nạp MimicMotion v1.1 + SVD XT 1.1 ({profile.dtype_name})...")

        dtype = self.gpu_manager.get_torch_dtype(profile)
        device = torch.device(self.gpu_manager.get_device())

        infer_cfg = OmegaConf.create(
            {
                "base_model_path": str(svd_dir),
                "ckpt_path": str(ckpt_path),
            }
        )
        pipeline = create_pipeline(infer_cfg, device)
        if hasattr(pipeline, "to"):
            try:
                pipeline.to(dtype=dtype)
            except Exception as exc:
                logger.warning("Không thể ép dtype=%s lên toàn bộ pipeline: %s", dtype, exc)

        self.gpu_manager.apply_pipeline_optimizations(pipeline, profile)
        self._active_pipeline = pipeline
        self._active_engine_id = "mimicmotion"
        self.model_status = f"Đã nạp: MimicMotion v1.1 ({profile.dtype_name})"
        return pipeline

    def _load_wan_animate_pipeline(
        self,
        profile: GPUProfile,
        hf_token: Optional[str],
        progress_cb: Optional[ProgressCallback],
    ) -> Any:
        if self._active_engine_id == "wan_animate" and self._active_pipeline is not None:
            return self._active_pipeline

        self.unload_dwpose()
        self.unload_active_pipeline()
        wan_dir = self.model_loader.ensure_wan_animate_weights(
            hf_token=hf_token,
            progress_cb=lambda msg: progress_cb(0.30, msg) if progress_cb else None,
        )

        if torch is None:
            raise PipelineStageError("E07_MODEL_LOAD", "Nạp model", "PyTorch chưa được cài đặt.")

        try:
            from diffusers import DiffusionPipeline
        except ImportError as exc:
            raise PipelineStageError("E07_MODEL_LOAD", "Nạp Wan2.2", f"Thiếu thư viện diffusers: {exc}") from exc

        if progress_cb:
            progress_cb(0.36, "Đang nạp Wan2.2-Animate-14B vào GPU (BF16 + Group Offload)...")

        dtype = torch.bfloat16 if profile.dtype_name == "bfloat16" else torch.float16
        pipeline = DiffusionPipeline.from_pretrained(str(wan_dir), torch_dtype=dtype)

        transformer = getattr(pipeline, "transformer", None)
        if transformer is not None and hasattr(transformer, "enable_group_offload") and profile.total_vram_gb < 60:
            try:
                transformer.enable_group_offload(
                    onload_device=torch.device("cuda"),
                    offload_device=torch.device("cpu"),
                    offload_type="leaf_level",
                    use_stream=True,
                )
            except Exception as exc:
                logger.warning("Không thể bật enable_group_offload, chuyển sang model_cpu_offload: %s", exc)
                self.gpu_manager.apply_pipeline_optimizations(pipeline, profile)
        else:
            if profile.total_vram_gb >= 60:
                pipeline.to("cuda")
            else:
                self.gpu_manager.apply_pipeline_optimizations(pipeline, profile)

        self._active_pipeline = pipeline
        self._active_engine_id = "wan_animate"
        self.model_status = f"Đã nạp: Wan2.2-Animate-14B ({profile.dtype_name})"
        return pipeline

    def _run_mimicmotion_inference(
        self,
        pipeline: Any,
        ref_image: Image.Image,
        skeleton_frames: List[np.ndarray],
        cfg: GenerationConfig,
        profile: GPUProfile,
        seed: int,
        progress_cb: Optional[ProgressCallback],
        cancel_check: Optional[CancelCheck],
    ) -> List[np.ndarray]:
        """Chạy MimicMotionPipeline thực tế với kiểm tra shape/dtype/device và tối ưu VRAM cho T4."""
        assert torch is not None
        device = self.gpu_manager.get_device()
        dtype = self.gpu_manager.get_torch_dtype(profile)

        w, h = cfg.native_dims()
        if ref_image.size != (w, h):
            raise PipelineStageError(
                "E08_AI_INFERENCE",
                "Kiểm tra đầu vào AI",
                f"Kích thước ảnh tham chiếu {ref_image.size} không khớp kích thước đích ({w}, {h}).",
            )

        pose_np = np.stack(skeleton_frames, axis=0).astype(np.float32) / 255.0
        if pose_np.ndim != 4 or pose_np.shape[1:] != (h, w, 3):
            raise PipelineStageError(
                "E08_AI_INFERENCE",
                "Kiểm tra tensor Pose",
                f"Shape tensor pose không hợp lệ: {pose_np.shape}, kỳ vọng (F, {h}, {w}, 3).",
            )

        # (F, 3, H, W) chuẩn hóa [-1, 1] theo đúng chuẩn Tencent/MimicMotion
        pose_tensor = torch.from_numpy(pose_np).permute(0, 3, 1, 2) * 2.0 - 1.0
        pose_tensor = pose_tensor.to(device=device, dtype=dtype)

        num_frames = len(skeleton_frames)
        tile_size, tile_overlap, decode_chunk, window_note = self.gpu_manager.compute_optimal_window_params(
            profile=profile,
            num_frames=num_frames,
            requested_tile_size=cfg.tile_size,
            requested_overlap=cfg.tile_overlap,
            requested_decode_chunk=cfg.decode_chunk_size,
        )
        if window_note and progress_cb:
            progress_cb(0.39, window_note)

        generator = torch.Generator(device=device).manual_seed(seed)

        sig = inspect.signature(pipeline.__call__)
        valid_params = set(sig.parameters.keys())

        call_kwargs: dict[str, Any] = {
            "image": ref_image,
            "image_pose": pose_tensor,
            "num_frames": num_frames,
            "height": h,
            "width": w,
            "fps": cfg.fps,
            "noise_aug_strength": float(cfg.motion_strength),
            "num_inference_steps": int(cfg.inference_steps),
            "decode_chunk_size": int(decode_chunk),
            "generator": generator,
            "output_type": "np",
        }

        if "tile_size" in valid_params:
            call_kwargs["tile_size"] = int(tile_size)
        if "tile_overlap" in valid_params:
            call_kwargs["tile_overlap"] = int(tile_overlap)
        if "frames_overlap" in valid_params:
            call_kwargs["frames_overlap"] = int(tile_overlap)
        if "guidance_scale" in valid_params:
            call_kwargs["guidance_scale"] = float(cfg.guidance_scale)
        elif "max_guidance_scale" in valid_params:
            call_kwargs["max_guidance_scale"] = float(cfg.guidance_scale)
            if "min_guidance_scale" in valid_params:
                call_kwargs["min_guidance_scale"] = max(1.0, float(cfg.guidance_scale) * 0.5)

        if "callback_on_step_end" in valid_params:
            def _step_cb(_pipe, step_idx, _timestep, callback_kwargs):
                self._check_cancel(cancel_check)
                if progress_cb:
                    frac = (step_idx + 1) / max(1, cfg.inference_steps)
                    progress_cb(
                        0.40 + frac * 0.42,
                        f"Suy luận MimicMotion ({num_frames} frames, {w}x{h}): "
                        f"step {step_idx + 1}/{cfg.inference_steps}",
                    )
                return callback_kwargs

            call_kwargs["callback_on_step_end"] = _step_cb

        # Chỉ truyền tham số thực sự có trong chữ ký pipeline chính thức
        filtered_kwargs = {k: v for k, v in call_kwargs.items() if k in valid_params}

        if progress_cb:
            progress_cb(
                0.40,
                f"Đang suy luận MimicMotion v1.1: {num_frames} frames ({w}x{h}), "
                f"tile={tile_size}, decode_chunk={decode_chunk}...",
            )

        with torch.inference_mode():
            result = pipeline(**filtered_kwargs)

        # Giải phóng pose_tensor ngay lập tức sau inference
        del pose_tensor
        self.gpu_manager.clear_vram()

        frames_out = result.frames[0] if hasattr(result, "frames") else result[0]
        output_frames: List[np.ndarray] = []
        for frame in frames_out:
            if isinstance(frame, Image.Image):
                output_frames.append(np.array(frame.convert("RGB"), dtype=np.uint8))
            else:
                arr = np.asarray(frame)
                if arr.dtype != np.uint8:
                    arr = np.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np.uint8)
                output_frames.append(arr)

        if not output_frames:
            raise PipelineStageError(
                "E08_AI_INFERENCE",
                "Decode khung hình",
                "MimicMotion không trả về khung hình nào sau suy luận.",
            )

        return output_frames

    def _run_wan_animate_inference(
        self,
        pipeline: Any,
        ref_image: Image.Image,
        skeleton_frames: List[np.ndarray],
        cfg: GenerationConfig,
        seed: int,
        progress_cb: Optional[ProgressCallback],
        cancel_check: Optional[CancelCheck],
    ) -> List[np.ndarray]:
        assert torch is not None
        w, h = cfg.native_dims()
        generator = torch.Generator(device="cuda").manual_seed(seed)
        pose_pils = [Image.fromarray(f) for f in skeleton_frames]

        sig = inspect.signature(pipeline.__call__)
        valid_params = set(sig.parameters.keys())
        call_kwargs: dict[str, Any] = {
            "image": ref_image,
            "pose_video": pose_pils,
            "height": h,
            "width": w,
            "num_frames": len(pose_pils),
            "num_inference_steps": int(cfg.inference_steps),
            "guidance_scale": float(cfg.guidance_scale),
            "generator": generator,
        }

        if "callback_on_step_end" in valid_params:
            def _step_cb(_pipe, step_idx, _timestep, callback_kwargs):
                self._check_cancel(cancel_check)
                if progress_cb:
                    frac = (step_idx + 1) / max(1, cfg.inference_steps)
                    progress_cb(
                        0.40 + frac * 0.42,
                        f"Suy luận Wan2.2-Animate-14B ({len(pose_pils)} frames): "
                        f"step {step_idx + 1}/{cfg.inference_steps}",
                    )
                return callback_kwargs

            call_kwargs["callback_on_step_end"] = _step_cb

        filtered_kwargs = {k: v for k, v in call_kwargs.items() if k in valid_params}
        if progress_cb:
            progress_cb(0.40, f"Đang suy luận Wan2.2-Animate-14B ({len(pose_pils)} frames, {w}x{h})...")

        with torch.inference_mode():
            result = pipeline(**filtered_kwargs)

        frames_out = result.frames[0] if hasattr(result, "frames") else result[0]
        output_frames: List[np.ndarray] = []
        for frame in frames_out:
            if isinstance(frame, Image.Image):
                output_frames.append(np.array(frame.convert("RGB"), dtype=np.uint8))
            else:
                arr = np.asarray(frame)
                if arr.dtype != np.uint8:
                    arr = np.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np.uint8)
                output_frames.append(arr)

        if not output_frames:
            raise PipelineStageError(
                "E08_AI_INFERENCE",
                "Decode khung hình",
                "Wan2.2-Animate-14B không trả về khung hình nào sau suy luận.",
            )
        return output_frames

    def generate(
        self,
        cfg: GenerationConfig,
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[CancelCheck] = None,
    ) -> GenerationResult:
        """Thực thi trọn vẹn pipeline 20 giai đoạn tạo video Motion Control thực tế."""
        t_start = time.time()
        run_id = uuid.uuid4().hex[:10]
        run_temp_dir = TEMP_DIR / f"run_{run_id}"
        run_temp_dir.mkdir(parents=True, exist_ok=True)
        pose_preview_path: Optional[Path] = None

        try:
            # Giai đoạn 1: Kiểm tra GPU & sức khỏe hệ thống
            if progress_cb:
                progress_cb(0.02, "[1/12] Kiểm tra GPU, CUDA, VRAM và sức khỏe hệ thống...")
            self._check_cancel(cancel_check)

            ok_gpu, gpu_msg = self.gpu_manager.validate_config_for_gpu(cfg)
            if not ok_gpu:
                raise PipelineStageError("E02_GPU_VRAM", "Kiểm tra GPU/VRAM", gpu_msg)
            profile = self.gpu_manager.detect_profile()

            health = run_system_health_check(check_remote_hf=False, require_gpu=True)
            if not health.can_generate:
                failed_list = "; ".join(f"{f.name}: {f.detail}" for f in health.required_failures)
                raise PipelineStageError(
                    "E01_HEALTH_CHECK",
                    "Kiểm tra hệ thống",
                    f"Hệ thống chưa đạt điều kiện bắt buộc để tạo video: {failed_list}",
                )

            # Giai đoạn 2: Kiểm tra ảnh nhân vật, video mẫu & thời lượng (>= 10s, không tự lặp)
            if progress_cb:
                progress_cb(0.05, "[2/12] Kiểm tra định dạng, metadata & thời lượng video mẫu (>= 10 giây)...")
            try:
                validate_image_file(cfg.image_path)
                video_meta = validate_video_file(cfg.video_path)
                target_duration_sec = resolve_target_duration(
                    video_meta,
                    requested_duration_sec=float(cfg.duration_sec),
                    use_reference_duration=bool(cfg.use_reference_duration),
                )
            except MediaValidationError as exc:
                raise PipelineStageError("E03_MEDIA_VALIDATE", "Kiểm tra đầu vào", str(exc)) from exc
            self._check_cancel(cancel_check)

            # Giai đoạn 3: Tiền xử lý ảnh & chuẩn hóa FPS/kích thước video mẫu (giữ nguyên toàn bộ thời lượng)
            native_w, native_h = cfg.native_dims()
            if progress_cb:
                progress_cb(
                    0.10,
                    f"[3/12] Chuẩn hóa ảnh & video {target_duration_sec:.1f}s về {native_w}x{native_h} @ {cfg.fps} FPS...",
                )
            try:
                ref_image = preprocess_reference_image(cfg.image_path, native_w, native_h)
                video_frames, actual_duration = extract_normalized_video_frames(
                    cfg.video_path, native_w, native_h, cfg.fps, target_duration_sec
                )
            except Exception as exc:
                raise PipelineStageError("E04_FRAME_PREP", "Tiền xử lý khung hình", str(exc)) from exc
            self._check_cancel(cancel_check)

            # Giai đoạn 4: Trích xuất DWPose toàn thân + căn chỉnh tỷ lệ
            if progress_cb:
                progress_cb(0.15, f"[4/12] Trích xuất DWPose cho {len(video_frames)} khung hình...")
            try:
                dwpose = self._get_dwpose(progress_cb)
                skeleton_frames, _ = dwpose.extract_sequence_and_align(
                    ref_image,
                    video_frames,
                    progress_cb=lambda frac, msg: progress_cb(0.15 + frac * 0.11, msg) if progress_cb else None,
                    cancel_check=cancel_check,
                )
            except (PoseDetectionError, InterruptedError):
                raise
            except Exception as exc:
                raise PipelineStageError("E05_POSE_DETECT", "Trích xuất DWPose", str(exc)) from exc

            # Giai đoạn 5: Xuất video xem trước Pose Skeleton
            if progress_cb:
                progress_cb(0.27, "[5/12] Đang xuất video Pose Skeleton (FFmpeg H.264)...")
            try:
                pose_preview_path = OUTPUTS_DIR / f"pose_{run_id}.mp4"
                render_pose_preview_video(skeleton_frames, pose_preview_path, fps=cfg.fps)
            except FFmpegEncodeError as exc:
                raise PipelineStageError("E06_POSE_PREVIEW", "Xuất Pose Skeleton", str(exc)) from exc
            self._check_cancel(cancel_check)

            # Giai đoạn 6 & 7: Nạp model & chạy AI Motion Transfer thực tế
            seed_used = cfg.seed if cfg.seed >= 0 else random.randint(0, 2**31 - 1)
            try:
                if cfg.engine_id == "wan_animate":
                    pipeline = self._load_wan_animate_pipeline(profile, cfg.hf_token, progress_cb)
                    generated_frames = self._run_wan_animate_inference(
                        pipeline, ref_image, skeleton_frames, cfg, seed_used, progress_cb, cancel_check
                    )
                else:
                    pipeline = self._load_mimicmotion_pipeline(profile, cfg.hf_token, progress_cb)
                    generated_frames = self._run_mimicmotion_inference(
                        pipeline, ref_image, skeleton_frames, cfg, profile, seed_used, progress_cb, cancel_check
                    )
            except (PipelineStageError, InterruptedError):
                raise
            except Exception as exc:
                if self.gpu_manager.is_oom_error(exc):
                    self.unload_active_pipeline()
                    raise PipelineStageError(
                        "E08_AI_INFERENCE",
                        "CUDA Out of Memory",
                        self.gpu_manager.format_oom_message(exc, cfg),
                    ) from exc
                raise PipelineStageError("E08_AI_INFERENCE", "Suy luận AI", str(exc)) from exc

            self._check_cancel(cancel_check)

            # Giai đoạn 8: Encode video MP4 thô sau AI inference
            if progress_cb:
                progress_cb(0.84, f"[8/12] Đang encode {len(generated_frames)} khung hình ra MP4 H.264...")
            raw_mp4 = run_temp_dir / "raw_generated.mp4"
            try:
                save_frames_to_mp4(generated_frames, raw_mp4, fps=cfg.fps, cancel_check=cancel_check)
            except FFmpegEncodeError as exc:
                raise PipelineStageError("E09_VIDEO_ENCODE", "Encode MP4", str(exc)) from exc

            current_video = raw_mp4
            final_fps = cfg.fps
            final_w, final_h = native_w, native_h
            notes_parts: List[str] = [
                f"Độ phân giải gốc: {native_w}x{native_h} ({cfg.native_resolution}) @ {cfg.fps} FPS ({len(generated_frames)} frames)"
            ]

            # Giai đoạn 9: Nội suy FPS & Post-Upscale nếu được bật
            try:
                if cfg.interpolate_fps and cfg.target_fps > cfg.fps:
                    if progress_cb:
                        progress_cb(0.88, f"[9/12] Đang nội suy khung hình lên {cfg.target_fps} FPS...")
                    interp_mp4 = run_temp_dir / "interpolated.mp4"
                    current_video, interp_note = self.post_processor.interpolate_fps(
                        current_video, interp_mp4, target_fps=cfg.target_fps
                    )
                    final_fps = cfg.target_fps
                    notes_parts.append(interp_note)

                if cfg.upscale_enabled:
                    up_w, up_h = cfg.upscale_dims()
                    if up_w > final_w or up_h > final_h:
                        if progress_cb:
                            progress_cb(0.92, f"[9/12] Đang nâng cấp hậu kỳ lên {up_w}x{up_h} ({cfg.upscale_resolution})...")
                        up_mp4 = run_temp_dir / "upscaled.mp4"
                        current_video, up_note = self.post_processor.upscale_video(
                            current_video, up_mp4, target_width=up_w, target_height=up_h
                        )
                        final_w, final_h = up_w, up_h
                        notes_parts.append(up_note)
            except Exception as exc:
                raise PipelineStageError("E10_POST_PROCESS", "Hậu kỳ video", str(exc)) from exc

            # Giai đoạn 10: Ghép âm thanh gốc (nếu bật) & lưu vào OUTPUTS_DIR (có thể là Google Drive)
            OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            final_mp4 = OUTPUTS_DIR / f"hotver_motion_{run_id}.mp4"
            audio_muxed = False
            try:
                if cfg.keep_audio and video_meta.has_audio:
                    if progress_cb:
                        progress_cb(0.96, "[10/12] Đang ghép âm thanh AAC từ video tham chiếu...")
                    final_mp4, audio_muxed, audio_msg = mux_audio_from_source(
                        current_video, cfg.video_path, final_mp4, duration_sec=actual_duration
                    )
                    notes_parts.append(audio_msg)
                else:
                    shutil.copy2(current_video, final_mp4)
                    notes_parts.append("Không giữ âm thanh gốc.")
            except Exception as exc:
                raise PipelineStageError("E11_AUDIO_MUX", "Ghép âm thanh", str(exc)) from exc

            # Giai đoạn 11: Xác minh file MP4 kết quả bằng FFprobe (kiểm tra thời lượng >= yêu cầu & FPS)
            if progress_cb:
                progress_cb(0.98, "[11/12] Đang xác minh thời lượng & FPS thực tế bằng FFprobe...")
            ok_final, verify_msg = verify_mp4_playable(
                final_mp4,
                min_expected_duration_sec=target_duration_sec,
            )
            if not ok_final:
                raise PipelineStageError("E12_OUTPUT_VERIFY", "Xác minh thời lượng & MP4", verify_msg)

            probe = probe_video_duration_and_fps(final_mp4)
            notes_parts.append(verify_msg)

            elapsed = round(time.time() - t_start, 2)
            if progress_cb:
                progress_cb(
                    1.0,
                    f"[12/12] Hoàn tất video {probe['duration_sec']:.2f}s @ {probe['fps']:.1f} FPS trong {elapsed:.1f}s!",
                )

            return GenerationResult(
                output_video_path=final_mp4,
                pose_preview_path=pose_preview_path,
                elapsed_sec=elapsed,
                native_resolution_str=f"{native_w}x{native_h} ({cfg.native_resolution})",
                final_resolution_str=f"{final_w}x{final_h}"
                + (f" (Upscale {cfg.upscale_resolution})" if cfg.upscale_enabled else " (Gốc)"),
                native_fps=cfg.fps,
                final_fps=final_fps,
                seed_used=seed_used,
                engine_id=cfg.engine_id,
                audio_muxed=audio_muxed,
                frames_generated=len(generated_frames),
                actual_duration_sec=float(probe["duration_sec"]),
                notes=" | ".join(notes_parts),
            )
        finally:
            # Chỉ dọn thư mục tạm run_temp_dir, tuyệt đối KHÔNG chạm vào OUTPUTS_DIR
            shutil.rmtree(run_temp_dir, ignore_errors=True)
            self.gpu_manager.clear_vram()
