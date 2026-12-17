"""
HOTVER MOTION CONTROL - Motion Control Inference Engine
Pipeline AI inference thực tế cho MimicMotion v1.1 + DWPose (Colab T4 16GB)
và Wan2.2-Animate-14B (GPU >= 24GB VRAM).
Không tạo video giả, không dùng tiến trình giả.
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
from core.model_loader import ModelLoader
from core.post_processing import PostProcessor
from core.pose_extractor import DWPoseExtractor, render_pose_preview_video
from core.video_processor import (
    extract_normalized_video_frames,
    mux_audio_from_source,
    preprocess_reference_image,
    save_frames_to_mp4,
    validate_image_file,
    validate_video_file,
)
from utils.logger import get_logger

logger = get_logger("motion_engine")

try:
    import torch
except ImportError:
    torch = None


ProgressCallback = Callable[[float, str], None]
CancelCheck = Callable[[], bool]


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
    notes: str


class MotionControlEngine:
    """Bộ điều phối toàn bộ 13 bước của pipeline HOTVER MOTION CONTROL."""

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
        """Giải phóng pipeline hiện tại khỏi VRAM."""
        if self._active_pipeline is not None:
            del self._active_pipeline
            self._active_pipeline = None
            self._active_engine_id = None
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
        """
        Tạo video xem trước Pose Skeleton (DWPose) trước khi chạy model tạo video chính thức.
        """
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

        self.unload_active_pipeline()
        self.model_loader.ensure_mimicmotion_repo(
            progress_cb=lambda msg: progress_cb(0.26, msg) if progress_cb else None
        )
        svd_dir, ckpt_path = self.model_loader.ensure_mimicmotion_weights(
            hf_token=hf_token,
            progress_cb=lambda msg: progress_cb(0.30, msg) if progress_cb else None,
        )

        if torch is None:
            raise ImportError("PyTorch chưa được cài đặt.")

        try:
            from omegaconf import OmegaConf
            from mimicmotion.utils.loader import create_pipeline
        except ImportError as exc:
            raise ImportError(
                "Thiếu dependency của Tencent/MimicMotion (omegaconf / diffusers / einops / decord). "
                f"Vui lòng chạy lại install.sh. Chi tiết: {exc}"
            ) from exc

        if progress_cb:
            progress_cb(0.36, "Đang nạp MimicMotion v1.1 vào GPU...")

        dtype = self.gpu_manager.get_torch_dtype(profile)
        device = torch.device(self.gpu_manager.get_device())

        infer_cfg = OmegaConf.create(
            {
                "base_model_path": str(svd_dir),
                "ckpt_path": str(ckpt_path),
            }
        )
        # Chữ ký create_pipeline(infer_config, device) trong Tencent/MimicMotion
        pipeline = create_pipeline(infer_cfg, device)
        if hasattr(pipeline, "to"):
            try:
                pipeline.to(dtype=dtype)
            except Exception:
                pass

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

        self.unload_active_pipeline()
        wan_dir = self.model_loader.ensure_wan_animate_weights(
            hf_token=hf_token,
            progress_cb=lambda msg: progress_cb(0.30, msg) if progress_cb else None,
        )

        if torch is None:
            raise ImportError("PyTorch chưa được cài đặt.")

        try:
            from diffusers import DiffusionPipeline
        except ImportError as exc:
            raise ImportError(f"Thiếu thư viện diffusers: {exc}") from exc

        if progress_cb:
            progress_cb(0.36, "Đang nạp Wan2.2-Animate-14B vào GPU (BF16 + Group Offload)...")

        dtype = torch.bfloat16 if profile.dtype_name == "bfloat16" else torch.float16
        pipeline = DiffusionPipeline.from_pretrained(str(wan_dir), torch_dtype=dtype)

        # Áp dụng group offload cho transformer 14B trên GPU 24GB-40GB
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
        """
        Chạy MimicMotionPipeline thực tế với hỗ trợ sliding-window chunking
        và tối ưu hóa VRAM cho Colab T4.
        """
        assert torch is not None
        device = self.gpu_manager.get_device()
        dtype = self.gpu_manager.get_torch_dtype(profile)

        # Chuyển pose skeleton sang tensor (F, 3, H, W) chuẩn hóa [-1, 1] theo chuẩn MimicMotion
        pose_np = np.stack(skeleton_frames, axis=0).astype(np.float32) / 255.0
        pose_tensor = torch.from_numpy(pose_np).permute(0, 3, 1, 2)  # (F, C, H, W)
        pose_tensor = pose_tensor * 2.0 - 1.0

        # Chèn ảnh tham chiếu pose ở đầu theo kiến trúc MimicMotion nếu pipeline yêu cầu
        num_frames = len(skeleton_frames)
        tile_size = min(cfg.tile_size, profile.recommended_tile_size if profile.tier == "t4" else cfg.tile_size)
        tile_size = max(8, min(tile_size, num_frames))
        tile_overlap = min(cfg.tile_overlap, max(2, tile_size // 4))
        decode_chunk = min(cfg.decode_chunk_size, profile.recommended_decode_chunk)

        w, h = cfg.native_dims()
        generator = torch.Generator(device=device).manual_seed(seed)

        # Kiểm tra signature thực tế của pipeline.__call__ để truyền đúng tham số
        sig = inspect.signature(pipeline.__call__)
        valid_params = set(sig.parameters.keys())

        call_kwargs: dict[str, Any] = {
            "image": ref_image,
            "image_pose": pose_tensor.to(device=device, dtype=dtype),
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

        # Callback tiến trình thực tế theo từng step denoising
        if "callback_on_step_end" in valid_params:
            def _step_cb(_pipe, step_idx, _timestep, callback_kwargs):
                self._check_cancel(cancel_check)
                if progress_cb:
                    frac = (step_idx + 1) / max(1, cfg.inference_steps)
                    progress_cb(
                        0.40 + frac * 0.42,
                        f"Đang suy luận AI MimicMotion: bước {step_idx + 1}/{cfg.inference_steps}...",
                    )
                return callback_kwargs

            call_kwargs["callback_on_step_end"] = _step_cb

        # Chỉ giữ lại tham số thực sự được pipeline hỗ trợ
        filtered_kwargs = {k: v for k, v in call_kwargs.items() if k in valid_params}

        if progress_cb:
            progress_cb(0.40, f"Đang tạo {num_frames} khung hình bằng MimicMotion v1.1 ({w}x{h})...")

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
        """Chạy Wan2.2-Animate-14B thực tế qua Diffusers trên GPU >= 24GB VRAM."""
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
                        f"Đang suy luận Wan2.2-Animate-14B: bước {step_idx + 1}/{cfg.inference_steps}...",
                    )
                return callback_kwargs

            call_kwargs["callback_on_step_end"] = _step_cb

        filtered_kwargs = {k: v for k, v in call_kwargs.items() if k in valid_params}
        if progress_cb:
            progress_cb(0.40, f"Đang tạo {len(pose_pils)} khung hình bằng Wan2.2-Animate-14B ({w}x{h})...")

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
        return output_frames

    def generate(
        self,
        cfg: GenerationConfig,
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[CancelCheck] = None,
    ) -> GenerationResult:
        """Thực thi trọn vẹn pipeline 13 bước tạo video Motion Control."""
        t_start = time.time()
        run_id = uuid.uuid4().hex[:10]
        run_temp_dir = TEMP_DIR / f"run_{run_id}"
        run_temp_dir.mkdir(parents=True, exist_ok=True)
        pose_preview_path: Optional[Path] = None

        try:
            # Bước 1: Kiểm tra GPU & CUDA
            if progress_cb:
                progress_cb(0.02, "Bước 1/13: Đang kiểm tra GPU, CUDA và cấu hình VRAM...")
            self._check_cancel(cancel_check)
            ok_gpu, gpu_msg = self.gpu_manager.validate_config_for_gpu(cfg)
            if not ok_gpu:
                raise RuntimeError(gpu_msg)
            profile = self.gpu_manager.detect_profile()

            # Bước 2 & 3: Kiểm tra ảnh và video đầu vào
            if progress_cb:
                progress_cb(0.05, "Bước 3/13: Đang kiểm tra ảnh nhân vật và video chuyển động mẫu...")
            validate_image_file(cfg.image_path)
            video_meta = validate_video_file(cfg.video_path)
            self._check_cancel(cancel_check)

            # Bước 4 & 5: Tiền xử lý ảnh nhân vật + chuẩn hóa FPS & kích thước video mẫu
            native_w, native_h = cfg.native_dims()
            if progress_cb:
                progress_cb(0.10, f"Bước 4-5/13: Tiền xử lý ảnh & chuẩn hóa video về {native_w}x{native_h} @ {cfg.fps} FPS...")
            ref_image = preprocess_reference_image(cfg.image_path, native_w, native_h)
            video_frames, actual_duration = extract_normalized_video_frames(
                cfg.video_path, native_w, native_h, cfg.fps, float(cfg.duration_sec)
            )
            self._check_cancel(cancel_check)

            # Bước 6: Trích xuất pose toàn thân bằng DWPose + lưu pose preview
            if progress_cb:
                progress_cb(0.15, "Bước 6/13: Đang trích xuất chuyển động toàn thân (DWPose)...")
            dwpose = self._get_dwpose(progress_cb)
            skeleton_frames, _ = dwpose.extract_sequence_and_align(
                ref_image,
                video_frames,
                progress_cb=lambda frac, msg: progress_cb(0.15 + frac * 0.12, msg) if progress_cb else None,
                cancel_check=cancel_check,
            )
            pose_preview_path = OUTPUTS_DIR / f"pose_{run_id}.mp4"
            render_pose_preview_video(skeleton_frames, pose_preview_path, fps=cfg.fps)
            self._check_cancel(cancel_check)

            # Bước 7: Nạp model & chạy AI Motion Transfer thực tế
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
            except Exception as exc:
                if self.gpu_manager.is_oom_error(exc):
                    self.unload_active_pipeline()
                    raise RuntimeError(self.gpu_manager.format_oom_message(exc, cfg)) from exc
                raise

            self._check_cancel(cancel_check)

            # Bước 8: Xuất video thô sau AI inference
            if progress_cb:
                progress_cb(0.84, "Bước 8/13: Đang ghép khung hình hậu kỳ...")
            raw_mp4 = run_temp_dir / "raw_generated.mp4"
            save_frames_to_mp4(generated_frames, raw_mp4, fps=cfg.fps)

            current_video = raw_mp4
            final_fps = cfg.fps
            final_w, final_h = native_w, native_h
            notes_parts: List[str] = [f"Độ phân giải gốc: {native_w}x{native_h} ({cfg.native_resolution}) @ {cfg.fps} FPS"]

            # Bước 9: Nội suy FPS & Upscale nếu người dùng bật
            if cfg.interpolate_fps and cfg.target_fps > cfg.fps:
                if progress_cb:
                    progress_cb(0.88, f"Bước 9/13: Đang nội suy khung hình lên {cfg.target_fps} FPS...")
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
                        progress_cb(0.92, f"Bước 9/13: Đang nâng cấp độ phân giải lên {up_w}x{up_h} ({cfg.upscale_resolution})...")
                    up_mp4 = run_temp_dir / "upscaled.mp4"
                    current_video, up_note = self.post_processor.upscale_video(
                        current_video, up_mp4, target_width=up_w, target_height=up_h
                    )
                    final_w, final_h = up_w, up_h
                    notes_parts.append(up_note)

            # Bước 10 & 11: Ghép âm thanh gốc (nếu bật) và xuất MP4 cuối cùng
            final_mp4 = OUTPUTS_DIR / f"hotver_motion_{run_id}.mp4"
            audio_muxed = False
            if cfg.keep_audio and video_meta.has_audio:
                if progress_cb:
                    progress_cb(0.96, "Bước 10/13: Đang ghép âm thanh từ video tham chiếu...")
                final_mp4, audio_muxed, audio_msg = mux_audio_from_source(
                    current_video, cfg.video_path, final_mp4, duration_sec=actual_duration
                )
                notes_parts.append(audio_msg)
            else:
                shutil.copy2(current_video, final_mp4)
                notes_parts.append("Không giữ âm thanh gốc.")

            elapsed = round(time.time() - t_start, 2)
            if progress_cb:
                progress_cb(1.0, f"Hoàn tất tạo video MP4 trong {elapsed:.1f} giây!")

            return GenerationResult(
                output_video_path=final_mp4,
                pose_preview_path=pose_preview_path,
                elapsed_sec=elapsed,
                native_resolution_str=f"{native_w}x{native_h} ({cfg.native_resolution})",
                final_resolution_str=f"{final_w}x{final_h}" + (f" (Upscale {cfg.upscale_resolution})" if cfg.upscale_enabled else " (Gốc)"),
                native_fps=cfg.fps,
                final_fps=final_fps,
                seed_used=seed_used,
                engine_id=cfg.engine_id,
                audio_muxed=audio_muxed,
                notes=" | ".join(notes_parts),
            )
        finally:
            # Bước 13: Giải phóng VRAM và dọn dẹp file tạm
            shutil.rmtree(run_temp_dir, ignore_errors=True)
            self.gpu_manager.clear_vram()
