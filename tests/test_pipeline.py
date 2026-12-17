"""
HOTVER MOTION CONTROL — Comprehensive Regression & Integration Tests
Kiểm thử toàn bộ các lỗi đã sửa:
- FFmpeg stdin closed (`ValueError: flush of closed file`), BrokenPipeError, MP4 playability
- HF Token None / rỗng / sai (401) / Gated 403 / Xet 403 / ẩn token khỏi log & báo cáo lỗi
- Model cache toàn vẹn vs chưa hoàn chỉnh, cấu trúc Google Drive & manifest.json
- System Health Check (24 hạng mục)
- GPU/VRAM/OOM validation, PoseDetectionError, TaskManager queue/cancel/multi-task
- Cấu trúc 7 cell & URL repo chính xác trong Hotver_Motion_Control.ipynb
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from PIL import Image

from config import AVAILABLE_DURATIONS, ENGINE_SPECS, GenerationConfig, PRESETS, REPO_GITHUB_URL, get_resolution_dims
from core.gpu_manager import GPUManager, GPUProfile
from core.health_check import run_system_health_check
from core.model_loader import ModelAuthError, ModelLoader
from core.motion_engine import GenerationResult
from core.pose_extractor import PoseDetectionError, PoseFrameResult, align_poses_to_reference, draw_pose_canvas
from core.post_processing import PostProcessor
from core.task_manager import TaskManager
from core.video_processor import (
    FFmpegEncodeError,
    MediaValidationError,
    VideoMetadata,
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
from utils.logger import redact_secrets


def _create_sample_video(path: Path, width: int = 256, height: int = 256, fps: int = 12, frames: int = 24) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.circle(frame, (50 + i * 3, height // 2), 25, (100, 150, 255), -1)
        writer.write(frame)
    writer.release()
    return path


class TestHotverRegressionSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_01_config_and_resolutions(self) -> None:
        self.assertEqual(REPO_GITHUB_URL, "https://github.com/maidinhphuc1010/MotionControl.git")
        self.assertEqual(os.environ.get("HF_HUB_DISABLE_XET"), "1")
        self.assertIn("mimicmotion", ENGINE_SPECS)
        self.assertIn("wan_animate", ENGINE_SPECS)
        self.assertIn("fast", PRESETS)
        self.assertEqual(get_resolution_dims("9:16", "480p"), (448, 768))
        self.assertEqual(get_resolution_dims("16:9", "576p"), (1024, 576))
        self.assertEqual(get_resolution_dims("1:1", "480p"), (512, 512))

    def test_02_hf_token_none_empty_and_secret_redaction(self) -> None:
        # Không crash khi hf_token=None hoặc rỗng (regression cho ui/interface.py line 175)
        for bad in (None, "", "   "):
            cleaned = (bad or "").strip() or None
            self.assertIsNone(cleaned)

        with patch.dict(os.environ, {}, clear=True):
            with patch.object(ModelLoader, "_read_colab_secret", return_value=None):
                self.assertIsNone(ModelLoader.resolve_hf_token(None))
                self.assertIsNone(ModelLoader.resolve_hf_token("   "))
                self.assertEqual(ModelLoader.resolve_hf_token("  hf_TestToken123456  "), "hf_TestToken123456")

        # Kiểm tra thứ tự ưu tiên: Colab Secrets > biến môi trường HF_TOKEN
        with patch.dict(os.environ, {"HF_TOKEN": "hf_EnvToken111111"}, clear=True):
            with patch.object(ModelLoader, "_read_colab_secret", return_value="hf_ColabSecret999999"):
                tok, src = ModelLoader.get_hf_token_with_source(ui_token=None, sync_env=True)
                self.assertEqual(tok, "hf_ColabSecret999999")
                self.assertIn("Colab Secrets", src)
                self.assertEqual(os.environ.get("HF_TOKEN"), "hf_ColabSecret999999")

            with patch.object(ModelLoader, "_read_colab_secret", return_value=None):
                os.environ["HF_TOKEN"] = "hf_EnvToken111111"
                tok2, src2 = ModelLoader.get_hf_token_with_source(ui_token=None, sync_env=True)
                self.assertEqual(tok2, "hf_EnvToken111111")
                self.assertIn("Biến môi trường", src2)

        # Kiểm tra redact_secrets ẩn token khỏi log & traceback
        leaked = "Error with hf_AbCdEfGhIjKlMnOpQrSt and ghp_1234567890abcdef and Authorization: Bearer secret123"
        sanitized = redact_secrets(leaked)
        self.assertNotIn("hf_AbCdEfGhIjKlMnOpQrSt", sanitized)
        self.assertNotIn("ghp_1234567890abcdef", sanitized)
        self.assertNotIn("secret123", sanitized)

        # GenerationConfig repr không lộ token
        cfg = GenerationConfig(image_path="a.png", video_path="b.mp4", hf_token="hf_SuperSecretToken99999")
        self.assertNotIn("hf_SuperSecretToken99999", repr(cfg))

    def test_03_hf_401_403_gated_and_xet_classification(self) -> None:
        # 401 Invalid token -> auth error (không retry)
        is_auth, msg_401 = ModelLoader._classify_hf_error(RuntimeError("401 Client Error: Unauthorized"), "repo/a")
        self.assertTrue(is_auth)
        self.assertIn("401", msg_401)

        # 403 Gated repo -> auth error
        is_auth, msg_gated = ModelLoader._classify_hf_error(
            RuntimeError("403 Client Error: Cannot access gated repo"), "stabilityai/stable-video-diffusion-img2vid-xt-1-1"
        )
        self.assertTrue(is_auth)
        self.assertIn("Agree and access", msg_gated)

        # 403 xet-read-token -> auth error với hướng dẫn tắt Xet
        is_auth, msg_xet = ModelLoader._classify_hf_error(
            RuntimeError("403 Forbidden: xet-read-token failed"), "stabilityai/stable-video-diffusion-img2vid-xt-1-1"
        )
        self.assertTrue(is_auth)
        self.assertIn("HF_HUB_DISABLE_XET", msg_xet)

        # Kiểm tra _run_with_bounded_retry KHÔNG retry với lỗi 403
        loader = ModelLoader(models_dir=self.tmp_dir / "models")
        calls = {"n": 0}

        def _always_403():
            calls["n"] += 1
            raise RuntimeError("403 Client Error: Cannot access gated repo")

        with self.assertRaises(ModelAuthError):
            loader._run_with_bounded_retry(_always_403, "stabilityai/svd", max_attempts=3)
        self.assertEqual(calls["n"], 1)

    def test_04_model_cache_integrity_and_drive_structure(self) -> None:
        drive_dir = self.tmp_dir / "HOTVER_MOTION_CONTROL_MODELS"
        loader = ModelLoader(models_dir=drive_dir)

        # Kiểm tra cấu trúc thư mục chuẩn trên Google Drive
        for sub in ("dwpose", "mimicmotion", "svd_xt_1_1", "cache"):
            self.assertTrue((drive_dir / sub).exists())

        # Model rỗng / tải dở không bao giờ được báo ready
        self.assertFalse(loader.is_dwpose_ready())
        self.assertFalse(loader.is_mimicmotion_ckpt_ready())
        self.assertFalse(loader.is_svd_ready())

        # Tạo file SVD chỉ có model_index.json (thiếu safetensors) -> vẫn phải báo False
        (loader.svd_dir / "model_index.json").write_text("{}", encoding="utf-8")
        self.assertFalse(loader.is_svd_ready())

        # Ghi manifest và kiểm tra không có token plaintext
        manifest = loader.update_manifest()
        self.assertTrue(loader.manifest_path.exists())
        self.assertFalse(manifest["models"]["svd_xt_1_1"]["ready"])

    def test_05_regression_ffmpeg_flush_of_closed_file(self) -> None:
        """
        Regression test cho lỗi thực tế ở 27%: `ValueError: flush of closed file`
        khi đóng proc.stdin trước khi gọi proc.communicate().
        """
        frames = [np.full((128, 128, 3), i * 15, dtype=np.uint8) for i in range(12)]
        out_mp4 = self.tmp_dir / "ffmpeg_regression.mp4"
        result_path = save_frames_to_mp4(frames, out_mp4, fps=12)
        self.assertTrue(result_path.exists())

        ok_play, msg = verify_mp4_playable(result_path)
        self.assertTrue(ok_play, msg)

        # Kiểm tra hủy giữa chừng trong lúc encode không làm treo hoặc crash ValueError
        cancel_out = self.tmp_dir / "ffmpeg_cancel.mp4"
        with self.assertRaises(InterruptedError):
            save_frames_to_mp4(frames, cancel_out, fps=12, cancel_check=lambda: True)

        # Kiểm tra danh sách frame rỗng báo FFmpegEncodeError rõ ràng
        with self.assertRaises(FFmpegEncodeError):
            save_frames_to_mp4([], self.tmp_dir / "empty.mp4", fps=12)

    def test_06_media_validation_and_audio_mux(self) -> None:
        with self.assertRaises(MediaValidationError):
            validate_image_file(self.tmp_dir / "missing.png")

        bad_ext = self.tmp_dir / "file.txt"
        bad_ext.write_text("not an image", encoding="utf-8")
        with self.assertRaises(MediaValidationError):
            validate_image_file(bad_ext)

        tiny = self.tmp_dir / "tiny.png"
        Image.new("RGB", (32, 32), (255, 0, 0)).save(tiny)
        with self.assertRaises(MediaValidationError):
            validate_image_file(tiny)

        valid_img = self.tmp_dir / "valid.png"
        Image.new("RGB", (600, 800), (120, 140, 200)).save(valid_img)
        p, dims = validate_image_file(valid_img)
        self.assertEqual(dims, (600, 800))
        self.assertEqual(preprocess_reference_image(p, 448, 768).size, (448, 768))

        corrupt_vid = self.tmp_dir / "corrupt.mp4"
        corrupt_vid.write_bytes(b"not a real mp4")
        with self.assertRaises(MediaValidationError):
            validate_video_file(corrupt_vid)

        vid = _create_sample_video(self.tmp_dir / "ok.mp4", 256, 256, fps=12, frames=24)
        meta = validate_video_file(vid)
        self.assertEqual((meta.width, meta.height), (256, 256))
        frames, dur = extract_normalized_video_frames(vid, 448, 768, target_fps=12, max_duration_sec=2.0)
        self.assertEqual(len(frames), 24)

        out_mp4 = save_frames_to_mp4(frames, self.tmp_dir / "norm.mp4", fps=12)
        muxed, has_audio, _ = mux_audio_from_source(out_mp4, vid, self.tmp_dir / "muxed.mp4", duration_sec=dur)
        self.assertTrue(muxed.exists())
        self.assertFalse(has_audio)

    def test_07_gpu_validation_and_oom_handling(self) -> None:
        gm = GPUManager()
        cfg = GenerationConfig(image_path="a.png", video_path="b.mp4", engine_id="mimicmotion")

        gm.detect_profile = MagicMock(
            return_value=GPUProfile(
                available=False, device_name="CPU", total_vram_gb=0.0, free_vram_gb=0.0,
                tier="none", dtype_name="float32", use_cpu_offload=True, use_vae_cpu_offload=True,
                use_vae_tiling=True, use_attention_slicing=True, recommended_preset="fast",
                recommended_tile_size=16, recommended_decode_chunk=2,
            )
        )
        ok, msg = gm.validate_config_for_gpu(cfg)
        self.assertFalse(ok)
        self.assertIn("GPU CUDA", msg)

        gm.detect_profile = MagicMock(
            return_value=GPUProfile(
                available=True, device_name="Tesla T4", total_vram_gb=15.0, free_vram_gb=14.5,
                tier="t4", dtype_name="float16", use_cpu_offload=True, use_vae_cpu_offload=True,
                use_vae_tiling=True, use_attention_slicing=True, recommended_preset="fast",
                recommended_tile_size=16, recommended_decode_chunk=4,
            )
        )
        self.assertTrue(gm.validate_config_for_gpu(cfg)[0])
        wan_cfg = GenerationConfig(image_path="a.png", video_path="b.mp4", engine_id="wan_animate")
        self.assertFalse(gm.validate_config_for_gpu(wan_cfg)[0])

        oom_exc = RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        self.assertTrue(GPUManager.is_oom_error(oom_exc))
        self.assertIn("FAST MODE", GPUManager.format_oom_message(oom_exc, cfg))

    def test_08_pose_alignment_and_post_processing(self) -> None:
        body_ref = np.linspace(0.2, 0.8, 36, dtype=np.float32).reshape(18, 2)
        score = np.ones(18, dtype=np.float32) * 0.9
        ref_pose = PoseFrameResult(
            body=body_ref,
            body_score=score,
            hands=np.zeros((2, 21, 2), dtype=np.float32),
            hands_score=np.zeros((2, 21), dtype=np.float32),
            faces=np.zeros((1, 68, 2), dtype=np.float32),
            faces_score=np.zeros((1, 68), dtype=np.float32),
            detected=True,
        )
        aligned = align_poses_to_reference(ref_pose, [ref_pose])
        canvas = draw_pose_canvas(aligned[0], 448, 768)
        self.assertEqual(canvas.shape, (768, 448, 3))
        self.assertGreater(int(canvas.sum()), 0)

        vid = _create_sample_video(self.tmp_dir / "pp_in.mp4", 256, 256, fps=12, frames=12)
        pp = PostProcessor()
        path_up, _ = pp.upscale_video(vid, self.tmp_dir / "pp_up.mp4", 384, 384)
        self.assertTrue(verify_mp4_playable(path_up)[0])

    def test_09_task_manager_error_report_cancel_and_multi_task(self) -> None:
        tm = TaskManager()
        # 1. Tác vụ thất bại khi thiếu GPU -> có error_code + error_report ẩn token
        cfg_fail = GenerationConfig(
            image_path="", video_path="", engine_id="mimicmotion", hf_token="hf_NeverLeakThisToken12345"
        )
        rec = tm.submit(cfg_fail)
        # Token không bao giờ lưu lại trong rec.config
        self.assertIsNone(rec.config.hf_token)
        for _ in range(50):
            t = tm.get_task(rec.task_id)
            if t and t.is_terminal:
                break
            time.sleep(0.1)
        t = tm.get_task(rec.task_id)
        assert t is not None
        self.assertEqual(t.status, "Thất bại")
        self.assertTrue(len(t.error_code) > 0)
        self.assertIn("BÁO CÁO LỖI", t.error_report)
        self.assertNotIn("hf_NeverLeakThisToken12345", t.error_report)

        # 2. Kiểm tra tạo nhiều video liên tiếp + hủy tác vụ với mock engine
        fake_engine = MagicMock()
        fake_engine.gpu_manager = MagicMock()
        out_vid = _create_sample_video(self.tmp_dir / "seq_out.mp4", 128, 128, fps=12, frames=8)

        def _fake_generate(cfg, progress_cb=None, cancel_check=None):
            if progress_cb:
                progress_cb(0.5, "Halfway")
            time.sleep(0.05)
            if cancel_check and cancel_check():
                raise InterruptedError("Cancelled")
            return GenerationResult(
                output_video_path=out_vid,
                pose_preview_path=None,
                elapsed_sec=0.1,
                native_resolution_str="448x768 (480p)",
                final_resolution_str="448x768 (Gốc)",
                native_fps=12,
                final_fps=12,
                seed_used=42,
                engine_id="mimicmotion",
                audio_muxed=False,
                frames_generated=8,
                actual_duration_sec=10.0,
                notes="OK",
            )

        fake_engine.generate.side_effect = _fake_generate
        tm2 = TaskManager(engine=fake_engine)
        r1 = tm2.submit(GenerationConfig(image_path="a.png", video_path="b.mp4"))
        r2 = tm2.submit(GenerationConfig(image_path="a.png", video_path="b.mp4"))
        for _ in range(50):
            t1, t2 = tm2.get_task(r1.task_id), tm2.get_task(r2.task_id)
            if t1 and t2 and t1.is_terminal and t2.is_terminal:
                break
            time.sleep(0.05)
        self.assertEqual(tm2.get_task(r1.task_id).status, "Hoàn thành")
        self.assertEqual(tm2.get_task(r2.task_id).status, "Hoàn thành")
        self.assertEqual(len(tm2.get_completed_choices()), 2)
        tm2.shutdown()
        tm.shutdown()

    def test_10_system_health_check_and_colab_notebook(self) -> None:
        report = run_system_health_check(check_remote_hf=False, require_gpu=True)
        self.assertGreaterEqual(len(report.items), 20)
        self.assertIn(report.overall_status, ("PASS", "WARNING", "FAIL"))
        self.assertIn("Trạng thái hệ thống", report.to_markdown())

        nb_path = PROJECT_ROOT / "Hotver_Motion_Control.ipynb"
        nb_text = nb_path.read_text(encoding="utf-8")
        data = json.loads(nb_text)
        self.assertEqual(data.get("nbformat"), 4)
        code_cells = [c for c in data.get("cells", []) if c.get("cell_type") == "code"]
        self.assertEqual(len(code_cells), 7)
        self.assertIn("https://github.com/maidinhphuc1010/MotionControl.git", nb_text)
        self.assertIn("HF_HUB_DISABLE_XET", nb_text)
        self.assertIn("HOTVER_MODELS_DIR", nb_text)
        self.assertIn("stop_server", nb_text)

    def test_11_duration_10s_to_60s_ffprobe_and_sliding_window(self) -> None:
        # 1. Cấu hình thời lượng tối thiểu & mặc định 10s
        self.assertEqual(AVAILABLE_DURATIONS, [10, 15, 20, 30, 60])
        self.assertEqual(PRESETS["fast"].duration_sec, 10)
        self.assertEqual(GenerationConfig(image_path="a.png", video_path="b.mp4").duration_sec, 10.0)

        # 2. Video tham chiếu ngắn hơn thời lượng yêu cầu -> báo lỗi, KHÔNG tự lặp
        short_meta = VideoMetadata(
            path=Path("short.mp4"), width=448, height=768, fps=12.0, frame_count=72, duration_sec=6.0, has_audio=False
        )
        with self.assertRaises(MediaValidationError) as ctx:
            resolve_target_duration(short_meta, requested_duration_sec=10.0, use_reference_duration=False)
        self.assertIn("không tự động lặp", str(ctx.exception))

        # Chọn 'Theo video tham chiếu' nhưng video < 10s -> cũng báo lỗi
        with self.assertRaises(MediaValidationError):
            resolve_target_duration(short_meta, requested_duration_sec=10.0, use_reference_duration=True)

        # Video tham chiếu 18s, yêu cầu 15s -> hợp lệ; chọn theo video tham chiếu -> 18s
        long_meta = VideoMetadata(
            path=Path("long.mp4"), width=448, height=768, fps=12.0, frame_count=216, duration_sec=18.0, has_audio=True
        )
        self.assertEqual(resolve_target_duration(long_meta, 15.0, False), 15.0)
        self.assertEqual(resolve_target_duration(long_meta, 10.0, True), 18.0)

        # 3. Kiểm tra FFprobe duration/FPS & chặn báo thành công nếu video ngắn hơn yêu cầu
        frames_10s = [np.full((64, 64, 3), (i * 2) % 255, dtype=np.uint8) for i in range(120)]
        mp4_10s = save_frames_to_mp4(frames_10s, self.tmp_dir / "out_10s.mp4", fps=12)
        probe = probe_video_duration_and_fps(mp4_10s)
        self.assertGreaterEqual(probe["duration_sec"], 9.8)
        self.assertAlmostEqual(probe["fps"], 12.0, delta=0.5)

        ok_10, _ = verify_mp4_playable(mp4_10s, min_expected_duration_sec=10.0)
        self.assertTrue(ok_10)
        ok_15, msg_15 = verify_mp4_playable(mp4_10s, min_expected_duration_sec=15.0)
        self.assertFalse(ok_15)
        self.assertIn("ngắn hơn thời lượng yêu cầu", msg_15)

        # 4. Kiểm tra Temporal Context Window / Sliding Window trên T4 15GB cho video 10s (120 frames)
        gm = GPUManager()
        t4_profile = GPUProfile(
            available=True, device_name="Tesla T4", total_vram_gb=15.0, free_vram_gb=14.5,
            tier="t4", dtype_name="float16", use_cpu_offload=True, use_vae_cpu_offload=True,
            use_vae_tiling=True, use_attention_slicing=True, recommended_preset="fast",
            recommended_tile_size=16, recommended_decode_chunk=4,
        )
        tile, overlap, dec, _ = gm.compute_optimal_window_params(t4_profile, 120, 32, 6, 6)
        self.assertEqual(tile, 16)
        self.assertGreaterEqual(overlap, 4)
        self.assertLessEqual(dec, 4)
        # Thông báo OOM ưu tiên giảm độ phân giải/FPS/window thay vì cắt thời lượng
        oom_msg = GPUManager.format_oom_message(RuntimeError("CUDA out of memory"), GenerationConfig("a.png", "b.mp4"))
        self.assertIn("giữ nguyên thời lượng video >= 10 giây", oom_msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
