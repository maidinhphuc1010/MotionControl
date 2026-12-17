"""
HOTVER MOTION CONTROL — Automated Unit & Integration Tests
Kiểm thử toàn bộ logic xử lý lỗi, tiền xử lý media, pose alignment/rendering,
quản lý GPU/VRAM, hàng đợi TaskManager, post-processing và cấu trúc Notebook.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

# Đảm bảo import được thư mục gốc dự án
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from PIL import Image

from config import ENGINE_SPECS, GenerationConfig, PRESETS, get_resolution_dims
from core.gpu_manager import GPUManager, GPUProfile
from core.pose_extractor import PoseFrameResult, align_poses_to_reference, draw_pose_canvas
from core.post_processing import PostProcessor
from core.task_manager import TaskManager
from core.video_processor import (
    MediaValidationError,
    extract_normalized_video_frames,
    mux_audio_from_source,
    preprocess_reference_image,
    save_frames_to_mp4,
    validate_image_file,
    validate_video_file,
)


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


class TestHotverMotionControl(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_01_config_and_resolutions(self) -> None:
        self.assertIn("mimicmotion", ENGINE_SPECS)
        self.assertIn("wan_animate", ENGINE_SPECS)
        self.assertIn("fast", PRESETS)
        self.assertIn("balanced", PRESETS)
        self.assertIn("high_quality", PRESETS)
        self.assertEqual(get_resolution_dims("9:16", "480p"), (448, 768))
        self.assertEqual(get_resolution_dims("16:9", "576p"), (1024, 576))
        self.assertEqual(get_resolution_dims("1:1", "480p"), (512, 512))

    def test_02_invalid_image_cases(self) -> None:
        # Không tồn tại
        with self.assertRaises(MediaValidationError):
            validate_image_file(self.tmp_dir / "missing.png")

        # Sai định dạng
        bad_ext = self.tmp_dir / "file.txt"
        bad_ext.write_text("not an image", encoding="utf-8")
        with self.assertRaises(MediaValidationError):
            validate_image_file(bad_ext)

        # File hỏng
        corrupt = self.tmp_dir / "corrupt.png"
        corrupt.write_bytes(b"corrupted bytes")
        with self.assertRaises(MediaValidationError):
            validate_image_file(corrupt)

        # Quá nhỏ
        tiny = self.tmp_dir / "tiny.png"
        Image.new("RGB", (32, 32), (255, 0, 0)).save(tiny)
        with self.assertRaises(MediaValidationError):
            validate_image_file(tiny)

        # Hợp lệ + tiền xử lý
        valid = self.tmp_dir / "valid.png"
        Image.new("RGB", (600, 800), (120, 140, 200)).save(valid)
        p, dims = validate_image_file(valid)
        self.assertEqual(dims, (600, 800))
        processed = preprocess_reference_image(p, 448, 768)
        self.assertEqual(processed.size, (448, 768))

    def test_03_invalid_and_valid_video_cases(self) -> None:
        # Sai định dạng
        bad_vid = self.tmp_dir / "clip.avi"
        bad_vid.write_bytes(b"dummy")
        with self.assertRaises(MediaValidationError):
            validate_video_file(bad_vid)

        # Video hỏng
        corrupt_vid = self.tmp_dir / "corrupt.mp4"
        corrupt_vid.write_bytes(b"not a real mp4")
        with self.assertRaises(MediaValidationError):
            validate_video_file(corrupt_vid)

        # Video hợp lệ + chuẩn hóa + xuất MP4
        vid = _create_sample_video(self.tmp_dir / "ok.mp4", 256, 256, fps=12, frames=24)
        meta = validate_video_file(vid)
        self.assertEqual((meta.width, meta.height), (256, 256))
        self.assertGreaterEqual(meta.duration_sec, 1.5)

        frames, dur = extract_normalized_video_frames(vid, 448, 768, target_fps=12, max_duration_sec=2.0)
        self.assertEqual(len(frames), 24)
        self.assertEqual(frames[0].shape, (768, 448, 3))
        self.assertGreater(dur, 1.5)

        out_mp4 = self.tmp_dir / "exported.mp4"
        save_frames_to_mp4(frames, out_mp4, fps=12)
        self.assertTrue(out_mp4.exists() and out_mp4.stat().st_size > 1000)

        # Audio mux fallback (video không có audio vẫn trả về file hợp lệ)
        muxed = self.tmp_dir / "muxed.mp4"
        out_path, has_audio, _ = mux_audio_from_source(out_mp4, vid, muxed, duration_sec=2.0)
        self.assertTrue(out_path.exists())
        self.assertFalse(has_audio)

    def test_04_gpu_validation_and_oom_handling(self) -> None:
        gm = GPUManager()
        cfg = GenerationConfig(image_path="a.png", video_path="b.mp4", engine_id="mimicmotion")

        # Giả lập không có GPU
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

        # Giả lập Colab T4 15GB chọn Wan2.2-Animate (yêu cầu >= 24GB)
        gm.detect_profile = MagicMock(
            return_value=GPUProfile(
                available=True, device_name="Tesla T4", total_vram_gb=15.0, free_vram_gb=14.5,
                tier="t4", dtype_name="float16", use_cpu_offload=True, use_vae_cpu_offload=True,
                use_vae_tiling=True, use_attention_slicing=True, recommended_preset="fast",
                recommended_tile_size=16, recommended_decode_chunk=4,
            )
        )
        wan_cfg = GenerationConfig(image_path="a.png", video_path="b.mp4", engine_id="wan_animate")
        ok_wan, msg_wan = gm.validate_config_for_gpu(wan_cfg)
        self.assertFalse(ok_wan)
        self.assertIn("MimicMotion", msg_wan)

        # Giả lập Colab T4 15GB chọn MimicMotion 480p -> hợp lệ
        ok_mm, _ = gm.validate_config_for_gpu(cfg)
        self.assertTrue(ok_mm)

        # OOM detector
        oom_exc = RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        self.assertTrue(GPUManager.is_oom_error(oom_exc))
        self.assertIn("FAST MODE", GPUManager.format_oom_message(oom_exc, cfg))

    def test_05_pose_alignment_and_canvas_render(self) -> None:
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
        seq = [ref_pose]
        aligned = align_poses_to_reference(ref_pose, seq)
        canvas = draw_pose_canvas(aligned[0], 448, 768)
        self.assertEqual(canvas.shape, (768, 448, 3))
        self.assertGreater(int(canvas.sum()), 0)

    def test_06_post_processor(self) -> None:
        vid = _create_sample_video(self.tmp_dir / "pp_in.mp4", 256, 256, fps=12, frames=12)
        pp = PostProcessor()
        up_out = self.tmp_dir / "pp_up.mp4"
        path_up, note_up = pp.upscale_video(vid, up_out, 384, 384)
        self.assertTrue(path_up.exists())
        self.assertTrue(len(note_up) > 0)

    def test_07_task_manager_error_reporting(self) -> None:
        tm = TaskManager()
        cfg = GenerationConfig(image_path="", video_path="", engine_id="mimicmotion")
        rec = tm.submit(cfg)
        for _ in range(50):
            t = tm.get_task(rec.task_id)
            if t and t.is_terminal:
                break
            time.sleep(0.1)
        t = tm.get_task(rec.task_id)
        self.assertIsNotNone(t)
        assert t is not None
        self.assertEqual(t.status, "Thất bại")
        self.assertTrue(len(t.error_message) > 0)
        self.assertGreaterEqual(len(tm.get_history_rows()), 1)

    def test_08_colab_notebook_json_valid(self) -> None:
        nb_path = PROJECT_ROOT / "Hotver_Motion_Control.ipynb"
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(data.get("nbformat"), 4)
        self.assertGreaterEqual(len(data.get("cells", [])), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
