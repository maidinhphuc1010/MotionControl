"""
HOTVER MOTION CONTROL - Model Downloader & Cache Manager
Tự động tải, kiểm tra cache và quản lý trọng số của DWPose, MimicMotion v1.1,
Stable Video Diffusion XT 1.1 và Wan2.2-Animate-14B.
Không tải lại nếu model đã tồn tại trong bộ nhớ đệm.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional, Tuple

from config import (
    DWPOSE_DETECTOR_FILENAME,
    DWPOSE_HF_REPO,
    DWPOSE_POSE_FILENAME,
    MIMICMOTION_BASE_SVD_REPO,
    MIMICMOTION_CKPT_FILENAME,
    MIMICMOTION_GITHUB_URL,
    MIMICMOTION_HF_REPO,
    MIMICMOTION_REPO_DIR,
    MODELS_DIR,
    WAN_ANIMATE_HF_REPO,
)
from utils.logger import get_logger

logger = get_logger("model_loader")

try:
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, LocalEntryNotFoundError
except ImportError:
    hf_hub_download = None
    snapshot_download = None
    GatedRepoError = Exception
    HfHubHTTPError = Exception
    LocalEntryNotFoundError = Exception


class ModelDownloadError(RuntimeError):
    """Lỗi khi tải model từ Hugging Face hoặc GitHub."""


class ModelLoader:
    """Quản lý tải và kiểm tra cache cho toàn bộ model của hệ thống."""

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = Path(models_dir)
        self.dwpose_dir = self.models_dir / "DWPose"
        self.mimicmotion_dir = self.models_dir / "MimicMotion"
        self.svd_dir = self.models_dir / "SVD_xt_1_1"
        self.wan_dir = self.models_dir / "Wan2.2-Animate-14B"

        for d in (self.dwpose_dir, self.mimicmotion_dir, self.svd_dir, self.wan_dir):
            d.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _ensure_hf_hub() -> None:
        if hf_hub_download is None or snapshot_download is None:
            raise ModelDownloadError(
                "Thư viện huggingface_hub chưa được cài đặt. Vui lòng chạy `pip install huggingface_hub`."
            )

    @staticmethod
    def resolve_hf_token(ui_token: Optional[str] = None) -> Optional[str]:
        token = (ui_token or "").strip()
        if token:
            return token
        return (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            or None
        )

    def ensure_dwpose_weights(
        self,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[Path, Path]:
        """Tải (hoặc dùng cache) hai file ONNX chính thức của DWPose từ yzd-v/DWPose."""
        det_path = self.dwpose_dir / DWPOSE_DETECTOR_FILENAME
        pose_path = self.dwpose_dir / DWPOSE_POSE_FILENAME

        if det_path.exists() and det_path.stat().st_size > 1_000_000 and pose_path.exists() and pose_path.stat().st_size > 1_000_000:
            logger.info("Sử dụng DWPose ONNX từ cache: %s", self.dwpose_dir)
            return det_path, pose_path

        self._ensure_hf_hub()
        try:
            if not det_path.exists() or det_path.stat().st_size < 1_000_000:
                if progress_cb:
                    progress_cb("Đang tải DWPose Detector (yolox_l.onnx)...")
                downloaded = hf_hub_download(
                    repo_id=DWPOSE_HF_REPO,
                    filename=DWPOSE_DETECTOR_FILENAME,
                    local_dir=str(self.dwpose_dir),
                )
                det_path = Path(downloaded)

            if not pose_path.exists() or pose_path.stat().st_size < 1_000_000:
                if progress_cb:
                    progress_cb("Đang tải DWPose Whole-Body (dw-ll_ucoco_384.onnx)...")
                downloaded = hf_hub_download(
                    repo_id=DWPOSE_HF_REPO,
                    filename=DWPOSE_POSE_FILENAME,
                    local_dir=str(self.dwpose_dir),
                )
                pose_path = Path(downloaded)
        except Exception as exc:
            raise ModelDownloadError(
                f"Tải model DWPose từ Hugging Face ({DWPOSE_HF_REPO}) thất bại. "
                f"Vui lòng kiểm tra kết nối mạng. Chi tiết: {exc}"
            ) from exc

        return det_path, pose_path

    def ensure_mimicmotion_repo(
        self,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Path:
        """Clone mã nguồn chính thức Tencent/MimicMotion nếu chưa có và thêm vào sys.path."""
        pipeline_file = MIMICMOTION_REPO_DIR / "mimicmotion" / "pipelines" / "pipeline_mimicmotion.py"
        if not pipeline_file.exists():
            git_bin = shutil.which("git")
            if not git_bin:
                raise ModelDownloadError(
                    "Không tìm thấy lệnh `git` để tải mã nguồn Tencent/MimicMotion. Vui lòng cài đặt git."
                )
            if progress_cb:
                progress_cb("Đang tải mã nguồn chính thức Tencent/MimicMotion...")
            if MIMICMOTION_REPO_DIR.exists():
                shutil.rmtree(MIMICMOTION_REPO_DIR, ignore_errors=True)
            MIMICMOTION_REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
            res = subprocess.run(
                [git_bin, "clone", "--depth", "1", MIMICMOTION_GITHUB_URL, str(MIMICMOTION_REPO_DIR)],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            if res.returncode != 0 or not pipeline_file.exists():
                raise ModelDownloadError(
                    f"Clone Tencent/MimicMotion thất bại: {res.stderr[-400:]}"
                )

        repo_str = str(MIMICMOTION_REPO_DIR)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        return MIMICMOTION_REPO_DIR

    def ensure_mimicmotion_weights(
        self,
        hf_token: Optional[str] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[Path, Path]:
        """
        Tải (hoặc dùng cache) MimicMotion_1-1.pth và base model SVD XT 1.1.
        Trả về (svd_dir, mimicmotion_ckpt_path).
        """
        self._ensure_hf_hub()
        token = self.resolve_hf_token(hf_token)

        # 1. Checkpoint MimicMotion_1-1.pth
        ckpt_path = self.mimicmotion_dir / MIMICMOTION_CKPT_FILENAME
        if not ckpt_path.exists() or ckpt_path.stat().st_size < 100_000_000:
            if progress_cb:
                progress_cb("Đang tải trọng số MimicMotion v1.1 (tencent/MimicMotion)...")
            try:
                downloaded = hf_hub_download(
                    repo_id=MIMICMOTION_HF_REPO,
                    filename=MIMICMOTION_CKPT_FILENAME,
                    local_dir=str(self.mimicmotion_dir),
                    token=token,
                )
                ckpt_path = Path(downloaded)
            except Exception as exc:
                raise ModelDownloadError(
                    f"Không thể tải {MIMICMOTION_CKPT_FILENAME} từ {MIMICMOTION_HF_REPO}. "
                    f"Vui lòng kiểm tra kết nối mạng. Chi tiết: {exc}"
                ) from exc
        else:
            logger.info("Sử dụng MimicMotion checkpoint từ cache: %s", ckpt_path)

        # 2. Base model stabilityai/stable-video-diffusion-img2vid-xt-1-1
        svd_index = self.svd_dir / "model_index.json"
        if not svd_index.exists():
            if progress_cb:
                progress_cb("Đang tải base model Stable Video Diffusion XT 1.1 (FP16)...")
            try:
                snapshot_download(
                    repo_id=MIMICMOTION_BASE_SVD_REPO,
                    local_dir=str(self.svd_dir),
                    token=token,
                    allow_patterns=[
                        "*.json",
                        "*.txt",
                        "*.fp16.safetensors",
                        "vae/*",
                        "image_encoder/*",
                        "feature_extractor/*",
                        "scheduler/*",
                        "unet/config.json",
                        "unet/*fp16*.safetensors",
                    ],
                )
            except GatedRepoError as exc:
                raise ModelDownloadError(
                    "Model nền 'stabilityai/stable-video-diffusion-img2vid-xt-1-1' yêu cầu xác nhận điều khoản "
                    "trên Hugging Face.\n"
                    "Hướng dẫn:\n"
                    "1. Truy cập https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt-1-1 và nhấn 'Agree and access'.\n"
                    "2. Tạo Access Token tại https://huggingface.co/settings/tokens.\n"
                    "3. Nhập HF_TOKEN vào ô 'Hugging Face Token' trên giao diện hoặc thiết lập biến môi trường HF_TOKEN."
                ) from exc
            except HfHubHTTPError as exc:
                if "401" in str(exc) or "403" in str(exc):
                    raise ModelDownloadError(
                        "Token Hugging Face chưa được cấp quyền truy cập "
                        "'stabilityai/stable-video-diffusion-img2vid-xt-1-1'. "
                        "Hãy chấp nhận giấy phép trên trang model và kiểm tra lại HF_TOKEN."
                    ) from exc
                raise ModelDownloadError(f"Lỗi mạng khi tải SVD XT 1.1: {exc}") from exc
            except Exception as exc:
                raise ModelDownloadError(f"Không thể tải SVD XT 1.1: {exc}") from exc
        else:
            logger.info("Sử dụng SVD XT 1.1 từ cache: %s", self.svd_dir)

        return self.svd_dir, ckpt_path

    def ensure_wan_animate_weights(
        self,
        hf_token: Optional[str] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Path:
        """Tải (hoặc dùng cache) Wan2.2-Animate-14B từ Wan-AI/Wan2.2-Animate-14B."""
        self._ensure_hf_hub()
        token = self.resolve_hf_token(hf_token)

        marker = self.wan_dir / "model_index.json"
        if marker.exists():
            logger.info("Sử dụng Wan2.2-Animate-14B từ cache: %s", self.wan_dir)
            return self.wan_dir

        if progress_cb:
            progress_cb("Đang tải Wan2.2-Animate-14B từ Hugging Face (yêu cầu dung lượng ổ đĩa ~35GB)...")
        try:
            snapshot_download(
                repo_id=WAN_ANIMATE_HF_REPO,
                local_dir=str(self.wan_dir),
                token=token,
            )
        except Exception as exc:
            raise ModelDownloadError(
                f"Tải Wan2.2-Animate-14B ({WAN_ANIMATE_HF_REPO}) thất bại. "
                f"Kiểm tra kết nối mạng và dung lượng ổ đĩa trống. Chi tiết: {exc}"
            ) from exc

        return self.wan_dir

    def get_cache_status_summary(self) -> str:
        """Tóm tắt các model hiện đã có sẵn trong cache."""
        parts = []
        if (self.dwpose_dir / DWPOSE_POSE_FILENAME).exists():
            parts.append("DWPose ✓")
        if (self.mimicmotion_dir / MIMICMOTION_CKPT_FILENAME).exists() and (self.svd_dir / "model_index.json").exists():
            parts.append("MimicMotion v1.1 ✓")
        if (self.wan_dir / "model_index.json").exists():
            parts.append("Wan2.2-Animate ✓")
        return " | ".join(parts) if parts else "Chưa tải (sẽ tự động tải khi chạy)"
