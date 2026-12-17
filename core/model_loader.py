"""
HOTVER MOTION CONTROL - Model Downloader & Permanent Cache Manager
Tự động tắt Hugging Face Xet trước khi import, kiểm tra quyền truy cập gated model bằng file nhỏ,
phân biệt lỗi 401/403/Xet/mạng, kiểm tra ổ đĩa, hỗ trợ lưu vĩnh viễn trên Google Drive (HOTVER_MODELS_DIR)
với cấu trúc chuẩn (dwpose/, mimicmotion/, svd_xt_1_1/, cache/, manifest.json).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

# BẮT BUỘC thiết lập trước khi import huggingface_hub để tránh lỗi 403 xet-read-token trên Colab
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

from config import (
    DWPOSE_DETECTOR_FILENAME,
    DWPOSE_HF_REPO,
    DWPOSE_POSE_FILENAME,
    MIMICMOTION_BASE_SVD_REPO,
    MIMICMOTION_CKPT_FILENAME,
    MIMICMOTION_GITHUB_URL,
    MIMICMOTION_HF_REPO,
    MIMICMOTION_REPO_DIR,
    MIN_DISK_GB_DWPOSE,
    MIN_DISK_GB_MIMICMOTION,
    MIN_DISK_GB_WAN,
    MODELS_DIR,
    WAN_ANIMATE_HF_REPO,
)
from utils.logger import get_logger, redact_secrets

logger = get_logger("model_loader")

try:
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError
except ImportError:
    hf_hub_download = None
    snapshot_download = None
    GatedRepoError = Exception
    HfHubHTTPError = Exception


class ModelDownloadError(RuntimeError):
    """Lỗi khi tải model từ Hugging Face hoặc GitHub."""


class ModelAuthError(ModelDownloadError):
    """Lỗi xác thực hoặc chưa được cấp quyền truy cập gated model (401/403 — không retry)."""


def _resolve_dir_with_legacy(base: Path, primary_name: str, legacy_name: str) -> Path:
    """Ưu tiên thư mục chuẩn mới; nếu thư mục legacy cũ đã có dữ liệu thì dùng tiếp để tránh tải lại."""
    primary = base / primary_name
    legacy = base / legacy_name
    if primary.exists() and any(primary.iterdir()):
        return primary
    if legacy.exists() and any(legacy.iterdir()):
        return legacy
    primary.mkdir(parents=True, exist_ok=True)
    return primary


class ModelLoader:
    """Quản lý tải, xác minh toàn vẹn và cache vĩnh viễn cho toàn bộ model."""

    def __init__(self, models_dir: Optional[Path] = None):
        env_dir = os.environ.get("HOTVER_MODELS_DIR")
        self.models_dir = Path(models_dir or env_dir or MODELS_DIR)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.dwpose_dir = _resolve_dir_with_legacy(self.models_dir, "dwpose", "DWPose")
        self.mimicmotion_dir = _resolve_dir_with_legacy(self.models_dir, "mimicmotion", "MimicMotion")
        self.svd_dir = _resolve_dir_with_legacy(self.models_dir, "svd_xt_1_1", "SVD_xt_1_1")
        self.wan_dir = self.models_dir / "wan2_2_animate_14b"
        self.hf_cache_dir = self.models_dir / "cache"
        self.manifest_path = self.models_dir / "manifest.json"

        for d in (self.dwpose_dir, self.mimicmotion_dir, self.svd_dir, self.wan_dir, self.hf_cache_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Điều hướng HF cache về thư mục cache/ trong HOTVER_MODELS_DIR
        os.environ.setdefault("HF_HUB_CACHE", str(self.hf_cache_dir))

    @staticmethod
    def _ensure_hf_hub() -> None:
        if hf_hub_download is None or snapshot_download is None:
            raise ModelDownloadError(
                "Thư viện huggingface_hub chưa được cài đặt. Vui lòng chạy `pip install huggingface_hub`."
            )

    @staticmethod
    def _read_colab_secret(secret_name: str = "HF_TOKEN") -> Optional[str]:
        """Đọc secret an toàn từ Google Colab Secrets (userdata) nếu đang chạy trên Colab."""
        try:
            from google.colab import userdata  # type: ignore

            val = userdata.get(secret_name)
            cleaned = (val or "").strip()
            return cleaned or None
        except Exception:
            return None

    @classmethod
    def get_hf_token_with_source(
        cls,
        ui_token: Optional[str] = None,
        sync_env: bool = True,
    ) -> Tuple[Optional[str], str]:
        """
        Tự động lấy Hugging Face Token theo thứ tự ưu tiên:
        1. Token người dùng chủ động nhập ghi đè trên giao diện (nếu có)
        2. Google Colab Secrets (`HF_TOKEN`)
        3. Biến môi trường (`HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`)
        Trả về (token, nguồn_mô_tả_an_toàn). Không bao giờ trả token vào chuỗi nguồn.
        """
        explicit = (ui_token or "").strip()
        if explicit:
            return explicit, "Giao diện Gradio (ghi đè)"

        colab_secret = cls._read_colab_secret("HF_TOKEN")
        if colab_secret:
            if sync_env:
                os.environ["HF_TOKEN"] = colab_secret
            return colab_secret, "Google Colab Secrets (HF_TOKEN)"

        env_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
        if env_token:
            return env_token, "Biến môi trường (HF_TOKEN)"

        return None, "Chưa cấu hình"

    @classmethod
    def resolve_hf_token(cls, ui_token: Optional[str] = None, sync_env: bool = True) -> Optional[str]:
        """Lấy HF Token tự động (Colab Secrets -> Biến môi trường -> UI override)."""
        token, _ = cls.get_hf_token_with_source(ui_token=ui_token, sync_env=sync_env)
        return token

    @staticmethod
    def _classify_hf_error(exc: Exception, repo_id: str) -> Tuple[bool, str]:
        """
        Phân loại lỗi Hugging Face.
        Trả về (is_auth_error_no_retry, thông báo tiếng Việt đã ẩn secret).
        """
        raw = redact_secrets(str(exc))
        low = raw.lower()

        if "xet-read-token" in low or ("xet" in low and "403" in low):
            return (
                True,
                f"Lỗi quyền truy cập Hugging Face Xet (403 xet-read-token) khi tải '{repo_id}'.\n"
                "Hệ thống đã bật HF_HUB_DISABLE_XET=1; nếu lỗi vẫn xảy ra, vui lòng khởi động lại Python runtime "
                "để biến môi trường có hiệu lực trước khi import huggingface_hub và kiểm tra lại quyền truy cập repo.",
            )

        if isinstance(exc, GatedRepoError) or "cannot access gated repo" in low or "gated" in low:
            return (
                True,
                f"Model '{repo_id}' là Gated Repository trên Hugging Face.\n"
                "Hướng dẫn khắc phục:\n"
                f"1. Truy cập https://huggingface.co/{repo_id} và nhấn 'Agree and access'.\n"
                "2. Tạo Access Token (quyền Read) tại https://huggingface.co/settings/tokens.\n"
                "3. Nhập Token vào ô HF_TOKEN (hoặc Colab Secrets tên HF_TOKEN).",
            )

        if "401" in low or "unauthorized" in low or "invalid credentials" in low or "invalid user token" in low:
            return (
                True,
                f"Hugging Face Token không hợp lệ (401 Unauthorized) khi truy cập '{repo_id}'. "
                "Vui lòng tạo lại Token hợp lệ tại https://huggingface.co/settings/tokens.",
            )

        if "403" in low or "forbidden" in low:
            return (
                True,
                f"Truy cập bị từ chối (403 Forbidden) cho '{repo_id}'. "
                "Hãy đảm bảo tài khoản của bạn đã nhấn 'Agree and access' trên trang model và Token có quyền Read.",
            )

        return (
            False,
            f"Lỗi kết nối mạng / timeout khi tải '{repo_id}': {raw}",
        )

    def _check_disk_space(self, required_gb: float, label: str) -> None:
        try:
            usage = shutil.disk_usage(str(self.models_dir))
            free_gb = usage.free / (1024 ** 3)
            if free_gb < required_gb:
                raise ModelDownloadError(
                    f"Dung lượng ổ đĩa tại {self.models_dir} không đủ để tải {label} "
                    f"(còn trống {free_gb:.1f} GB, cần tối thiểu {required_gb:.1f} GB)."
                )
        except ModelDownloadError:
            raise
        except OSError:
            pass

    def _run_with_bounded_retry(self, fn: Callable[[], Any], repo_id: str, max_attempts: int = 3) -> Any:
        """Retry có giới hạn cho lỗi mạng tạm thời; dừng ngay với lỗi xác thực 401/403."""
        last_exc: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            try:
                return fn()
            except Exception as exc:
                is_auth, msg = self._classify_hf_error(exc, repo_id)
                if is_auth:
                    raise ModelAuthError(msg) from exc
                last_exc = exc
                if attempt < max_attempts:
                    wait_s = 2 ** attempt
                    logger.warning(
                        "Tải '%s' thất bại tạm thời (lần %d/%d), thử lại sau %ds: %s",
                        repo_id,
                        attempt,
                        max_attempts,
                        wait_s,
                        redact_secrets(str(exc)),
                    )
                    time.sleep(wait_s)
        _, final_msg = self._classify_hf_error(last_exc or RuntimeError("Unknown error"), repo_id)
        raise ModelDownloadError(final_msg) from last_exc

    # ------------------------------------------------------------------
    # KIỂM TRA TÍNH TOÀN VẸN CACHE (KHÔNG ĐÁNH DẤU READY KHI THIẾU FILE)
    # ------------------------------------------------------------------
    def is_dwpose_ready(self) -> bool:
        det = self.dwpose_dir / DWPOSE_DETECTOR_FILENAME
        pose = self.dwpose_dir / DWPOSE_POSE_FILENAME
        return (
            det.exists()
            and det.stat().st_size > 10_000_000
            and pose.exists()
            and pose.stat().st_size > 10_000_000
        )

    def is_mimicmotion_ckpt_ready(self) -> bool:
        ckpt = self.mimicmotion_dir / MIMICMOTION_CKPT_FILENAME
        return ckpt.exists() and ckpt.stat().st_size > 500_000_000

    def is_svd_ready(self) -> bool:
        """Xác minh toàn vẹn SVD XT 1.1: model_index.json + config + trọng số safetensors."""
        required_files = [
            self.svd_dir / "model_index.json",
            self.svd_dir / "vae" / "config.json",
            self.svd_dir / "unet" / "config.json",
            self.svd_dir / "image_encoder" / "config.json",
            self.svd_dir / "scheduler" / "scheduler_config.json",
        ]
        if not all(p.exists() and p.stat().st_size > 10 for p in required_files):
            return False
        unet_weights = list((self.svd_dir / "unet").glob("*.safetensors"))
        vae_weights = list((self.svd_dir / "vae").glob("*.safetensors"))
        if not unet_weights or not vae_weights:
            return False
        return all(w.stat().st_size > 10_000_000 for w in unet_weights) and all(
            w.stat().st_size > 10_000_000 for w in vae_weights
        )

    def is_wan_ready(self) -> bool:
        return (self.wan_dir / "model_index.json").exists() and any(self.wan_dir.rglob("*.safetensors"))

    def update_manifest(self) -> Dict[str, Any]:
        """Lưu trạng thái toàn vẹn của model vào manifest.json (tuyệt đối không lưu token)."""
        manifest = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "models_dir": str(self.models_dir),
            "models": {
                "dwpose": {
                    "repo": DWPOSE_HF_REPO,
                    "ready": self.is_dwpose_ready(),
                    "dir": str(self.dwpose_dir),
                },
                "mimicmotion": {
                    "repo": MIMICMOTION_HF_REPO,
                    "filename": MIMICMOTION_CKPT_FILENAME,
                    "ready": self.is_mimicmotion_ckpt_ready(),
                    "dir": str(self.mimicmotion_dir),
                },
                "svd_xt_1_1": {
                    "repo": MIMICMOTION_BASE_SVD_REPO,
                    "ready": self.is_svd_ready(),
                    "dir": str(self.svd_dir),
                },
                "wan2_2_animate_14b": {
                    "repo": WAN_ANIMATE_HF_REPO,
                    "ready": self.is_wan_ready(),
                    "dir": str(self.wan_dir),
                },
            },
        }
        try:
            self.manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            logger.warning("Không thể ghi manifest.json: %s", exc)
        return manifest

    def verify_gated_model_access(
        self,
        repo_id: str = MIMICMOTION_BASE_SVD_REPO,
        hf_token: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Kiểm tra quyền truy cập gated model bằng file cấu hình nhỏ (model_index.json) trước khi tải lớn."""
        if repo_id == MIMICMOTION_BASE_SVD_REPO and self.is_svd_ready():
            return True, "SVD XT 1.1 đã có sẵn đầy đủ trong cache (không cần tải lại)."

        self._ensure_hf_hub()
        token = self.resolve_hf_token(hf_token)
        if not token:
            return (
                False,
                f"Chưa có Hugging Face Token để truy cập gated model '{repo_id}'. "
                "Vui lòng thiết lập HF_TOKEN hoặc nhập Token trên giao diện.",
            )

        try:
            hf_hub_download(
                repo_id=repo_id,
                filename="model_index.json",
                token=token,
                cache_dir=str(self.hf_cache_dir),
            )
            return True, f"Xác thực thành công quyền truy cập '{repo_id}'."
        except Exception as exc:
            _, msg = self._classify_hf_error(exc, repo_id)
            return False, msg

    # ------------------------------------------------------------------
    # TẢI MODEL (CHỈ TẢI FILE CÒN THIẾU, TÁI SỬ DỤNG CACHE)
    # ------------------------------------------------------------------
    def ensure_dwpose_weights(
        self,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[Path, Path]:
        det_path = self.dwpose_dir / DWPOSE_DETECTOR_FILENAME
        pose_path = self.dwpose_dir / DWPOSE_POSE_FILENAME

        if self.is_dwpose_ready():
            logger.info("Sử dụng DWPose ONNX từ cache: %s", self.dwpose_dir)
            self.update_manifest()
            return det_path, pose_path

        self._ensure_hf_hub()
        self._check_disk_space(MIN_DISK_GB_DWPOSE, "DWPose ONNX")

        if not det_path.exists() or det_path.stat().st_size < 10_000_000:
            if progress_cb:
                progress_cb("Đang tải DWPose Detector (yolox_l.onnx)...")
            det_path = Path(
                self._run_with_bounded_retry(
                    lambda: hf_hub_download(
                        repo_id=DWPOSE_HF_REPO,
                        filename=DWPOSE_DETECTOR_FILENAME,
                        local_dir=str(self.dwpose_dir),
                    ),
                    DWPOSE_HF_REPO,
                )
            )

        if not pose_path.exists() or pose_path.stat().st_size < 10_000_000:
            if progress_cb:
                progress_cb("Đang tải DWPose Whole-Body (dw-ll_ucoco_384.onnx)...")
            pose_path = Path(
                self._run_with_bounded_retry(
                    lambda: hf_hub_download(
                        repo_id=DWPOSE_HF_REPO,
                        filename=DWPOSE_POSE_FILENAME,
                        local_dir=str(self.dwpose_dir),
                    ),
                    DWPOSE_HF_REPO,
                )
            )

        if not self.is_dwpose_ready():
            raise ModelDownloadError("DWPose ONNX tải chưa hoàn chỉnh hoặc dung lượng file không hợp lệ.")

        self.update_manifest()
        return det_path, pose_path

    def ensure_mimicmotion_repo(
        self,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Path:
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
                raise ModelDownloadError(f"Clone Tencent/MimicMotion thất bại: {res.stderr[-400:]}")

        repo_str = str(MIMICMOTION_REPO_DIR)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        return MIMICMOTION_REPO_DIR

    def ensure_mimicmotion_weights(
        self,
        hf_token: Optional[str] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[Path, Path]:
        """Tải (hoặc dùng cache) MimicMotion_1-1.pth và base model SVD XT 1.1."""
        ckpt_path = self.mimicmotion_dir / MIMICMOTION_CKPT_FILENAME

        # Nếu cả 2 đã hoàn chỉnh trong cache -> KHÔNG cần HF Token!
        if self.is_mimicmotion_ckpt_ready() and self.is_svd_ready():
            logger.info("Sử dụng MimicMotion v1.1 + SVD XT 1.1 từ cache: %s", self.models_dir)
            self.update_manifest()
            return self.svd_dir, ckpt_path

        self._ensure_hf_hub()
        token = self.resolve_hf_token(hf_token)

        # 1. Checkpoint MimicMotion_1-1.pth
        if not self.is_mimicmotion_ckpt_ready():
            self._check_disk_space(3.0, "MimicMotion_1-1.pth")
            if progress_cb:
                progress_cb("Đang tải trọng số MimicMotion v1.1 (tencent/MimicMotion)...")
            ckpt_path = Path(
                self._run_with_bounded_retry(
                    lambda: hf_hub_download(
                        repo_id=MIMICMOTION_HF_REPO,
                        filename=MIMICMOTION_CKPT_FILENAME,
                        local_dir=str(self.mimicmotion_dir),
                        token=token,
                    ),
                    MIMICMOTION_HF_REPO,
                )
            )
            if not self.is_mimicmotion_ckpt_ready():
                raise ModelDownloadError("File MimicMotion_1-1.pth tải chưa hoàn chỉnh.")

        # 2. Base model stabilityai/stable-video-diffusion-img2vid-xt-1-1
        if not self.is_svd_ready():
            if progress_cb:
                progress_cb("Đang kiểm tra quyền truy cập gated model SVD XT 1.1...")
            ok_access, access_msg = self.verify_gated_model_access(MIMICMOTION_BASE_SVD_REPO, token)
            if not ok_access:
                raise ModelAuthError(access_msg)

            self._check_disk_space(MIN_DISK_GB_MIMICMOTION, "Stable Video Diffusion XT 1.1")
            if progress_cb:
                progress_cb("Đang tải base model Stable Video Diffusion XT 1.1 (FP16 HTTP)...")
            self._run_with_bounded_retry(
                lambda: snapshot_download(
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
                ),
                MIMICMOTION_BASE_SVD_REPO,
            )
            if not self.is_svd_ready():
                raise ModelDownloadError(
                    "SVD XT 1.1 tải chưa đầy đủ (thiếu config hoặc file .safetensors). "
                    "Vui lòng chạy lại để tiếp tục tải các file còn thiếu."
                )

        self.update_manifest()
        return self.svd_dir, ckpt_path

    def ensure_wan_animate_weights(
        self,
        hf_token: Optional[str] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Path:
        if self.is_wan_ready():
            logger.info("Sử dụng Wan2.2-Animate-14B từ cache: %s", self.wan_dir)
            self.update_manifest()
            return self.wan_dir

        self._ensure_hf_hub()
        self._check_disk_space(MIN_DISK_GB_WAN, "Wan2.2-Animate-14B")
        token = self.resolve_hf_token(hf_token)

        if progress_cb:
            progress_cb("Đang tải Wan2.2-Animate-14B từ Hugging Face (~35GB)...")
        self._run_with_bounded_retry(
            lambda: snapshot_download(
                repo_id=WAN_ANIMATE_HF_REPO,
                local_dir=str(self.wan_dir),
                token=token,
            ),
            WAN_ANIMATE_HF_REPO,
        )
        if not self.is_wan_ready():
            raise ModelDownloadError("Wan2.2-Animate-14B tải chưa hoàn chỉnh.")

        self.update_manifest()
        return self.wan_dir

    def stage_to_local_ssd_if_beneficial(
        self,
        ssd_dir: Path = Path("/content/hotver_ssd_models"),
        min_free_gb: float = 18.0,
    ) -> Optional[Path]:
        """
        Nếu model đang nằm trên Google Drive (/content/drive/...) và SSD cục bộ Colab còn dư dung lượng,
        copy sang SSD cục bộ để tăng tốc load checkpoint lên 3-5x.
        """
        if "/drive/" not in str(self.models_dir).replace("\\", "/"):
            return None
        try:
            ssd_dir.parent.mkdir(parents=True, exist_ok=True)
            free_gb = shutil.disk_usage(str(ssd_dir.parent)).free / (1024 ** 3)
            if free_gb < min_free_gb:
                logger.info("SSD cục bộ còn %.1f GB (< %.1f GB), đọc trực tiếp từ Google Drive.", free_gb, min_free_gb)
                return None
            for sub in (self.dwpose_dir, self.mimicmotion_dir, self.svd_dir):
                target = ssd_dir / sub.name
                if sub.exists() and not target.exists():
                    shutil.copytree(sub, target)
            logger.info("Đã đồng bộ cache model sang SSD cục bộ: %s", ssd_dir)
            return ssd_dir
        except Exception as exc:
            logger.warning("Không thể đồng bộ model sang SSD cục bộ (sẽ dùng trực tiếp Drive): %s", exc)
            return None

    def get_cache_status_summary(self) -> str:
        parts = []
        if self.is_dwpose_ready():
            parts.append("DWPose ✓")
        if self.is_mimicmotion_ckpt_ready() and self.is_svd_ready():
            parts.append("MimicMotion v1.1 + SVD ✓")
        elif self.is_mimicmotion_ckpt_ready():
            parts.append("MimicMotion ✓ (thiếu SVD)")
        if self.is_wan_ready():
            parts.append("Wan2.2-Animate ✓")
        return " | ".join(parts) if parts else "Chưa tải (sẽ tự động tải khi chạy)"
