"""
HOTVER MOTION CONTROL - Logging Utility (Secret-Safe)
Hệ thống ghi log thống nhất ra console và file, tự động che giấu Token/mật khẩu
để không bao giờ rò rỉ dữ liệu xác thực ra log hoặc báo cáo lỗi.
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from typing import Optional

from config import TEMP_DIR

_LOG_FORMAT = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Biểu thức chính quy phát hiện Hugging Face Token, GitHub PAT, Bearer token
_SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{10,}"),
    re.compile(r"ghp_[A-Za-z0-9]{10,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{10,}"),
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[A-Za-z0-9._\-]+"),
    re.compile(r"(?i)(hf_token\s*[:=]\s*)['\"]?[A-Za-z0-9._\-]+['\"]?"),
]


def redact_secrets(text: str) -> str:
    """Ẩn toàn bộ token/mật khẩu trước khi hiển thị hoặc ghi log."""
    if not text:
        return text
    sanitized = str(text)
    for pat in _SECRET_PATTERNS:
        if pat.groups >= 1:
            sanitized = pat.sub(r"\1[REDACTED]", sanitized)
        else:
            sanitized = pat.sub("[REDACTED_TOKEN]", sanitized)
    return sanitized


class _SecretRedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: (redact_secrets(v) if isinstance(v, str) else v)
                    for k, v in record.args.items()
                }
        return True


def get_log_file_path() -> Path:
    return TEMP_DIR / "hotver_motion_control.log"


def get_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """Khởi tạo hoặc lấy logger theo tên module."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)
    secret_filter = _SecretRedactingFilter()

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(secret_filter)
    logger.addHandler(stream_handler)

    try:
        target_file = log_file or get_log_file_path()
        target_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(target_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.addFilter(secret_filter)
        logger.addHandler(file_handler)
    except OSError:
        pass

    logger.propagate = False
    return logger
