"""
HOTVER MOTION CONTROL - Logging Utility
Hệ thống ghi log thống nhất ra console và file.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

from config import TEMP_DIR

_LOG_FORMAT = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """Khởi tạo hoặc lấy logger theo tên module."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    try:
        target_file = log_file or (TEMP_DIR / "hotver_motion_control.log")
        target_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(target_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        pass

    logger.propagate = False
    return logger
