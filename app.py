"""
HOTVER MOTION CONTROL - Application Entrypoint & Server Lifecycle Manager
Quản lý vòng đời Gradio server an toàn (tránh trùng port & HTTP 404),
kiểm tra sức khỏe hệ thống trước khi chạy, hỗ trợ Gradio 5.x & 6.x và xác thực Basic Auth.
"""

from __future__ import annotations

import argparse
import inspect
import os
import socket
import sys
from pathlib import Path
from typing import Any, Optional, Tuple

# Tắt Hugging Face Xet trước khi bất kỳ module nào import huggingface_hub
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

# Đảm bảo project root luôn nằm trong sys.path
_ROOT_DIR = Path(__file__).resolve().parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from core.health_check import run_system_health_check
from core.task_manager import TaskManager
from utils.logger import get_logger
from utils.system_info import is_running_in_colab

logger = get_logger("app")

# Theo dõi phiên server hiện tại để đóng sạch khi khởi động lại trong cùng tiến trình (Colab)
_ACTIVE_DEMO: Any = None
_ACTIVE_TASK_MANAGER: Optional[TaskManager] = None


def _find_available_port(host: str, preferred_port: int, max_tries: int = 20) -> int:
    """Tìm cổng trống bắt đầu từ preferred_port để tránh xung đột port gây HTTP 404."""
    bind_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    for offset in range(max_tries):
        port = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex((bind_host, port)) != 0:
                return port
    return preferred_port


def stop_server() -> None:
    """Dừng sạch server Gradio đang chạy, hủy tác vụ và giải phóng GPU VRAM."""
    global _ACTIVE_DEMO, _ACTIVE_TASK_MANAGER
    if _ACTIVE_DEMO is not None:
        try:
            _ACTIVE_DEMO.close()
            logger.info("Đã dừng server Gradio hiện tại.")
        except Exception as exc:
            logger.warning("Lỗi khi đóng Gradio server: %s", exc)
        _ACTIVE_DEMO = None

    if _ACTIVE_TASK_MANAGER is not None:
        try:
            _ACTIVE_TASK_MANAGER.shutdown()
            logger.info("Đã hủy tác vụ và giải phóng GPU VRAM.")
        except Exception as exc:
            logger.warning("Lỗi khi dọn TaskManager: %s", exc)
        _ACTIVE_TASK_MANAGER = None


def _parse_auth(auth_str: Optional[str]) -> Optional[Tuple[str, str]]:
    if not auth_str or ":" not in auth_str:
        return None
    user, pwd = auth_str.split(":", 1)
    user, pwd = user.strip(), pwd.strip()
    if user and pwd:
        return (user, pwd)
    return None


def launch_app(
    host: str = "0.0.0.0",
    port: int = 7860,
    share: Optional[bool] = None,
    auth: Optional[Tuple[str, str]] = None,
    prevent_thread_lock: bool = False,
    skip_health_check: bool = False,
) -> Any:
    """
    Khởi chạy HOTVER MOTION CONTROL một cách an toàn.
    Hỗ trợ gọi trực tiếp từ CLI (`python app.py`) hoặc từ cell Google Colab (tránh HTTP 404).
    """
    global _ACTIVE_DEMO, _ACTIVE_TASK_MANAGER

    # Đóng server cũ nếu đang chạy trong cùng kernel Colab
    stop_server()

    # Tự động nạp HF_TOKEN từ Colab Secrets vào môi trường tiến trình (nếu có, không log token)
    from core.model_loader import ModelLoader

    _tok, _src = ModelLoader.get_hf_token_with_source(sync_env=True)
    if _tok:
        logger.info("Đã tự động nhận diện Hugging Face Token từ: %s", _src)

    if not skip_health_check:
        report = run_system_health_check(check_remote_hf=False, require_gpu=False)
        logger.info("\n%s", report.to_console_text())
        if not report.can_generate:
            failed = ", ".join(f"{i.name} ({i.detail})" for i in report.required_failures)
            raise RuntimeError(
                f"Không thể khởi chạy vì thiếu thành phần bắt buộc: {failed}. "
                "Vui lòng chạy lại bước cài đặt dependency trước khi khởi chạy."
            )

    from ui.interface import build_interface, get_ui_launch_extras

    use_share = is_running_in_colab() if share is None else bool(share)
    actual_port = _find_available_port(host, port)
    if actual_port != port:
        logger.warning("Cổng %d đang bận, tự động chuyển sang cổng %d.", port, actual_port)

    task_manager = TaskManager()
    demo = build_interface(task_manager)

    _ACTIVE_TASK_MANAGER = task_manager
    _ACTIVE_DEMO = demo

    # Tương thích Gradio 5.x & 6.x
    queue_params = set(inspect.signature(demo.queue).parameters.keys())
    queue_kwargs: dict[str, Any] = {}
    if "default_concurrency_limit" in queue_params:
        queue_kwargs["default_concurrency_limit"] = 2

    launch_params = set(inspect.signature(demo.launch).parameters.keys())
    launch_kwargs: dict[str, Any] = {
        "server_name": host,
        "server_port": actual_port,
        "share": use_share,
        "show_error": True,
        "prevent_thread_lock": prevent_thread_lock,
        "inbrowser": not is_running_in_colab() and os.environ.get("HOTVER_NO_BROWSER") != "1",
    }
    if auth is not None and "auth" in launch_params:
        launch_kwargs["auth"] = auth

    for k, v in get_ui_launch_extras().items():
        if k in launch_params:
            launch_kwargs[k] = v

    logger.info(
        "Đang khởi chạy HOTVER MOTION CONTROL tại http://%s:%d (share=%s)...",
        host,
        actual_port,
        use_share,
    )
    app_info = demo.queue(**queue_kwargs).launch(**launch_kwargs)
    return app_info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HOTVER MOTION CONTROL — Open-Source AI Motion Transfer")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Địa chỉ bind server (mặc định: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=7860, help="Cổng chạy Gradio (mặc định: 7860)")
    parser.add_argument(
        "--share",
        action="store_true",
        default=is_running_in_colab(),
        help="Tạo public link Gradio (tự động bật trên Google Colab)",
    )
    parser.add_argument("--no-share", action="store_true", help="Tắt tạo public link Gradio")
    parser.add_argument(
        "--auth",
        type=str,
        default=os.environ.get("HOTVER_GRADIO_AUTH", ""),
        help="Xác thực Basic Auth dạng user:password khi dùng --share",
    )
    parser.add_argument(
        "--skip-health-check",
        action="store_true",
        help="Bỏ qua bước kiểm tra hệ thống trước khi mở server",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    share = False if args.no_share else bool(args.share)
    launch_app(
        host=args.host,
        port=args.port,
        share=share,
        auth=_parse_auth(args.auth),
        prevent_thread_lock=False,
        skip_health_check=args.skip_health_check,
    )


if __name__ == "__main__":
    main()
