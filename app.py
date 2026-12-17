"""
HOTVER MOTION CONTROL - Application Entrypoint
Khởi chạy giao diện web Gradio (hỗ trợ Google Colab và máy cục bộ).
"""

from __future__ import annotations

import argparse
import os

from core.task_manager import TaskManager
from ui.interface import build_interface
from utils.logger import get_logger
from utils.system_info import check_environment_compatibility, is_running_in_colab

logger = get_logger("app")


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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    share = False if args.no_share else bool(args.share)

    compat = check_environment_compatibility()
    logger.info("Môi trường hệ thống: %s", compat)

    task_manager = TaskManager()
    demo = build_interface(task_manager)

    logger.info("Khởi chạy HOTVER MOTION CONTROL tại http://%s:%d (share=%s)", args.host, args.port, share)
    demo.queue(default_concurrency_limit=2).launch(
        server_name=args.host,
        server_port=args.port,
        share=share,
        show_error=True,
        inbrowser=not is_running_in_colab() and os.environ.get("HOTVER_NO_BROWSER") != "1",
    )


if __name__ == "__main__":
    main()
