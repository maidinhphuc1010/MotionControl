"""
HOTVER MOTION CONTROL - Task Queue & Session History Manager
Quản lý hàng đợi tác vụ tạo video, theo dõi tiến trình thực tế, hỗ trợ hủy tác vụ,
lưu lịch sử video đã tạo trong phiên chạy và tự động giải phóng tài nguyên sau khi hoàn tất.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from config import GenerationConfig
from core.motion_engine import GenerationResult, MotionControlEngine
from utils.logger import get_logger

logger = get_logger("task_manager")


@dataclass
class TaskRecord:
    task_id: str
    created_at: str
    config: GenerationConfig
    status: str = "Đang chờ"  # "Đang chờ" | "Đang xử lý" | "Hoàn thành" | "Đã hủy" | "Thất bại"
    progress: float = 0.0     # 0.0 -> 1.0
    stage_message: str = "Đang chờ trong hàng đợi..."
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    elapsed_sec: float = 0.0
    result: Optional[GenerationResult] = None
    error_message: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def is_terminal(self) -> bool:
        return self.status in ("Hoàn thành", "Đã hủy", "Thất bại")

    def live_elapsed_sec(self) -> float:
        if self.started_at is None:
            return 0.0
        if self.finished_at is not None:
            return round(self.finished_at - self.started_at, 1)
        return round(time.time() - self.started_at, 1)


class TaskManager:
    """Quản lý hàng đợi xử lý tuần tự cho 1 GPU để tránh tràn VRAM."""

    def __init__(self, engine: Optional[MotionControlEngine] = None):
        self.engine = engine or MotionControlEngine()
        self._queue: queue.Queue[str] = queue.Queue()
        self._tasks: Dict[str, TaskRecord] = {}
        self._order: List[str] = []
        self._lock = threading.Lock()
        self._current_task_id: Optional[str] = None
        self._worker = threading.Thread(target=self._worker_loop, name="HotverTaskWorker", daemon=True)
        self._worker.start()

    def submit(self, cfg: GenerationConfig) -> TaskRecord:
        """Thêm một tác vụ mới vào hàng đợi xử lý."""
        task_id = uuid.uuid4().hex[:8].upper()
        record = TaskRecord(
            task_id=task_id,
            created_at=datetime.now().strftime("%H:%M:%S"),
            config=cfg,
        )
        with self._lock:
            self._tasks[task_id] = record
            self._order.insert(0, task_id)
        self._queue.put(task_id)
        logger.info("Đã thêm tác vụ #%s vào hàng đợi.", task_id)
        return record

    def get_task(self, task_id: str) -> Optional[TaskRecord]:
        with self._lock:
            return self._tasks.get(task_id)

    def get_current_task(self) -> Optional[TaskRecord]:
        with self._lock:
            if self._current_task_id:
                return self._tasks.get(self._current_task_id)
            return None

    def cancel_task(self, task_id: Optional[str] = None) -> str:
        """Yêu cầu hủy tác vụ đang chạy hoặc đang chờ."""
        with self._lock:
            target_id = task_id or self._current_task_id
            if not target_id or target_id not in self._tasks:
                return "Hiện không có tác vụ nào đang chạy để hủy."
            rec = self._tasks[target_id]
            if rec.is_terminal:
                return f"Tác vụ #{target_id} đã kết thúc ({rec.status})."
            rec.cancel_event.set()
            if rec.status == "Đang chờ":
                rec.status = "Đã hủy"
                rec.stage_message = "Đã hủy trước khi bắt đầu xử lý."
                rec.finished_at = time.time()
            else:
                rec.stage_message = "Đang gửi tín hiệu hủy tác vụ..."
            return f"Đã gửi yêu cầu hủy tác vụ #{target_id}."

    def get_system_status_label(self) -> str:
        with self._lock:
            if self._current_task_id:
                rec = self._tasks.get(self._current_task_id)
                if rec and rec.status == "Đang xử lý":
                    return f"Đang xử lý #{rec.task_id} ({int(rec.progress * 100)}%)"
            pending = sum(1 for t in self._tasks.values() if t.status == "Đang chờ")
            if pending > 0:
                return f"Hàng đợi: {pending} tác vụ"
            return "Sẵn sàng"

    def get_history_rows(self) -> List[List[str]]:
        """Trả về bảng lịch sử tác vụ cho giao diện Gradio."""
        rows: List[List[str]] = []
        with self._lock:
            for tid in self._order:
                t = self._tasks[tid]
                res_str = t.result.final_resolution_str if t.result else f"{t.config.native_resolution} (Gốc)"
                rows.append(
                    [
                        f"#{t.task_id}",
                        t.created_at,
                        t.config.engine_id,
                        t.config.preset_key.upper(),
                        res_str,
                        f"{int(t.progress * 100)}%",
                        f"{t.live_elapsed_sec():.1f}s",
                        t.status,
                    ]
                )
        return rows

    def get_completed_choices(self) -> List[str]:
        """Danh sách các video đã hoàn thành trong phiên để người dùng chọn tải lại."""
        choices: List[str] = []
        with self._lock:
            for tid in self._order:
                t = self._tasks[tid]
                if t.status == "Hoàn thành" and t.result and t.result.output_video_path.exists():
                    choices.append(f"#{t.task_id} | {t.created_at} | {t.result.final_resolution_str}")
        return choices

    def get_video_by_choice_label(self, label: str) -> Optional[Path]:
        if not label or not label.startswith("#"):
            return None
        tid = label.split("|")[0].strip().lstrip("#")
        rec = self.get_task(tid)
        if rec and rec.result and rec.result.output_video_path.exists():
            return rec.result.output_video_path
        return None

    def _worker_loop(self) -> None:
        while True:
            task_id = self._queue.get()
            rec = self.get_task(task_id)
            if rec is None or rec.cancel_event.is_set():
                self._queue.task_done()
                continue

            with self._lock:
                self._current_task_id = task_id
                rec.status = "Đang xử lý"
                rec.started_at = time.time()
                rec.progress = 0.01
                rec.stage_message = "Đang khởi tạo pipeline..."

            def _progress_cb(frac: float, msg: str) -> None:
                with self._lock:
                    rec.progress = max(0.0, min(1.0, float(frac)))
                    rec.stage_message = msg

            try:
                result = self.engine.generate(
                    rec.config,
                    progress_cb=_progress_cb,
                    cancel_check=rec.cancel_event.is_set,
                )
                with self._lock:
                    rec.result = result
                    rec.progress = 1.0
                    rec.status = "Hoàn thành"
                    rec.finished_at = time.time()
                    rec.elapsed_sec = result.elapsed_sec
                    rec.stage_message = f"Hoàn tất trong {result.elapsed_sec:.1f}s — {result.notes}"
            except InterruptedError as exc:
                with self._lock:
                    rec.status = "Đã hủy"
                    rec.finished_at = time.time()
                    rec.elapsed_sec = rec.live_elapsed_sec()
                    rec.stage_message = str(exc)
            except Exception as exc:
                logger.exception("Tác vụ #%s thất bại", task_id)
                with self._lock:
                    rec.status = "Thất bại"
                    rec.finished_at = time.time()
                    rec.elapsed_sec = rec.live_elapsed_sec()
                    rec.error_message = str(exc)
                    rec.stage_message = f"Lỗi: {exc}"
            finally:
                with self._lock:
                    self._current_task_id = None
                self.engine.gpu_manager.clear_vram()
                self._queue.task_done()
