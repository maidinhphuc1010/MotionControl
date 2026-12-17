"""
HOTVER MOTION CONTROL - Task Queue & Session History Manager
Quản lý hàng đợi tác vụ đơn GPU, theo dõi tiến trình thực tế & VRAM,
mã lỗi riêng theo giai đoạn, báo cáo lỗi ẩn token, hỗ trợ retry/hủy tác vụ và dọn tài nguyên.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from config import GenerationConfig
from core.motion_engine import GenerationResult, MotionControlEngine, PipelineStageError
from utils.logger import get_log_file_path, get_logger, redact_secrets
from utils.system_info import get_system_metrics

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
    error_code: str = ""
    error_message: str = ""
    error_report: str = ""
    vram_used_gb: float = 0.0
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
        self._pending_tokens: Dict[str, Optional[str]] = {}
        self._order: List[str] = []
        self._lock = threading.Lock()
        self._current_task_id: Optional[str] = None
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._worker_loop, name="HotverTaskWorker", daemon=True)
        self._worker.start()

    def submit(self, cfg: GenerationConfig) -> TaskRecord:
        """Thêm tác vụ mới vào hàng đợi (tách riêng hf_token để không lưu trong lịch sử tác vụ)."""
        task_id = uuid.uuid4().hex[:8].upper()
        ephemeral_token = (cfg.hf_token or "").strip() or None
        sanitized_cfg = replace(cfg, hf_token=None)

        record = TaskRecord(
            task_id=task_id,
            created_at=datetime.now().strftime("%H:%M:%S"),
            config=sanitized_cfg,
        )
        with self._lock:
            self._tasks[task_id] = record
            self._pending_tokens[task_id] = ephemeral_token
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
            self._pending_tokens.pop(target_id, None)
            if rec.status == "Đang chờ":
                rec.status = "Đã hủy"
                rec.stage_message = "Đã hủy trước khi bắt đầu xử lý."
                rec.finished_at = time.time()
            else:
                rec.stage_message = "Đang gửi tín hiệu hủy tác vụ..."
            return f"Đã gửi yêu cầu hủy tác vụ #{target_id}."

    def cancel_all(self) -> int:
        """Hủy toàn bộ tác vụ đang chạy hoặc đang chờ (dùng khi dừng ứng dụng)."""
        count = 0
        with self._lock:
            for tid, rec in self._tasks.items():
                if not rec.is_terminal:
                    rec.cancel_event.set()
                    self._pending_tokens.pop(tid, None)
                    if rec.status == "Đang chờ":
                        rec.status = "Đã hủy"
                        rec.stage_message = "Đã hủy do dừng ứng dụng."
                        rec.finished_at = time.time()
                    count += 1
        return count

    def shutdown(self) -> None:
        """Dừng sạch TaskManager, hủy tác vụ và giải phóng GPU VRAM."""
        self.cancel_all()
        self._stop_event.set()
        self.engine.unload_dwpose()
        self.engine.unload_active_pipeline()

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
                status_col = f"{t.status} ({t.error_code})" if t.error_code else t.status
                rows.append(
                    [
                        f"#{t.task_id}",
                        t.created_at,
                        t.config.engine_id,
                        t.config.preset_key.upper(),
                        res_str,
                        f"{int(t.progress * 100)}%",
                        f"{t.live_elapsed_sec():.1f}s",
                        status_col,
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

    def _build_safe_error_report(self, rec: TaskRecord, exc: Exception) -> str:
        """Tạo báo cáo lỗi chi tiết (đã ẩn mọi token/mật khẩu) để người dùng sao chép."""
        m = get_system_metrics()
        code = exc.code if isinstance(exc, PipelineStageError) else "E99_UNEXPECTED"
        stage = exc.stage if isinstance(exc, PipelineStageError) else rec.stage_message
        clean_err = redact_secrets(str(exc))
        return (
            f"=== BÁO CÁO LỖI HOTVER MOTION CONTROL ===\n"
            f"Tác vụ      : #{rec.task_id} ({rec.created_at})\n"
            f"Mã lỗi      : {code}\n"
            f"Giai đoạn   : {stage}\n"
            f"Tiến trình  : {int(rec.progress * 100)}% ({rec.live_elapsed_sec():.1f}s)\n"
            f"Cấu hình    : engine={rec.config.engine_id}, mode={rec.config.preset_key}, "
            f"native={rec.config.native_resolution}, fps={rec.config.fps}, dur={rec.config.duration_sec}s\n"
            f"Phần cứng   : {m.gpu_name} | VRAM {m.vram_used_gb:.1f}/{m.vram_total_gb:.1f} GB | "
            f"RAM {m.ram_used_gb:.1f}/{m.ram_total_gb:.1f} GB\n"
            f"Môi trường  : Python {m.python_version} | PyTorch {m.torch_version} | CUDA {m.cuda_version}\n"
            f"Chi tiết lỗi: {clean_err}\n"
            f"File log    : {get_log_file_path()}\n"
        )

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                task_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            rec = self.get_task(task_id)
            with self._lock:
                ephemeral_token = self._pending_tokens.pop(task_id, None)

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
                m = get_system_metrics()
                with self._lock:
                    rec.progress = max(0.0, min(1.0, float(frac)))
                    rec.stage_message = redact_secrets(msg)
                    rec.vram_used_gb = m.vram_used_gb

            run_cfg = replace(rec.config, hf_token=ephemeral_token)
            try:
                result = self.engine.generate(
                    run_cfg,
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
                    rec.stage_message = redact_secrets(str(exc))
            except Exception as exc:
                tb_safe = redact_secrets(traceback.format_exc())
                logger.error("Tác vụ #%s thất bại:\n%s", task_id, tb_safe)
                err_code = exc.code if isinstance(exc, PipelineStageError) else "E99_UNEXPECTED"
                safe_msg = redact_secrets(str(exc))
                report = self._build_safe_error_report(rec, exc)
                with self._lock:
                    rec.status = "Thất bại"
                    rec.finished_at = time.time()
                    rec.elapsed_sec = rec.live_elapsed_sec()
                    rec.error_code = err_code
                    rec.error_message = safe_msg
                    rec.error_report = report
                    rec.stage_message = f"[{err_code}] {safe_msg}"
            finally:
                ephemeral_token = None
                run_cfg.hf_token = None
                with self._lock:
                    self._current_task_id = None
                self.engine.gpu_manager.clear_vram()
                self._queue.task_done()
