"""本地单 worker 任务队列。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Callable
from uuid import uuid4


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class TaskRecord:
    task_id: str
    task_type: str
    status: str = "queued"
    progress: int = 0
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: str = ""
    started_at: str | None = None
    finished_at: str | None = None


class LocalTaskQueue:
    """单 worker 队列，避免低内存开发机并行加载多个处理模型。"""

    def __init__(self, max_workers: int = 1) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="video-assistant")
        self._tasks: dict[str, TaskRecord] = {}
        self._lock = Lock()

    def submit(self, task_type: str, callback: Callable[[], dict[str, Any]]) -> TaskRecord:
        record = TaskRecord(task_id=uuid4().hex[:12], task_type=task_type, created_at=_now())
        with self._lock:
            self._tasks[record.task_id] = record
        self._executor.submit(self._run, record.task_id, callback)
        return record

    def get(self, task_id: str) -> TaskRecord | None:
        with self._lock:
            record = self._tasks.get(task_id)
            return TaskRecord(**asdict(record)) if record else None

    def _run(self, task_id: str, callback: Callable[[], dict[str, Any]]) -> None:
        with self._lock:
            record = self._tasks[task_id]
            record.status = "running"
            record.progress = 1
            record.started_at = _now()
        try:
            result = callback()
        except Exception as exc:
            with self._lock:
                record = self._tasks[task_id]
                record.status = "failed"
                record.progress = 100
                record.error = f"{type(exc).__name__}: {exc}"
                record.finished_at = _now()
            return
        with self._lock:
            record = self._tasks[task_id]
            record.status = "success"
            record.progress = 100
            record.result = result
            record.finished_at = _now()


__all__ = ["LocalTaskQueue", "TaskRecord"]
