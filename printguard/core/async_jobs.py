"""Background worker threads and generation-tracked job registry for PrintGuard.

Blender's ``bpy`` API is NOT thread-safe. All worker callables executed via
``BackgroundJob`` must operate strictly on pure-Python/NumPy snapshots and
read-only ``mathutils.bvhtree.BVHTree`` instances, returning pure data to be
committed back to ``bpy`` on the main thread (via a Modal Operator timer or
``bpy.app.timers``).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any


class JobCancelled(Exception):
    """Raised inside a background worker when cancellation is requested."""


ProgressCallback = Callable[[float, str], None]
WorkerCallable = Callable[[ProgressCallback, threading.Event], Any]


def yield_to_main_thread(
    last_yield_t: float,
    *,
    interval_sec: float = 0.015,
    sleep_sec: float = 0.002,
) -> float:
    """Release the GIL briefly from worker threads so Blender's UI stays responsive."""
    if threading.current_thread() is threading.main_thread():
        return last_yield_t
    now = time.perf_counter()
    if (now - last_yield_t) >= interval_sec:
        time.sleep(sleep_sec)
        return time.perf_counter()
    return last_yield_t


def yield_now(sleep_sec: float = 0.002) -> None:
    """Unconditionally release the GIL briefly when executing off the main thread."""
    if threading.current_thread() is not threading.main_thread():
        time.sleep(sleep_sec)


class BackgroundJob:
    """Thread-safe background task wrapper with progress, status, and cancellation."""

    def __init__(
        self,
        label: str,
        worker_fn: WorkerCallable,
    ) -> None:
        self.label: str = str(label)
        self._worker_fn: WorkerCallable = worker_fn
        self.cancel_event: threading.Event = threading.Event()
        self.done_event: threading.Event = threading.Event()

        self._lock = threading.Lock()
        self._progress: float = 0.0
        self._status: str = label
        self._result: Any = None
        self._error: BaseException | None = None
        self._cancelled: bool = False
        self._started_at: float = 0.0
        self._finished_at: float = 0.0
        self._thread: threading.Thread | None = None

    def _update_progress(self, fraction: float, status: str | None = None) -> None:
        clamped = max(0.0, min(1.0, float(fraction)))
        with self._lock:
            self._progress = clamped
            if status:
                self._status = str(status)

    def _run(self) -> None:
        try:
            res = self._worker_fn(self._update_progress, self.cancel_event)
            with self._lock:
                if self.cancel_event.is_set():
                    self._cancelled = True
                else:
                    self._result = res
                    self._progress = 1.0
        except JobCancelled:
            with self._lock:
                self._cancelled = True
        except BaseException as exc:  # noqa: BLE001
            with self._lock:
                if self.cancel_event.is_set():
                    self._cancelled = True
                else:
                    self._error = exc
        finally:
            self._finished_at = time.perf_counter()
            self.done_event.set()

    def start(self) -> BackgroundJob:
        """Start the background daemon thread."""
        if self._thread is not None:
            return self
        self._started_at = time.perf_counter()
        self._thread = threading.Thread(
            target=self._run,
            name=f"PrintGuardJob:{self.label}",
            daemon=True,
        )
        self._thread.start()
        return self

    def cancel(self) -> None:
        """Signal the worker thread to stop at the next checkpoint."""
        self.cancel_event.set()
        with self._lock:
            self._status = f"Cancelling {self.label}..."

    def join(self, timeout: float | None = None) -> None:
        """Wait for the worker thread to terminate."""
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def is_done(self) -> bool:
        return self.done_event.is_set()

    def is_running(self) -> bool:
        return self._thread is not None and not self.done_event.is_set()

    @property
    def is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled or self.cancel_event.is_set()

    @property
    def result(self) -> Any:
        with self._lock:
            return self._result

    @property
    def error(self) -> BaseException | None:
        with self._lock:
            return self._error

    def get_state(self) -> tuple[float, str]:
        """Return ``(progress_0_to_1, status_message)`` safely from any thread."""
        with self._lock:
            return self._progress, self._status

    @property
    def elapsed_sec(self) -> float:
        if self._started_at <= 0.0:
            return 0.0
        end = self._finished_at if self._finished_at > 0.0 else time.perf_counter()
        return max(0.0, end - self._started_at)


class JobRegistry:
    """Tracks active modal and per-object background jobs for UI status and cleanup."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._modal_job: BackgroundJob | None = None
        self._stack_jobs: dict[int, tuple[int, BackgroundJob]] = {}
        self._gen_counter: int = 0

    def try_acquire_modal(self, job: BackgroundJob) -> bool:
        """Register ``job`` as the active modal job if none is currently running."""
        with self._lock:
            if self._modal_job is not None and not self._modal_job.is_done():
                return False
            self._modal_job = job
            return True

    def release_modal(self, job: BackgroundJob) -> None:
        with self._lock:
            if self._modal_job is job:
                self._modal_job = None

    def has_active_modal(self) -> bool:
        with self._lock:
            return self._modal_job is not None and not self._modal_job.is_done()

    def register_stack_job(self, obj_key: int, job: BackgroundJob) -> int:
        """Cancel any older stack job for ``obj_key`` and register ``job`` with a new gen ID."""
        with self._lock:
            prev = self._stack_jobs.get(obj_key)
            if prev is not None and not prev[1].is_done():
                prev[1].cancel()
            self._gen_counter += 1
            gen = self._gen_counter
            self._stack_jobs[obj_key] = (gen, job)
            return gen

    def is_latest_stack_gen(self, obj_key: int, gen: int) -> bool:
        with self._lock:
            cur = self._stack_jobs.get(obj_key)
            return cur is not None and cur[0] == gen

    def release_stack_job(self, obj_key: int, gen: int) -> None:
        with self._lock:
            cur = self._stack_jobs.get(obj_key)
            if cur is not None and cur[0] == gen:
                self._stack_jobs.pop(obj_key, None)

    def cancel_stack_job(self, obj_key: int) -> None:
        """Cancel and remove any in-flight stack job for ``obj_key``."""
        with self._lock:
            cur = self._stack_jobs.pop(obj_key, None)
        if cur is not None:
            cur[1].cancel()

    def has_active_stack_job(self, obj_key: int) -> bool:
        """Return True if a stack background job for ``obj_key`` is currently running."""
        with self._lock:
            cur = self._stack_jobs.get(obj_key)
            return cur is not None and not cur[1].is_done()

    def get_status_banner(self) -> tuple[bool, str, float]:
        """Return ``(is_busy, status_text, progress_0_to_1)`` for N-Panel UI feedback."""
        with self._lock:
            if self._modal_job is not None and not self._modal_job.is_done():
                p, s = self._modal_job.get_state()
                return True, s, p
            for _gen, job in self._stack_jobs.values():
                if not job.is_done():
                    p, s = job.get_state()
                    return True, s, p
        return False, "", 0.0

    def cancel_all(self, wait_timeout: float = 0.5) -> None:
        """Cancel all running background jobs (called on extension unregister)."""
        jobs: list[BackgroundJob] = []
        with self._lock:
            if self._modal_job is not None:
                jobs.append(self._modal_job)
                self._modal_job = None
            for _gen, job in self._stack_jobs.values():
                jobs.append(job)
            self._stack_jobs.clear()
        for job in jobs:
            job.cancel()
        for job in jobs:
            job.join(timeout=wait_timeout)


_JOB_REGISTRY = JobRegistry()


def get_job_registry() -> JobRegistry:
    """Return the global PrintGuard JobRegistry singleton."""
    return _JOB_REGISTRY
