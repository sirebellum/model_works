"""Blender built-in Modal Operator + WindowManager timer mixin for background jobs.

Keeps Blender's GUI event loop responsive during long-running raycasting and
geometry calculations (preventing OS "Wait or Force Quit" dialogs) while
preserving synchronous ``execute()`` behavior for headless CLI scripts/tests.
"""

from __future__ import annotations

from typing import Any

import bpy

from ..core.async_jobs import BackgroundJob, get_job_registry
from ..viewport.overlay import tag_ui_regions_redraw, tag_viewports_redraw


class PG_AsyncModalMixin:
    """Mixin running a pure-data worker thread driven by ``wm.event_timer_add``."""

    async_job_label: str = "Processing"
    async_timer_step_sec: float = 0.05

    def prepare_async_payload(self, context) -> Any:
        """Collect read-only snapshots on the main thread; return None to fall back to execute."""
        return None

    def run_async_worker(self, payload: Any, progress_cb, cancel_event) -> Any:
        """Pure-Python/NumPy worker executed on a background thread (no ``bpy`` calls)."""
        raise NotImplementedError

    def finish_async(self, context, payload: Any, result: Any) -> set[str]:
        """Commit ``result`` to ``bpy`` on the main thread."""
        return {"FINISHED"}

    def cleanup_async_payload(self, payload: Any) -> None:
        """Optional hook to release temporary payload resources on cancel/error."""

    def _set_status_text(self, context, text: str | None) -> None:
        area = getattr(context, "area", None)
        if area is not None:
            area.header_text_set(text)
        workspace = getattr(context, "workspace", None)
        if workspace is not None:
            workspace.status_text_set(text)

    def _cleanup_modal(self, context, *, preserve_payload: bool = False) -> None:
        wm = getattr(context, "window_manager", None)
        timer = getattr(self, "_pg_timer", None)
        if wm is not None and timer is not None:
            try:
                wm.event_timer_remove(timer)
            except Exception:
                pass
            self._pg_timer = None
        if wm is not None and getattr(self, "_pg_progress_open", False):
            try:
                wm.progress_end()
            except Exception:
                pass
            self._pg_progress_open = False
        self._set_status_text(context, None)
        job = getattr(self, "_pg_job", None)
        if job is not None:
            get_job_registry().release_modal(job)
            self._pg_job = None
        payload = getattr(self, "_pg_payload", None)
        self._pg_payload = None
        if not preserve_payload and payload is not None:
            self.cleanup_async_payload(payload)
        tag_viewports_redraw()

    def invoke(self, context, event):
        return self.start_async_modal(context)

    def _run_sync_fallback(self, context) -> set[str]:
        self._pg_force_sync = True
        try:
            return self.execute(context)
        finally:
            self._pg_force_sync = False

    def start_async_modal(self, context) -> set[str]:
        """Snapshot payload and start background thread + modal timer loop."""
        if bpy.app.background or getattr(context, "window_manager", None) is None:
            return self._run_sync_fallback(context)

        if get_job_registry().has_active_modal():
            self.report({"WARNING"}, "PrintGuard is already running a background calculation")
            return {"CANCELLED"}

        payload = self.prepare_async_payload(context)
        if payload is None:
            return self._run_sync_fallback(context)

        job = BackgroundJob(
            self.async_job_label,
            lambda pcb, cev: self.run_async_worker(payload, pcb, cev),
        )
        if not get_job_registry().try_acquire_modal(job):
            self.report({"WARNING"}, "PrintGuard is already running a background calculation")
            return {"CANCELLED"}

        self._pg_payload = payload
        self._pg_job = job
        self._pg_progress_open = False
        self._pg_timer = None
        self._pg_last_ui_state: tuple[int, str] | None = None

        wm = context.window_manager
        window = getattr(context, "window", None)
        try:
            self._pg_timer = wm.event_timer_add(self.async_timer_step_sec, window=window)
            wm.progress_begin(0, 100)
            self._pg_progress_open = True
            self._set_status_text(
                context, f"PrintGuard: {self.async_job_label}... 0% (Esc to cancel)"
            )
            wm.modal_handler_add(self)
            job.start()
            tag_ui_regions_redraw()
        except Exception:
            job.cancel()
            self._cleanup_modal(context)
            raise
        return {"RUNNING_MODAL"}

    def cancel(self, context) -> None:
        job = getattr(self, "_pg_job", None)
        if job is not None:
            job.cancel()
        self._cleanup_modal(context)

    def modal(self, context, event):
        job: BackgroundJob | None = getattr(self, "_pg_job", None)
        if job is None:
            self._cleanup_modal(context)
            return {"CANCELLED"}

        if event.type == "ESC" and event.value == "PRESS":
            if not job.is_cancelled:
                job.cancel()
                self._pg_last_ui_state = None
                self._set_status_text(context, f"PrintGuard: Cancelling {self.async_job_label}...")
                tag_ui_regions_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "TIMER":
            prog, status = job.get_state()
            pct = int(round(prog * 100.0))

            if not job.is_done():
                ui_state = (pct, status)
                if ui_state != getattr(self, "_pg_last_ui_state", None):
                    self._pg_last_ui_state = ui_state
                    wm = getattr(context, "window_manager", None)
                    if wm is not None and getattr(self, "_pg_progress_open", False):
                        wm.progress_update(pct)
                    self._set_status_text(context, f"PrintGuard: {status} ({pct}%) — Esc to cancel")
                    tag_ui_regions_redraw()
                return {"RUNNING_MODAL"}

            wm = getattr(context, "window_manager", None)
            if wm is not None and getattr(self, "_pg_progress_open", False):
                wm.progress_update(pct)

            payload = self._pg_payload
            cancelled = job.is_cancelled
            err = job.error
            result = job.result
            self._cleanup_modal(context, preserve_payload=(not cancelled and err is None))

            if cancelled:
                self.report({"INFO"}, f"{self.async_job_label} cancelled")
                return {"CANCELLED"}
            if err is not None:
                self.report({"ERROR"}, f"{self.async_job_label} failed: {err}")
                return {"CANCELLED"}

            try:
                return self.finish_async(context, payload, result)
            except Exception:
                if payload is not None:
                    self.cleanup_async_payload(payload)
                raise

        # Keep viewport navigation and OS window events responsive (no Wait/Kill dialog)
        return {"PASS_THROUGH"}
