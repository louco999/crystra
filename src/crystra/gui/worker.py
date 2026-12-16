"""Non-blocking QThread refinement worker wrapping `RefinementSession`."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from crystra.inp.ast_nodes import InpDocument
from crystra.solver.problem import SolverCancelled
from crystra.solver.runner import IterationEvent, PatternResult, RefinementSession


_MAX_PENDING_RWP_POINTS = 2000
_MAX_PENDING_LOGS = 80
_MIN_TELEMETRY_INTERVAL_S = 0.05   # Cap live UI telemetry repaints at <= 20 Hz
_MIN_LOG_INTERVAL_S = 0.15         # Cap routine console log lines at ~6-7 lines/s


class RefinementWorker(QThread):
    """Background worker executing `RefinementSession.run` off the GUI thread."""

    iteration_updated = pyqtSignal(object)
    telemetry_ready = pyqtSignal()
    fit_frame_ready = pyqtSignal()
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)
    log_message = pyqtSignal(str)

    def __init__(
        self,
        doc: InpDocument,
        *,
        base_dir: Path | str | None = None,
        out_path: Path | str | None = None,
        original_text: str | None = None,
        start_paused_step: bool = False,
        iters_override: int | None = None,
        zoomed_range: tuple[float, float] | None = None,
        write_outputs: bool = True,
        animate_enabled: bool = False,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._start_paused_step = bool(start_paused_step)
        self._iters_override = iters_override
        self._zoomed_range = zoomed_range
        self._animate_enabled = bool(animate_enabled)
        self._frame_lock = threading.Lock()
        self._latest_patterns: list[PatternResult] | None = None
        self._frame_pending: bool = False

        # Coalesced UI telemetry buffer: prevents Qt main-thread event-queue
        # flooding during fast/long-running continuous Simulated Annealing.
        self._telemetry_lock = threading.Lock()
        self._telemetry_pending: bool = False
        self._latest_event: IterationEvent | None = None
        self._pending_rwp_points: list[tuple[int, float]] = []
        self._pending_logs: list[str] = []
        self._last_ui_emit_ts: float = 0.0
        self._last_log_ts: float = 0.0
        self._best_rwp: float = math.inf
        self._seen_events: int = 0
        self._keep_best_on_stop: bool = False

        self._session = RefinementSession(
            doc,
            observer=self._on_iteration,
            base_dir=base_dir,
            out_path=out_path,
            original_text=original_text,
            write_outputs=write_outputs,
            animate_patterns=self._animate_enabled,
            interactive_continue=(iters_override is None),
        )
        if self._start_paused_step:
            self._session.step()

    @property
    def session(self) -> RefinementSession:
        return self._session

    @property
    def animate_enabled(self) -> bool:
        return self._animate_enabled

    def set_animate_enabled(self, enabled: bool) -> None:
        en = bool(enabled)
        self._animate_enabled = en
        self._session.set_animate_patterns(en)
        if not en:
            self.clear_pending_frame()

    def consume_latest_frame(self) -> list[PatternResult] | None:
        with self._frame_lock:
            pats = self._latest_patterns
            self._latest_patterns = None
            self._frame_pending = False
            return pats

    def clear_pending_frame(self) -> None:
        with self._frame_lock:
            self._latest_patterns = None
            self._frame_pending = False

    def consume_telemetry(
        self,
    ) -> tuple[IterationEvent | None, list[tuple[int, float]], list[str], float]:
        """Atomically drain coalesced telemetry (latest event, batched Rwp points, logs, best Rwp)."""
        with self._telemetry_lock:
            ev = self._latest_event
            pts = self._pending_rwp_points
            logs = self._pending_logs
            best = self._best_rwp
            self._latest_event = None
            self._pending_rwp_points = []
            self._pending_logs = []
            self._telemetry_pending = False
            return ev, pts, logs, best

    def clear_pending_telemetry(self) -> None:
        with self._telemetry_lock:
            self._latest_event = None
            self._pending_rwp_points = []
            self._pending_logs = []
            self._telemetry_pending = False

    def _on_iteration(self, event: IterationEvent) -> bool:
        if self.isInterruptionRequested() or self._session.is_stopped:
            return False
        if event.patterns_snapshot is not None and self._animate_enabled:
            should_emit_frame = False
            with self._frame_lock:
                self._latest_patterns = event.patterns_snapshot
                if not self._frame_pending:
                    self._frame_pending = True
                    should_emit_frame = True
            if should_emit_frame:
                self.fit_frame_ready.emit()

        now = time.monotonic()
        rwp_val = float(event.r_wp)
        should_emit_telemetry = False
        with self._telemetry_lock:
            self._seen_events += 1
            is_new_best = math.isfinite(rwp_val) and (rwp_val < self._best_rwp - 1e-4)
            if is_new_best:
                self._best_rwp = rwp_val
            self._latest_event = event
            if math.isfinite(rwp_val):
                self._pending_rwp_points.append((int(event.iteration), rwp_val))
                if len(self._pending_rwp_points) > _MAX_PENDING_RWP_POINTS:
                    self._pending_rwp_points = self._pending_rwp_points[-_MAX_PENDING_RWP_POINTS:]

            if (
                self._seen_events <= 5
                or is_new_best
                or (now - self._last_log_ts) >= _MIN_LOG_INTERVAL_S
            ):
                self._last_log_ts = now
                tag = " [BEST]" if (is_new_best and self._seen_events > 1) else ""
                self._pending_logs.append(
                    f"Cycle {event.cycle} Iter {event.iteration}: "
                    f"Rwp={event.r_wp:.4f}% Rp={event.r_p:.4f}% GoF={event.gof:.4f}{tag}"
                )
                if len(self._pending_logs) > _MAX_PENDING_LOGS:
                    self._pending_logs = self._pending_logs[-_MAX_PENDING_LOGS:]

            if not self._telemetry_pending and (
                self._seen_events <= 5
                or is_new_best
                or (now - self._last_ui_emit_ts) >= _MIN_TELEMETRY_INTERVAL_S
            ):
                self._telemetry_pending = True
                self._last_ui_emit_ts = now
                should_emit_telemetry = True

        if should_emit_telemetry:
            self.telemetry_ready.emit()
        return True

    def pause(self) -> None:
        self._session.pause()

    def resume(self) -> None:
        self._session.resume()

    def step(self) -> None:
        self._session.step()

    def stop(self, *, keep_best: bool = False) -> None:
        self._keep_best_on_stop = bool(keep_best)
        self._session.stop()
        if not keep_best:
            self.requestInterruption()

    def break_cycle(self) -> None:
        self._session.break_cycle()

    def run(self) -> None:
        try:
            if self.isInterruptionRequested():
                return
            result = self._session.run(
                iters_override=self._iters_override,
                zoomed_range=self._zoomed_range,
            )
            # Flush any trailing coalesced telemetry before finished_ok
            with self._telemetry_lock:
                has_trailing = (
                    self._latest_event is not None
                    or bool(self._pending_rwp_points)
                    or bool(self._pending_logs)
                )
                if has_trailing and not self._telemetry_pending:
                    self._telemetry_pending = True
                    emit_flush = True
                else:
                    emit_flush = False
            if emit_flush and not self.isInterruptionRequested():
                self.telemetry_ready.emit()

            if not self.isInterruptionRequested() or self._keep_best_on_stop:
                self.finished_ok.emit(result)
        except SolverCancelled:
            return
        except Exception as exc:
            self.log_message.emit(f"Refinement failed: {exc}")
            self.failed.emit(str(exc))


__all__ = ["RefinementWorker"]
