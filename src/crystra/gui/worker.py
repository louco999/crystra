"""Non-blocking QThread refinement worker wrapping `RefinementSession`."""

from __future__ import annotations

from pathlib import Path
import threading

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from crystra.inp.ast_nodes import InpDocument
from crystra.solver.problem import SolverCancelled
from crystra.solver.runner import IterationEvent, PatternResult, RefinementSession


class RefinementWorker(QThread):
    """Background worker executing `RefinementSession.run` off the GUI thread."""

    iteration_updated = pyqtSignal(object)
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
        self.iteration_updated.emit(event)
        self.log_message.emit(
            f"Cycle {event.cycle} Iter {event.iteration}: "
            f"Rwp={event.r_wp:.4f}% Rp={event.r_p:.4f}% GoF={event.gof:.4f}"
        )
        return True

    def pause(self) -> None:
        self._session.pause()

    def resume(self) -> None:
        self._session.resume()

    def step(self) -> None:
        self._session.step()

    def stop(self) -> None:
        self._session.stop()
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
            if not self.isInterruptionRequested():
                self.finished_ok.emit(result)
        except SolverCancelled:
            return
        except Exception as exc:
            self.log_message.emit(f"Refinement failed: {exc}")
            self.failed.emit(str(exc))


__all__ = ["RefinementWorker"]
