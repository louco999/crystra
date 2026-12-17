"""Thread-safe PyQt6 GUI bridge and background QThread workers for Crystra AI."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any, Callable

from PyQt6.QtCore import (
    QObject,
    Qt,
    QThread,
    pyqtSignal,
    pyqtSlot,
)

from crystra.ai.agent import AgentTurnResult, CrystraAIAgent, ToolTraceEntry
from crystra.ai.config import AIConfig
from crystra.ai.providers import ProviderError, test_provider_connection
from crystra.inp.ast_nodes import InpDocument
from crystra.solver.runner import RefinementResult


class _MainThreadInvoker(QObject):
    """Marshals callables from any worker QThread safely onto the Qt GUI main thread."""

    _dispatch = pyqtSignal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._dispatch.connect(self._exec_slot, Qt.ConnectionType.BlockingQueuedConnection)

    @pyqtSlot(object)
    def _exec_slot(self, box: dict[str, Any]) -> None:
        try:
            box["result"] = box["fn"]()
        except BaseException as exc:
            box["error"] = exc

    def call(self, fn: Callable[[], Any]) -> Any:
        if QThread.currentThread() is self.thread():
            return fn()
        box: dict[str, Any] = {"fn": fn, "result": None, "error": None}
        self._dispatch.emit(box)
        if box["error"] is not None:
            raise box["error"]
        return box["result"]


class GuiWorkspaceAdapter:
    """Thread-safe `WorkspaceAdapter` operating directly on a live Crystra `MainWindow`."""

    def __init__(self, main_window: Any) -> None:
        self._mw = main_window
        self._invoker = _MainThreadInvoker(main_window)
        self._undo_stack: list[str] = []
        self._last_error: str = ""
        self._fit_lock = threading.Lock()
        self._fit_done_event: threading.Event | None = None
        self._fit_result: RefinementResult | None = None
        self._fit_error: str = ""

    def record_error(self, message: str) -> None:
        self._last_error = str(message or "").strip()
        with self._fit_lock:
            if self._fit_done_event is not None and not self._fit_done_event.is_set():
                self._fit_error = self._last_error
                self._fit_done_event.set()

    def clear_error(self) -> None:
        self._last_error = ""

    def record_result(self, result: RefinementResult) -> None:
        self._last_error = ""
        with self._fit_lock:
            if self._fit_done_event is not None and not self._fit_done_event.is_set():
                self._fit_result = result
                self._fit_error = ""
                self._fit_done_event.set()

    def get_inp_path(self) -> Path | None:
        return self._invoker.call(lambda: self._mw.state.current_inp_path)

    def get_inp_text(self) -> str:
        return self._invoker.call(lambda: self._mw.inp_editor.toPlainText())

    def get_doc(self) -> InpDocument | None:
        return self._invoker.call(lambda: self._mw.state.doc)

    def get_last_result(self) -> RefinementResult | None:
        return self._invoker.call(lambda: self._mw.state.last_result)

    def get_last_error(self) -> str:
        return self._last_error

    def is_fitting(self) -> bool:
        return bool(self._invoker.call(lambda: self._mw.is_fitting))

    def set_inp_text(self, text: str) -> tuple[bool, str]:
        def _apply() -> tuple[bool, str]:
            prev = self._mw.inp_editor.toPlainText()
            if prev != text:
                self._undo_stack.append(prev)
            ok = bool(self._mw.set_inp_text_and_sync(text))
            if ok:
                self._last_error = ""
                return True, "Applied validated .inp edit to INP Editor and synced workspace."
            return False, self._last_error or "Editor sync reported an error."

        return self._invoker.call(_apply)

    def undo_inp_edit(self) -> tuple[bool, str]:
        if not self._undo_stack:
            return False, "No previous AI edit available to undo."
        prev = self._undo_stack.pop()

        def _restore() -> tuple[bool, str]:
            ok = bool(self._mw.set_inp_text_and_sync(prev))
            return ok, "Reverted INP Editor to previous version." if ok else "Reverted text, but sync reported a warning."

        return self._invoker.call(_restore)

    def has_undo(self) -> bool:
        return bool(self._undo_stack)

    def load_example_file(self, path: Path) -> tuple[bool, str]:
        def _load() -> tuple[bool, str]:
            ok = bool(self._mw.load_inp(path))
            if ok:
                self._last_error = ""
                return True, f"Loaded example {path.name} into Crystra workbench."
            return False, self._last_error or f"Failed to load {path}"

        return self._invoker.call(_load)

    def run_refinement(self, iters: int | None = None) -> tuple[bool, str, RefinementResult | None]:
        # If called directly on the GUI thread (e.g. unit test), run headless cleanly without deadlock;
        # when called from AIAgentWorker (background thread), drive the live MainWindow Send & Run!
        if QThread.currentThread() is self._invoker.thread():
            from crystra.ai.tools import HeadlessWorkspaceAdapter

            h = HeadlessWorkspaceAdapter(inp_path=self.get_inp_path(), inp_text=self.get_inp_text())
            ok, msg, res = h.run_refinement(iters=iters)
            if ok and res is not None:
                self._mw.state.last_result = res
                self.record_result(res)
            elif not ok:
                self.record_error(msg)
            return ok, msg, res

        # If caller explicitly requested a temporary iteration override, run headless against a temp file
        # so we don't mutate the user's .inp `iters` directive, then push result into GUI views.
        if iters is not None:
            from crystra.ai.tools import HeadlessWorkspaceAdapter

            inp_path = self.get_inp_path()
            inp_text = self.get_inp_text()
            h = HeadlessWorkspaceAdapter(inp_path=inp_path, inp_text=inp_text)
            ok, msg, res = h.run_refinement(iters=iters)
            if ok and res is not None:
                def _push_res() -> None:
                    self._mw.state.last_result = res
                    self._mw.scan_plot.update_from_result(res)
                    self._mw._notify_sync_callbacks()
                    for cb in list(self._mw._result_callbacks):
                        try:
                            cb(res)
                        except Exception:
                            pass

                self._invoker.call(_push_res)
                return True, msg, res
            return False, msg, None

        done_ev = threading.Event()
        with self._fit_lock:
            self._fit_done_event = done_ev
            self._fit_result = None
            self._fit_error = ""

        def _kickoff() -> tuple[bool, str]:
            if self._mw.is_fitting:
                return False, "A refinement is already running."
            started = bool(self._mw.send_and_run())
            if not started:
                return False, self._last_error or "Failed to start refinement (check INP syntax and scan file)."
            return True, "Started refinement."

        started, start_msg = self._invoker.call(_kickoff)
        if not started:
            with self._fit_lock:
                self._fit_done_event = None
            return False, start_msg, None

        # Wait for worker finished_ok or failed (up to 180 s)
        t_start = time.monotonic()
        while not done_ev.wait(timeout=0.25):
            if time.monotonic() - t_start > 180.0:
                self._invoker.call(lambda: self._mw.stop_fit())
                with self._fit_lock:
                    self._fit_done_event = None
                return False, "Refinement timed out after 180 s and was stopped.", None
            still_running = bool(self._invoker.call(lambda: self._mw.is_fitting))
            if not still_running and not done_ev.is_set():
                # Worker exited cleanly or was stopped manually
                res_now = self.get_last_result()
                err_now = self._last_error
                with self._fit_lock:
                    self._fit_done_event = None
                if err_now:
                    return False, err_now, None
                if res_now is not None:
                    return (
                        True,
                        f"Refinement finished (Rwp={res_now.r_wp:.4f}%, GoF={res_now.gof:.4f}, iters={res_now.iters_run}).",
                        res_now,
                    )
                return False, "Refinement stopped before producing a result.", None

        with self._fit_lock:
            res = self._fit_result
            err = self._fit_error
            self._fit_done_event = None

        if err:
            return False, err, None
        if res is None:
            res = self.get_last_result()
        if res is None:
            return False, "Refinement finished without a result.", None
        return (
            True,
            f"Refinement converged/completed (Rwp={res.r_wp:.4f}%, GoF={res.gof:.4f}, iters={res.iters_run}).",
            res,
        )

    def step_refinement(self) -> tuple[bool, str]:
        def _step() -> tuple[bool, str]:
            self._mw.step_fit()
            return True, "Stepped 1 refinement iteration."

        return self._invoker.call(_step)

    def stop_refinement(self) -> tuple[bool, str]:
        def _stop() -> tuple[bool, str]:
            self._mw.stop_fit()
            return True, "Requested stop of active refinement."

        return self._invoker.call(_stop)

    def open_view(self, view_name: str) -> tuple[bool, str]:
        key = (view_name or "").strip().lower()

        def _open() -> tuple[bool, str]:
            mapping: dict[str, Callable[[], None]] = {
                "scan_window": self._mw._on_view_scan_window,
                "scan": self._mw._on_view_scan_window,
                "parameters": self._mw._on_view_parameters_window,
                "3d_structure": self._mw._on_view_3d_structure,
                "structure": self._mw._on_view_3d_structure,
                "corr_matrix": self._mw._on_view_corr_matrix,
                "correlation": self._mw._on_view_corr_matrix,
                "weight_pie": self._mw._on_view_weight_pie,
                "waterfall": self._mw._on_view_2d_offset,
                "fit_window": self._mw._on_fit_window,
            }
            fn = mapping.get(key)
            if fn is None:
                return False, f"Unknown view '{view_name}'. Supported: {sorted(set(mapping.keys()))}"
            fn()
            return True, f"Opened view '{key}'."

        return self._invoker.call(_open)

    def export_output(self, fmt: str, out_path: Path) -> tuple[bool, str]:
        fmt_l = (fmt or "").strip().lower()

        def _exp() -> tuple[bool, str]:
            exporters = {
                "svg": self._mw.export_svg,
                "pdf": self._mw.export_pdf,
                "png": self._mw.export_png,
                "docx": self._mw.export_docx,
                "csv": self._mw.export_csv,
                "cif": self._mw.export_cif,
                "fcf": self._mw.export_fcf,
            }
            fn = exporters.get(fmt_l)
            if fn is None:
                return False, f"Unsupported export format '{fmt}'."
            ok = bool(fn(out_path))
            return (True, f"Exported {fmt_l.upper()} to {out_path}") if ok else (False, f"Export {fmt_l.upper()} failed.")

        return self._invoker.call(_exp)


class AIAgentWorker(QThread):
    """Background Qt worker executing one `CrystraAIAgent.send_message` turn."""

    tool_event = pyqtSignal(object)     # ToolTraceEntry
    turn_finished = pyqtSignal(object)  # AgentTurnResult
    turn_failed = pyqtSignal(str, str)  # (message, hint)

    def __init__(
        self,
        agent: CrystraAIAgent,
        user_text: str,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._agent = agent
        self._user_text = user_text
        self._cancelled = threading.Event()

    def request_cancel(self) -> None:
        self._cancelled.set()

    def run(self) -> None:
        try:
            res = self._agent.send_message(
                self._user_text,
                on_tool_event=lambda entry: self.tool_event.emit(entry),
                cancel_check=self._cancelled.is_set,
            )
            self.turn_finished.emit(res)
        except ProviderError as exc:
            self.turn_failed.emit(str(exc), exc.hint)
        except Exception as exc:
            self.turn_failed.emit(f"AI Agent error: {exc}", "")


class ConnectionTestWorker(QThread):
    """Async worker for testing an LLM provider endpoint from AI Settings."""

    finished_test = pyqtSignal(bool, str)

    def __init__(self, cfg: AIConfig, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._cfg = cfg

    def run(self) -> None:
        ok, msg, _ms = test_provider_connection(self._cfg)
        self.finished_test.emit(ok, msg)
