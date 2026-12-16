"""Fit Control Window (live Rwp, iteration controls, console log) and Weight% Pie widget."""

from __future__ import annotations

import math

import pyqtgraph as pg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QShowEvent
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from crystra.solver.runner import IterationEvent, RefinementResult


class FitControlPanel(QWidget):
    """Dockable Fit Control panel with Run/Step/Pause/Stop/Break/Fit Zoomed, live Rwp & log."""

    run_requested = pyqtSignal()
    step_requested = pyqtSignal()
    pause_requested = pyqtSignal()
    stop_requested = pyqtSignal()
    break_cycle_requested = pyqtSignal()
    fit_zoomed_requested = pyqtSignal()
    animate_changed = pyqtSignal(bool)
    verbose_changed = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("fit_window")
        self.setWindowTitle("Fit Window")

        self._iters: list[int] = []
        self._rwps: list[float] = []
        self._total_plot_steps: int = 0
        self._best_rwp: float = math.inf
        self._symbols_enabled: bool = True
        self._init_ui()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # Control buttons
        btn_row1 = QHBoxLayout()
        btn_row1.setSpacing(4)
        self.btn_run = QPushButton("Run", self)
        self.btn_run.setObjectName("btn_run_fit")
        self.btn_run.setToolTip("Run refinement (F6)")

        self.btn_step = QPushButton("Step", self)
        self.btn_step.setObjectName("btn_step_fit")
        self.btn_step.setToolTip("Step 1 iteration (F7)")

        self.btn_pause = QPushButton("Pause", self)
        self.btn_pause.setObjectName("btn_pause_fit")

        self.btn_stop = QPushButton("Stop", self)
        self.btn_stop.setObjectName("btn_stop_fit")
        self.btn_stop.setToolTip("Stop refinement (F8)")

        self.btn_break = QPushButton("Break Cycle", self)
        self.btn_break.setObjectName("btn_break_cycle")

        self.btn_fit_zoomed = QPushButton("Fit Zoomed", self)
        self.btn_fit_zoomed.setObjectName("btn_fit_zoomed")

        self.btn_run.clicked.connect(self.run_requested)
        self.btn_step.clicked.connect(self.step_requested)
        self.btn_pause.clicked.connect(self.pause_requested)
        self.btn_stop.clicked.connect(self.stop_requested)
        self.btn_break.clicked.connect(self.break_cycle_requested)
        self.btn_fit_zoomed.clicked.connect(self.fit_zoomed_requested)

        for btn in (
            self.btn_run,
            self.btn_step,
            self.btn_pause,
            self.btn_stop,
            self.btn_break,
            self.btn_fit_zoomed,
        ):
            btn_row1.addWidget(btn)
        root.addLayout(btn_row1)

        # Animate & Verbose options
        opt_row = QHBoxLayout()
        opt_row.setSpacing(8)
        self.chk_animate = QCheckBox("Animate", self)
        self.chk_animate.setObjectName("chk_animate")
        self.chk_animate.setChecked(True)
        self.chk_animate.toggled.connect(self.animate_changed)
        opt_row.addWidget(self.chk_animate)

        opt_row.addWidget(QLabel("Verbose:", self))
        self.verbose_combo = QComboBox(self)
        self.verbose_combo.setObjectName("verbose_combo")
        self.verbose_combo.addItems(["-1", "0", "1"])
        self.verbose_combo.setCurrentText("0")
        self.verbose_combo.currentTextChanged.connect(
            lambda txt: self.verbose_changed.emit(int(txt))
        )
        opt_row.addWidget(self.verbose_combo)
        opt_row.addStretch(1)
        root.addLayout(opt_row)

        # Fit Metrics readout
        metrics_box = QGroupBox("Fit Metrics", self)
        metrics_layout = QVBoxLayout(metrics_box)
        metrics_layout.setContentsMargins(6, 4, 6, 4)
        metrics_layout.setSpacing(2)

        row_m1 = QHBoxLayout()
        self.rwp_label = QLabel("Rwp: --", metrics_box)
        self.rwp_label.setObjectName("rwp_label")
        self.rp_label = QLabel("Rp: --", metrics_box)
        self.rp_label.setObjectName("rp_label")
        self.rexp_label = QLabel("Rexp: --", metrics_box)
        self.rexp_label.setObjectName("rexp_label")
        row_m1.addWidget(self.rwp_label)
        row_m1.addWidget(self.rp_label)
        row_m1.addWidget(self.rexp_label)
        metrics_layout.addLayout(row_m1)

        row_m2 = QHBoxLayout()
        self.gof_label = QLabel("GoF: --", metrics_box)
        self.gof_label.setObjectName("gof_label")
        self.iter_label = QLabel("Iter: 0", metrics_box)
        self.iter_label.setObjectName("iter_label")
        row_m2.addWidget(self.gof_label)
        row_m2.addWidget(self.iter_label)
        row_m2.addStretch(1)
        metrics_layout.addLayout(row_m2)
        root.addWidget(metrics_box)

        # Splitter between live Rwp plot and read-only console log
        splitter = QSplitter(Qt.Orientation.Vertical, self)

        self.rwp_plot = pg.PlotWidget(splitter)
        self.rwp_plot.setObjectName("rwp_plot")
        self.rwp_plot.setWindowTitle("Live Rwp")
        self.rwp_plot.setBackground("w")
        self.rwp_plot.showGrid(x=True, y=True, alpha=0.25)
        self.rwp_plot.setLabel("bottom", "Iteration")
        self.rwp_plot.setLabel("left", "Rwp (%)")
        self.rwp_plot.setMinimumHeight(120)
        self.rwp_curve = pg.PlotDataItem(
            name="Rwp",
            pen=pg.mkPen("#d62728", width=1.8),
            symbol="o",
            symbolSize=5,
            symbolBrush="#d62728",
        )
        self.rwp_plot.addItem(self.rwp_curve)

        self.console_log = QPlainTextEdit(splitter)
        self.console_log.setObjectName("console_log")
        self.console_log.setReadOnly(True)
        self.console_log.setMaximumBlockCount(1000)

        splitter.addWidget(self.rwp_plot)
        splitter.addWidget(self.console_log)
        splitter.setSizes([180, 180])
        root.addWidget(splitter, 1)

    def reset(self) -> None:
        self._iters.clear()
        self._rwps.clear()
        self._total_plot_steps = 0
        self._best_rwp = math.inf
        if not self._symbols_enabled:
            self.rwp_curve.setSymbol("o")
            self.rwp_curve.setSymbolSize(5)
            self._symbols_enabled = True
        self.rwp_curve.setData([], [])
        self.rwp_label.setText("Rwp: --")
        self.rp_label.setText("Rp: --")
        self.rexp_label.setText("Rexp: --")
        self.gof_label.setText("GoF: --")
        self.iter_label.setText("Iter: 0")

    def on_iteration(self, event: IterationEvent) -> None:
        rwp_val = float(event.r_wp)
        pts = [(int(event.iteration), rwp_val)] if math.isfinite(rwp_val) else []
        if math.isfinite(rwp_val) and rwp_val < self._best_rwp:
            self._best_rwp = rwp_val
        self.on_telemetry_batch(event, pts, self._best_rwp)

    def on_telemetry_batch(
        self,
        event: IterationEvent | None,
        rwp_points: list[tuple[int, float]],
        best_rwp: float = math.inf,
    ) -> None:
        """Update metrics and rolling live Rwp plot in O(1) bounded memory/time."""
        if math.isfinite(best_rwp) and best_rwp < self._best_rwp:
            self._best_rwp = best_rwp

        if event is not None:
            rwp_txt = f"Rwp: {event.r_wp:.3f}%"
            if math.isfinite(self._best_rwp) and self._total_plot_steps > 5:
                rwp_txt += f" (Best: {self._best_rwp:.3f}%)"
            self.rwp_label.setText(rwp_txt)
            self.rp_label.setText(f"Rp: {event.r_p:.3f}%")
            self.rexp_label.setText(f"Rexp: {event.r_exp:.3f}%")
            self.gof_label.setText(f"GoF: {event.gof:.3f}")
            cyc = int(getattr(event, "cycle", 0) or 0)
            if cyc > 0:
                self.iter_label.setText(f"Cyc {cyc} · Iter {event.iteration}")
            else:
                self.iter_label.setText(f"Iter: {event.iteration}")

        if rwp_points:
            for _, rv in rwp_points:
                if math.isfinite(rv):
                    self._total_plot_steps += 1
                    self._iters.append(self._total_plot_steps)
                    self._rwps.append(rv)
            # Keep a bounded 2,000-point rolling window so continuous SA runs forever in O(1) RAM
            max_pts = 2000
            if len(self._iters) > max_pts:
                self._iters = self._iters[-max_pts:]
                self._rwps = self._rwps[-max_pts:]
            # Drop per-point scatter markers once > 120 points to avoid O(N^2) Qt paint stalls
            if self._symbols_enabled and len(self._iters) > 120:
                self.rwp_curve.setSymbol(None)
                self._symbols_enabled = False
            self.rwp_curve.setData(self._iters, self._rwps)

    def on_finished(self, result: RefinementResult) -> None:
        self.rwp_label.setText(f"Rwp: {result.r_wp:.3f}%")
        self.rp_label.setText(f"Rp: {result.r_p:.3f}%")
        self.rexp_label.setText(f"Rexp: {result.r_exp:.3f}%")
        self.gof_label.setText(f"GoF: {result.gof:.3f}")
        self.iter_label.setText(f"Iter: {result.iters_run}")

        if not self._rwps and result.rwp_history:
            hist = result.rwp_history[-2000:]
            xs = list(range(1, len(hist) + 1))
            ys = [float(v) for v in hist]
            self._iters = xs
            self._rwps = ys
            if self._symbols_enabled and len(self._iters) > 120:
                self.rwp_curve.setSymbol(None)
                self._symbols_enabled = False
            self.rwp_curve.setData(self._iters, self._rwps)
        elif not self._rwps and math.isfinite(float(result.r_wp)):
            self._iters = [max(1, int(result.iters_run))]
            self._rwps = [float(result.r_wp)]
            self.rwp_curve.setData(self._iters, self._rwps)

    def append_log(self, msg: str) -> None:
        self.console_log.appendPlainText(msg)

    def append_logs(self, msgs: list[str]) -> None:
        if msgs:
            self.console_log.appendPlainText("\n".join(msgs))

    def set_button_states(
        self,
        *,
        can_start_or_resume: bool,
        running: bool,
        paused: bool,
    ) -> None:
        self.btn_run.setEnabled(can_start_or_resume)
        self.btn_step.setEnabled(can_start_or_resume)
        self.btn_fit_zoomed.setEnabled(can_start_or_resume and not running)
        self.btn_pause.setEnabled(running and not paused)
        self.btn_stop.setEnabled(running)
        self.btn_break.setEnabled(running)


class WeightPieWidget(QWidget):
    """Quantitative phase weight-percent pie chart and summary table."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("weight_pie_widget")
        self.setWindowTitle("Weight% Pie Chart")
        self._closed: bool = False
        self._needs_redraw: bool = False
        self._init_ui()
        self.update_from_result(None)

    def cleanup(self) -> None:
        self._closed = True
        self._needs_redraw = False
        canvas = getattr(self, "canvas", None)
        if canvas is not None:
            canvas._draw_pending = False
            canvas._is_drawing = True

    def closeEvent(self, event: QCloseEvent) -> None:
        canvas = getattr(self, "canvas", None)
        if canvas is not None:
            canvas._draw_pending = False
        if not self._closed:
            self._needs_redraw = True
        super().closeEvent(event)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if self._closed:
            return
        canvas = getattr(self, "canvas", None)
        if canvas is not None:
            canvas._is_drawing = False
            if self._needs_redraw:
                self._needs_redraw = False
                canvas.draw_idle()

    def _schedule_canvas_draw(self) -> None:
        if self._closed:
            return
        if self.isVisible():
            self._needs_redraw = False
            self.canvas.draw_idle()
        else:
            self._needs_redraw = True
            self.canvas._draw_pending = False

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        self.status_label = QLabel("No quantitative phase weights", self)
        self.status_label.setObjectName("weight_pie_label")
        root.addWidget(self.status_label)

        self.figure = Figure(figsize=(4.5, 3.6), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setObjectName("weight_pie_canvas")
        root.addWidget(self.canvas, 1)

        self.table = QTableWidget(0, 3, self)
        self.table.setObjectName("weight_pie_table")
        self.table.setHorizontalHeaderLabels(["Phase", "Weight %", "ESD"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMaximumHeight(160)
        root.addWidget(self.table)

    def update_from_result(self, result: RefinementResult | None) -> None:
        if self._closed:
            return
        entries: list[tuple[str, float, float | None]] = []

        if result is not None:
            qsum = result.quant_summary
            if qsum is not None:
                phases = getattr(qsum, "phases", None)
                if phases is None and isinstance(qsum, dict):
                    phases = qsum.get("phases")
                if phases:
                    for pqr in phases:
                        if getattr(pqr, "removed", False):
                            continue
                        wt = getattr(pqr, "weight_percent", None)
                        if wt is not None and math.isfinite(float(wt)) and float(wt) > 0.0:
                            pname = getattr(pqr, "phase_name", "") or f"Phase {getattr(pqr, 'phase_idx', 0)}"
                            esd = getattr(pqr, "weight_percent_esd", None)
                            entries.append((str(pname), float(wt), float(esd) if esd is not None else None))

                amorph = getattr(qsum, "weight_percent_amorphous", None)
                if amorph is None and isinstance(qsum, dict):
                    amorph = qsum.get("weight_percent_amorphous")
                if amorph is not None and math.isfinite(float(amorph)) and float(amorph) > 0.0:
                    amorph_esd = getattr(qsum, "weight_percent_amorphous_esd", None)
                    entries.append(
                        (
                            "Amorphous",
                            float(amorph),
                            float(amorph_esd) if amorph_esd is not None else None,
                        )
                    )

            if not entries and result.structures:
                for st in result.structures:
                    if st.is_dummy:
                        continue
                    wt = st.weight_percent
                    if wt is not None and math.isfinite(float(wt)) and float(wt) > 0.0:
                        pname = st.phase_name or f"Phase {st.phase_idx}"
                        entries.append(
                            (
                                pname,
                                float(wt),
                                float(st.weight_percent_esd) if st.weight_percent_esd is not None else None,
                            )
                        )

        self.figure.clear()
        ax = self.figure.add_subplot(111)

        total_wt = sum(w for _, w, _ in entries)
        if not entries or not math.isfinite(total_wt) or total_wt <= 0.0:
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                "No quantitative phase weights",
                ha="center",
                va="center",
                fontsize=11,
                color="#555555",
            )
            self._schedule_canvas_draw()
            self.table.setRowCount(0)
            self.status_label.setText("No quantitative phase weights")
            return

        labels = [name for name, _, _ in entries]
        weights = [wt for _, wt, _ in entries]
        ax.pie(
            weights,
            labels=labels,
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 1.0},
        )
        ax.set_title("Quantitative Phase Weight %")
        ax.axis("equal")
        self.figure.subplots_adjust(left=0.06, right=0.94, top=0.88, bottom=0.06)
        self._schedule_canvas_draw()

        self.table.setRowCount(len(entries))
        for r, (name, wt, esd) in enumerate(entries):
            self.table.setItem(r, 0, QTableWidgetItem(name))
            self.table.setItem(r, 1, QTableWidgetItem(f"{wt:.3f}"))
            self.table.setItem(r, 2, QTableWidgetItem(f"{esd:.4f}" if esd is not None else "--"))
        self.status_label.setText(f"{len(entries)} phase(s) — total {total_wt:.2f}%")


__all__ = ["FitControlPanel", "WeightPieWidget"]
