"""2D-Offset (Waterfall) and PlanView diffraction multi-scan visualizer."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from crystra.gui.models import LoadedScan
from crystra.solver.runner import RefinementResult

_WATERFALL_COLORS: tuple[str, ...] = (
    "#1F77B4",
    "#D62728",
    "#2CA02C",
    "#FF7F0E",
    "#9467BD",
    "#17BECF",
    "#8C564B",
    "#E377C2",
)


class WaterfallPlotWidget(QWidget):
    """Multi-pattern 2D-Offset waterfall & PlanView 2D ImageView visualizer."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("waterfall_plot_widget")
        self.setWindowTitle("2D-Offset / PlanView")

        self._last_scans: list[LoadedScan] = []
        self._last_result: RefinementResult | None = None
        self._init_ui()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)

        self.chk_auto_offset = QCheckBox("Auto Offset", self)
        self.chk_auto_offset.setObjectName("chk_auto_offset")
        self.chk_auto_offset.setChecked(True)
        self.chk_auto_offset.toggled.connect(self._replot_from_cache)
        ctrl.addWidget(self.chk_auto_offset)

        ctrl.addWidget(QLabel("Offset Step:", self))
        self.offset_spin = QDoubleSpinBox(self)
        self.offset_spin.setObjectName("offset_step_spin")
        self.offset_spin.setRange(0.0, 1e8)
        self.offset_spin.setDecimals(1)
        self.offset_spin.setSingleStep(50.0)
        self.offset_spin.setValue(250.0)
        self.offset_spin.valueChanged.connect(self._on_manual_offset_changed)
        ctrl.addWidget(self.offset_spin)

        self.chk_weighted_diff = QCheckBox("Weighted Diff |Yobs - Ycalc|/sigma", self)
        self.chk_weighted_diff.setObjectName("chk_weighted_diff")
        self.chk_weighted_diff.setChecked(False)
        self.chk_weighted_diff.toggled.connect(self._replot_from_cache)
        ctrl.addWidget(self.chk_weighted_diff)

        self.info_label = QLabel("0 scans", self)
        self.info_label.setObjectName("waterfall_info_label")
        ctrl.addWidget(self.info_label, 1)
        root.addLayout(ctrl)

        self.tabs = QTabWidget(self)
        self.tabs.setObjectName("waterfall_tabs")

        self.waterfall_plot = pg.PlotWidget(self.tabs)
        self.waterfall_plot.setObjectName("waterfall_plot")
        self.waterfall_plot.setBackground("w")
        self.waterfall_plot.showGrid(x=True, y=True, alpha=0.25)
        self.waterfall_plot.setLabel("bottom", "2theta (deg)")
        self.waterfall_plot.setLabel("left", "Intensity + Offset")
        legend = self.waterfall_plot.addLegend(
            offset=(-14, 12),
            brush=pg.mkBrush(255, 255, 255, 225),
            pen=pg.mkPen("#cbd5e1", width=1.0),
        )
        if legend is not None:
            legend.anchor(itemPos=(1.0, 0.0), parentPos=(1.0, 0.0), offset=(-14, 12))
        self.tabs.addTab(self.waterfall_plot, "2D-Offset")

        self.planview_image = pg.ImageView(self.tabs)
        self.planview_image.setObjectName("planview_image")
        hist_vb = getattr(getattr(self.planview_image.ui, "histogram", None), "vb", None)
        for vb in (self.planview_image.view, self.planview_image.ui.roiPlot.getViewBox(), hist_vb):
            if vb is not None:
                try:
                    vb.destroyed.disconnect()
                except Exception:
                    pass
                try:
                    vb.unregister()
                except Exception:
                    pass
        self.tabs.addTab(self.planview_image, "PlanView")

        root.addWidget(self.tabs, 1)

    def _on_manual_offset_changed(self, _val: float) -> None:
        if self.chk_auto_offset.isChecked():
            self.chk_auto_offset.blockSignals(True)
            self.chk_auto_offset.setChecked(False)
            self.chk_auto_offset.blockSignals(False)
        self._replot_from_cache()

    def _replot_from_cache(self) -> None:
        self.update_from_state(self._last_scans, self._last_result)

    def update_from_state(
        self,
        scans: Sequence[LoadedScan],
        result: RefinementResult | None = None,
    ) -> None:
        """Render all patterns (post-fit) or all pre-fit scans in 2D-Offset and PlanView."""
        self._last_scans = list(scans)
        self._last_result = result

        self.waterfall_plot.clear()

        series: list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]] = []
        if result is not None and result.patterns:
            for idx, pat in enumerate(result.patterns):
                if pat.x.size == 0 or pat.y_obs.size != pat.x.size:
                    continue
                lbl = pat.filename or f"Pattern {idx + 1}"
                yc = pat.y_calc if pat.y_calc.size == pat.x.size else None
                sig = pat.sigma if pat.sigma.size == pat.x.size else None
                series.append((lbl, pat.x, pat.y_obs, yc, sig))
        else:
            for idx, sc in enumerate(scans):
                if sc.pattern is None or sc.x.size == 0:
                    continue
                yc = None
                sig = sc.sigma if (sc.sigma is not None and sc.sigma.size == sc.x.size) else None
                series.append((sc.label or f"Scan {idx + 1}", sc.x, sc.y, yc, sig))

        if not series:
            self.info_label.setText("0 scans")
            self.planview_image.clear()
            return

        use_wdiff = self.chk_weighted_diff.isChecked()
        curves_for_planview: list[tuple[np.ndarray, np.ndarray]] = []
        max_ptp = 1.0
        for _lbl, x, y_obs, y_calc, sigma in series:
            if use_wdiff and y_calc is not None:
                sig_safe = np.where((sigma is not None) & np.isfinite(sigma) & (sigma > 0.0), sigma, 1.0) if sigma is not None else np.ones_like(y_obs)
                y_val = np.abs(y_obs - y_calc) / sig_safe
            else:
                y_val = y_obs
            if y_val.size > 0:
                ptp = float(np.ptp(y_val))
                if math.isfinite(ptp):
                    max_ptp = max(max_ptp, ptp)
            curves_for_planview.append((x, y_val))

        if self.chk_auto_offset.isChecked():
            step = max(max_ptp * 0.6, 1.0)
            self.offset_spin.blockSignals(True)
            self.offset_spin.setValue(round(step, 1))
            self.offset_spin.blockSignals(False)
        else:
            step = float(self.offset_spin.value())

        many_series = len(series) > 24
        downsample_x = len(series) > 32
        vb = self.waterfall_plot.getViewBox()
        prev_auto = tuple(vb.autoRangeEnabled()) if vb is not None else (True, True)
        if vb is not None:
            vb.disableAutoRange()

        try:
            for idx, (lbl, x, y_obs, y_calc, sigma) in enumerate(series):
                color = _WATERFALL_COLORS[idx % len(_WATERFALL_COLORS)]
                offset = idx * step
                if downsample_x and x.size > 2048:
                    stride = max(1, x.size // 2048)
                    x_plot = x[::stride]
                    y_obs_plot = y_obs[::stride]
                    y_calc_plot = y_calc[::stride] if y_calc is not None else None
                    sig_plot = sigma[::stride] if sigma is not None else None
                else:
                    x_plot = x
                    y_obs_plot = y_obs
                    y_calc_plot = y_calc
                    sig_plot = sigma

                if use_wdiff and y_calc_plot is not None:
                    sig_safe = (
                        np.where((sig_plot is not None) & np.isfinite(sig_plot) & (sig_plot > 0.0), sig_plot, 1.0)
                        if sig_plot is not None
                        else np.ones_like(y_obs_plot)
                    )
                    wdiff = np.abs(y_obs_plot - y_calc_plot) / sig_safe
                    item = pg.PlotDataItem(
                        x_plot,
                        wdiff + offset,
                        name=None if many_series else f"{lbl} |ΔY|/σ",
                        pen=pg.mkPen(color, width=1.4),
                    )
                    self.waterfall_plot.addItem(item)
                else:
                    obs_item = pg.PlotDataItem(
                        x_plot,
                        y_obs_plot + offset,
                        name=None if many_series else f"{lbl}",
                        pen=pg.mkPen(color, width=1.2),
                    )
                    self.waterfall_plot.addItem(obs_item)
                    if y_calc_plot is not None:
                        calc_item = pg.PlotDataItem(
                            x_plot,
                            y_calc_plot + offset,
                            name=None if many_series else f"{lbl} Ycalc",
                            pen=pg.mkPen("#d62728", width=1.0),
                        )
                        self.waterfall_plot.addItem(calc_item)
        finally:
            if vb is not None and any(prev_auto):
                vb.enableAutoRange(x=bool(prev_auto[0]), y=bool(prev_auto[1]))

        self._update_planview(curves_for_planview)
        self.info_label.setText(f"{len(series)} scan(s)")

    def _update_planview(self, curves: list[tuple[np.ndarray, np.ndarray]]) -> None:
        x_mins = [float(np.min(x)) for x, _ in curves if x.size > 0]
        x_maxs = [float(np.max(x)) for x, _ in curves if x.size > 0]
        if not x_mins or not x_maxs:
            self.planview_image.clear()
            return
        x_lo = min(x_mins)
        x_hi = max(x_maxs)
        n_pts = min(max([len(x) for x, _ in curves] + [2]), 1024)
        x_common = np.linspace(x_lo, x_hi if x_hi > x_lo else x_lo + 1.0, n_pts)

        grid = np.zeros((n_pts, len(curves)), dtype=np.float64)
        for col_i, (x, y) in enumerate(curves):
            if x.size == 1:
                grid[:, col_i] = float(y[0])
            else:
                order = np.argsort(x)
                grid[:, col_i] = np.interp(x_common, x[order], y[order])

        grid = np.where(np.isfinite(grid), grid, 0.0)
        vmin = float(np.min(grid))
        vmax = float(np.max(grid))
        levels = (vmin, vmax) if vmax > vmin else (vmin, vmin + 1.0)
        self.planview_image.setImage(
            grid,
            autoRange=True,
            autoLevels=False,
            levels=levels,
        )


__all__ = ["WaterfallPlotWidget"]
