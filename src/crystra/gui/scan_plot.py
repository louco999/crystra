"""Interactive pyqtgraph Scan Window with QuickZoom, hkl ticks, Cumulative Chi2, and axis scales."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from crystra.gui.models import LoadedScan
from crystra.solver.runner import PatternResult, RefinementResult

_PHASE_COLORS: tuple[str, ...] = (
    "#1F77B4",
    "#D62728",
    "#2CA02C",
    "#FF7F0E",
    "#9467BD",
    "#17BECF",
    "#8C564B",
    "#E377C2",
)

_X_SCALE_ALIASES: dict[str, str] = {
    "2theta": "2theta",
    "linear 2theta": "2theta",
    "linear 2θ": "2theta",
    "2θ": "2theta",
    "d": "d-spacing",
    "d-spacing": "d-spacing",
    "d-spacing (å)": "d-spacing",
    "q": "Q",
    "q (å⁻¹)": "Q",
    "2pi/d": "Q",
    "2π/d": "Q",
}

_Y_SCALE_ALIASES: dict[str, str] = {
    "linear": "Linear",
    "log": "Logarithmic",
    "logarithmic": "Logarithmic",
    "sqrt": "Square Root",
    "square root": "Square Root",
}


class ScanPlotWidget(QWidget):
    """Interactive diffraction scan viewer with QuickZoom, phase curves, hkl ticks & Cum Chi2."""

    hkl_clicked = pyqtSignal(int, str)
    zoom_range_changed = pyqtSignal(object)
    cum_chi2_toggled = pyqtSignal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("scan_plot_widget")
        self.setWindowTitle("Scan Window")

        self._wavelength: float = 1.540596
        self._x_scale: str = "2theta"
        self._y_scale: str = "Linear"
        self._fix_y1: str = "Unfix"
        self._fix_y2: str = "Unfix"
        self._show_cum_chi2: bool = False

        self._syncing_zoom: bool = False
        self._updating_data: bool = False
        self._live_anim_active: bool = False
        self._region_modified: bool = False
        self._data_x_bounds: tuple[float, float] | None = None
        self._highlighted_phase: int | None = None
        self._visibility_map: dict[str, bool] = {}

        # Raw pattern cache in native X (2theta) coordinates
        self._x_raw: np.ndarray = np.zeros(0, dtype=np.float64)
        self._y_obs_raw: np.ndarray = np.zeros(0, dtype=np.float64)
        self._y_calc_raw: np.ndarray = np.zeros(0, dtype=np.float64)
        self._y_diff_raw: np.ndarray = np.zeros(0, dtype=np.float64)
        self._bkg_raw: np.ndarray = np.zeros(0, dtype=np.float64)
        self._cum_chi2_raw: np.ndarray = np.zeros(0, dtype=np.float64)
        self._phase_curves_raw: dict[int, tuple[str, np.ndarray]] = {}
        self._hkl_ticks_raw: dict[int, list[dict[str, Any]]] = {}

        self._phase_items: dict[int, pg.PlotDataItem] = {}
        self._hkl_items: list[pg.ScatterPlotItem] = []

        # Cached X-transform & Yobs bounds for fast live animation frames
        self._cached_x_sorted: np.ndarray = np.zeros(0, dtype=np.float64)
        self._cached_x_mask: np.ndarray = np.zeros(0, dtype=bool)
        self._cached_x_order: np.ndarray = np.zeros(0, dtype=np.intp)
        self._cached_x_identity: bool = False
        self._cached_x_raw_len: int = 0
        self._cached_x_scale: str = self._x_scale
        self._cached_wl: float = self._wavelength
        self._cached_yobs_t_min: float = 0.0
        self._cached_yobs_t_max: float = 0.0
        self._live_x_cache: tuple[
            tuple[int, float, float, str, float],
            tuple[np.ndarray, np.ndarray, np.ndarray, bool, float, float],
        ] | None = None

        self._init_ui()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        # Controls toolbar row 1: scales & Y-axis fixing
        ctrl_row1 = QHBoxLayout()
        ctrl_row1.setSpacing(6)

        ctrl_row1.addWidget(QLabel("X:", self))
        self.x_scale_combo = QComboBox(self)
        self.x_scale_combo.setObjectName("x_scale_combo")
        self.x_scale_combo.addItems(["2theta", "d-spacing", "Q"])
        self.x_scale_combo.currentTextChanged.connect(self._on_x_scale_changed)
        ctrl_row1.addWidget(self.x_scale_combo)

        ctrl_row1.addWidget(QLabel("Y:", self))
        self.y_scale_combo = QComboBox(self)
        self.y_scale_combo.setObjectName("y_scale_combo")
        self.y_scale_combo.addItems(["Linear", "Logarithmic", "Square Root"])
        self.y_scale_combo.currentTextChanged.connect(self._on_y_scale_changed)
        ctrl_row1.addWidget(self.y_scale_combo)

        ctrl_row1.addWidget(QLabel("Y1:", self))
        self.fix_y1_combo = QComboBox(self)
        self.fix_y1_combo.setObjectName("fix_y1_combo")
        self.fix_y1_combo.addItems(["Unfix", "Zero", "Min Y"])
        self.fix_y1_combo.currentTextChanged.connect(self._on_fix_y_changed)
        ctrl_row1.addWidget(self.fix_y1_combo)

        ctrl_row1.addWidget(QLabel("Y2:", self))
        self.fix_y2_combo = QComboBox(self)
        self.fix_y2_combo.setObjectName("fix_y2_combo")
        self.fix_y2_combo.addItems(["Unfix", "Max Y"])
        self.fix_y2_combo.currentTextChanged.connect(self._on_fix_y_changed)
        ctrl_row1.addWidget(self.fix_y2_combo)

        self.btn_unzoom = QPushButton("Unzoom", self)
        self.btn_unzoom.setObjectName("btn_unzoom")
        self.btn_unzoom.clicked.connect(self.unzoom)
        ctrl_row1.addWidget(self.btn_unzoom)

        ctrl_row1.addStretch(1)
        root.addLayout(ctrl_row1)

        # Controls toolbar row 2: curve visibility checkboxes + reflection readout
        ctrl_row2 = QHBoxLayout()
        ctrl_row2.setSpacing(8)

        self.chk_yobs = QCheckBox("Yobs", self)
        self.chk_yobs.setObjectName("chk_yobs")
        self.chk_yobs.setChecked(True)
        self.chk_ycalc = QCheckBox("Ycalc", self)
        self.chk_ycalc.setObjectName("chk_ycalc")
        self.chk_ycalc.setChecked(True)
        self.chk_bkg = QCheckBox("Bkg", self)
        self.chk_bkg.setObjectName("chk_bkg")
        self.chk_bkg.setChecked(True)
        self.chk_ydiff = QCheckBox("Ydiff", self)
        self.chk_ydiff.setObjectName("chk_ydiff")
        self.chk_ydiff.setChecked(True)
        self.chk_cum_chi2 = QCheckBox("Cumulative Chi2", self)
        self.chk_cum_chi2.setObjectName("chk_cum_chi2")
        self.chk_cum_chi2.setChecked(False)
        self.chk_hkl_ticks = QCheckBox("hkl Ticks", self)
        self.chk_hkl_ticks.setObjectName("chk_hkl_ticks")
        self.chk_hkl_ticks.setChecked(True)

        for chk in (
            self.chk_yobs,
            self.chk_ycalc,
            self.chk_bkg,
            self.chk_ydiff,
            self.chk_hkl_ticks,
        ):
            chk.toggled.connect(self._on_visibility_checkbox_toggled)
            ctrl_row2.addWidget(chk)

        self.chk_cum_chi2.toggled.connect(self.set_show_cum_chi2)
        ctrl_row2.addWidget(self.chk_cum_chi2)

        self.hkl_info_label = QLabel("", self)
        self.hkl_info_label.setObjectName("hkl_info_label")
        ctrl_row2.addWidget(self.hkl_info_label, 1)
        root.addLayout(ctrl_row2)

        # QuickZoom overview strip
        self.quick_zoom_plot = pg.PlotWidget(self)
        self.quick_zoom_plot.setObjectName("quick_zoom_plot")
        self.quick_zoom_plot.setBackground("#f8f9fa")
        self.quick_zoom_plot.setFixedHeight(68)
        self.quick_zoom_plot.hideAxis("left")
        self.quick_zoom_plot.setMenuEnabled(False)
        self.quick_zoom_plot.setMouseEnabled(x=False, y=False)
        self.quick_zoom_curve = pg.PlotDataItem(
            name="QuickZoom Yobs",
            pen=pg.mkPen("#4a6fa5", width=1.0),
        )
        self.quick_zoom_plot.addItem(self.quick_zoom_curve)

        self.quick_zoom_region = pg.LinearRegionItem(values=[20.0, 80.0])
        self.quick_zoom_region.setObjectName("quick_zoom_region")
        self.quick_zoom_region.setZValue(10)
        self.quick_zoom_region.sigRegionChanged.connect(self._on_region_changed)
        self.quick_zoom_plot.addItem(self.quick_zoom_region)
        root.addWidget(self.quick_zoom_plot)

        # Main plot + toggleable Cumulative Chi2 sub-panel inside splitter
        self.plot_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.plot_splitter.setObjectName("scan_plot_splitter")

        self.scan_plot = pg.PlotWidget(self.plot_splitter)
        self.scan_plot.setObjectName("scan_plot")
        self.scan_plot.setWindowTitle("Scan Window")
        self.scan_plot.setBackground("w")
        self.scan_plot.showGrid(x=True, y=True, alpha=0.25)
        self.scan_plot.setLabel("bottom", "2theta (deg)")
        self.scan_plot.setLabel("left", "Intensity")
        legend = self.scan_plot.addLegend(
            offset=(-14, 12),
            brush=pg.mkBrush(255, 255, 255, 225),
            pen=pg.mkPen("#cbd5e1", width=1.0),
        )
        if legend is not None:
            legend.anchor(itemPos=(1.0, 0.0), parentPos=(1.0, 0.0), offset=(-14, 12))
        self.scan_plot.sigXRangeChanged.connect(self._on_main_x_range_changed)

        self.yobs_item = pg.PlotDataItem(
            name="Yobs",
            pen=pg.mkPen("#1f77b4", width=1.2),
        )
        self.ycalc_item = pg.PlotDataItem(
            name="Ycalc",
            pen=pg.mkPen("#d62728", width=1.5),
        )
        self.bkg_item = pg.PlotDataItem(
            name="Bkg",
            pen=pg.mkPen("#2ca02c", width=1.2, style=Qt.PenStyle.DashLine),
        )
        self.ydiff_item = pg.PlotDataItem(
            name="Ydiff",
            pen=pg.mkPen("#666666", width=1.1),
        )
        for it in (self.yobs_item, self.ycalc_item, self.bkg_item, self.ydiff_item):
            self.scan_plot.addItem(it)

        # Cumulative Chi2 sub-plot
        self.cum_chi2_plot = pg.PlotWidget(self.plot_splitter)
        self.cum_chi2_plot.setObjectName("cum_chi2_plot")
        self.cum_chi2_plot.setWindowTitle("Cumulative Chi2")
        self.cum_chi2_plot.setBackground("w")
        self.cum_chi2_plot.showGrid(x=True, y=True, alpha=0.25)
        self.cum_chi2_plot.setLabel("bottom", "2theta (deg)")
        self.cum_chi2_plot.setLabel("left", "Cumulative Chi2")
        self.cum_chi2_plot.setXLink(self.scan_plot)
        self.cum_chi2_item = pg.PlotDataItem(
            name="Cumulative Chi2",
            pen=pg.mkPen("#9467bd", width=1.5),
        )
        self.cum_chi2_plot.addItem(self.cum_chi2_item)
        self.cum_chi2_plot.setVisible(False)

        self.plot_splitter.addWidget(self.scan_plot)
        self.plot_splitter.addWidget(self.cum_chi2_plot)
        self.plot_splitter.setSizes([520, 180])
        root.addWidget(self.plot_splitter, 1)

    # ------------------------------------------------------------------
    # Public Controls & Queries
    # ------------------------------------------------------------------

    def is_cum_chi2_visible(self) -> bool:
        return self._show_cum_chi2

    def set_show_cum_chi2(self, visible: bool) -> None:
        vis = bool(visible)
        changed = vis != self._show_cum_chi2
        self._show_cum_chi2 = vis
        if self.chk_cum_chi2.isChecked() != vis:
            self.chk_cum_chi2.blockSignals(True)
            self.chk_cum_chi2.setChecked(vis)
            self.chk_cum_chi2.blockSignals(False)
        self.cum_chi2_plot.setVisible(vis)
        self._render_cum_chi2()
        if changed:
            self.cum_chi2_toggled.emit(vis)

    def set_x_scale(self, scale: str) -> None:
        norm = _X_SCALE_ALIASES.get(scale.strip().lower(), "2theta")
        if norm != self._x_scale:
            self._x_scale = norm
            self.x_scale_combo.blockSignals(True)
            self.x_scale_combo.setCurrentText(norm)
            self.x_scale_combo.blockSignals(False)
            self._replot_all(reset_zoom=True)

    def x_scale(self) -> str:
        return self._x_scale

    def set_y_scale(self, scale: str) -> None:
        norm = _Y_SCALE_ALIASES.get(scale.strip().lower(), "Linear")
        if norm != self._y_scale:
            self._y_scale = norm
            self.y_scale_combo.blockSignals(True)
            self.y_scale_combo.setCurrentText(norm)
            self.y_scale_combo.blockSignals(False)
            self._replot_all(reset_zoom=False)

    def y_scale(self) -> str:
        return self._y_scale

    def set_fix_y1(self, mode: str) -> None:
        if mode in ("Unfix", "Zero", "Min Y"):
            self._fix_y1 = mode
            self.fix_y1_combo.blockSignals(True)
            self.fix_y1_combo.setCurrentText(mode)
            self.fix_y1_combo.blockSignals(False)
            self._apply_y_range()

    def set_fix_y2(self, mode: str) -> None:
        if mode in ("Unfix", "Max Y"):
            self._fix_y2 = mode
            self.fix_y2_combo.blockSignals(True)
            self.fix_y2_combo.setCurrentText(mode)
            self.fix_y2_combo.blockSignals(False)
            self._apply_y_range()

    def unzoom(self) -> None:
        self._region_modified = False
        if self._data_x_bounds is not None:
            lo, hi = self._data_x_bounds
            self._set_x_bounds_both(lo, hi)
        else:
            self.scan_plot.enableAutoRange(axis="x")
        self._apply_y_range()
        self.zoom_range_changed.emit(None)

    def get_zoomed_range(self) -> tuple[float, float] | None:
        """Return zoomed X-range in native 2theta coordinates, or None when unzoomed."""
        lo_disp, hi_disp = self.quick_zoom_region.getRegion()
        if lo_disp > hi_disp:
            lo_disp, hi_disp = hi_disp, lo_disp
        if not (math.isfinite(lo_disp) and math.isfinite(hi_disp)) or hi_disp <= lo_disp:
            return None

        if self._data_x_bounds is not None:
            d_lo, d_hi = self._data_x_bounds
            span = max(d_hi - d_lo, 1e-9)
            is_narrowed = (lo_disp > d_lo + 1e-4 * span) or (hi_disp < d_hi - 1e-4 * span)
            if not is_narrowed and not self._region_modified:
                return None
        elif not self._region_modified:
            return None

        return self._display_bounds_to_2theta(lo_disp, hi_disp)

    def set_phase_visibility(self, key: str, visible: bool) -> None:
        """Toggle visibility for `"phase:<idx>"` or `"xdd:<idx>"` keys from ParameterTreePanel."""
        vis = bool(visible)
        self._visibility_map[key] = vis
        if key.startswith("phase:"):
            try:
                p_idx = int(key.split(":", 1)[1])
            except ValueError:
                return
            if p_idx in self._phase_items:
                self._phase_items[p_idx].setVisible(vis)
            for item in self._hkl_items:
                if getattr(item, "_phase_idx", None) == p_idx:
                    item.setVisible(vis and self.chk_hkl_ticks.isChecked())
        elif key == "xdd:0":
            self.yobs_item.setVisible(vis and self.chk_yobs.isChecked())
            self.ycalc_item.setVisible(vis and self.chk_ycalc.isChecked())
            self.bkg_item.setVisible(vis and self.chk_bkg.isChecked())
            self.ydiff_item.setVisible(vis and self.chk_ydiff.isChecked())

    # ------------------------------------------------------------------
    # Data Update API (Pre-fit & Post-fit)
    # ------------------------------------------------------------------

    def update_from_scans(
        self,
        scans: Sequence[LoadedScan],
        *,
        wavelength: float | None = None,
    ) -> None:
        """Display pre-fit `Yobs` from `scans[0]` (or clear if empty)."""
        if wavelength is not None and math.isfinite(wavelength) and wavelength > 0.0:
            self._wavelength = float(wavelength)

        valid = [s for s in scans if s.pattern is not None and len(s.x) > 0]
        if not valid:
            self._clear_all_data()
            self._replot_all(reset_zoom=True)
            return

        pat = valid[0].pattern
        assert pat is not None
        if pat.wavelength is not None and math.isfinite(pat.wavelength) and pat.wavelength > 0.0:
            self._wavelength = float(pat.wavelength)

        self._x_raw = np.asarray(pat.x, dtype=np.float64).copy()
        self._y_obs_raw = np.asarray(pat.y, dtype=np.float64).copy()
        self._y_calc_raw = np.zeros(0, dtype=np.float64)
        self._y_diff_raw = np.zeros(0, dtype=np.float64)
        self._bkg_raw = np.zeros(0, dtype=np.float64)
        self._cum_chi2_raw = np.zeros(0, dtype=np.float64)
        self._phase_curves_raw.clear()
        self._hkl_ticks_raw.clear()
        self._highlighted_phase = None
        self.hkl_info_label.setText("")

        self._replot_all(reset_zoom=True)

    def update_from_result(self, result: RefinementResult | None) -> None:
        """Render post-fit curves, per-phase contributions, hkl ticks & Cumulative Chi2."""
        if result is None or not result.patterns:
            self._y_calc_raw = np.zeros(0, dtype=np.float64)
            self._y_diff_raw = np.zeros(0, dtype=np.float64)
            self._bkg_raw = np.zeros(0, dtype=np.float64)
            self._cum_chi2_raw = np.zeros(0, dtype=np.float64)
            self._phase_curves_raw.clear()
            self._hkl_ticks_raw.clear()
            self._highlighted_phase = None
            self.hkl_info_label.setText("")
            self._replot_all(reset_zoom=False)
            return

        pat: PatternResult = result.patterns[0]
        for st in result.structures:
            if st.wavelength is not None and math.isfinite(st.wavelength) and st.wavelength > 0.0:
                self._wavelength = float(st.wavelength)
                break

        self._x_raw = np.asarray(pat.x, dtype=np.float64).copy()
        self._y_obs_raw = np.asarray(pat.y_obs, dtype=np.float64).copy()
        self._y_calc_raw = np.asarray(pat.y_calc, dtype=np.float64).copy()
        self._y_diff_raw = np.asarray(pat.y_diff, dtype=np.float64).copy()
        self._bkg_raw = np.asarray(pat.bkg, dtype=np.float64).copy()

        if pat.cum_chi2.size == pat.x.size and pat.x.size > 0:
            self._cum_chi2_raw = np.asarray(pat.cum_chi2, dtype=np.float64).copy()
        elif pat.x.size > 0 and pat.y_obs.size == pat.x.size and pat.y_calc.size == pat.x.size:
            if pat.weights.size == pat.x.size:
                w = np.where(np.isfinite(pat.weights) & (pat.weights > 0.0), pat.weights, 0.0)
            elif pat.sigma.size == pat.x.size:
                sig = np.where(np.isfinite(pat.sigma) & (pat.sigma > 0.0), pat.sigma, 1.0)
                w = 1.0 / (sig * sig)
            else:
                w = np.ones_like(pat.x)
            self._cum_chi2_raw = np.cumsum(((pat.y_obs - pat.y_calc) ** 2) * w)
        else:
            self._cum_chi2_raw = np.zeros(0, dtype=np.float64)

        struct_by_idx = {st.phase_idx: st for st in result.structures}
        struct_idx_by_name = {
            st.phase_name: st.phase_idx for st in result.structures if st.phase_name
        }
        self._phase_curves_raw.clear()
        pc_items = (
            list(pat.phase_curves.items())
            if isinstance(pat.phase_curves, Mapping)
            else list(enumerate(pat.phase_curves or ()))
        )
        has_int_keys = any(isinstance(k, (int, np.integer)) for k, _ in pc_items)
        for raw_key, curve in pc_items:
            if isinstance(raw_key, (int, np.integer)):
                p_idx = int(raw_key)
            elif isinstance(raw_key, str) and raw_key.isdigit():
                p_idx = int(raw_key)
            else:
                if has_int_keys:
                    # Skip duplicate phase_name string aliases when int indices exist
                    continue
                p_idx = struct_idx_by_name.get(str(raw_key), len(self._phase_curves_raw))
            st = struct_by_idx.get(p_idx)
            pname = (st.phase_name if st is not None and st.phase_name else f"Phase {p_idx}")
            self._phase_curves_raw[p_idx] = (pname, np.asarray(curve, dtype=np.float64).copy())

        self._hkl_ticks_raw.clear()
        for p_idx, tick_arr in pat.hkl_ticks.items():
            st = struct_by_idx.get(int(p_idx))
            pname = (st.phase_name if st is not None and st.phase_name else f"Phase {p_idx}")
            ticks: list[dict[str, Any]] = []
            if st is not None and st.reflections:
                for row in st.reflections:
                    xo = row.get("Xo")
                    if xo is None or not math.isfinite(float(xo)):
                        continue
                    ticks.append(
                        {
                            "phase_idx": int(p_idx),
                            "phase_name": pname,
                            "x": float(xo),
                            "h": int(row.get("H", 0)),
                            "k": int(row.get("K", 0)),
                            "l": int(row.get("L", 0)),
                            "d": float(row.get("D_spacing", 0.0)),
                        }
                    )
            else:
                for xo in np.asarray(tick_arr, dtype=np.float64):
                    if math.isfinite(float(xo)):
                        th_rad = math.radians(float(xo) * 0.5)
                        sin_t = math.sin(th_rad)
                        d_est = (self._wavelength / (2.0 * sin_t)) if sin_t > 1e-6 else 0.0
                        ticks.append(
                            {
                                "phase_idx": int(p_idx),
                                "phase_name": pname,
                                "x": float(xo),
                                "h": 0,
                                "k": 0,
                                "l": 0,
                                "d": d_est,
                            }
                        )
            self._hkl_ticks_raw[int(p_idx)] = ticks

        self._replot_all(reset_zoom=False)

    @staticmethod
    def _peak_decimate(
        x_arr: np.ndarray,
        y_arr: np.ndarray,
        max_pts: int = 500,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = x_arr.size
        if n <= max_pts or max_pts < 4:
            return x_arr, y_arr
        step = max(2, (n * 2) // max_pts)
        m = (n // step) * step
        if m <= 0:
            return x_arr, y_arr
        xr = x_arr[:m].reshape(-1, step)
        yr = y_arr[:m].reshape(-1, step)
        x_out = np.empty(xr.shape[0] * 2, dtype=np.float64)
        y_out = np.empty(xr.shape[0] * 2, dtype=np.float64)
        x_out[0::2] = xr[:, 0]
        x_out[1::2] = xr[:, -1]
        y_out[0::2] = yr.min(axis=1)
        y_out[1::2] = yr.max(axis=1)
        return x_out, y_out

    def _enter_live_anim_mode(self, x_plot: np.ndarray, *, allow_yobs_decimate: bool) -> None:
        if self._live_anim_active:
            return
        self._live_anim_active = True
        self.yobs_item.setPen(pg.mkPen("#1f77b4", width=1.0))
        self.ycalc_item.setPen(pg.mkPen("#d62728", width=1.0))
        self.ydiff_item.setPen(pg.mkPen("#666666", width=1.0))
        for it in (self.yobs_item, self.ycalc_item, self.ydiff_item):
            it.setDownsampling(auto=True, method="peak")
            it.setClipToView(True)
        if (
            allow_yobs_decimate
            and x_plot.size > 500
            and self._y_obs_raw.size == self._x_raw.size
            and self._cached_x_sorted.size == x_plot.size
        ):
            yo_m = (
                self._y_obs_raw
                if self._cached_x_identity
                else self._y_obs_raw[self._cached_x_mask][self._cached_x_order]
            )
            xo_d, yo_d = self._peak_decimate(x_plot, self._transform_y(yo_m), 500)
            self.yobs_item.setData(xo_d, yo_d, skipFiniteCheck=True)

    def end_live_fit(self, *, restore_yobs: bool = True) -> None:
        """Restore full-resolution curve settings and Y AutoRange after live animation."""
        if not self._live_anim_active:
            return
        self._live_anim_active = False
        self.yobs_item.setPen(pg.mkPen("#1f77b4", width=1.2))
        self.ycalc_item.setPen(pg.mkPen("#d62728", width=1.5))
        self.ydiff_item.setPen(pg.mkPen("#666666", width=1.1))
        for it in (self.yobs_item, self.ycalc_item, self.ydiff_item):
            it.setDownsampling(ds=False, auto=False)
            it.setClipToView(False)
        if restore_yobs:
            prev_updating = self._updating_data
            self._updating_data = True
            try:
                if self._cached_x_sorted.size > 0:
                    y_obs_t = np.zeros(0, dtype=np.float64)
                    if self._y_obs_raw.size == self._x_raw.size:
                        yo_m = (
                            self._y_obs_raw
                            if self._cached_x_identity
                            else self._y_obs_raw[self._cached_x_mask][self._cached_x_order]
                        )
                        y_obs_t = self._transform_y(yo_m)
                        self.yobs_item.setData(
                            self._cached_x_sorted, y_obs_t, skipFiniteCheck=False
                        )
                    if (
                        self._y_calc_raw.size == self._x_raw.size
                        and self._y_calc_raw.size > 0
                    ):
                        yc_m = (
                            self._y_calc_raw
                            if self._cached_x_identity
                            else self._y_calc_raw[self._cached_x_mask][self._cached_x_order]
                        )
                        y_calc_t = self._transform_y(yc_m)
                        self.ycalc_item.setData(
                            self._cached_x_sorted, y_calc_t, skipFiniteCheck=False
                        )
                        if self._y_diff_raw.size == self._x_raw.size:
                            yd_m = (
                                self._y_diff_raw
                                if self._cached_x_identity
                                else self._y_diff_raw[self._cached_x_mask][self._cached_x_order]
                            )
                            y_min_main = (
                                min(float(np.min(y_obs_t)), float(np.min(y_calc_t)))
                                if y_obs_t.size > 0
                                else float(np.min(y_calc_t))
                            )
                            y_max_main = (
                                max(float(np.max(y_obs_t)), float(np.max(y_calc_t)))
                                if y_obs_t.size > 0
                                else float(np.max(y_calc_t))
                            )
                            y_span = max(y_max_main - y_min_main, 1.0)
                            n_tick_rows = max(1, len(self._hkl_ticks_raw))
                            tick_band_step = 0.045 * y_span
                            tick_top = y_min_main - 0.05 * y_span
                            tick_bottom = tick_top - n_tick_rows * tick_band_step
                            yd_clean = np.where(np.isfinite(yd_m), yd_m, 0.0)
                            if self._y_scale == "Linear":
                                diff_plot = yd_clean
                            elif self._y_scale == "Logarithmic":
                                scale_ref = max(float(np.max(np.abs(yd_clean))), 1.0)
                                diff_plot = (yd_clean / scale_ref) * (0.12 * y_span)
                            else:
                                diff_plot = np.sign(yd_clean) * np.sqrt(np.abs(yd_clean))
                            diff_offset = (tick_bottom - 0.06 * y_span) - float(
                                np.max(diff_plot)
                            )
                            self.ydiff_item.setData(
                                self._cached_x_sorted,
                                diff_plot + diff_offset,
                                skipFiniteCheck=False,
                            )
                        else:
                            self.ydiff_item.setData([], [])
                    else:
                        self.ycalc_item.setData([], [])
                        self.ydiff_item.setData([], [])
                else:
                    self.ycalc_item.setData([], [])
                    self.ydiff_item.setData([], [])
                self._apply_y_range()
            finally:
                self._updating_data = prev_updating

    def update_live_fit(self, pat: PatternResult) -> None:
        """Fast live-animation update: refresh only `ycalc_item` and `ydiff_item` via `setData()`."""
        x_in = np.asarray(pat.x, dtype=np.float64)
        yc_in = np.asarray(pat.y_calc, dtype=np.float64)
        if x_in.size == 0 or yc_in.size != x_in.size:
            return
        yd_in = (
            np.asarray(pat.y_diff, dtype=np.float64)
            if pat.y_diff.size == x_in.size
            else (np.asarray(pat.y_obs, dtype=np.float64) - yc_in)
        )

        # Bootstrap if no pre-loaded scan was drawn yet (e.g., yobs_eqn or inline start)
        if self._x_raw.size == 0:
            if pat.y_obs.size == x_in.size:
                self._x_raw = x_in.copy()
                self._y_obs_raw = np.asarray(pat.y_obs, dtype=np.float64).copy()
                self._y_calc_raw = yc_in.copy()
                self._y_diff_raw = yd_in.copy()
                self._replot_all(reset_zoom=True)
            return

        self._updating_data = True
        vb = self.scan_plot.getViewBox()
        self.scan_plot.setUpdatesEnabled(False)
        try:
            if vb is not None and self._fix_y1 == "Unfix" and self._fix_y2 == "Unfix":
                vb.disableAutoRange(axis=pg.ViewBox.YAxis)

            is_full_cached = bool(
                x_in.size == self._cached_x_raw_len
                and self._cached_x_scale == self._x_scale
                and self._cached_wl == self._wavelength
                and self._cached_x_sorted.size > 0
            )
            if is_full_cached:
                x_plot = self._cached_x_sorted
                if self._cached_x_identity:
                    y_calc_m = yc_in
                    y_diff_m = yd_in
                else:
                    y_calc_m = yc_in[self._cached_x_mask][self._cached_x_order]
                    y_diff_m = yd_in[self._cached_x_mask][self._cached_x_order]
                yobs_t_min = self._cached_yobs_t_min
                yobs_t_max = self._cached_yobs_t_max
            else:
                cache_key = (
                    int(x_in.size),
                    float(x_in[0]),
                    float(x_in[-1]),
                    self._x_scale,
                    self._wavelength,
                )
                cached = self._live_x_cache
                if cached is not None and cached[0] == cache_key:
                    x_plot, l_mask, l_order, l_ident, l_yobs_min, l_yobs_max = cached[1]
                else:
                    x_disp, l_mask = self._transform_x_mask(x_in)
                    if x_disp.size == 0:
                        return
                    l_order = np.argsort(x_disp)
                    x_plot = x_disp[l_order]
                    l_ident = bool(
                        l_mask.size == x_in.size
                        and np.all(l_mask)
                        and np.all(np.diff(x_disp) >= 0.0)
                    )
                    if pat.y_obs.size == x_in.size:
                        yo_sub = pat.y_obs if l_ident else np.asarray(pat.y_obs, dtype=np.float64)[l_mask][l_order]
                        yo_sub_t = self._transform_y(yo_sub)
                        l_yobs_min = float(np.min(yo_sub_t))
                        l_yobs_max = float(np.max(yo_sub_t))
                    else:
                        l_yobs_min = self._cached_yobs_t_min
                        l_yobs_max = self._cached_yobs_t_max
                    self._live_x_cache = (
                        cache_key,
                        (x_plot, l_mask, l_order, l_ident, l_yobs_min, l_yobs_max),
                    )
                if l_ident:
                    y_calc_m = yc_in
                    y_diff_m = yd_in
                else:
                    y_calc_m = yc_in[l_mask][l_order]
                    y_diff_m = yd_in[l_mask][l_order]
                if self._cached_x_sorted.size > 0 and self._cached_yobs_t_max >= self._cached_yobs_t_min:
                    yobs_t_min = self._cached_yobs_t_min
                    yobs_t_max = self._cached_yobs_t_max
                else:
                    yobs_t_min = l_yobs_min
                    yobs_t_max = l_yobs_max

            self._enter_live_anim_mode(x_plot, allow_yobs_decimate=is_full_cached)

            y_calc_t = self._transform_y(y_calc_m)
            y_min_main = min(yobs_t_min, float(np.min(y_calc_t)))
            y_max_main = max(yobs_t_max, float(np.max(y_calc_t)))
            y_span = max(y_max_main - y_min_main, 1.0)

            n_tick_rows = max(1, len(self._hkl_ticks_raw))
            tick_band_step = 0.045 * y_span
            tick_top = y_min_main - 0.05 * y_span
            tick_bottom = tick_top - n_tick_rows * tick_band_step

            y_diff_clean = np.where(np.isfinite(y_diff_m), y_diff_m, 0.0)
            if self._y_scale == "Linear":
                diff_plot = y_diff_clean
            elif self._y_scale == "Logarithmic":
                scale_ref = max(float(np.max(np.abs(y_diff_clean))), 1.0)
                diff_plot = (y_diff_clean / scale_ref) * (0.12 * y_span)
            else:
                diff_plot = np.sign(y_diff_clean) * np.sqrt(np.abs(y_diff_clean))
            diff_offset = (tick_bottom - 0.06 * y_span) - float(np.max(diff_plot))
            diff_shifted = diff_plot + diff_offset

            xc_d, yc_d = self._peak_decimate(x_plot, y_calc_t, 500)
            xd_d, yd_d = self._peak_decimate(x_plot, diff_shifted, 500)
            self.ycalc_item.setData(xc_d, yc_d, skipFiniteCheck=True)
            self.ydiff_item.setData(xd_d, yd_d, skipFiniteCheck=True)

            if x_in.size == self._x_raw.size:
                self._y_calc_raw = yc_in
                self._y_diff_raw = yd_in

            xdd_vis = self._visibility_map.get("xdd:0", True)
            yc_vis = xdd_vis and self.chk_ycalc.isChecked()
            yd_vis = xdd_vis and self.chk_ydiff.isChecked()
            if self.ycalc_item.isVisible() != yc_vis:
                self.ycalc_item.setVisible(yc_vis)
            if self.ydiff_item.isVisible() != yd_vis:
                self.ydiff_item.setVisible(yd_vis)

            if self._fix_y1 != "Unfix" or self._fix_y2 != "Unfix":
                self._apply_y_range()
            elif vb is not None and yd_d.size > 0:
                cur_yr = vb.viewRange()[1]
                lo_need = float(np.min(yd_d))
                hi_need = y_max_main
                if lo_need < cur_yr[0] or hi_need > cur_yr[1]:
                    self.scan_plot.setYRange(
                        min(cur_yr[0], lo_need), max(cur_yr[1], hi_need), padding=0.02
                    )
        finally:
            self.scan_plot.setUpdatesEnabled(True)
            self._updating_data = False

    # ------------------------------------------------------------------
    # Internal Plotting & Coordinate Transforms
    # ------------------------------------------------------------------

    def _clear_all_data(self) -> None:
        self._x_raw = np.zeros(0, dtype=np.float64)
        self._y_obs_raw = np.zeros(0, dtype=np.float64)
        self._y_calc_raw = np.zeros(0, dtype=np.float64)
        self._y_diff_raw = np.zeros(0, dtype=np.float64)
        self._bkg_raw = np.zeros(0, dtype=np.float64)
        self._cum_chi2_raw = np.zeros(0, dtype=np.float64)
        self._phase_curves_raw.clear()
        self._hkl_ticks_raw.clear()
        self._data_x_bounds = None
        self._region_modified = False
        self._cached_x_sorted = np.zeros(0, dtype=np.float64)
        self._cached_x_mask = np.zeros(0, dtype=bool)
        self._cached_x_order = np.zeros(0, dtype=np.intp)
        self._cached_x_identity = False
        self._cached_x_raw_len = 0
        self._cached_yobs_t_min = 0.0
        self._cached_yobs_t_max = 0.0
        self._live_x_cache = None

    def _transform_x_mask(self, x_2th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if x_2th.size == 0:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)
        if self._x_scale == "2theta":
            mask = np.isfinite(x_2th)
            return x_2th[mask], mask
        theta_rad = np.radians(x_2th * 0.5)
        sin_th = np.sin(theta_rad)
        valid = np.isfinite(x_2th) & (sin_th > 1e-6)
        d_vals = np.empty_like(x_2th)
        d_vals[valid] = self._wavelength / (2.0 * sin_th[valid])
        if self._x_scale == "d-spacing":
            return d_vals[valid], valid
        # Q = 2*pi / d
        q_vals = (2.0 * np.pi) / d_vals[valid]
        return q_vals, valid

    def _transform_single_x(self, x_2th: float) -> float | None:
        if not math.isfinite(x_2th):
            return None
        if self._x_scale == "2theta":
            return float(x_2th)
        sin_th = math.sin(math.radians(x_2th * 0.5))
        if sin_th <= 1e-6:
            return None
        d_val = self._wavelength / (2.0 * sin_th)
        if self._x_scale == "d-spacing":
            return float(d_val)
        return float((2.0 * math.pi) / d_val)

    def _display_bounds_to_2theta(self, lo: float, hi: float) -> tuple[float, float]:
        if self._x_scale == "2theta":
            return (float(lo), float(hi))

        def _to_2th(val: float) -> float:
            if val <= 0.0:
                return 0.0
            d_val = val if self._x_scale == "d-spacing" else ((2.0 * math.pi) / val)
            if d_val <= 0.0:
                return 180.0
            ratio = max(-1.0, min(1.0, self._wavelength / (2.0 * d_val)))
            return float(2.0 * math.degrees(math.asin(ratio)))

        t1 = _to_2th(lo)
        t2 = _to_2th(hi)
        return (min(t1, t2), max(t1, t2))

    def _transform_y(self, y: np.ndarray) -> np.ndarray:
        if y.size == 0:
            return y
        y_clean = np.where(np.isfinite(y), y, 0.0)
        if self._y_scale == "Linear":
            return y_clean
        if self._y_scale == "Logarithmic":
            return np.log10(np.maximum(y_clean, 1e-3))
        return np.sqrt(np.maximum(y_clean, 0.0))

    def _clear_dynamic_items(self) -> None:
        for item in self._phase_items.values():
            self.scan_plot.removeItem(item)
        self._phase_items.clear()
        for item in self._hkl_items:
            self.scan_plot.removeItem(item)
        self._hkl_items.clear()

    def _replot_all(self, *, reset_zoom: bool) -> None:
        self._updating_data = True
        try:
            self.end_live_fit(restore_yobs=False)
            self._clear_dynamic_items()

            if self._x_raw.size == 0 or self._y_obs_raw.size != self._x_raw.size:
                for it in (
                    self.yobs_item,
                    self.ycalc_item,
                    self.bkg_item,
                    self.ydiff_item,
                    self.quick_zoom_curve,
                    self.cum_chi2_item,
                ):
                    it.setData([], [])
                self._data_x_bounds = None
                self._cached_x_sorted = np.zeros(0, dtype=np.float64)
                self._cached_x_mask = np.zeros(0, dtype=bool)
                self._cached_x_order = np.zeros(0, dtype=np.intp)
                self._cached_x_identity = False
                self._cached_x_raw_len = 0
                self._cached_yobs_t_min = 0.0
                self._cached_yobs_t_max = 0.0
                self._live_x_cache = None
                return

            x_disp, mask = self._transform_x_mask(self._x_raw)
            if x_disp.size == 0:
                return

            order = np.argsort(x_disp)
            x_sorted = x_disp[order]

            def _prep_y(arr: np.ndarray) -> np.ndarray:
                if arr.size != self._x_raw.size:
                    return np.zeros(0, dtype=np.float64)
                return arr[mask][order]

            y_obs_m = _prep_y(self._y_obs_raw)
            y_calc_m = _prep_y(self._y_calc_raw)
            y_diff_m = _prep_y(self._y_diff_raw)
            y_bkg_m = _prep_y(self._bkg_raw)

            y_obs_t = self._transform_y(y_obs_m)
            y_calc_t = self._transform_y(y_calc_m) if y_calc_m.size else np.zeros(0)
            y_bkg_t = self._transform_y(y_bkg_m) if y_bkg_m.size else np.zeros(0)

            self._cached_x_sorted = x_sorted
            self._cached_x_mask = mask
            self._cached_x_order = order
            self._cached_x_identity = bool(
                mask.size == self._x_raw.size
                and np.all(mask)
                and (x_disp.size < 2 or np.all(np.diff(x_disp) >= 0.0))
            )
            self._cached_x_raw_len = int(self._x_raw.size)
            self._cached_x_scale = self._x_scale
            self._cached_wl = self._wavelength
            self._cached_yobs_t_min = float(np.min(y_obs_t))
            self._cached_yobs_t_max = float(np.max(y_obs_t))
            self._live_x_cache = None

            self.yobs_item.setData(x_sorted, y_obs_t)
            self.quick_zoom_curve.setData(x_sorted, y_obs_t)
            self.ycalc_item.setData(x_sorted, y_calc_t) if y_calc_t.size else self.ycalc_item.setData([], [])
            self.bkg_item.setData(x_sorted, y_bkg_t) if y_bkg_t.size else self.bkg_item.setData([], [])

            # Compute clean baseline below pattern for hkl ticks and Ydiff
            y_all_main = [y_obs_t]
            if y_calc_t.size:
                y_all_main.append(y_calc_t)
            y_cat = np.concatenate(y_all_main)
            y_min_main = float(np.min(y_cat))
            y_max_main = float(np.max(y_cat))
            y_span = max(y_max_main - y_min_main, 1.0)

            n_tick_rows = max(1, len(self._hkl_ticks_raw))
            tick_band_step = 0.045 * y_span
            tick_top = y_min_main - 0.05 * y_span
            tick_bottom = tick_top - n_tick_rows * tick_band_step

            if y_diff_m.size:
                y_diff_m = np.where(np.isfinite(y_diff_m), y_diff_m, 0.0)
                if self._y_scale == "Linear":
                    diff_plot = y_diff_m
                elif self._y_scale == "Logarithmic":
                    scale_ref = max(float(np.max(np.abs(y_diff_m))), 1.0)
                    diff_plot = (y_diff_m / scale_ref) * (0.12 * y_span)
                else:
                    diff_plot = np.sign(y_diff_m) * np.sqrt(np.abs(y_diff_m))
                diff_offset = (tick_bottom - 0.06 * y_span) - float(np.max(diff_plot))
                self.ydiff_item.setData(x_sorted, diff_plot + diff_offset)
            else:
                self.ydiff_item.setData([], [])

            # Phase curves
            xdd_vis = self._visibility_map.get("xdd:0", True)
            self.yobs_item.setVisible(xdd_vis and self.chk_yobs.isChecked())
            self.ycalc_item.setVisible(xdd_vis and self.chk_ycalc.isChecked())
            self.bkg_item.setVisible(xdd_vis and self.chk_bkg.isChecked())
            self.ydiff_item.setVisible(xdd_vis and self.chk_ydiff.isChecked())

            for p_idx, (pname, p_arr) in sorted(self._phase_curves_raw.items()):
                pm = _prep_y(p_arr)
                if pm.size != x_sorted.size:
                    continue
                pt = self._transform_y(pm)
                color = _PHASE_COLORS[p_idx % len(_PHASE_COLORS)]
                width = 2.4 if self._highlighted_phase == p_idx else 1.2
                item = pg.PlotDataItem(
                    x_sorted,
                    pt,
                    name=f"Phase {p_idx}: {pname}",
                    pen=pg.mkPen(color, width=width, style=Qt.PenStyle.DotLine),
                )
                p_vis = self._visibility_map.get(f"phase:{p_idx}", True)
                item.setVisible(p_vis)
                self.scan_plot.addItem(item)
                self._phase_items[p_idx] = item

            # hkl ticks
            for row_i, (p_idx, ticks) in enumerate(sorted(self._hkl_ticks_raw.items())):
                tx: list[float] = []
                tdata: list[dict[str, Any]] = []
                y_row = tick_top - row_i * tick_band_step
                for tk in ticks:
                    xv = self._transform_single_x(float(tk["x"]))
                    if xv is not None:
                        tx.append(xv)
                        tdata.append(tk)
                if not tx:
                    continue
                ty = [y_row] * len(tx)
                color = _PHASE_COLORS[p_idx % len(_PHASE_COLORS)]
                size = 15 if self._highlighted_phase == p_idx else 12
                tick_item = pg.ScatterPlotItem(
                    x=tx,
                    y=ty,
                    data=tdata,
                    symbol="|",
                    size=size,
                    pen=pg.mkPen(color, width=1.6),
                    brush=pg.mkBrush(color),
                    hoverable=True,
                )
                tick_item._phase_idx = p_idx  # type: ignore[attr-defined]
                tick_item.sigClicked.connect(self._on_hkl_scatter_clicked)
                tick_item.sigHovered.connect(self._on_hkl_scatter_hovered)
                p_vis = self._visibility_map.get(f"phase:{p_idx}", True)
                tick_item.setVisible(p_vis and self.chk_hkl_ticks.isChecked())
                self.scan_plot.addItem(tick_item)
                self._hkl_items.append(tick_item)

            # Axis labels
            x_lbl = {
                "2theta": "2theta (deg)",
                "d-spacing": "d-spacing (A)",
                "Q": "Q (A^-1)",
            }.get(self._x_scale, "2theta (deg)")
            y_lbl = {
                "Linear": "Intensity",
                "Logarithmic": "log10(Intensity)",
                "Square Root": "sqrt(Intensity)",
            }.get(self._y_scale, "Intensity")
            self.scan_plot.setLabel("bottom", x_lbl)
            self.scan_plot.setLabel("left", y_lbl)
            self.cum_chi2_plot.setLabel("bottom", x_lbl)

            d_lo = float(x_sorted[0])
            d_hi = float(x_sorted[-1])
            self._data_x_bounds = (d_lo, d_hi)
            if d_hi > d_lo:
                self.quick_zoom_plot.setXRange(d_lo, d_hi, padding=0.0)
                if reset_zoom or not self._region_modified:
                    self._region_modified = False
                    self._set_x_bounds_both(d_lo, d_hi)

            self._apply_y_range()
            self._render_cum_chi2()
        finally:
            self._updating_data = False

    def _render_cum_chi2(self) -> None:
        if self._x_raw.size == 0 or self._cum_chi2_raw.size != self._x_raw.size:
            self.cum_chi2_item.setData([], [])
            return
        x_disp, mask = self._transform_x_mask(self._x_raw)
        if x_disp.size == 0:
            self.cum_chi2_item.setData([], [])
            return
        order = np.argsort(x_disp)
        x_sorted = x_disp[order]
        chi_sorted = self._cum_chi2_raw[mask][order]
        chi_sorted = np.where(np.isfinite(chi_sorted), chi_sorted, 0.0)
        self.cum_chi2_item.setData(x_sorted, chi_sorted)

    def _set_x_bounds_both(self, lo: float, hi: float) -> None:
        if hi <= lo:
            return
        self._syncing_zoom = True
        try:
            self.quick_zoom_region.setRegion((lo, hi))
            self.scan_plot.setXRange(lo, hi, padding=0.0)
        finally:
            self._syncing_zoom = False

    def _apply_y_range(self) -> None:
        if self._fix_y1 == "Unfix" and self._fix_y2 == "Unfix":
            self.scan_plot.enableAutoRange(axis="y")
            return
        ys: list[np.ndarray] = []
        for it in (self.yobs_item, self.ycalc_item, self.bkg_item, self.ydiff_item):
            if it.isVisible():
                _xd, yd = it.getData()
                if yd is not None and len(yd) > 0:
                    ys.append(np.asarray(yd, dtype=np.float64))
        if not ys:
            return
        all_y = np.concatenate(ys)
        y_min = float(np.min(all_y))
        y_max = float(np.max(all_y))
        cur_yrange = self.scan_plot.getViewBox().viewRange()[1]
        y1 = 0.0 if self._fix_y1 == "Zero" else (y_min if self._fix_y1 == "Min Y" else float(cur_yrange[0]))
        y2 = y_max if self._fix_y2 == "Max Y" else float(cur_yrange[1])
        if y2 <= y1:
            y2 = y1 + 1.0
        self.scan_plot.setYRange(y1, y2, padding=0.02)

    # ------------------------------------------------------------------
    # Slots & Signals
    # ------------------------------------------------------------------

    def _on_x_scale_changed(self, text: str) -> None:
        self._x_scale = _X_SCALE_ALIASES.get(text.strip().lower(), "2theta")
        self._replot_all(reset_zoom=True)

    def _on_y_scale_changed(self, text: str) -> None:
        self._y_scale = _Y_SCALE_ALIASES.get(text.strip().lower(), "Linear")
        self._replot_all(reset_zoom=False)

    def _on_fix_y_changed(self, _text: str) -> None:
        self._fix_y1 = self.fix_y1_combo.currentText()
        self._fix_y2 = self.fix_y2_combo.currentText()
        self._apply_y_range()

    def _on_visibility_checkbox_toggled(self, _checked: bool) -> None:
        xdd_vis = self._visibility_map.get("xdd:0", True)
        self.yobs_item.setVisible(xdd_vis and self.chk_yobs.isChecked())
        self.ycalc_item.setVisible(xdd_vis and self.chk_ycalc.isChecked())
        self.bkg_item.setVisible(xdd_vis and self.chk_bkg.isChecked())
        self.ydiff_item.setVisible(xdd_vis and self.chk_ydiff.isChecked())
        show_ticks = self.chk_hkl_ticks.isChecked()
        for item in self._hkl_items:
            p_idx = getattr(item, "_phase_idx", 0)
            p_vis = self._visibility_map.get(f"phase:{p_idx}", True)
            item.setVisible(p_vis and show_ticks)

    def _on_region_changed(self) -> None:
        if self._syncing_zoom:
            return
        lo, hi = self.quick_zoom_region.getRegion()
        if lo > hi:
            lo, hi = hi, lo
        if not self._updating_data:
            self._region_modified = True
        self._syncing_zoom = True
        try:
            self.scan_plot.setXRange(lo, hi, padding=0.0)
        finally:
            self._syncing_zoom = False
        self.zoom_range_changed.emit(self.get_zoomed_range())

    def _on_main_x_range_changed(self, _view_box: Any, x_range: tuple[float, float]) -> None:
        if self._syncing_zoom or self._updating_data:
            return
        lo, hi = float(x_range[0]), float(x_range[1])
        if hi <= lo:
            return
        cur_lo, cur_hi = self.quick_zoom_region.getRegion()
        if abs(cur_lo - lo) <= 1e-6 and abs(cur_hi - hi) <= 1e-6:
            return
        self._region_modified = True
        self._syncing_zoom = True
        try:
            self.quick_zoom_region.setRegion((lo, hi))
        finally:
            self._syncing_zoom = False

    def _format_tick_info(self, spot: Any) -> tuple[int, str]:
        meta = spot.data() if hasattr(spot, "data") and callable(spot.data) else None
        if isinstance(meta, dict):
            p_idx = int(meta.get("phase_idx", 0))
            pname = str(meta.get("phase_name", f"Phase {p_idx}"))
            h, k, l = int(meta.get("h", 0)), int(meta.get("k", 0)), int(meta.get("l", 0))
            d_val = float(meta.get("d", 0.0))
            x_val = float(meta.get("x", 0.0))
            return p_idx, f"{pname}: ({h} {k} {l}) d={d_val:.4f} A @ {x_val:.3f} deg"
        return 0, "(0 0 0)"

    def _on_hkl_scatter_clicked(self, *args: Any) -> None:
        points = args[1] if len(args) > 1 else []
        if not points:
            return
        p_idx, info = self._format_tick_info(points[0])
        self._highlighted_phase = p_idx
        self.hkl_info_label.setText(info)
        for idx, curve in self._phase_items.items():
            color = _PHASE_COLORS[idx % len(_PHASE_COLORS)]
            width = 2.6 if idx == p_idx else 1.2
            curve.setPen(pg.mkPen(color, width=width, style=Qt.PenStyle.DotLine))
        self.hkl_clicked.emit(p_idx, info)

    def _on_hkl_scatter_hovered(self, *args: Any) -> None:
        points = args[1] if len(args) > 1 else []
        if not points:
            return
        _p_idx, info = self._format_tick_info(points[0])
        self.hkl_info_label.setText(info)
        try:
            QToolTip.showText(self.cursor().pos(), info, self.scan_plot)
        except Exception:
            pass

    def closeEvent(self, event: Any) -> None:
        for pw in (self.quick_zoom_plot, self.scan_plot, self.cum_chi2_plot):
            pi = pw.plotItem
            vb = pi.getViewBox() if pi is not None else None
            if vb is not None:
                try:
                    vb.destroyed.disconnect()
                except Exception:
                    pass
                try:
                    vb.unregister()
                except Exception:
                    pass
        super().closeEvent(event)


__all__ = ["ScanPlotWidget"]
