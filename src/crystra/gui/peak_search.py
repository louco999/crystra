"""Modeless Peak Search dialog powered by `PeakSearchEngine`."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from crystra.modules.indexing import DetectedPeak, PeakSearchEngine


class PeakTableModel(QAbstractTableModel):
    """Table model displaying detected powder diffraction peaks."""

    COLUMNS: tuple[str, ...] = ("2Theta (deg)", "d (A)", "Intensity", "FWHM (deg)", "Prominence")

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._peaks: list[DetectedPeak] = []

    def set_peaks(self, peaks: Sequence[DetectedPeak]) -> None:
        self.beginResetModel()
        self._peaks = list(peaks)
        self.endResetModel()

    def peaks(self) -> list[DetectedPeak]:
        return list(self._peaks)

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._peaks)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self.COLUMNS)

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if (
            orientation == Qt.Orientation.Horizontal
            and role == Qt.ItemDataRole.DisplayRole
            and 0 <= section < len(self.COLUMNS)
        ):
            return self.COLUMNS[section]
        return None

    def data(
        self,
        index: QModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if not index.isValid():
            return None
        row = index.row()
        col = index.column()
        if row < 0 or row >= len(self._peaks):
            return None
        pk = self._peaks[row]
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            if col == 0:
                return round(float(pk.two_theta), 4)
            if col == 1:
                return round(float(pk.d_spacing), 4) if pk.d_spacing is not None else ""
            if col == 2:
                return round(float(pk.intensity), 2)
            if col == 3:
                return round(float(pk.fwhm_est), 4) if pk.fwhm_est is not None else ""
            if col == 4:
                return round(float(pk.prominence), 2)
        return None


class PeakSearchDialog(QDialog):
    """Modeless Peak Search dialog for finding reflections and exporting `xo_Is`."""

    xo_is_requested = pyqtSignal(str)

    def __init__(self, main_window: Any = None, parent: QWidget | None = None) -> None:
        super().__init__(parent or main_window)
        self._main_window = main_window
        self._engine = PeakSearchEngine()
        self.setObjectName("peak_search_dialog")
        self.setWindowTitle("Peak Search")
        self.resize(640, 440)

        layout = QVBoxLayout(self)

        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(QLabel("Wavelength (A):", self))
        self.wavelength_spin = QDoubleSpinBox(self)
        self.wavelength_spin.setObjectName("peak_wavelength_spin")
        self.wavelength_spin.setRange(0.01, 20.0)
        self.wavelength_spin.setDecimals(6)
        self.wavelength_spin.setValue(1.540596)
        ctrl_row.addWidget(self.wavelength_spin)

        ctrl_row.addWidget(QLabel("Noise Mult:", self))
        self.noise_spin = QDoubleSpinBox(self)
        self.noise_spin.setObjectName("peak_noise_spin")
        self.noise_spin.setRange(0.5, 50.0)
        self.noise_spin.setDecimals(2)
        self.noise_spin.setValue(4.0)
        ctrl_row.addWidget(self.noise_spin)

        ctrl_row.addWidget(QLabel("Min Dist (deg):", self))
        self.min_dist_spin = QDoubleSpinBox(self)
        self.min_dist_spin.setObjectName("peak_mindist_spin")
        self.min_dist_spin.setRange(0.001, 10.0)
        self.min_dist_spin.setDecimals(4)
        self.min_dist_spin.setValue(0.05)
        ctrl_row.addWidget(self.min_dist_spin)

        self.search_btn = QPushButton("Search", self)
        self.search_btn.setObjectName("peak_search_btn")
        self.search_btn.clicked.connect(self.run_search)
        ctrl_row.addWidget(self.search_btn)

        layout.addLayout(ctrl_row)

        self.table_model = PeakTableModel(self)
        self.table_view = QTableView(self)
        self.table_view.setObjectName("peak_search_table")
        self.table_view.setModel(self.table_model)
        self.table_view.setAlternatingRowColors(True)
        self.table_view.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        layout.addWidget(self.table_view, 1)

        bottom_row = QHBoxLayout()
        self.status_label = QLabel("Ready.", self)
        self.status_label.setObjectName("peak_status_label")
        bottom_row.addWidget(self.status_label, 1)

        self.insert_btn = QPushButton("Insert xo_Is", self)
        self.insert_btn.setObjectName("peak_insert_btn")
        self.insert_btn.clicked.connect(self.insert_xo_is)
        bottom_row.addWidget(self.insert_btn)

        self.close_btn = QPushButton("Close", self)
        self.close_btn.setObjectName("peak_close_btn")
        self.close_btn.clicked.connect(self.close)
        bottom_row.addWidget(self.close_btn)

        layout.addLayout(bottom_row)

    def _active_scan_xy(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self._main_window is None:
            return None
        state = getattr(self._main_window, "state", None)
        if state is None:
            return None
        for scan in getattr(state, "loaded_scans", ()):
            if scan.pattern is not None and len(scan.x) > 0 and len(scan.y) > 0:
                return np.asarray(scan.x, dtype=np.float64), np.asarray(scan.y, dtype=np.float64)
        return None

    def run_search(self) -> list[DetectedPeak]:
        xy = self._active_scan_xy()
        if xy is None:
            self.table_model.set_peaks([])
            self.status_label.setText("No scan loaded.")
            return []
        x, y = xy
        try:
            peaks = self._engine.search_peaks(
                x,
                y,
                wavelength=float(self.wavelength_spin.value()),
                noise_multiplier=float(self.noise_spin.value()),
                min_distance_deg=float(self.min_dist_spin.value()),
            )
        except Exception as exc:
            self.table_model.set_peaks([])
            self.status_label.setText(f"Peak search error: {exc}")
            if self._main_window is not None and hasattr(self._main_window, "_log_error"):
                self._main_window._log_error(f"Peak search failed: {exc}")
            return []

        self.table_model.set_peaks(peaks)
        self.table_view.resizeColumnsToContents()
        self.status_label.setText(f"Detected {len(peaks)} peak(s).")
        return peaks

    def build_xo_is_block(self) -> str:
        peaks = self.table_model.peaks()
        if not peaks:
            return ""
        lines = ["xo_Is"]
        for pk in peaks:
            lines.append(f"   xo {pk.two_theta:.4f} I @ {pk.intensity:.2f}")
        return "\n".join(lines) + "\n"

    def insert_xo_is(self) -> bool:
        block = self.build_xo_is_block()
        if not block:
            self.status_label.setText("No peaks to insert.")
            return False
        if self._main_window is not None and hasattr(self._main_window, "insert_str_block"):
            self._main_window.insert_str_block(block, label="xo_Is peaks")
        self.xo_is_requested.emit(block)
        return True


__all__ = ["PeakSearchDialog", "PeakTableModel"]
