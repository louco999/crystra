"""Correlation Matrix QTableView model and pyqtgraph heatmap widget."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QLabel, QSplitter, QTableView, QVBoxLayout, QWidget

from crystra.solver.runner import RefinementResult


class CorrelationTableModel(QAbstractTableModel):
    """Table model displaying normalized parameter correlation matrix (`100.0` diagonal)."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._matrix: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._labels: list[str] = []

    def set_matrix(
        self,
        matrix: np.ndarray | None,
        labels: Sequence[str] | None = None,
    ) -> None:
        self.beginResetModel()
        if matrix is None:
            self._matrix = np.zeros((0, 0), dtype=np.float64)
            self._labels = []
        else:
            arr = np.asarray(matrix, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[0] != arr.shape[1]:
                self._matrix = np.zeros((0, 0), dtype=np.float64)
                self._labels = []
            else:
                n = int(arr.shape[0])
                self._matrix = arr.copy()
                lbls = list(labels or [])
                if len(lbls) < n:
                    lbls.extend(f"p{i}" for i in range(len(lbls), n))
                self._labels = [str(x) for x in lbls[:n]]
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return int(self._matrix.shape[0])

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return int(self._matrix.shape[1]) if self._matrix.ndim == 2 else 0

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        _ = orientation
        if role == Qt.ItemDataRole.DisplayRole and 0 <= section < len(self._labels):
            return self._labels[section]
        return None

    def data(
        self,
        index: QModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if not index.isValid():
            return None
        r, c = index.row(), index.column()
        if r < 0 or c < 0 or r >= self._matrix.shape[0] or c >= self._matrix.shape[1]:
            return None
        val = float(self._matrix[r, c])
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            return f"{val:.1f}" if math.isfinite(val) else "--"
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int(Qt.AlignmentFlag.AlignCenter)
        if role == Qt.ItemDataRole.BackgroundRole:
            if r == c:
                return QColor(232, 238, 245)
            if math.isfinite(val):
                aval = abs(val)
                if aval >= 80.0:
                    return QColor(255, 160, 160)
                if aval >= 50.0:
                    return QColor(255, 224, 150)
        return None


class CorrelationMatrixWidget(QWidget):
    """Combined Correlation Matrix table and heatmap viewer."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("corr_matrix_widget")
        self.setWindowTitle("Correlation Matrix")
        self._init_ui()
        self.update_from_result(None)

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        self.status_label = QLabel("No correlation matrix available.", self)
        self.status_label.setObjectName("corr_status_label")
        root.addWidget(self.status_label)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)

        self.table_model = CorrelationTableModel(self)
        self.table_view = QTableView(splitter)
        self.table_view.setObjectName("corr_matrix_table")
        self.table_view.setModel(self.table_model)
        self.table_view.setAlternatingRowColors(False)

        self.heatmap_view = pg.ImageView(splitter)
        self.heatmap_view.setObjectName("corr_heatmap")
        hist_vb = getattr(getattr(self.heatmap_view.ui, "histogram", None), "vb", None)
        for vb in (self.heatmap_view.view, self.heatmap_view.ui.roiPlot.getViewBox(), hist_vb):
            if vb is not None:
                try:
                    vb.destroyed.disconnect()
                except Exception:
                    pass
                try:
                    vb.unregister()
                except Exception:
                    pass
        try:
            cmap = pg.ColorMap(
                pos=[0.0, 0.5, 1.0],
                color=[[33, 102, 172, 255], [247, 247, 247, 255], [178, 24, 43, 255]],
            )
            self.heatmap_view.setColorMap(cmap)
        except Exception:
            pass

        splitter.addWidget(self.table_view)
        splitter.addWidget(self.heatmap_view)
        splitter.setSizes([380, 320])
        root.addWidget(splitter, 1)

    def update_from_result(self, result: RefinementResult | None) -> None:
        if result is None or result.corr_matrix is None:
            self.table_model.set_matrix(None, None)
            self.heatmap_view.clear()
            self.status_label.setText(
                "No correlation matrix available (run refinement with do_errors / C_matrix_normalized)."
            )
            return

        mat = np.asarray(result.corr_matrix, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[0] != mat.shape[1]:
            self.table_model.set_matrix(None, None)
            self.heatmap_view.clear()
            self.status_label.setText("Correlation matrix is empty (0 refined parameters).")
            return

        mat_clean = np.where(np.isfinite(mat), mat, 0.0)
        labels = list(result.corr_labels) if result.corr_labels else [f"p{i}" for i in range(mat_clean.shape[0])]
        self.table_model.set_matrix(mat_clean, labels)
        self.table_view.resizeColumnsToContents()

        # Pass fixed (-100, 100) levels to avoid ZeroDivisionError on 1x1 constant [[100]] matrix
        self.heatmap_view.setImage(
            mat_clean.T,
            autoRange=True,
            autoLevels=False,
            levels=(-100.0, 100.0),
        )
        n = int(mat_clean.shape[0])
        self.status_label.setText(f"Correlation Matrix ({n} x {n} parameters)")


__all__ = ["CorrelationMatrixWidget", "CorrelationTableModel"]
