"""Modeless Rigid-Body `.rgd` Editor and geometry preview dialog."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from crystra.crystal.hkl import UnitCell
from crystra.data.registry import get_default_registry, get_rgd
from crystra.gui.inp_editor import InpSyntaxHighlighter
from crystra.inp.ast_nodes import RigidNode, StrNode
from crystra.inp.parser import parse_inp
from crystra.inp.preprocessor import preprocess_inp
from crystra.solver.rigid_body import RigidBodyModel


class RigidPreviewTableModel(QAbstractTableModel):
    """Table model displaying evaluated fractional and Cartesian coordinates."""

    COLUMNS: tuple[str, ...] = (
        "Site",
        "x_frac",
        "y_frac",
        "z_frac",
        "x_cart (A)",
        "y_cart (A)",
        "z_cart (A)",
    )

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._rows: list[tuple[str, float, float, float, float, float, float]] = []

    def set_rows(
        self,
        rows: list[tuple[str, float, float, float, float, float, float]],
    ) -> None:
        self.beginResetModel()
        self._rows = list(rows)
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._rows)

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
        r = index.row()
        c = index.column()
        if r < 0 or r >= len(self._rows):
            return None
        row = self._rows[r]
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            if c == 0:
                return row[0]
            return round(float(row[c]), 5)
        return None


class RigidBodyEditorDialog(QDialog):
    """Modeless Rigid-Body Editor supporting `.rgd` templates, file loading, and preview."""

    rigid_inserted = pyqtSignal(str)

    def __init__(self, main_window: Any = None, parent: QWidget | None = None) -> None:
        super().__init__(parent or main_window)
        self._main_window = main_window
        self.setObjectName("rigid_body_editor")
        self.setWindowTitle("Rigid-Body Editor")
        self.resize(720, 520)

        layout = QVBoxLayout(self)

        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("Library .rgd:", self))
        self.template_combo = QComboBox(self)
        self.template_combo.setObjectName("rigid_template_combo")
        try:
            idx_map = get_default_registry()._get_rgd_index()
            names = sorted(set(idx_map.values()), key=str.lower)
        except Exception:
            names = []
        self.template_combo.addItems(names)
        top_row.addWidget(self.template_combo, 1)

        self.load_template_btn = QPushButton("Load Template", self)
        self.load_template_btn.setObjectName("rigid_load_template_btn")
        self.load_template_btn.clicked.connect(self.load_selected_template)
        top_row.addWidget(self.load_template_btn)

        self.load_btn = QPushButton("Load .rgd", self)
        self.load_btn.setObjectName("rigid_load_btn")
        self.load_btn.clicked.connect(self._on_load_file)
        top_row.addWidget(self.load_btn)

        layout.addLayout(top_row)

        splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.rigid_text_editor = QPlainTextEdit(self)
        self.rigid_text_editor.setObjectName("rigid_text_editor")
        self.rigid_text_editor.setReadOnly(False)
        self.rigid_text_editor.setPlaceholderText(
            "Enter or load a rigid-body definition (e.g. z_matrix / point_for_site / rotate / translate)..."
        )
        self._highlighter = InpSyntaxHighlighter(self.rigid_text_editor.document())
        splitter.addWidget(self.rigid_text_editor)

        self.preview_model = RigidPreviewTableModel(self)
        self.preview_table = QTableView(self)
        self.preview_table.setObjectName("rigid_preview_table")
        self.preview_table.setModel(self.preview_model)
        self.preview_table.setAlternatingRowColors(True)
        splitter.addWidget(self.preview_table)
        splitter.setSizes([280, 180])
        layout.addWidget(splitter, 1)

        bottom_row = QHBoxLayout()
        self.status_label = QLabel("Ready.", self)
        self.status_label.setObjectName("rigid_status_label")
        bottom_row.addWidget(self.status_label, 1)

        self.eval_btn = QPushButton("Evaluate Preview", self)
        self.eval_btn.setObjectName("rigid_eval_btn")
        self.eval_btn.clicked.connect(self.evaluate_preview)
        bottom_row.addWidget(self.eval_btn)

        self.insert_btn = QPushButton("Insert into INP", self)
        self.insert_btn.setObjectName("rigid_insert_btn")
        self.insert_btn.clicked.connect(self.insert_into_inp)
        bottom_row.addWidget(self.insert_btn)

        self.close_btn = QPushButton("Close", self)
        self.close_btn.setObjectName("rigid_close_btn")
        self.close_btn.clicked.connect(self.close)
        bottom_row.addWidget(self.close_btn)

        layout.addLayout(bottom_row)

    def load_selected_template(self) -> bool:
        name = self.template_combo.currentText().strip()
        if not name:
            return False
        try:
            text = get_rgd(name)
        except Exception as exc:
            self.status_label.setText(f"Template error: {exc}")
            return False
        self.rigid_text_editor.setPlainText(text)
        self.status_label.setText(f"Loaded template: {name}")
        return True

    def load_rgd_file(self, path: str | Path) -> bool:
        p = Path(path)
        try:
            if not p.is_file():
                raise FileNotFoundError(f"Rigid-body file not found: {p}")
            try:
                text = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                text = p.read_text(encoding="latin-1")
        except Exception as exc:
            self.status_label.setText(f"Load error: {exc}")
            if self._main_window is not None and hasattr(self._main_window, "_log_error"):
                self._main_window._log_error(f"Failed to load .rgd {p}: {exc}")
            return False
        self.rigid_text_editor.setPlainText(text)
        self.status_label.setText(f"Loaded {p.name}")
        return True

    def _on_load_file(self) -> None:
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "Load Rigid-Body File",
            "",
            "Rigid Body (*.rgd *.inp);;All Files (*)",
        )
        if fname:
            self.load_rgd_file(fname)

    def _active_cell(self) -> UnitCell:
        if self._main_window is not None:
            doc = getattr(getattr(self._main_window, "state", None), "doc", None)
            if doc is not None:
                for node in doc.root.iter_subtree():
                    if isinstance(node, StrNode):
                        ev = getattr(self._main_window, "_eval_node_param", None)
                        if ev is None:
                            continue
                        a = ev(doc, node, "a", 10.0)
                        b = ev(doc, node, "b", a)
                        c = ev(doc, node, "c", a)
                        al = ev(doc, node, "al", 90.0)
                        be = ev(doc, node, "be", 90.0)
                        ga = ev(doc, node, "ga", 90.0)
                        if a > 0 and b > 0 and c > 0:
                            return UnitCell(a=a, b=b, c=c, al=al, be=be, ga=ga)
        return UnitCell(a=10.0, b=10.0, c=10.0, al=90.0, be=90.0, ga=90.0)

    def evaluate_preview(self) -> bool:
        raw = self.rigid_text_editor.toPlainText().strip()
        if not raw:
            self.preview_model.set_rows([])
            self.status_label.setText("No rigid-body script to evaluate.")
            return False

        try:
            prep = preprocess_inp(Path.cwd() / "rigid_preview.inp", text_override=raw)
            doc = parse_inp(prep, source_name="<rigid_preview>")
            doc.eval_all_params()
            rigid_nodes = [n for n in doc.all_nodes("rigid") if isinstance(n, RigidNode)]
            if not rigid_nodes:
                raise ValueError("No `rigid` block found in editor text.")

            cell = self._active_cell()
            ctx = doc.make_eval_context(scope_node=doc.root)
            rows: list[tuple[str, float, float, float, float, float, float]] = []
            for rn in rigid_nodes:
                model = RigidBodyModel.from_ast(
                    rn,
                    cell,
                    eval_ctx=ctx,
                    doc=doc,
                )
                res = model.evaluate_with_jacobian(eval_ctx=ctx, cell=cell, doc=doc)
                for idx, sname in enumerate(res.site_names):
                    fx, fy, fz = res.frac_coords[idx]
                    cx, cy, cz = res.cart_coords[idx]
                    rows.append(
                        (
                            sname,
                            float(fx),
                            float(fy),
                            float(fz),
                            float(cx),
                            float(cy),
                            float(cz),
                        )
                    )
            self.preview_model.set_rows(rows)
            self.preview_table.resizeColumnsToContents()
            self.status_label.setText(f"Evaluated {len(rows)} rigid-body point(s).")
            return True
        except Exception as exc:
            self.preview_model.set_rows([])
            self.status_label.setText(f"Evaluation error: {exc}")
            return False

    def insert_into_inp(self) -> bool:
        text = self.rigid_text_editor.toPlainText().strip()
        if not text:
            self.status_label.setText("Nothing to insert.")
            return False
        if self._main_window is not None and hasattr(self._main_window, "insert_str_block"):
            self._main_window.insert_str_block(text + "\n", label="rigid body")
        self.rigid_inserted.emit(text)
        return True


__all__ = ["RigidBodyEditorDialog", "RigidPreviewTableModel"]
