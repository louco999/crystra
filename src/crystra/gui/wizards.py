"""Modeless CIF Import Wizard and New-Run Wizard dialogs for Crystra GUI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from crystra.crystal.io_formats import CifModel, cif_to_str_ast, read_cif


class CifImportDialog(QDialog):
    """Modeless dialog for previewing a `.cif` file and inserting a standalone `str` block."""

    cif_imported = pyqtSignal(str, str)

    def __init__(self, main_window: Any = None, parent: QWidget | None = None) -> None:
        super().__init__(parent or main_window)
        self._main_window = main_window
        self._cif_model: CifModel | None = None
        self._loaded_path: Path | None = None
        self.setObjectName("cif_import_dialog")
        self.setWindowTitle("CIF Import Wizard")
        self.resize(540, 420)

        layout = QVBoxLayout(self)

        file_row = QHBoxLayout()
        file_row.addWidget(QLabel("CIF File:", self))
        self.path_edit = QLineEdit(self)
        self.path_edit.setObjectName("cif_path_edit")
        file_row.addWidget(self.path_edit, 1)
        self.browse_btn = QPushButton("Browse...", self)
        self.browse_btn.setObjectName("cif_browse_btn")
        self.browse_btn.clicked.connect(self._on_browse)
        file_row.addWidget(self.browse_btn)
        layout.addLayout(file_row)

        opts_row = QHBoxLayout()
        self.chk_refine_cell = QCheckBox("Refine cell", self)
        self.chk_refine_cell.setObjectName("cif_refine_cell_chk")
        self.chk_refine_coords = QCheckBox("Refine coordinates", self)
        self.chk_refine_coords.setObjectName("cif_refine_coords_chk")
        self.chk_refine_adps = QCheckBox("Refine ADPs", self)
        self.chk_refine_adps.setObjectName("cif_refine_adps_chk")
        opts_row.addWidget(self.chk_refine_cell)
        opts_row.addWidget(self.chk_refine_coords)
        opts_row.addWidget(self.chk_refine_adps)
        layout.addLayout(opts_row)

        self.preview_edit = QPlainTextEdit(self)
        self.preview_edit.setObjectName("cif_preview_text")
        self.preview_edit.setReadOnly(True)
        layout.addWidget(self.preview_edit, 1)

        self.status_label = QLabel("Select a .cif file to preview.", self)
        self.status_label.setObjectName("cif_status_label")
        layout.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.import_btn = QPushButton("Import", self)
        self.import_btn.setObjectName("cif_import_btn")
        self.import_btn.clicked.connect(self._on_import)
        self.cancel_btn = QPushButton("Cancel", self)
        self.cancel_btn.setObjectName("cif_cancel_btn")
        self.cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.import_btn)
        btn_row.addWidget(self.cancel_btn)
        layout.addLayout(btn_row)

    def _on_browse(self) -> None:
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "Select CIF File",
            "",
            "CIF Files (*.cif);;All Files (*)",
        )
        if fname:
            self.load_cif_preview(fname)

    def load_cif_preview(self, path: str | Path) -> bool:
        p = Path(path)
        self.path_edit.setText(str(p))
        try:
            if not p.is_file():
                raise FileNotFoundError(f"CIF file not found: {p}")
            model = read_cif(p)
        except Exception as exc:
            self._cif_model = None
            self._loaded_path = None
            self.preview_edit.clear()
            self.status_label.setText(f"CIF error: {exc}")
            if self._main_window is not None and hasattr(self._main_window, "_log_error"):
                self._main_window._log_error(f"Invalid CIF file {p}: {exc}")
            return False

        self._cif_model = model
        self._loaded_path = p
        str_block = cif_to_str_ast(
            model,
            refine_cell=self.chk_refine_cell.isChecked(),
            refine_coords=self.chk_refine_coords.isChecked(),
            refine_adps=self.chk_refine_adps.isChecked(),
        )
        self.preview_edit.setPlainText(str_block)
        self.status_label.setText(
            f"Loaded {p.name}: SG={model.space_group.hm_symbol}, "
            f"a={model.cell.a:.4f}, sites={len(model.sites)}"
        )
        return True

    def _on_import(self) -> None:
        self.import_selected()

    def import_selected(self) -> bool:
        path_txt = self.path_edit.text().strip()
        if not path_txt:
            self.status_label.setText("No CIF file selected.")
            return False
        if self._cif_model is None or self._loaded_path != Path(path_txt):
            if not self.load_cif_preview(path_txt):
                return False
        if self._cif_model is None:
            return False

        str_block = cif_to_str_ast(
            self._cif_model,
            refine_cell=self.chk_refine_cell.isChecked(),
            refine_coords=self.chk_refine_coords.isChecked(),
            refine_adps=self.chk_refine_adps.isChecked(),
        )
        fname = Path(path_txt).name if path_txt else "imported.cif"
        if self._main_window is not None and hasattr(self._main_window, "insert_str_block"):
            self._main_window.insert_str_block(str_block, label=fname)
        self.cif_imported.emit(fname, str_block)
        self.accept()
        return True


class NewRunWizardDialog(QDialog):
    """Modeless wizard creating a clean `.inp` script from scan, radiation, profile, and CIF."""

    inp_created = pyqtSignal(str)

    def __init__(self, main_window: Any = None, parent: QWidget | None = None) -> None:
        super().__init__(parent or main_window)
        self._main_window = main_window
        self.setObjectName("new_run_wizard")
        self.setWindowTitle("New Run Wizard")
        self.resize(520, 320)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        scan_row = QHBoxLayout()
        self.scan_edit = QLineEdit(self)
        self.scan_edit.setObjectName("wizard_scan_edit")
        self.scan_browse_btn = QPushButton("Browse...", self)
        self.scan_browse_btn.setObjectName("wizard_scan_browse_btn")
        self.scan_browse_btn.clicked.connect(self._on_browse_scan)
        scan_row.addWidget(self.scan_edit, 1)
        scan_row.addWidget(self.scan_browse_btn)
        form.addRow("Scan file:", scan_row)

        self.radiation_combo = QComboBox(self)
        self.radiation_combo.setObjectName("wizard_radiation_combo")
        self.radiation_combo.addItems(["CuKa5", "CuKa1", "CuKa2", "MoKa2", "CoKa3", "Neutron"])
        form.addRow("Radiation:", self.radiation_combo)

        self.profile_combo = QComboBox(self)
        self.profile_combo.setObjectName("wizard_profile_combo")
        self.profile_combo.addItems(["TCHZ", "FP", "PV"])
        form.addRow("Peak profile:", self.profile_combo)

        self.bkg_spin = QSpinBox(self)
        self.bkg_spin.setObjectName("wizard_bkg_spin")
        self.bkg_spin.setRange(1, 12)
        self.bkg_spin.setValue(4)
        form.addRow("Background terms:", self.bkg_spin)

        self.iters_spin = QSpinBox(self)
        self.iters_spin.setObjectName("wizard_iters_spin")
        self.iters_spin.setRange(1, 5000)
        self.iters_spin.setValue(20)
        form.addRow("Iterations:", self.iters_spin)

        cif_row = QHBoxLayout()
        self.cif_edit = QLineEdit(self)
        self.cif_edit.setObjectName("wizard_cif_edit")
        self.cif_browse_btn = QPushButton("Browse...", self)
        self.cif_browse_btn.setObjectName("wizard_cif_browse_btn")
        self.cif_browse_btn.clicked.connect(self._on_browse_cif)
        cif_row.addWidget(self.cif_edit, 1)
        cif_row.addWidget(self.cif_browse_btn)
        form.addRow("Optional CIF phase:", cif_row)

        layout.addLayout(form)

        self.status_label = QLabel("", self)
        self.status_label.setObjectName("wizard_status_label")
        layout.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.create_btn = QPushButton("Create INP", self)
        self.create_btn.setObjectName("wizard_create_btn")
        self.create_btn.clicked.connect(self._on_create)
        self.cancel_btn = QPushButton("Cancel", self)
        self.cancel_btn.setObjectName("wizard_cancel_btn")
        self.cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.create_btn)
        btn_row.addWidget(self.cancel_btn)
        layout.addLayout(btn_row)

    def _on_browse_scan(self) -> None:
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "Select Diffraction Scan",
            "",
            "Diffraction Data (*.xy *.xye *.xdd *.dat *.raw *.uxd *.gsa *.gsas);;All Files (*)",
        )
        if fname:
            self.scan_edit.setText(fname)

    def _on_browse_cif(self) -> None:
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "Select CIF File",
            "",
            "CIF Files (*.cif);;All Files (*)",
        )
        if fname:
            self.cif_edit.setText(fname)

    def build_inp_text(self) -> str:
        """Build a valid `.inp` script from current wizard selections."""
        scan_path = self.scan_edit.text().strip() or "scan.xy"
        rad = self.radiation_combo.currentText()
        profile = self.profile_combo.currentText()
        bkg_n = int(self.bkg_spin.value())
        iters = int(self.iters_spin.value())
        cif_path_str = self.cif_edit.text().strip()

        lines: list[str] = [
            f"iters {iters}",
            "chi2_convergence_criteria 0.001",
            "",
            f'xdd "{scan_path}"',
        ]
        bkg_terms = " ".join(["0.0"] * bkg_n)
        lines.append(f"   bkg @ {bkg_terms}")

        if rad == "Neutron":
            lines.extend(
                [
                    "   neutron_data",
                    "   lam",
                    "      ymin_on_ymax 0.001",
                    "      la 1.0 lo 1.540596 lh 0.1",
                ]
            )
        else:
            lines.append(f"   {rad}(0.0001)")

        lines.append("   Zero_Error(@, 0.0)")

        if cif_path_str:
            cif_model = read_cif(Path(cif_path_str))
            str_block = cif_to_str_ast(cif_model, refine_cell=True)
            str_lines = [ln for ln in str_block.splitlines()]
            # Insert scale and chosen profile inside the str block
            extra_lines = ["   scale @ 0.001"]
            if profile == "TCHZ":
                extra_lines.append("   TCHZ_Peak_Type(0.01, 0.0, 0.02, 0.0, 0.02, 0.0)")
            elif profile == "PV":
                extra_lines.append(
                    "   PV_Peak_Type(0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0)"
                )
            else:
                extra_lines.append("   Simple_Axial_Model(@, 10.0)")
                extra_lines.append("   CS_L(@, 100.0)")
            lines.append("")
            if str_lines:
                lines.append(str_lines[0])
                lines.extend(extra_lines)
                lines.extend(str_lines[1:])

        return "\n".join(lines) + "\n"

    def _on_create(self) -> None:
        self.create_inp()

    def create_inp(self) -> bool:
        try:
            text = self.build_inp_text()
        except Exception as exc:
            self.status_label.setText(f"Wizard error: {exc}")
            if self._main_window is not None and hasattr(self._main_window, "_log_error"):
                self._main_window._log_error(f"New Run Wizard failed: {exc}")
            return False

        if self._main_window is not None:
            self._main_window.set_inp_text_and_sync(text)
        self.inp_created.emit(text)
        self.accept()
        return True


__all__ = ["CifImportDialog", "NewRunWizardDialog"]
