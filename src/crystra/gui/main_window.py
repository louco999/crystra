"""Main MDI desktop workbench window for Crystra."""

from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Callable

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QAction, QCloseEvent
from PyQt6.QtWidgets import (
    QDockWidget,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMdiArea,
    QMdiSubWindow,
    QPlainTextEdit,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from crystra import __release_tag__
from crystra.crystal.io_formats import cif_to_str_ast, read_cif
from crystra.gui.corr_matrix import CorrelationMatrixWidget
from crystra.gui.exporters import (
    export_cif as _export_cif_state,
    export_csv as _export_csv_state,
    export_docx as _export_docx_state,
    export_fcf as _export_fcf_state,
    export_pdf as _export_pdf_state,
    export_png as _export_png_state,
    export_svg as _export_svg_state,
)
from crystra.gui.fit_window import FitControlPanel, WeightPieWidget
from crystra.gui.gl_normals import NormalsPanel, Surface3DPanel
from crystra.gui.gl_structure import Structure3DPanel
from crystra.gui.inp_editor import InpCodeEditor, InpEditorPanel, OutCodeViewer
from crystra.gui.models import (
    ProjectState,
    load_scan_file,
    load_scans_from_doc,
    parse_inp_text,
)
from crystra.gui.param_grids import ParameterGridPanel, apply_param_edit_to_text
from crystra.gui.param_tree import ParameterTreePanel
from crystra.gui.peak_search import PeakSearchDialog
from crystra.gui.rigid_editor import RigidBodyEditorDialog
from crystra.gui.scan_plot import ScanPlotWidget
from crystra.gui.waterfall_plot import WaterfallPlotWidget
from crystra.gui.worker import RefinementWorker
from crystra.gui.wizards import CifImportDialog, NewRunWizardDialog
from crystra.inp.ast_nodes import InpDocument, LamNode, ParamDef
from crystra.inp.out_writer import render_inp_text
from crystra.solver.runner import IterationEvent, RefinementResult


_UNSET_ZOOM: Any = object()


class MainWindow(QMainWindow):
    """Primary MDI workbench window coordinating `.inp` editing, refinement, and views."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Crystra {__release_tag__} — Crystallographic Refinement & Analysis")
        self.resize(1480, 880)

        self.state = ProjectState()
        self._worker: RefinementWorker | None = None
        self._retiring_workers: list[RefinementWorker] = []
        self._worker_busy: bool = False
        self._zoomed_range: tuple[float, float] | None = None
        self._updating_editor = False
        self._scans_from_doc = False
        self._run_source_text: str | None = None
        self._run_doc: InpDocument | None = None
        self._run_inp_path: Path | None = None
        self._fresh_parsed: tuple[str, Path | None, Any, InpDocument] | None = None

        self._subwindows: dict[str, QMdiSubWindow] = {}
        self._docks: dict[str, QDockWidget] = {}
        self._extension_views: dict[str, QWidget] = {}
        self._sync_callbacks: list[Callable[[ProjectState], None]] = []
        self._iteration_callbacks: list[Callable[[IterationEvent], None]] = []
        self._result_callbacks: list[Callable[[RefinementResult], None]] = []
        self._error_callbacks: list[Callable[[str], None]] = []
        self._phase_visibility: dict[str, bool] = {}

        self._peak_dialog: PeakSearchDialog | None = None
        self._rigid_dialog: RigidBodyEditorDialog | None = None
        self._cif_dialog: CifImportDialog | None = None
        self._new_run_dialog: NewRunWizardDialog | None = None

        self._sync_timer = QTimer(self)
        self._sync_timer.setSingleShot(True)
        self._sync_timer.setInterval(250)
        self._sync_timer.timeout.connect(self._on_debounced_sync)

        self.mdi_area = QMdiArea(self)
        self.mdi_area.setObjectName("mdi_area")
        self.mdi_area.setViewMode(QMdiArea.ViewMode.SubWindowView)
        self.setCentralWidget(self.mdi_area)

        self._init_docks()
        self._init_actions_and_menus()
        self._init_ai_coach()
        self._update_fit_actions()
        self.statusBar().showMessage("Ready")

    # ------------------------------------------------------------------
    # Properties & Extension Hooks
    # ------------------------------------------------------------------

    @property
    def is_fitting(self) -> bool:
        return bool(
            self._worker is not None and (self._worker.isRunning() or self._worker_busy)
        )

    @property
    def is_running(self) -> bool:
        return self.is_fitting

    @property
    def zoomed_range(self) -> tuple[float, float] | None:
        return self._zoomed_range

    def set_zoomed_range(self, bounds: tuple[float, float] | None) -> None:
        self._zoomed_range = bounds

    def register_sync_callback(self, cb: Callable[[ProjectState], None]) -> None:
        if callable(cb) and cb not in self._sync_callbacks:
            self._sync_callbacks.append(cb)

    def register_iteration_callback(self, cb: Callable[[IterationEvent], None]) -> None:
        if callable(cb) and cb not in self._iteration_callbacks:
            self._iteration_callbacks.append(cb)

    def register_result_callback(self, cb: Callable[[RefinementResult], None]) -> None:
        if callable(cb) and cb not in self._result_callbacks:
            self._result_callbacks.append(cb)

    def register_error_callback(self, cb: Callable[[str], None]) -> None:
        if callable(cb) and cb not in self._error_callbacks:
            self._error_callbacks.append(cb)

    def _init_ai_coach(self) -> None:
        try:
            from crystra.ai.dock_widget import attach_ai_coach

            attach_ai_coach(self)
        except Exception as exc:
            self._log_warning(f"AI Coach dock unavailable: {exc}")

    def open_mdi_widget(self, key: str, title: str, widget: QWidget) -> QMdiSubWindow:
        """Show or focus an MDI subwindow keyed by `key`."""
        existing = self._subwindows.get(key)
        if existing is not None and existing in self.mdi_area.subWindowList():
            if existing.widget() is not widget:
                existing.setWidget(widget)
            existing.setWindowTitle(title)
            widget.show()
            existing.show()
            self.mdi_area.setActiveSubWindow(existing)
            return existing

        sub = QMdiSubWindow()
        sub.setObjectName(f"subwin_{key}")
        sub.setWindowTitle(title)
        sub.setWidget(widget)
        sub.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.mdi_area.addSubWindow(sub)
        self._subwindows[key] = sub
        self._extension_views[key] = widget
        widget.show()
        sub.show()
        self.mdi_area.setActiveSubWindow(sub)
        return sub

    def register_dock(
        self,
        key: str,
        title: str,
        widget: QWidget,
        area: Qt.DockWidgetArea = Qt.DockWidgetArea.LeftDockWidgetArea,
    ) -> QDockWidget:
        dock = self._docks.get(key)
        if dock is None:
            dock = QDockWidget(title, self)
            dock.setObjectName(f"{key}_dock")
            self.addDockWidget(area, dock)
            self._docks[key] = dock
        dock.setWindowTitle(title)
        dock.setWidget(widget)
        dock.show()
        dock.raise_()
        self._extension_views[key] = widget
        return dock

    def set_inp_editor_widget(self, editor: QPlainTextEdit) -> None:
        """Replace the `.inp` editor widget (extension hook for M6.2 syntax editor)."""
        current_text = self.inp_editor.toPlainText()
        try:
            self.inp_editor.textChanged.disconnect(self._on_editor_text_changed)
        except (TypeError, RuntimeError):
            pass
        editor.setObjectName("inp_editor")
        editor.setReadOnly(False)
        self._updating_editor = True
        try:
            editor.setPlainText(current_text)
        finally:
            self._updating_editor = False
        if hasattr(self, "inp_editor_panel"):
            self.inp_editor_panel.replace_editor(editor)
        else:
            self.inp_editor_dock.setWidget(editor)
        self.inp_editor = editor
        self.inp_editor.textChanged.connect(self._on_editor_text_changed)

    # ------------------------------------------------------------------
    # Dock & Menu Setup
    # ------------------------------------------------------------------

    def _init_docks(self) -> None:
        # 1. INP Editor dock (M6.2 syntax-highlighted editor + M8.5 Send & Run toolbar)
        self.inp_editor_panel = InpEditorPanel(self)
        self.inp_editor = self.inp_editor_panel.editor
        self.btn_send_and_run = self.inp_editor_panel.btn_send_and_run
        self.inp_editor_panel.send_run_requested.connect(self.send_and_run)
        self.inp_editor.textChanged.connect(self._on_editor_text_changed)

        self.inp_editor_dock = QDockWidget("INP Editor", self)
        self.inp_editor_dock.setObjectName("inp_editor_dock")
        self.inp_editor_dock.setWidget(self.inp_editor_panel)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.inp_editor_dock)
        self._docks["inp_editor"] = self.inp_editor_dock

        # 2. Parameters Window (M6.2 TreeView + editable/sortable TableView)
        self.parameters_panel = QWidget(self)
        self.parameters_panel.setObjectName("parameters_panel")
        param_layout = QVBoxLayout(self.parameters_panel)
        param_layout.setContentsMargins(4, 4, 4, 4)

        param_splitter = QSplitter(Qt.Orientation.Vertical, self.parameters_panel)
        self.param_tree_panel = ParameterTreePanel(param_splitter)
        self.param_grid_panel = ParameterGridPanel(param_splitter)
        param_splitter.addWidget(self.param_tree_panel)
        param_splitter.addWidget(self.param_grid_panel)
        param_splitter.setSizes([260, 260])
        param_layout.addWidget(param_splitter)

        self.param_tree_panel.visibility_changed.connect(self._on_tree_visibility_changed)
        self.param_grid_panel.set_apply_handlers(
            self._on_grid_value_edited,
            self._on_grid_refine_edited,
        )
        self.param_grid_panel.edit_rejected.connect(self._log_warning)

        self.open_mdi_widget("parameters", "Parameters Window", self.parameters_panel)

        # 3. Interactive Visualization MDI widgets (M6.3)
        self.scan_plot = ScanPlotWidget(self)
        self.scan_plot.hkl_clicked.connect(lambda _p, info: self._log_info(info))
        self.scan_plot.zoom_range_changed.connect(self._on_scan_zoom_range_changed)
        self.scan_plot.cum_chi2_toggled.connect(self._on_scan_cum_chi2_toggled)
        self.open_mdi_widget("scan_window", "Scan Window", self.scan_plot)

        self.waterfall_plot = WaterfallPlotWidget(self)
        self.corr_widget = CorrelationMatrixWidget(self)
        self.weight_pie_widget = WeightPieWidget(self)

        # 3b. OpenGL 3D viewers (M6.4) — kept unparented until open_mdi_widget()
        # so MainWindow.show() avoids eager OpenGL RHI init when 3D views are unused.
        self.structure_3d_panel = Structure3DPanel()
        self.normals_panel = NormalsPanel()
        self.surface_3d_panel = Surface3DPanel()

        for panel in (
            self.waterfall_plot,
            self.corr_widget,
            self.weight_pie_widget,
            self.structure_3d_panel,
            self.normals_panel,
            self.surface_3d_panel,
        ):
            panel.hide()

        # 4. Fit Control dock (M6.3 FitControlPanel preserving MainWindow label/log aliases)
        self.fit_panel = FitControlPanel(self)
        self.rwp_label = self.fit_panel.rwp_label
        self.rp_label = self.fit_panel.rp_label
        self.rexp_label = self.fit_panel.rexp_label
        self.gof_label = self.fit_panel.gof_label
        self.iter_label = self.fit_panel.iter_label
        self.console_log = self.fit_panel.console_log
        self.btn_run = self.fit_panel.btn_run
        self.btn_step = self.fit_panel.btn_step
        self.btn_pause = self.fit_panel.btn_pause
        self.btn_stop = self.fit_panel.btn_stop
        self.btn_break = self.fit_panel.btn_break

        self.fit_panel.run_requested.connect(self.run_fit)
        self.fit_panel.step_requested.connect(self.step_fit)
        self.fit_panel.pause_requested.connect(self.pause_fit)
        self.fit_panel.stop_requested.connect(self.stop_fit)
        self.fit_panel.break_cycle_requested.connect(self.break_cycle)
        self.fit_panel.fit_zoomed_requested.connect(self.fit_zoomed_region)
        self.fit_panel.animate_changed.connect(self._on_animate_changed)

        self.fit_dock = QDockWidget("Fit Control", self)
        self.fit_dock.setObjectName("fit_dock")
        self.fit_dock.setWidget(self.fit_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.fit_dock)
        self._docks["fit_window"] = self.fit_dock

        # 5. Output / Log console mirror dock
        self.output_log_mirror = QPlainTextEdit(self)
        self.output_log_mirror.setObjectName("output_log_mirror")
        self.output_log_mirror.setReadOnly(True)
        self.output_log_mirror.setMaximumBlockCount(1000)

        self.console_dock = QDockWidget("Output Log", self)
        self.console_dock.setObjectName("console_dock")
        self.console_dock.setWidget(self.output_log_mirror)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.console_dock)
        self._docks["console_log"] = self.console_dock

    def _make_action(
        self,
        text: str,
        slot: Callable[..., Any],
        *,
        object_name: str,
        checkable: bool = False,
    ) -> QAction:
        act = QAction(text, self)
        act.setObjectName(object_name)
        act.setCheckable(checkable)
        act.triggered.connect(slot)
        return act

    def _init_actions_and_menus(self) -> None:
        mbar = self.menuBar()

        # 1. File
        self.menu_file = mbar.addMenu("&File")
        self.action_new_project = self._make_action(
            "New Project", self._on_new_project, object_name="action_new_project"
        )
        self.action_new_run_wizard = self._make_action(
            "New Run Wizard", self._on_new_run_wizard, object_name="action_new_run_wizard"
        )
        self.action_open_inp = self._make_action(
            "Open INP", self._on_open_inp, object_name="action_open_inp"
        )
        self.action_save_inp = self._make_action(
            "Save INP", self._on_save_inp, object_name="action_save_inp"
        )
        self.action_import_cif = self._make_action(
            "Import CIF", self._on_import_cif, object_name="action_import_cif"
        )
        self.action_cif_wizard = self._make_action(
            "CIF Import Wizard", self._on_cif_import_wizard, object_name="action_cif_wizard"
        )
        self.action_load_scan = self._make_action(
            "Load Scan", self._on_load_scan, object_name="action_load_scan"
        )
        self.action_export_svg = self._make_action(
            "Export SVG", self._on_export_svg, object_name="action_export_svg"
        )
        self.action_export_pdf = self._make_action(
            "Export PDF", self._on_export_pdf, object_name="action_export_pdf"
        )
        self.action_export_png = self._make_action(
            "Export PNG", self._on_export_png, object_name="action_export_png"
        )
        self.action_export_docx = self._make_action(
            "Export DOCX", self._on_export_docx, object_name="action_export_docx"
        )
        self.action_export_csv = self._make_action(
            "Export CSV", self._on_export_csv, object_name="action_export_csv"
        )
        self.action_export_cif = self._make_action(
            "Export CIF", self._on_export_cif, object_name="action_export_cif"
        )
        self.action_export_fcf = self._make_action(
            "Export FCF", self._on_export_fcf, object_name="action_export_fcf"
        )
        self.action_exit = self._make_action(
            "Exit", self._on_exit, object_name="action_exit"
        )

        for act in (
            self.action_new_project,
            self.action_new_run_wizard,
            self.action_open_inp,
            self.action_save_inp,
            self.action_import_cif,
            self.action_cif_wizard,
            self.action_load_scan,
        ):
            self.menu_file.addAction(act)

        # Categorized bundled examples submenu for zero-CLI desktop users (10 categories · 37 examples)
        self.menu_examples = self.menu_file.addMenu("Open Example")
        example_catalog = (
            ("01 Rietveld", (
                ("Corundum FPA (alpha-Al2O3)", "01_rietveld/corundum_fpa/corundum_fpa.inp"),
                ("Quartz TCHZ (alpha-SiO2)", "01_rietveld/quartz_tchz/quartz_tchz.inp"),
                ("Preferred Orientation (Brucite MD)", "01_rietveld/preferred_orientation_brucite/brucite_po.inp"),
                ("Synchrotron Capillary + muR (CeO2)", "01_rietveld/synchrotron_capillary_ceo2/ceo2_synchrotron.inp"),
                ("Parametric Multi-T Thermal Expansion (SrTiO3)", "01_rietveld/parametric_thermal_expansion/srtio3_parametric.inp"),
            )),
            ("02 Quantitative QPA", (
                ("3-Phase QPA (Al2O3 + TiO2 + ZrSiO4)", "02_quantitative_qpa/multiphase_qpa/multiphase_quant.inp"),
                ("Internal-Standard Amorphous QPA", "02_quantitative_qpa/amorphous_internal_standard/amorphous_qpa.inp"),
                ("External-Standard K-Factor QPA", "02_quantitative_qpa/external_standard_kfactor/kfactor_qpa.inp"),
            )),
            ("03 Pawley, Le Bail & Peaks", (
                ("Corundum Pawley (hkl_Is)", "03_pawley_lebail/corundum_pawley/corundum_pawley.inp"),
                ("Rutile Le Bail Extraction", "03_pawley_lebail/rutile_lebail/rutile_lebail.inp"),
                ("Single-Peak Fitting (xo_Is Triplet)", "03_pawley_lebail/single_peak_fitting/single_peak_fitting.inp"),
            )),
            ("04 Microstructure & WPPM", (
                ("Nanocrystalline CeO2 Size-Strain", "04_microstructure_wppm/nanocrystalline_ceo2/ceo2_size_strain.inp"),
                ("WPPM Lognormal Spheres (CeO2)", "04_microstructure_wppm/wppm_lognormal_spheres/ceo2_wppm.inp"),
                ("Anisotropic Microstrain (Stephens)", "04_microstructure_wppm/anisotropic_stephens_strain/rutile_stephens.inp"),
            )),
            ("05 Indexing & Single Crystal", (
                ("Silicon LSI Powder Indexing (Cubic)", "05_indexing_single_crystal/silicon_indexing/silicon_indexing.inp"),
                ("Rutile LSI Powder Indexing (Tetragonal)", "05_indexing_single_crystal/tetragonal_rutile_indexing/rutile_indexing.inp"),
                ("Corundum Single-Crystal HKLF4", "05_indexing_single_crystal/corundum_single_crystal/corundum_sc.inp"),
                ("Single-Crystal Anisotropic ADPs (Uij)", "05_indexing_single_crystal/single_crystal_aniso_adp/rutile_aniso_adp.inp"),
            )),
            ("06 Structure Solution, SA & Rigid Bodies", (
                ("Simulated Annealing Auto_T (PbSO4 Inorganic)", "06_structure_solution_rigid/sa_auto_t_inorganic/pbso4_sa_auto_t.inp"),
                ("Simulated Annealing Organic Rigid-Body (Z-Matrix)", "06_structure_solution_rigid/sa_rigid_body_molecule/organic_rigid_sa.inp"),
                ("Fast Decompose Simulated Annealing (Quartz)", "06_structure_solution_rigid/sa_decompose_fast/quartz_decompose_sa.inp"),
                ("Simulated Annealing + occ_merge (Rutile)", "06_structure_solution_rigid/sa_occ_merge/rutile_occ_merge_sa.inp"),
                ("Charge Flipping Ab-Initio (Rutile)", "06_structure_solution_rigid/charge_flipping_rutile/rutile_cf.inp"),
                ("Distance Restraints (alpha-Quartz)", "06_structure_solution_rigid/rigid_body_restraints/quartz_restraints.inp"),
                ("Molecular Rigid Body (Z-Matrix)", "06_structure_solution_rigid/molecular_rigid_body/rigid_body_zmatrix.inp"),
                ("Energy Minimization (only_penalties + Anti-Bump)", "06_structure_solution_rigid/energy_min_anti_bump/sio4_energy_min.inp"),
            )),
            ("07 PDF Total Scattering", (
                ("Fluorite CeO2 Real-Space G(r)", "07_pdf_total_scattering/ceo2_pdf_gr/ceo2_pdf.inp"),
                ("Real-Space PDF Simulated Annealing (Rutile)", "07_pdf_total_scattering/pdf_structure_solution_sa/rutile_pdf_sa.inp"),
                ("Nanoparticle PDF Envelope (3.2 nm CeO2)", "07_pdf_total_scattering/pdf_nanoparticle_size/ceo2_nano_pdf.inp"),
            )),
            ("08 Magnetic, Neutron & Laue", (
                ("Neutron TOF Powder (CeO2, 2 Banks)", "08_magnetic_and_tof/neutron_tof_ceo2/ceo2_tof.inp"),
                ("Magnetic Structure (Pnma Antiferromagnet)", "08_magnetic_and_tof/magnetic_antiferromagnet/afm_pnma_magnetic.inp"),
                ("Joint X-Ray + Neutron CW (BaTiO3)", "08_magnetic_and_tof/joint_xray_neutron_rietveld/batio3_joint_xr_nd.inp"),
                ("White-Beam Neutron Laue (.hkl-lam)", "08_magnetic_and_tof/laue_single_crystal/rutile_laue.inp"),
            )),
            ("09 Stacking Faults", (
                ("FCC/HCP Stacking-Fault Disorder", "09_stacking_faults/fcc_hcp_stacking_faults/fcc_sf.inp"),
                ("HCP Deformation Stacking Faults (2H-Co)", "09_stacking_faults/hcp_deformation_faults/hcp_faulted.inp"),
            )),
            ("10 General Fitting & Global Opt", (
                ("General Curve Fitting (fit_obj Raman)", "10_general_fitting/fit_obj_spectroscopy/raman_fit_obj.inp"),
                ("Global Optimization SA (2D Rastrigin)", "10_general_fitting/global_opt_rastrigin_sa/rastrigin_sa.inp"),
            )),
        )
        ex_idx = 0
        for cat_title, items in example_catalog:
            sub_m = self.menu_examples.addMenu(cat_title)
            for label, rel_path in items:
                ex_act = self._make_action(
                    label,
                    lambda _chk=False, rp=rel_path: self._open_bundled_example(rp),
                    object_name=f"action_example_{ex_idx}",
                )
                sub_m.addAction(ex_act)
                ex_idx += 1
        self.menu_file.addSeparator()
        for act in (
            self.action_export_svg,
            self.action_export_pdf,
            self.action_export_png,
            self.action_export_docx,
            self.action_export_csv,
            self.action_export_cif,
            self.action_export_fcf,
        ):
            self.menu_file.addAction(act)
        self.menu_file.addSeparator()
        self.menu_file.addAction(self.action_exit)

        # 2. View
        self.menu_view = mbar.addMenu("&View")
        self.action_scan_window = self._make_action(
            "Scan Window", self._on_view_scan_window, object_name="action_scan_window"
        )
        self.action_parameters_window = self._make_action(
            "Parameters Window", self._on_view_parameters_window, object_name="action_parameters_window"
        )
        self.action_3d_structure = self._make_action(
            "3D Structure", self._on_view_3d_structure, object_name="action_3d_structure"
        )
        self.action_normals_plot = self._make_action(
            "Normals Plot", self._on_view_normals_plot, object_name="action_normals_plot"
        )
        self.action_surface_3d = self._make_action(
            "Electron Cloud / 3D Surface",
            self._on_view_surface_3d,
            object_name="action_surface_3d",
        )
        self.action_cumulative_chi2 = self._make_action(
            "Cumulative Chi2",
            self._on_view_cumulative_chi2,
            object_name="action_cumulative_chi2",
            checkable=True,
        )
        self.action_2d_offset = self._make_action(
            "2D-Offset", self._on_view_2d_offset, object_name="action_2d_offset"
        )
        self.action_corr_matrix = self._make_action(
            "Correlation Matrix", self._on_view_corr_matrix, object_name="action_corr_matrix"
        )
        self.action_weight_pie = self._make_action(
            "Weight% Pie", self._on_view_weight_pie, object_name="action_weight_pie"
        )
        self.action_search_peaks = self._make_action(
            "Search Peaks", self._on_search_peaks, object_name="action_search_peaks"
        )
        self.action_sync_inp = self._make_action(
            "Sync INP", self._on_sync_inp, object_name="action_sync_inp"
        )

        for act in (
            self.action_scan_window,
            self.action_parameters_window,
            self.action_3d_structure,
            self.action_normals_plot,
            self.action_surface_3d,
            self.action_cumulative_chi2,
            self.action_2d_offset,
            self.action_corr_matrix,
            self.action_weight_pie,
            self.action_search_peaks,
            self.action_sync_inp,
        ):
            self.menu_view.addAction(act)

        self.menu_view.addSeparator()
        self.menu_x_scale = self.menu_view.addMenu("X-Axis Scale")
        self.action_x_2theta = self._make_action(
            "2theta", lambda _c=False: self.scan_plot.set_x_scale("2theta"), object_name="action_x_2theta"
        )
        self.action_x_d = self._make_action(
            "d-spacing", lambda _c=False: self.scan_plot.set_x_scale("d-spacing"), object_name="action_x_d"
        )
        self.action_x_q = self._make_action(
            "Q", lambda _c=False: self.scan_plot.set_x_scale("Q"), object_name="action_x_q"
        )
        for act in (self.action_x_2theta, self.action_x_d, self.action_x_q):
            self.menu_x_scale.addAction(act)

        self.menu_y_scale = self.menu_view.addMenu("Y-Axis Scale")
        self.action_y_linear = self._make_action(
            "Linear", lambda _c=False: self.scan_plot.set_y_scale("Linear"), object_name="action_y_linear"
        )
        self.action_y_log = self._make_action(
            "Logarithmic", lambda _c=False: self.scan_plot.set_y_scale("Logarithmic"), object_name="action_y_log"
        )
        self.action_y_sqrt = self._make_action(
            "Square Root", lambda _c=False: self.scan_plot.set_y_scale("Square Root"), object_name="action_y_sqrt"
        )
        for act in (self.action_y_linear, self.action_y_log, self.action_y_sqrt):
            self.menu_y_scale.addAction(act)

        self.menu_y_bounds = self.menu_view.addMenu("Fix Y Bounds")
        self.action_y1_unfix = self._make_action(
            "Fix Y1: Unfix", lambda _c=False: self.scan_plot.set_fix_y1("Unfix"), object_name="action_y1_unfix"
        )
        self.action_y1_zero = self._make_action(
            "Fix Y1: Zero", lambda _c=False: self.scan_plot.set_fix_y1("Zero"), object_name="action_y1_zero"
        )
        self.action_y1_min = self._make_action(
            "Fix Y1: Min Y", lambda _c=False: self.scan_plot.set_fix_y1("Min Y"), object_name="action_y1_min"
        )
        self.action_y2_unfix = self._make_action(
            "Fix Y2: Unfix", lambda _c=False: self.scan_plot.set_fix_y2("Unfix"), object_name="action_y2_unfix"
        )
        self.action_y2_max = self._make_action(
            "Fix Y2: Max Y", lambda _c=False: self.scan_plot.set_fix_y2("Max Y"), object_name="action_y2_max"
        )
        for act in (
            self.action_y1_unfix,
            self.action_y1_zero,
            self.action_y1_min,
            self.action_y2_unfix,
            self.action_y2_max,
        ):
            self.menu_y_bounds.addAction(act)

        self.action_unzoom = self._make_action(
            "Unzoom", lambda _c=False: self.scan_plot.unzoom(), object_name="action_unzoom"
        )
        self.menu_view.addAction(self.action_unzoom)

        # 3. Fit
        self.menu_fit = mbar.addMenu("&Fit")
        self.action_fit_window = self._make_action(
            "Fit Window", self._on_fit_window, object_name="action_fit_window"
        )
        self.action_run_fit = self._make_action(
            "Run Fit", self._on_run_fit, object_name="action_run_fit"
        )
        self.action_run_fit.setShortcut("F6")
        self.action_send_and_run = self._make_action(
            "Send && Run", self._on_send_and_run, object_name="action_send_and_run"
        )
        self.action_fit_zoomed = self._make_action(
            "Fit Zoomed Region", self._on_fit_zoomed, object_name="action_fit_zoomed"
        )
        self.action_step = self._make_action(
            "Step", self._on_step_fit, object_name="action_step"
        )
        self.action_step.setShortcut("F7")
        self.action_pause = self._make_action(
            "Pause", self._on_pause_fit, object_name="action_pause"
        )
        self.action_stop = self._make_action(
            "Stop", self._on_stop_fit, object_name="action_stop"
        )
        self.action_stop.setShortcut("F8")
        self.action_break_cycle = self._make_action(
            "Break Cycle", self._on_break_cycle, object_name="action_break_cycle"
        )

        for act in (
            self.action_fit_window,
            self.action_run_fit,
            self.action_send_and_run,
            self.action_fit_zoomed,
            self.action_step,
            self.action_pause,
            self.action_stop,
            self.action_break_cycle,
        ):
            self.menu_fit.addAction(act)

        # 4. Launch
        self.menu_launch = mbar.addMenu("&Launch")
        self.action_launch_kernel = self._make_action(
            "Launch Kernel", self._on_run_fit, object_name="action_launch_kernel"
        )
        self.action_edit_inp = self._make_action(
            "Edit INP", self._on_edit_inp, object_name="action_edit_inp"
        )
        self.action_edit_out = self._make_action(
            "Edit OUT", self._on_edit_out, object_name="action_edit_out"
        )
        for act in (
            self.action_launch_kernel,
            self.action_edit_inp,
            self.action_edit_out,
        ):
            self.menu_launch.addAction(act)

        # 5. Tools
        self.menu_tools = mbar.addMenu("&Tools")
        self.action_rigid_body_editor = self._make_action(
            "Rigid-Body Editor", self._on_rigid_body_editor, object_name="action_rigid_body_editor"
        )
        self.menu_tools.addAction(self.action_rigid_body_editor)

        # 6. Window
        self.menu_window = mbar.addMenu("&Window")
        self.action_show_tabs = self._make_action(
            "Show Tabs", self._on_show_tabs, object_name="action_show_tabs", checkable=True
        )
        self.action_tile = self._make_action(
            "Tile", self._on_tile, object_name="action_tile"
        )
        self.action_cascade = self._make_action(
            "Cascade", self._on_cascade, object_name="action_cascade"
        )
        for act in (self.action_show_tabs, self.action_tile, self.action_cascade):
            self.menu_window.addAction(act)

        # 7. Help
        self.menu_help = mbar.addMenu("&Help")
        self.action_about = self._make_action(
            "About", self._on_about, object_name="action_about"
        )
        self.menu_help.addAction(self.action_about)

    # ------------------------------------------------------------------
    # Logging & State Helpers
    # ------------------------------------------------------------------

    def _log_info(self, message: str) -> None:
        self.console_log.appendPlainText(message)
        if hasattr(self, "output_log_mirror"):
            self.output_log_mirror.appendPlainText(message)
        self.statusBar().showMessage(message)

    def _log_warning(self, message: str) -> None:
        line = f"[WARN] {message}"
        self.console_log.appendPlainText(line)
        if hasattr(self, "output_log_mirror"):
            self.output_log_mirror.appendPlainText(line)
        self.statusBar().showMessage(message)

    def _log_error(self, message: str) -> None:
        self.state.last_error = message
        line = f"[ERROR] {message}"
        self.console_log.appendPlainText(line)
        if hasattr(self, "output_log_mirror"):
            self.output_log_mirror.appendPlainText(line)
        self.statusBar().showMessage(message)
        for cb in list(self._error_callbacks):
            try:
                cb(message)
            except Exception:
                pass

    def _on_editor_text_changed(self) -> None:
        if getattr(self, "_is_closing", False):
            return
        hl = getattr(self.inp_editor, "highlighter", None)
        if getattr(hl, "is_rehighlighting", False):
            return
        if not self._updating_editor:
            self._fresh_parsed = None
            self.state.inp_text = self.inp_editor.toPlainText()
            self._sync_timer.start()
        self._update_fit_actions()

    def _on_debounced_sync(self) -> None:
        if getattr(self, "_is_closing", False):
            return
        self.sync_inp_to_ui()

    def _refresh_parameter_views(self) -> None:
        if hasattr(self, "param_tree_panel"):
            self.param_tree_panel.set_document(self.state.doc)
        if hasattr(self, "param_grid_panel"):
            self.param_grid_panel.set_document(self.state.doc)

    def _on_tree_visibility_changed(self, key: str, visible: bool) -> None:
        self._phase_visibility[key] = visible
        if hasattr(self, "scan_plot"):
            self.scan_plot.set_phase_visibility(key, visible)

    def _on_grid_value_edited(self, pdef: ParamDef, new_val_str: str) -> bool:
        doc = self.state.doc
        if doc is None:
            return False
        try:
            new_text = apply_param_edit_to_text(
                self.inp_editor.toPlainText(),
                doc,
                pdef,
                new_value_str=new_val_str,
            )
        except Exception as exc:
            self._log_warning(f"Could not sync parameter '{pdef.keyword}' to editor: {exc}")
            self._refresh_parameter_views()
            return False
        _, new_doc, parse_err = parse_inp_text(new_text, inp_path=self.state.current_inp_path)
        if parse_err is not None or new_doc is None:
            self._log_warning(
                f"Rejected parameter edit for '{pdef.keyword}': {parse_err or 'Invalid INP syntax'}"
            )
            self._refresh_parameter_views()
            return False
        return self.set_inp_text_and_sync(new_text)

    def _on_grid_refine_edited(self, pdef: ParamDef, new_flag: str) -> bool:
        doc = self.state.doc
        if doc is None:
            return False
        try:
            new_text = apply_param_edit_to_text(
                self.inp_editor.toPlainText(),
                doc,
                pdef,
                new_refine=new_flag,
            )
        except Exception as exc:
            self._log_warning(f"Could not update refine flag for '{pdef.keyword}': {exc}")
            self._refresh_parameter_views()
            return False
        _, new_doc, parse_err = parse_inp_text(new_text, inp_path=self.state.current_inp_path)
        if parse_err is not None or new_doc is None:
            self._log_warning(
                f"Rejected refine flag update for '{pdef.keyword}': {parse_err or 'Invalid INP syntax'}"
            )
            self._refresh_parameter_views()
            return False
        return self.set_inp_text_and_sync(new_text)

    def _update_fit_actions(self) -> None:
        if self.state.doc is not None:
            has_inp = True
        elif self.state.inp_text:
            has_inp = bool(self.state.inp_text.strip())
        elif self.inp_editor.document().isEmpty():
            has_inp = False
        else:
            has_inp = bool(self.inp_editor.toPlainText().strip())
        running = self.is_fitting
        paused = bool(self._worker is not None and self._worker.session.is_paused)

        can_start_or_resume = has_inp and ((not running) or paused)
        self.action_run_fit.setEnabled(can_start_or_resume)
        self.action_launch_kernel.setEnabled(can_start_or_resume)
        if hasattr(self, "action_send_and_run"):
            self.action_send_and_run.setEnabled(has_inp and not running)
        if hasattr(self, "btn_send_and_run"):
            self.btn_send_and_run.setEnabled(has_inp and not running)
        self.action_fit_zoomed.setEnabled(can_start_or_resume and not running)
        self.action_step.setEnabled(can_start_or_resume)
        self.action_pause.setEnabled(running and not paused)
        self.action_stop.setEnabled(running)
        self.action_break_cycle.setEnabled(running)

        self.fit_panel.set_button_states(
            can_start_or_resume=can_start_or_resume,
            running=running,
            paused=paused,
        )

    # ------------------------------------------------------------------
    # Public Project & Refinement API (NEVER wired directly to triggered)
    # ------------------------------------------------------------------

    def _infer_wavelength(self) -> float | None:
        doc = self.state.doc
        if doc is not None:
            for ch in doc.root.children:
                if isinstance(ch, LamNode) and ch.lines:
                    for line in ch.lines:
                        lo_p = line.get("lo") if isinstance(line, dict) else getattr(line, "lo", None)
                        if isinstance(lo_p, ParamDef):
                            return float(lo_p.initial_value)
                        if isinstance(lo_p, (int, float)):
                            return float(lo_p)
            for node in doc.root.iter_subtree():
                if isinstance(node, LamNode) and node.lines:
                    for line in node.lines:
                        lo_p = line.get("lo") if isinstance(line, dict) else getattr(line, "lo", None)
                        if isinstance(lo_p, ParamDef):
                            return float(lo_p.initial_value)
                        if isinstance(lo_p, (int, float)):
                            return float(lo_p)
        for sc in self.state.loaded_scans:
            if sc.pattern is not None and sc.pattern.wavelength:
                return float(sc.pattern.wavelength)
        return None

    def _notify_sync_callbacks(self) -> None:
        self._refresh_parameter_views()
        if hasattr(self, "scan_plot") and self.state.last_result is None:
            self.scan_plot.update_from_scans(
                self.state.loaded_scans,
                wavelength=self._infer_wavelength(),
            )
        if hasattr(self, "waterfall_plot") and self.waterfall_plot.isVisible():
            self.waterfall_plot.update_from_state(
                self.state.loaded_scans,
                self.state.last_result,
            )
        if hasattr(self, "structure_3d_panel"):
            self.structure_3d_panel.update_from_state(
                self.state.doc,
                self.state.last_result,
            )
        if hasattr(self, "normals_panel"):
            self.normals_panel.update_from_state(
                self.state.doc,
                self.state.last_result,
            )
        if hasattr(self, "surface_3d_panel") and self.surface_3d_panel.isVisible():
            self.surface_3d_panel.update_from_state(
                self.state.loaded_scans,
                self.state.last_result,
            )
        for cb in self._sync_callbacks:
            try:
                cb(self.state)
            except Exception:
                pass

    def set_inp_text_and_sync(self, text: str) -> bool:
        """Replace editor text programmatically without re-entrant debounce, then sync."""
        if self._sync_timer.isActive():
            self._sync_timer.stop()
        self._updating_editor = True
        try:
            self.inp_editor.setPlainText(text)
        finally:
            self._updating_editor = False
        self.state.inp_text = text
        return self.sync_inp_to_ui(_text=text)

    def insert_str_block(self, block_text: str, *, label: str = "block") -> bool:
        """Append a standalone block (e.g. `str`, `xo_Is`, `rigid`) into `.inp` editor & sync."""
        existing = self.inp_editor.toPlainText()
        if existing.strip():
            sep = "\n" if existing.endswith("\n") else "\n\n"
            new_text = existing + sep + block_text
        else:
            new_text = block_text
        ok = self.set_inp_text_and_sync(new_text)
        self._log_info(f"Inserted {label}.")
        return ok

    def new_project(self) -> None:
        if self._sync_timer.isActive():
            self._sync_timer.stop()
        if self.is_fitting:
            self.stop_fit()
        if self._worker is not None:
            self._worker.clear_pending_frame()
        self._disconnect_worker_signals(self._worker)
        self._worker_busy = False
        self._worker = None
        self._run_source_text = None
        self._run_doc = None
        self._run_inp_path = None
        self._fresh_parsed = None
        self.state = ProjectState()
        self._scans_from_doc = False
        self._zoomed_range = None
        self._updating_editor = True
        try:
            self.inp_editor.setPlainText("")
        finally:
            self._updating_editor = False
        self.inp_editor.document().setModified(False)
        if hasattr(self, "inp_editor_panel"):
            self.inp_editor_panel.set_file_path(None)
        if isinstance(self.inp_editor, InpCodeEditor):
            self.inp_editor.set_error_line(None)
        self.fit_panel.reset()
        self.scan_plot.update_from_scans([])
        self.scan_plot.update_from_result(None)
        self.waterfall_plot.update_from_state([], None)
        self.corr_widget.update_from_result(None)
        self.weight_pie_widget.update_from_result(None)
        self._notify_sync_callbacks()
        self._log_info("Created new project.")
        self._update_fit_actions()

    def load_inp(self, path: str | Path) -> bool:
        if self._sync_timer.isActive():
            self._sync_timer.stop()
        try:
            p = Path(path)
            if not p.is_file():
                self._log_error(f"INP file not found: {p}")
                return False
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            self._log_error(f"Failed to read INP file {path}: {exc}")
            return False

        if self.is_fitting:
            self.stop_fit()
        if self._worker is not None:
            self._worker.clear_pending_frame()
        self._disconnect_worker_signals(self._worker)
        self._worker_busy = False
        self._worker = None
        self._run_source_text = None
        self._run_doc = None
        self._run_inp_path = None
        self._fresh_parsed = None

        self.state.current_inp_path = p
        self.state.inp_text = text
        self.state.loaded_scans = []
        self._scans_from_doc = False
        self._zoomed_range = None
        self.state.last_result = None
        self.state.rwp_history.clear()
        self.fit_panel.reset()
        self.corr_widget.update_from_result(None)
        self.weight_pie_widget.update_from_result(None)

        self._updating_editor = True
        try:
            self.inp_editor.setPlainText(text)
        finally:
            self._updating_editor = False
        self.inp_editor.document().setModified(False)
        if hasattr(self, "inp_editor_panel"):
            self.inp_editor_panel.set_file_path(p)

        ok = self.sync_inp_to_ui(_text=text)
        if ok:
            self._log_info(f"Loaded INP: {p}")
        return ok

    def save_inp(self, path: str | Path | None = None) -> bool:
        target = Path(path) if path is not None else self.state.current_inp_path
        if target is None:
            self._log_error("Cannot save INP: no target path specified.")
            return False
        text = self.inp_editor.toPlainText()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        except Exception as exc:
            self._log_error(f"Failed to save INP to {target}: {exc}")
            return False

        self.state.current_inp_path = target
        self.state.inp_text = text
        self.inp_editor.document().setModified(False)
        if hasattr(self, "inp_editor_panel"):
            self.inp_editor_panel.set_file_path(target)
        self._log_info(f"Saved INP: {target}")
        return True

    def load_scan(self, path: str | Path) -> bool:
        try:
            p = Path(path)
            if not p.is_file():
                self._log_error(f"Scan file not found: {p}")
                return False
            scans = load_scan_file(p)
            valid = [s for s in scans if s.pattern is not None]
            if not valid:
                err_detail = scans[0].error if scans else "Unknown scan error"
                self._log_error(f"Failed to load scan {p}: {err_detail}")
                return False
            self.state.loaded_scans = scans
            self._scans_from_doc = False
            self.state.last_result = None
            total_pts = sum(len(s.pattern) for s in valid if s.pattern is not None)
            self._log_info(f"Loaded scan {p.name} ({len(valid)} range(s), {total_pts} points).")
            self._notify_sync_callbacks()
            return True
        except Exception as exc:
            self._log_error(f"Failed to load scan {path}: {exc}")
            return False

    def import_cif(self, path: str | Path) -> bool:
        try:
            p = Path(path)
            if not p.is_file():
                self._log_error(f"CIF file not found: {p}")
                return False
            cif_model = read_cif(p)
            str_block = cif_to_str_ast(cif_model)
        except Exception as exc:
            self._log_error(f"Invalid CIF file {path}: {exc}")
            return False

        existing = self.inp_editor.toPlainText()
        if existing.strip():
            sep = "\n" if existing.endswith("\n") else "\n\n"
            new_text = existing + sep + str_block
        else:
            new_text = str_block

        self.set_inp_text_and_sync(new_text)
        self._log_info(f"Imported CIF: {Path(path).name}")
        return True

    def sync_inp_to_ui(self, *, _text: str | None = None) -> bool:
        if self._sync_timer.isActive():
            self._sync_timer.stop()
        text = _text if _text is not None else self.inp_editor.toPlainText()
        self.state.inp_text = text
        if not text.strip():
            self._fresh_parsed = None
            self.state.preprocessed = None
            self.state.doc = None
            self.state.last_error = None
            if isinstance(self.inp_editor, InpCodeEditor):
                self.inp_editor.set_error_line(None)
            if self._scans_from_doc:
                self.state.loaded_scans = []
                self._scans_from_doc = False
            self._notify_sync_callbacks()
            self._update_fit_actions()
            return True

        prep, doc, err = parse_inp_text(text, inp_path=self.state.current_inp_path)
        if err is not None or doc is None:
            self._fresh_parsed = None
            self.state.preprocessed = None
            self.state.doc = None
            if isinstance(self.inp_editor, InpCodeEditor):
                m_line = re.search(r":(\d+):", err or "") or re.search(
                    r"\bline\s+(\d+)\b", err or "", re.IGNORECASE
                )
                self.inp_editor.set_error_line(int(m_line.group(1)) if m_line else None)
            self._log_error(f"INP parse error: {err or 'Unknown error'}")
            self._notify_sync_callbacks()
            self._update_fit_actions()
            return False

        if isinstance(self.inp_editor, InpCodeEditor):
            self.inp_editor.set_error_line(None)
        self.state.preprocessed = prep
        self.state.doc = doc
        self.state.last_error = None
        self._fresh_parsed = (text, self.state.current_inp_path, prep, doc)

        base_dir = (
            self.state.current_inp_path.parent
            if self.state.current_inp_path is not None
            else Path.cwd()
        )
        if doc.xdds:
            scans = load_scans_from_doc(doc, base_dir=base_dir)
            self.state.loaded_scans = scans
            self._scans_from_doc = True
            for s in scans:
                if s.error:
                    self._log_warning(f"Scan warning ({s.filename} range {s.range_idx}): {s.error}")
        elif self._scans_from_doc:
            self.state.loaded_scans = []
            self._scans_from_doc = False

        self._notify_sync_callbacks()
        self._update_fit_actions()
        return True

    def _start_worker(
        self,
        *,
        start_paused_step: bool,
        zoomed_range: Any = _UNSET_ZOOM,
    ) -> None:
        if self._sync_timer.isActive():
            self._sync_timer.stop()
        text = self.inp_editor.toPlainText()
        if not text.strip():
            self._log_warning("No .inp loaded; cannot start refinement.")
            self._update_fit_actions()
            return

        cached = self._fresh_parsed
        self._fresh_parsed = None
        if (
            cached is not None
            and cached[0] == text
            and cached[1] == self.state.current_inp_path
        ):
            prep, doc, err = cached[2], cached[3], None
        else:
            prep, doc, err = parse_inp_text(text, inp_path=self.state.current_inp_path)
        if err is not None or doc is None:
            self.state.preprocessed = None
            self.state.doc = None
            self._log_error(f"Cannot run fit — INP parse error: {err or 'Unknown error'}")
            self._update_fit_actions()
            return

        self.state.preprocessed = prep
        self.state.doc = doc
        self.state.inp_text = text
        self.state.last_error = None
        self.state.rwp_history.clear()
        self.fit_panel.reset()

        if self.state.current_inp_path is not None:
            base_dir: Path | None = self.state.current_inp_path.parent
            out_path: Path | None = self.state.current_inp_path.with_suffix(".out")
        else:
            base_dir = Path.cwd()
            out_path = None

        effective_zoom = self._zoomed_range if zoomed_range is _UNSET_ZOOM else zoomed_range
        self._run_source_text = text
        self._run_doc = doc
        self._run_inp_path = self.state.current_inp_path
        self._disconnect_worker_signals(self._worker)
        worker = RefinementWorker(
            doc,
            base_dir=base_dir,
            out_path=out_path,
            original_text=text,
            start_paused_step=start_paused_step,
            zoomed_range=effective_zoom,
            write_outputs=(out_path is not None),
            animate_enabled=self.fit_panel.chk_animate.isChecked(),
            parent=self,
        )
        worker.iteration_updated.connect(self._on_worker_iteration)
        worker.telemetry_ready.connect(
            self._on_worker_telemetry, Qt.ConnectionType.QueuedConnection
        )
        worker.fit_frame_ready.connect(
            self._on_worker_fit_frame, Qt.ConnectionType.QueuedConnection
        )
        worker.finished_ok.connect(self._on_worker_finished_ok)
        worker.failed.connect(self._on_worker_failed)
        worker.log_message.connect(self._on_worker_log_message)
        worker.finished.connect(self._on_worker_thread_finished)

        self._worker = worker
        self._worker_busy = True
        self._stopping_gracefully = False
        self._update_fit_actions()
        worker.start()

    def send_and_run(self) -> bool:
        """Silently save linked `.inp` (if any), parse to Parameters Window, and run refinement."""
        if self.is_fitting:
            self._log_warning("Refinement is already running; stop it before Send & Run.")
            return False
        if self._sync_timer.isActive():
            self._sync_timer.stop()
        text = self.inp_editor.toPlainText()
        if not text.strip():
            self._log_warning("No .inp loaded; cannot Send & Run.")
            self._update_fit_actions()
            return False

        cached = self._fresh_parsed
        already_synced = (
            cached is not None
            and cached[0] == text
            and cached[1] == self.state.current_inp_path
            and self.state.doc is cached[3]
        )
        if not already_synced and not self.sync_inp_to_ui():
            return False

        if self.state.current_inp_path is not None:
            target = self.state.current_inp_path
            needs_disk_write = bool(self.inp_editor.document().isModified())
            if not needs_disk_write:
                try:
                    if not target.is_file():
                        needs_disk_write = True
                    else:
                        disk_norm = target.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
                        needs_disk_write = (disk_norm != text)
                except OSError:
                    needs_disk_write = True
            if needs_disk_write:
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(text, encoding="utf-8")
                    self.inp_editor.document().setModified(False)
                except OSError as exc:
                    self._log_error(f"Failed to auto-save INP before Send & Run ({target}): {exc}")
                    return False

        if hasattr(self, "inp_editor_panel"):
            self.inp_editor_panel.set_file_path(self.state.current_inp_path)

        self._start_worker(start_paused_step=False)
        return self.is_fitting

    def run_fit(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            if self._worker.session.is_paused:
                self._worker.resume()
                self._log_info("Resumed refinement.")
                self._update_fit_actions()
                return
            self._log_info("Refinement is already running.")
            return
        self._start_worker(start_paused_step=False)

    def fit_zoomed_region(self) -> None:
        """Refine using the active ScanPlotWidget QuickZoom region (if zoomed)."""
        if self._worker is not None and self._worker.isRunning():
            if self._worker.session.is_paused:
                self._worker.resume()
                self._log_info("Resumed refinement.")
                self._update_fit_actions()
                return
            self._log_info("Refinement is already running.")
            return
        zr = self.scan_plot.get_zoomed_range()
        self._start_worker(start_paused_step=False, zoomed_range=zr)

    def step_fit(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.step()
            self._log_info("Stepping 1 iteration.")
            self._update_fit_actions()
            return
        self._start_worker(start_paused_step=True)

    def pause_fit(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.pause()
            self._log_info("Paused refinement.")
            self._update_fit_actions()
        else:
            self._log_warning("No active refinement to pause.")

    def _retire_worker(self, worker: RefinementWorker | None, *, wait_ms: int = 1500) -> None:
        if worker is None:
            return
        worker.clear_pending_frame()
        worker.clear_pending_telemetry()
        if worker.isRunning():
            worker.stop(keep_best=False)
            worker.wait(wait_ms)
        self._disconnect_worker_signals(worker)
        if worker.isRunning():
            if worker not in self._retiring_workers:
                self._retiring_workers.append(worker)
                worker.finished.connect(
                    lambda w=worker: self._on_retiring_worker_finished(w)
                )
        else:
            if getattr(self, "_is_closing", False) and hasattr(worker, "_session"):
                worker._session = None
            worker.deleteLater()

    def _on_retiring_worker_finished(self, worker: RefinementWorker) -> None:
        try:
            self._retiring_workers.remove(worker)
        except ValueError:
            pass
        if getattr(self, "_is_closing", False) and hasattr(worker, "_session"):
            worker._session = None
        try:
            worker.deleteLater()
        except RuntimeError:
            pass

    def stop_fit(self) -> None:
        if self._worker is not None and (self._worker.isRunning() or self._worker_busy):
            if not getattr(self, "_stopping_gracefully", False) and self._worker.isRunning():
                self._stopping_gracefully = True
                self._worker.stop(keep_best=True)
                self._log_info("Stopping refinement (keeping best solution found so far)...")
                self._update_fit_actions()
                return
            w = self._worker
            self._worker = None
            self._worker_busy = False
            self._stopping_gracefully = False
            self._retire_worker(w, wait_ms=1500)
            self.scan_plot.end_live_fit()
            self._log_info("Stopped refinement.")
        else:
            self._log_info("No active refinement to stop.")
        self._update_fit_actions()

    def break_cycle(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.break_cycle()
            self._log_info("Requested cycle break.")
        else:
            self._log_warning("No active refinement to break cycle.")

    # ------------------------------------------------------------------
    # Worker Signal Handlers
    # ------------------------------------------------------------------

    def _disconnect_worker_signals(self, worker: RefinementWorker | None) -> None:
        if worker is None:
            return
        for sig, slot in (
            (worker.iteration_updated, self._on_worker_iteration),
            (worker.telemetry_ready, self._on_worker_telemetry),
            (worker.fit_frame_ready, self._on_worker_fit_frame),
            (worker.finished_ok, self._on_worker_finished_ok),
            (worker.failed, self._on_worker_failed),
            (worker.log_message, self._on_worker_log_message),
            (worker.finished, self._on_worker_thread_finished),
        ):
            try:
                sig.disconnect(slot)
            except (TypeError, RuntimeError):
                pass

    def _on_animate_changed(self, enabled: bool) -> None:
        if self._worker is not None:
            self._worker.set_animate_enabled(bool(enabled))

    def _on_worker_fit_frame(self) -> None:
        if self._worker is None or self.sender() is not self._worker or not self._worker_busy:
            return
        patterns = self._worker.consume_latest_frame()
        if not patterns or not self.fit_panel.chk_animate.isChecked():
            return
        self.scan_plot.update_live_fit(patterns[0])

    def _on_worker_log_message(self, msg: str) -> None:
        if self._worker is None or self.sender() is not self._worker:
            return
        self._log_info(msg)

    def _on_worker_telemetry(self) -> None:
        if self._worker is None or self.sender() is not self._worker:
            return
        event, rwp_points, logs, best_rwp = self._worker.consume_telemetry()
        if rwp_points:
            self.state.rwp_history.extend(rwp_points)
            if len(self.state.rwp_history) > 5000:
                self.state.rwp_history = self.state.rwp_history[-5000:]
        if event is not None or rwp_points:
            self.fit_panel.on_telemetry_batch(event, rwp_points, best_rwp)
        if logs:
            joined = "\n".join(logs)
            self.console_log.appendPlainText(joined)
            if hasattr(self, "output_log_mirror"):
                self.output_log_mirror.appendPlainText(joined)
            self.statusBar().showMessage(logs[-1])
        if event is not None and self._iteration_callbacks:
            for cb in self._iteration_callbacks:
                try:
                    cb(event)
                except Exception:
                    pass

    def _on_worker_iteration(self, event: IterationEvent) -> None:
        if self._worker is None or self.sender() is not self._worker:
            return
        self.state.rwp_history.append((int(event.iteration), float(event.r_wp)))
        if len(self.state.rwp_history) > 5000:
            self.state.rwp_history = self.state.rwp_history[-5000:]
        self.fit_panel.on_iteration(event)
        for cb in self._iteration_callbacks:
            try:
                cb(event)
            except Exception:
                pass

    def _on_worker_finished_ok(self, result: RefinementResult) -> None:
        if self._worker is None or self.sender() is not self._worker:
            return
        self._stopping_gracefully = False
        self._worker.clear_pending_frame()
        self._worker.clear_pending_telemetry()
        self.scan_plot.end_live_fit()
        self.state.last_result = result
        self._apply_post_run_inp_writeback(result)
        self.fit_panel.on_finished(result)
        self.scan_plot.update_from_result(result)
        if self.waterfall_plot.isVisible():
            self.waterfall_plot.update_from_state(self.state.loaded_scans, result)
        self.corr_widget.update_from_result(result)
        self.weight_pie_widget.update_from_result(result)
        self.structure_3d_panel.update_from_state(self.state.doc, result)
        self.normals_panel.update_from_state(self.state.doc, result)
        if self.surface_3d_panel.isVisible():
            self.surface_3d_panel.update_from_state(self.state.loaded_scans, result)
        self._log_info(
            f"Refinement finished: Rwp={result.r_wp:.4f}% Rp={result.r_p:.4f}% "
            f"Rexp={result.r_exp:.4f}% GoF={result.gof:.4f} (iters={result.iters_run})"
        )
        for msg in getattr(result, "messages", ()) or ():
            self._log_warning(str(msg))
        for cb in self._result_callbacks:
            try:
                cb(result)
            except Exception:
                pass

    def _apply_post_run_inp_writeback(self, result: RefinementResult) -> None:
        if self._run_source_text is None or self._run_doc is None:
            return
        if self.inp_editor.toPlainText() != self._run_source_text:
            self._log_warning(
                "INP Editor was modified during refinement; skipped auto-writeback."
            )
            return
        try:
            updated_text = render_inp_text(
                self._run_source_text,
                self._run_doc,
                result,
            )
        except Exception as exc:
            self._log_warning(f"Post-run INP writeback skipped: {exc}")
            return

        norm_run = self._run_source_text.replace("\r\n", "\n").replace("\r", "\n")
        had_r_wp = (
            "r_wp" in self._run_doc.r_factor_spans
            or self._run_doc.root.r_wp is not None
            or any(
                isinstance(getattr(xn, "r_factor_spans", None), dict)
                and "r_wp" in xn.r_factor_spans
                for xn in self._run_doc.xdds
            )
        )
        added_top_lines = (
            1
            if (
                not had_r_wp
                and updated_text.startswith("r_wp  ")
                and updated_text.count("\n") == norm_run.count("\n") + 1
            )
            else 0
        )

        if self._sync_timer.isActive():
            self._sync_timer.stop()
        self._updating_editor = True
        try:
            if hasattr(self.inp_editor, "apply_text_preserving_view"):
                self.inp_editor.apply_text_preserving_view(
                    updated_text,
                    added_top_lines=added_top_lines,
                )
            else:
                cur = self.inp_editor.textCursor()
                cur.beginEditBlock()
                cur.select(cur.SelectionType.Document)
                cur.insertText(updated_text)
                cur.endEditBlock()
        finally:
            self._updating_editor = False

        cur_text = self.inp_editor.toPlainText()
        prep_new, doc_new, err_new = parse_inp_text(
            cur_text, inp_path=self.state.current_inp_path
        )
        if err_new is None and doc_new is not None:
            self.state.preprocessed = prep_new
            self.state.doc = doc_new
            self.state.inp_text = cur_text
            self._refresh_parameter_views()

        if (
            self._run_inp_path is not None
            and self._run_inp_path == self.state.current_inp_path
        ):
            try:
                self._run_inp_path.parent.mkdir(parents=True, exist_ok=True)
                self._run_inp_path.write_text(updated_text, encoding="utf-8")
                self.inp_editor.document().setModified(False)
            except OSError as exc:
                self._log_warning(
                    f"Failed to auto-save updated INP to {self._run_inp_path}: {exc}"
                )

    def _on_worker_failed(self, err_msg: str) -> None:
        if self._worker is None or self.sender() is not self._worker:
            return
        self._stopping_gracefully = False
        self._worker.clear_pending_frame()
        self._worker.clear_pending_telemetry()
        self.scan_plot.end_live_fit()
        self._log_error(f"Refinement failed: {err_msg}")

    def _on_worker_thread_finished(self) -> None:
        if self._worker is None or self.sender() is not self._worker:
            return
        self._stopping_gracefully = False
        self._worker_busy = False
        self._update_fit_actions()

    # ------------------------------------------------------------------
    # Export API (first positional arg `path: str | Path`)
    # ------------------------------------------------------------------

    def _safe_export(
        self,
        label: str,
        fn: Callable[[], Path],
        path: str | Path,
    ) -> Path | None:
        try:
            out = Path(fn())
            self._log_info(f"Exported {label}: {out}")
            return out
        except Exception as exc:
            self._log_error(f"Export {label} failed ({path}): {exc}")
            return None

    def export_svg(self, path: str | Path) -> Path | None:
        return self._safe_export("SVG", lambda: _export_svg_state(self.state, path), path)

    def export_pdf(self, path: str | Path) -> Path | None:
        return self._safe_export("PDF", lambda: _export_pdf_state(self.state, path), path)

    def export_png(self, path: str | Path) -> Path | None:
        return self._safe_export("PNG", lambda: _export_png_state(self.state, path), path)

    def export_docx(self, path: str | Path) -> Path | None:
        return self._safe_export("DOCX", lambda: _export_docx_state(self.state, path), path)

    def export_csv(self, path: str | Path) -> Path | None:
        return self._safe_export("CSV", lambda: _export_csv_state(self.state, path), path)

    def export_cif(self, path: str | Path) -> Path | None:
        return self._safe_export("CIF", lambda: _export_cif_state(self.state, path), path)

    def export_fcf(self, path: str | Path) -> Path | None:
        return self._safe_export("FCF", lambda: _export_fcf_state(self.state, path), path)

    # ------------------------------------------------------------------
    # Private Menu / Action Slots (accept `_checked: bool = False`)
    # ------------------------------------------------------------------

    def _show_modeless_dialog(self, dlg: Any) -> None:
        if self.testAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen):
            dlg.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _on_new_project(self, _checked: bool = False) -> None:
        self.new_project()

    def _on_new_run_wizard(self, _checked: bool = False) -> None:
        if self._new_run_dialog is None:
            self._new_run_dialog = NewRunWizardDialog(self)
        self._show_modeless_dialog(self._new_run_dialog)

    def _on_cif_import_wizard(self, _checked: bool = False) -> None:
        if self._cif_dialog is None:
            self._cif_dialog = CifImportDialog(self)
        self._show_modeless_dialog(self._cif_dialog)

    @staticmethod
    def _find_examples_dir() -> Path | None:
        candidates: list[Path] = []
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "examples")
        if getattr(sys, "frozen", False):
            candidates.append(Path(sys.executable).resolve().parent / "examples")
        pkg_root = Path(__file__).resolve().parents[3]
        candidates.append(pkg_root / "examples")
        candidates.append(Path.cwd() / "examples")
        for cand in candidates:
            if cand.is_dir():
                return cand
        return None

    def _open_bundled_example(self, rel_inp: str) -> None:
        ex_root = self._find_examples_dir()
        if ex_root is None:
            self.append_log("[WARN] Bundled examples folder was not found.")
            return
        src_inp = ex_root / rel_inp
        if not src_inp.is_file():
            self.append_log(f"[WARN] Example file not found: {src_inp}")
            return
        src_dir = src_inp.parent
        target_inp = src_inp
        try:
            probe = src_dir / ".crystra_write_test"
            probe.write_text("", encoding="utf-8")
            probe.unlink(missing_ok=True)
        except OSError:
            user_dir = Path.home() / "Documents" / "Crystra Examples" / src_dir.parent.name / src_dir.name
            user_dir.mkdir(parents=True, exist_ok=True)
            for item in src_dir.iterdir():
                if item.is_file():
                    dst = user_dir / item.name
                    if not dst.exists():
                        shutil.copy2(item, dst)
            target_inp = user_dir / src_inp.name
        self.load_inp(target_inp)
        self.append_log(f"Loaded example: {target_inp.name} (click 'Send & Run' to refine)")

    def _on_open_inp(self, _checked: bool = False) -> None:
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "Open INP File",
            "",
            "Crystra Input (*.inp *.out);;All Files (*)",
        )
        if fname:
            self.load_inp(fname)

    def _on_save_inp(self, _checked: bool = False) -> None:
        if self.state.current_inp_path is not None:
            self.save_inp(self.state.current_inp_path)
            return
        fname, _ = QFileDialog.getSaveFileName(
            self,
            "Save INP File",
            "",
            "Crystra Input (*.inp);;All Files (*)",
        )
        if fname:
            self.save_inp(fname)

    def _on_import_cif(self, _checked: bool = False) -> None:
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "Import CIF File",
            "",
            "CIF Files (*.cif);;All Files (*)",
        )
        if fname:
            self.import_cif(fname)

    def _on_load_scan(self, _checked: bool = False) -> None:
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "Load Diffraction Scan",
            "",
            "Diffraction Data (*.xy *.xye *.xdd *.dat *.raw *.uxd *.gsa *.gsas);;All Files (*)",
        )
        if fname:
            self.load_scan(fname)

    def _run_export_dialog(
        self,
        title: str,
        file_filter: str,
        exporter: Callable[[str | Path], Path | None],
    ) -> None:
        fname, _ = QFileDialog.getSaveFileName(self, title, "", file_filter)
        if not fname:
            return
        exporter(fname)

    def _on_export_svg(self, _checked: bool = False) -> None:
        self._run_export_dialog("Export SVG", "SVG (*.svg)", self.export_svg)

    def _on_export_pdf(self, _checked: bool = False) -> None:
        self._run_export_dialog("Export PDF", "PDF (*.pdf)", self.export_pdf)

    def _on_export_png(self, _checked: bool = False) -> None:
        self._run_export_dialog("Export PNG", "PNG (*.png)", self.export_png)

    def _on_export_docx(self, _checked: bool = False) -> None:
        self._run_export_dialog("Export DOCX", "Word Document (*.docx)", self.export_docx)

    def _on_export_csv(self, _checked: bool = False) -> None:
        self._run_export_dialog("Export CSV", "CSV (*.csv)", self.export_csv)

    def _on_export_cif(self, _checked: bool = False) -> None:
        self._run_export_dialog("Export CIF", "CIF (*.cif)", self.export_cif)

    def _on_export_fcf(self, _checked: bool = False) -> None:
        self._run_export_dialog("Export FCF", "FCF (*.fcf)", self.export_fcf)

    def _on_exit(self, _checked: bool = False) -> None:
        self.close()

    def _on_view_scan_window(self, _checked: bool = False) -> None:
        self.open_mdi_widget("scan_window", "Scan Window", self.scan_plot)

    def _on_view_parameters_window(self, _checked: bool = False) -> None:
        if "parameters" in self._docks:
            dock = self._docks["parameters"]
            dock.show()
            dock.raise_()
            return
        if "parameters" in self._subwindows:
            sub = self._subwindows["parameters"]
            sub.show()
            self.mdi_area.setActiveSubWindow(sub)
            return
        self.open_mdi_widget("parameters", "Parameters Window", self.parameters_panel)

    def _on_view_3d_structure(self, _checked: bool = False) -> None:
        self.structure_3d_panel.update_from_state(self.state.doc, self.state.last_result)
        self.open_mdi_widget("structure_3d", "3D Structure", self.structure_3d_panel)

    def _on_view_normals_plot(self, _checked: bool = False) -> None:
        self.normals_panel.update_from_state(self.state.doc, self.state.last_result)
        self.open_mdi_widget("normals_plot", "Normals Plot", self.normals_panel)

    def _on_view_surface_3d(self, _checked: bool = False) -> None:
        self.surface_3d_panel.update_from_state(self.state.loaded_scans, self.state.last_result)
        self.open_mdi_widget("surface_3d", "3D Surface", self.surface_3d_panel)

    def _on_scan_zoom_range_changed(self, rng: object) -> None:
        if rng is None:
            self._zoomed_range = None

    def _on_scan_cum_chi2_toggled(self, visible: bool) -> None:
        if not hasattr(self, "action_cumulative_chi2"):
            return
        vis = bool(visible)
        if self.action_cumulative_chi2.isChecked() != vis:
            self.action_cumulative_chi2.blockSignals(True)
            self.action_cumulative_chi2.setChecked(vis)
            self.action_cumulative_chi2.blockSignals(False)

    def _on_view_cumulative_chi2(self, checked: bool | None = None) -> None:
        show_chi2 = (not self.scan_plot.is_cum_chi2_visible()) if checked is None else bool(checked)
        if self.action_cumulative_chi2.isChecked() != show_chi2:
            self.action_cumulative_chi2.blockSignals(True)
            self.action_cumulative_chi2.setChecked(show_chi2)
            self.action_cumulative_chi2.blockSignals(False)
        self.scan_plot.set_show_cum_chi2(show_chi2)
        self._on_view_scan_window()

    def _on_view_2d_offset(self, _checked: bool = False) -> None:
        self.waterfall_plot.update_from_state(
            self.state.loaded_scans,
            self.state.last_result,
        )
        self.open_mdi_widget("waterfall", "2D-Offset / PlanView", self.waterfall_plot)

    def _on_view_corr_matrix(self, _checked: bool = False) -> None:
        self.corr_widget.update_from_result(self.state.last_result)
        self.open_mdi_widget("corr_matrix", "Correlation Matrix", self.corr_widget)

    def _on_view_weight_pie(self, _checked: bool = False) -> None:
        self.weight_pie_widget.update_from_result(self.state.last_result)
        self.open_mdi_widget("weight_pie", "Weight% Pie Chart", self.weight_pie_widget)

    def _on_fit_zoomed(self, _checked: bool = False) -> None:
        self.fit_zoomed_region()

    def _on_search_peaks(self, _checked: bool = False) -> None:
        if self._peak_dialog is None:
            self._peak_dialog = PeakSearchDialog(self)
        self._show_modeless_dialog(self._peak_dialog)

    def _on_sync_inp(self, _checked: bool = False) -> None:
        self.sync_inp_to_ui()

    def _on_fit_window(self, _checked: bool = False) -> None:
        self.fit_dock.show()
        self.fit_dock.raise_()

    def _on_run_fit(self, _checked: bool = False) -> None:
        self.run_fit()

    def _on_send_and_run(self, _checked: bool = False) -> None:
        self.send_and_run()

    def _on_step_fit(self, _checked: bool = False) -> None:
        self.step_fit()

    def _on_pause_fit(self, _checked: bool = False) -> None:
        self.pause_fit()

    def _on_stop_fit(self, _checked: bool = False) -> None:
        self.stop_fit()

    def _on_break_cycle(self, _checked: bool = False) -> None:
        self.break_cycle()

    def _on_edit_inp(self, _checked: bool = False) -> None:
        self.inp_editor_dock.show()
        self.inp_editor_dock.raise_()
        self.inp_editor.setFocus()

    def _on_edit_out(self, _checked: bool = False) -> None:
        inp_path = self.state.current_inp_path
        if inp_path is None:
            self._log_warning("No project file loaded; cannot locate .out file.")
            return
        out_path = inp_path.with_suffix(".out")
        if not out_path.is_file():
            self._log_warning(f"Output file not found yet: {out_path}")
            return
        try:
            out_text = out_path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            self._log_error(f"Failed to read OUT file {out_path}: {exc}")
            return
        viewer = OutCodeViewer(self)
        viewer.setPlainText(out_text)
        self.open_mdi_widget("out_editor", f"OUT: {out_path.name}", viewer)

    def _on_rigid_body_editor(self, _checked: bool = False) -> None:
        if self._rigid_dialog is None:
            self._rigid_dialog = RigidBodyEditorDialog(self)
        self._show_modeless_dialog(self._rigid_dialog)

    def _on_show_tabs(self, checked: bool = False) -> None:
        mode = (
            QMdiArea.ViewMode.TabbedView
            if checked
            else QMdiArea.ViewMode.SubWindowView
        )
        self.mdi_area.setViewMode(mode)

    def _on_tile(self, _checked: bool = False) -> None:
        self.mdi_area.tileSubWindows()

    def _on_cascade(self, _checked: bool = False) -> None:
        self.mdi_area.cascadeSubWindows()

    def _on_about(self, _checked: bool = False) -> None:
        about_lbl = QLabel(
            f"Crystra {__release_tag__}\n"
            "Independent Crystallographic Refinement & Physics-Grounded AI Coach Workbench",
            self,
        )
        about_lbl.setObjectName("about_label")
        about_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        about_lbl.setMargin(16)
        self.open_mdi_widget("about", "About Crystra", about_lbl)

    # ------------------------------------------------------------------
    # Qt Lifecycle
    # ------------------------------------------------------------------

    def closeEvent(self, event: QCloseEvent) -> None:
        self._is_closing = True
        if self._sync_timer.isActive():
            self._sync_timer.stop()
        hl = getattr(self.inp_editor, "highlighter", None)
        if hl is not None and hasattr(hl, "reset_sync_highlighting"):
            hl.reset_sync_highlighting()
        for dlg in (
            self._peak_dialog,
            self._rigid_dialog,
            self._cif_dialog,
            self._new_run_dialog,
        ):
            if dlg is not None:
                dlg.close()
        if getattr(self, "ai_coach_widget", None) is not None:
            try:
                self.ai_coach_widget.shutdown_workers()
            except Exception:
                pass
        if self._worker is not None:
            w = self._worker
            self._worker = None
            self._retire_worker(w, wait_ms=2000)
        for rw in list(self._retiring_workers):
            if rw.isRunning():
                rw.stop()
                rw.wait(2000)
            self._on_retiring_worker_finished(rw)
        self._worker_busy = False
        self._run_doc = None
        self._fresh_parsed = None
        if hasattr(self, "state") and self.state is not None:
            self.state.doc = None
            self.state.preprocessed = None
            self.state.last_result = None
        if hasattr(self, "param_tree_panel") and self.param_tree_panel is not None:
            self.param_tree_panel.set_document(None)
        if hasattr(self, "param_grid_panel") and self.param_grid_panel is not None:
            self.param_grid_panel.set_document(None)
        try:
            from crystra.solver.runner import clear_transient_session_caches

            clear_transient_session_caches()
        except Exception:
            pass
        if hasattr(self, "weight_pie_widget") and self.weight_pie_widget is not None:
            self.weight_pie_widget.cleanup()
        try:
            import pyqtgraph as pg

            for iv in self.findChildren(pg.ImageView):
                pt = getattr(iv, "playTimer", None)
                if pt is not None:
                    try:
                        pt.stop()
                    except Exception:
                        pass
                ui = getattr(iv, "ui", None)
                roi_plot = getattr(ui, "roiPlot", None) if ui is not None else None
                roi_vb = roi_plot.getViewBox() if roi_plot is not None else None
                hist_vb = getattr(getattr(ui, "histogram", None), "vb", None)
                for vb in (getattr(iv, "view", None), roi_vb, hist_vb):
                    if vb is not None:
                        try:
                            vb.destroyed.disconnect()
                        except Exception:
                            pass
                        try:
                            vb.unregister()
                        except Exception:
                            pass
                if roi_plot is not None:
                    for attr_name in ("frameTicks", "timeLine", "normRgn"):
                        item = getattr(iv, attr_name, None)
                        if item is not None:
                            try:
                                roi_plot.removeItem(item)
                            except Exception:
                                pass
                    roi_pi = getattr(roi_plot, "plotItem", None)
                    if roi_pi is not None:
                        try:
                            roi_pi.close()
                        except Exception:
                            pass
                        try:
                            roi_plot.plotItem = None
                        except Exception:
                            pass
                    try:
                        sc = roi_plot.scene()
                        if sc is not None:
                            sc.clear()
                    except Exception:
                        pass
                for view_attr in ("graphicsView", "histogram"):
                    vw = getattr(ui, view_attr, None) if ui is not None else None
                    if vw is not None:
                        try:
                            sc = vw.scene()
                            if sc is not None:
                                sc.clear()
                        except Exception:
                            pass
            for pw in self.findChildren(pg.PlotWidget):
                pi = getattr(pw, "plotItem", None)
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
                if pi is not None:
                    try:
                        pi.close()
                    except Exception:
                        pass
                    try:
                        pw.plotItem = None
                    except Exception:
                        pass
                try:
                    sc = pw.scene()
                    if sc is not None:
                        sc.clear()
                except Exception:
                    pass
        except Exception:
            pass
        for panel_attr in ("structure_3d_panel", "normals_panel", "surface_3d_panel"):
            panel = getattr(self, panel_attr, None)
            if panel is not None:
                if hasattr(panel, "_lazy_doc"):
                    panel._lazy_doc = None
                if hasattr(panel, "_lazy_result"):
                    panel._lazy_result = None
                if panel.parent() is None:
                    try:
                        panel.close()
                        panel.deleteLater()
                    except RuntimeError:
                        pass
        try:
            from PyQt6.QtCore import QEvent
            from PyQt6.QtWidgets import QApplication

            QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        except Exception:
            pass
        super().closeEvent(event)


__all__ = ["MainWindow"]
