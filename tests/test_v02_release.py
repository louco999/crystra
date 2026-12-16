"""Release regression suite for Crystra v0.3.0.

Verifies:
  1. Package version, CLI metadata, and CRYSTRA_DISABLE_NATIVE flag handling.
  2. All 37 categorized Apache-2.0 examples across all 10 crystallographic categories
     (including full Simulated Annealing, PDF SA, Joint X-Ray/Neutron, Laue, Parametric,
     K-Factor QPA, Stephens strain, ADPs, Stacking Faults, and fit_obj suites).
  3. Headless GUI boot, categorized File -> Open Example catalog integrity,
     refinement workbench loading, and rigid-body editor dialog smoke test.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

import crystra
from crystra.solver.runner import run_inp

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"

# (rel_path, expected_mode, max_rwp_or_None)
CATEGORIZED_EXAMPLES: list[tuple[str, str, float | None]] = [
    # 01 Rietveld
    ("01_rietveld/corundum_fpa/corundum_fpa.inp", "rietveld", 6.0),
    ("01_rietveld/quartz_tchz/quartz_tchz.inp", "rietveld", 7.5),
    ("01_rietveld/preferred_orientation_brucite/brucite_po.inp", "rietveld", 9.0),
    ("01_rietveld/synchrotron_capillary_ceo2/ceo2_synchrotron.inp", "rietveld", 4.0),
    ("01_rietveld/parametric_thermal_expansion/srtio3_parametric.inp", "rietveld", 8.5),
    # 02 Quantitative QPA
    ("02_quantitative_qpa/multiphase_qpa/multiphase_quant.inp", "rietveld", 6.0),
    ("02_quantitative_qpa/amorphous_internal_standard/amorphous_qpa.inp", "rietveld", 6.5),
    ("02_quantitative_qpa/external_standard_kfactor/kfactor_qpa.inp", "rietveld", 6.0),
    # 03 Pawley, Le Bail & Peaks
    ("03_pawley_lebail/corundum_pawley/corundum_pawley.inp", "pawley", 8.0),
    ("03_pawley_lebail/rutile_lebail/rutile_lebail.inp", "lebail", 6.5),
    ("03_pawley_lebail/single_peak_fitting/single_peak_fitting.inp", "xo_is", 6.0),
    # 04 Microstructure & WPPM
    ("04_microstructure_wppm/nanocrystalline_ceo2/ceo2_size_strain.inp", "rietveld", 5.0),
    ("04_microstructure_wppm/wppm_lognormal_spheres/ceo2_wppm.inp", "rietveld", 5.0),
    ("04_microstructure_wppm/anisotropic_stephens_strain/rutile_stephens.inp", "rietveld", 7.0),
    # 05 Indexing & Single Crystal
    ("05_indexing_single_crystal/silicon_indexing/silicon_indexing.inp", "indexing", None),
    ("05_indexing_single_crystal/tetragonal_rutile_indexing/rutile_indexing.inp", "indexing", None),
    ("05_indexing_single_crystal/corundum_single_crystal/corundum_sc.inp", "single_crystal", 2.5),
    ("05_indexing_single_crystal/single_crystal_aniso_adp/rutile_aniso_adp.inp", "single_crystal", 3.5),
    # 06 Structure Solution, Simulated Annealing & Rigid Bodies
    ("06_structure_solution_rigid/sa_auto_t_inorganic/pbso4_sa_auto_t.inp", "rietveld", 5.0),
    ("06_structure_solution_rigid/sa_rigid_body_molecule/organic_rigid_sa.inp", "rietveld", 9.0),
    ("06_structure_solution_rigid/sa_decompose_fast/quartz_decompose_sa.inp", "rietveld", 5.0),
    ("06_structure_solution_rigid/sa_occ_merge/rutile_occ_merge_sa.inp", "rietveld", 8.0),
    ("06_structure_solution_rigid/charge_flipping_rutile/rutile_cf.inp", "charge_flipping", 35.0),
    ("06_structure_solution_rigid/rigid_body_restraints/quartz_restraints.inp", "rietveld", 7.5),
    ("06_structure_solution_rigid/molecular_rigid_body/rigid_body_zmatrix.inp", "rietveld", 2.5),
    ("06_structure_solution_rigid/energy_min_anti_bump/sio4_energy_min.inp", "rietveld", 0.5),
    # 07 PDF Total Scattering
    ("07_pdf_total_scattering/ceo2_pdf_gr/ceo2_pdf.inp", "pdf", 6.0),
    ("07_pdf_total_scattering/pdf_structure_solution_sa/rutile_pdf_sa.inp", "pdf", 5.0),
    ("07_pdf_total_scattering/pdf_nanoparticle_size/ceo2_nano_pdf.inp", "pdf", 5.0),
    # 08 Magnetic, Neutron & Laue
    ("08_magnetic_and_tof/neutron_tof_ceo2/ceo2_tof.inp", "tof", 9.0),
    ("08_magnetic_and_tof/magnetic_antiferromagnet/afm_pnma_magnetic.inp", "magnetic", 10.0),
    ("08_magnetic_and_tof/joint_xray_neutron_rietveld/batio3_joint_xr_nd.inp", "rietveld", 8.5),
    ("08_magnetic_and_tof/laue_single_crystal/rutile_laue.inp", "laue", 6.0),
    # 09 Stacking Faults
    ("09_stacking_faults/fcc_hcp_stacking_faults/fcc_sf.inp", "rietveld", 10.0),
    ("09_stacking_faults/hcp_deformation_faults/hcp_faulted.inp", "rietveld", 12.0),
    # 10 General Fitting & Global Optimization
    ("10_general_fitting/fit_obj_spectroscopy/raman_fit_obj.inp", "fit_obj", 7.0),
    ("10_general_fitting/global_opt_rastrigin_sa/rastrigin_sa.inp", "generic", 0.5),
]


def test_version_and_cli_info() -> None:
    assert crystra.__version__ == "0.3.0"
    proc = subprocess.run(
        [sys.executable, "-m", "crystra", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "0.3.0" in proc.stdout

    info_proc = subprocess.run(
        [sys.executable, "-m", "crystra", "info"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Crystra 0.3.0" in info_proc.stdout
    assert "PDF" in info_proc.stdout
    assert "Charge Flipping" in info_proc.stdout


def test_examples_readme_and_all_files_exist() -> None:
    readme = EXAMPLES_DIR / "README.md"
    assert readme.is_file()
    txt = readme.read_text(encoding="utf-8")
    for rel_path, _, _ in CATEGORIZED_EXAMPLES:
        p = EXAMPLES_DIR / rel_path
        assert p.is_file(), f"Missing categorized example: {p}"
        assert rel_path in txt, f"Example {rel_path} missing from examples/README.md"


@pytest.mark.parametrize("rel_path,expected_mode,max_rwp", CATEGORIZED_EXAMPLES)
def test_categorized_example_runs(
    rel_path: str,
    expected_mode: str,
    max_rwp: float | None,
) -> None:
    inp_path = EXAMPLES_DIR / rel_path
    res = run_inp(inp_path, write_outputs=False)
    assert res.mode == expected_mode, f"{rel_path}: expected mode {expected_mode}, got {res.mode}"

    if max_rwp is not None:
        assert res.r_wp is not None and math.isfinite(res.r_wp)
        assert res.r_wp < max_rwp, f"{rel_path}: Rwp={res.r_wp:.3f}% >= {max_rwp}%"

    # Scientific accuracy spot-checks across key modalities
    if rel_path.endswith("brucite_po.inp"):
        assert abs(res.params["po_001"].value - 0.62) < 0.03
        assert abs(res.params["o_z"].value - 0.2216) < 0.005
    elif rel_path.endswith("ceo2_synchrotron.inp"):
        assert abs(res.params["mu_r"].value - 1.85) < 0.08
    elif rel_path.endswith("srtio3_parametric.inp"):
        assert abs(res.params["a_300K"].value - 3.905) < 0.003
        assert abs(res.params["alpha_ppm"].value - 10.8) < 0.8
    elif rel_path.endswith("multiphase_quant.inp"):
        assert res.quant_summary is not None
        wps = {ph.phase_name: ph.weight_percent for ph in res.quant_summary.phases}
        assert abs(wps["Corundum"] - 48.0) < 1.0
        assert abs(wps["Rutile"] - 32.0) < 1.0
        assert abs(wps["Zircon"] - 20.0) < 1.0
    elif rel_path.endswith("amorphous_qpa.inp"):
        assert res.quant_summary is not None
        assert res.quant_summary.weight_percent_amorphous is not None
        assert abs(res.quant_summary.weight_percent_amorphous - 30.0) < 1.5
    elif rel_path.endswith("kfactor_qpa.inp"):
        assert abs(res.params["wp_corundum"].value - 45.0) < 1.5
        assert abs(res.params["wp_rutile"].value - 30.0) < 1.5
        assert abs(res.params["wp_amorphous"].value - 25.0) < 2.0
    elif rel_path.endswith("single_peak_fitting.inp"):
        assert abs(res.params["pk1_pos"].value - 28.45) < 0.03
        assert abs(res.params["pk2_pos"].value - 29.10) < 0.03
        assert abs(res.params["pk3_pos"].value - 30.85) < 0.03
    elif rel_path.endswith("ceo2_size_strain.inp"):
        assert abs(res.params["cs_l"].value - 180.0) < 10.0
        assert abs(res.params["strain_g"].value - 0.25) < 0.02
    elif rel_path.endswith("ceo2_wppm.inp"):
        assert abs(res.params["wppm_mu"].value - 2.15) < 0.08
        assert abs(res.params["wppm_sigma"].value - 0.30) < 0.05
    elif rel_path.endswith("silicon_indexing.inp"):
        ir = res.extra_state.get("indexing_result")
        sols = getattr(ir, "solutions", []) if ir is not None else []
        assert len(sols) >= 1
        top = sols[0]
        assert abs(top.a - 5.4309) < 0.01
        assert abs(top.volume - 160.18) < 1.0
        assert top.gof > 50.0
    elif rel_path.endswith("rutile_indexing.inp"):
        ir = res.extra_state.get("indexing_result")
        sols = getattr(ir, "solutions", []) if ir is not None else []
        assert len(sols) >= 1
        top = sols[0]
        assert abs(top.a - 4.5937) < 0.01
        assert abs(top.c - 2.9587) < 0.01
        assert top.gof > 50.0
    elif rel_path.endswith("rutile_aniso_adp.inp"):
        assert abs(res.params["ti_u11"].value - 0.0068) < 0.0008
        assert abs(res.params["o_x"].value - 0.3048) < 0.002
    elif rel_path.endswith("rutile_cf.inp"):
        assert res.cf_result is not None
        assert res.cf_result.n_obs_above_d_min >= 50
    elif rel_path.endswith("rigid_body_zmatrix.inp"):
        assert abs(res.params["r_cc"].value - 1.54) < 0.02
        assert abs(res.params["rot_x"].value - 22.0) < 1.0
    elif rel_path.endswith("ceo2_pdf.inp"):
        assert abs(res.params["a_ceo2"].value - 5.4112) < 0.005
        assert abs(res.params["damp_fwhm"].value - 62.0) < 4.0
    elif rel_path.endswith("rutile_pdf_sa.inp"):
        assert abs(res.params["o_x"].value - 0.3048) < 0.005
    elif rel_path.endswith("ceo2_nano_pdf.inp"):
        assert abs(res.params["d_np_angstrom"].value - 32.0) < 1.0
    elif rel_path.endswith("ceo2_tof.inp"):
        assert abs(res.params["a_ceo2"].value - 5.4112) < 0.005
    elif rel_path.endswith("afm_pnma_magnetic.inp"):
        assert abs(abs(res.params["mx"].value) - 3.80) < 0.25
    elif rel_path.endswith("batio3_joint_xr_nd.inp"):
        assert abs(res.params["a_bto"].value - 3.9945) < 0.003
        assert abs(res.params["c_bto"].value - 4.0335) < 0.003
        assert abs(res.params["z_o1"].value - 0.9760) < 0.008
    elif rel_path.endswith("rutile_laue.inp"):
        assert abs(res.params["o_x"].value - 0.3048) < 0.003
        assert abs(res.params["laue_alpha"].value - 0.45) < 0.05
    elif rel_path.endswith("raman_fit_obj.inp"):
        assert abs(res.params["x_lor"].value - 464.5) < 0.5
        assert abs(res.params["x_gau"].value - 520.2) < 0.5
    elif rel_path.endswith("rastrigin_sa.inp"):
        assert abs(res.params["x1"].value) < 0.05
        assert abs(res.params["x2"].value) < 0.05


def test_cli_check_command_on_sample_examples() -> None:
    for rel_path in (
        "01_rietveld/corundum_fpa/corundum_fpa.inp",
        "06_structure_solution_rigid/sa_auto_t_inorganic/pbso4_sa_auto_t.inp",
        "07_pdf_total_scattering/ceo2_pdf_gr/ceo2_pdf.inp",
        "08_magnetic_and_tof/neutron_tof_ceo2/ceo2_tof.inp",
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "crystra", "check", str(EXAMPLES_DIR / rel_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.returncode == 0


def test_gui_headless_smoke_and_example_menu() -> None:
    pytest.importorskip("PyQt6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from crystra.gui.app import create_app
    from crystra.gui.rigid_editor import RigidBodyEditorDialog

    app, win = create_app()
    try:
        assert "0.3.0" in win.windowTitle()
        # Verify categorized File -> Open Example submenus exist (10 categories, 37 items)
        submenus = [act.menu() for act in win.menu_examples.actions() if act.menu() is not None]
        assert len(submenus) == 10
        total_items = sum(len(m.actions()) for m in submenus)
        assert total_items == len(CATEGORIZED_EXAMPLES)

        # Load a categorized example in the GUI without running external I/O
        win.load_inp(EXAMPLES_DIR / "01_rietveld/corundum_fpa/corundum_fpa.inp")
        assert "Corundum_Al2O3" in win.inp_editor.toPlainText()

        dlg = RigidBodyEditorDialog(parent=win)
        assert dlg is not None
        dlg.close()
    finally:
        win.close()
        app.processEvents()


def test_continuous_sa_gui_responsive_and_keeps_best_on_stop(tmp_path: Path) -> None:
    """Verify unbounded continuous Simulated Annealing never freezes the GUI and keeps global best on Stop."""
    pytest.importorskip("PyQt6")
    import re
    import time
    from PyQt6.QtCore import QTimer

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from crystra.gui.app import create_app

    src_dir = EXAMPLES_DIR / "06_structure_solution_rigid" / "sa_occ_merge"
    (tmp_path / "rutile_occ_merge.xy").write_bytes((src_dir / "rutile_occ_merge.xy").read_bytes())
    raw_txt = (src_dir / "rutile_occ_merge_sa.inp").read_text(encoding="utf-8")
    # Remove explicit `iters` so GUI enters continuous interactive SA mode
    unbounded_txt = re.sub(r"(?m)^iters\s+\d+\s*$", "'iters omitted for continuous SA", raw_txt)
    inp = tmp_path / "rutile_sa_continuous.inp"
    inp.write_text(unbounded_txt, encoding="utf-8")

    app, win = create_app()
    try:
        win.load_inp(inp)
        win.fit_panel.chk_animate.setChecked(True)
        ticks: list[float] = []
        last_t = [time.perf_counter()]

        def _hb() -> None:
            now = time.perf_counter()
            ticks.append((now - last_t[0]) * 1000.0)
            last_t[0] = now

        hb = QTimer()
        hb.setInterval(50)
        hb.timeout.connect(_hb)
        hb.start()

        win.register_result_callback(lambda _res: (hb.stop(), app.quit()))
        assert win.send_and_run()
        QTimer.singleShot(2500, win.stop_fit)
        QTimer.singleShot(15000, app.quit)
        app.exec()

        assert win.state.last_result is not None
        assert win.state.last_result.r_wp is not None and math.isfinite(win.state.last_result.r_wp)
        assert win.state.last_result.r_wp < 25.0
        assert len(win.fit_panel._iters) <= 2000
        assert win.console_log.blockCount() <= 1005
        assert len(ticks) >= 10
    finally:
        win.close()
        app.processEvents()
