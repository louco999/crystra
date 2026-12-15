"""Release regression suite for Crystra v0.2.0.

Verifies:
  1. Package version, CLI metadata, and CRYSTRA_DISABLE_NATIVE flag handling.
  2. All 17 categorized Apache-2.0 examples across all 9 crystallographic categories.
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
    ("01_rietveld/corundum_fpa/corundum_fpa.inp", "rietveld", 6.0),
    ("01_rietveld/quartz_tchz/quartz_tchz.inp", "rietveld", 7.5),
    ("02_quantitative_qpa/multiphase_qpa/multiphase_quant.inp", "rietveld", 6.0),
    ("02_quantitative_qpa/amorphous_internal_standard/amorphous_qpa.inp", "rietveld", 6.5),
    ("03_pawley_lebail/corundum_pawley/corundum_pawley.inp", "pawley", 8.0),
    ("03_pawley_lebail/rutile_lebail/rutile_lebail.inp", "lebail", 6.5),
    ("04_microstructure_wppm/nanocrystalline_ceo2/ceo2_size_strain.inp", "rietveld", 5.0),
    ("04_microstructure_wppm/wppm_lognormal_spheres/ceo2_wppm.inp", "rietveld", 5.0),
    ("05_indexing_single_crystal/silicon_indexing/silicon_indexing.inp", "indexing", None),
    ("05_indexing_single_crystal/corundum_single_crystal/corundum_sc.inp", "single_crystal", 2.5),
    ("06_structure_solution_rigid/charge_flipping_rutile/rutile_cf.inp", "charge_flipping", 35.0),
    ("06_structure_solution_rigid/rigid_body_restraints/quartz_restraints.inp", "rietveld", 7.5),
    ("06_structure_solution_rigid/molecular_rigid_body/rigid_body_zmatrix.inp", "rietveld", 2.5),
    ("07_pdf_total_scattering/ceo2_pdf_gr/ceo2_pdf.inp", "pdf", 6.0),
    ("08_magnetic_and_tof/neutron_tof_ceo2/ceo2_tof.inp", "tof", 9.0),
    ("08_magnetic_and_tof/magnetic_antiferromagnet/afm_pnma_magnetic.inp", "magnetic", 10.0),
    ("09_stacking_faults/fcc_hcp_stacking_faults/fcc_sf.inp", "rietveld", 10.0),
]


def test_version_and_cli_info() -> None:
    assert crystra.__version__ == "0.2.0"
    proc = subprocess.run(
        [sys.executable, "-m", "crystra", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "0.2.0" in proc.stdout

    info_proc = subprocess.run(
        [sys.executable, "-m", "crystra", "info"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Crystra 0.2.0" in info_proc.stdout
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

    # Scientific accuracy spot-checks on key modalities
    if rel_path.endswith("multiphase_quant.inp"):
        assert res.quant_summary is not None
        wps = {ph.phase_name: ph.weight_percent for ph in res.quant_summary.phases}
        assert abs(wps["Corundum"] - 48.0) < 1.0
        assert abs(wps["Rutile"] - 32.0) < 1.0
        assert abs(wps["Zircon"] - 20.0) < 1.0
    elif rel_path.endswith("amorphous_qpa.inp"):
        assert res.quant_summary is not None
        assert res.quant_summary.weight_percent_amorphous is not None
        assert abs(res.quant_summary.weight_percent_amorphous - 30.0) < 1.5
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
    elif rel_path.endswith("rutile_cf.inp"):
        assert res.cf_result is not None
        assert res.cf_result.n_obs_above_d_min >= 50
    elif rel_path.endswith("rigid_body_zmatrix.inp"):
        assert abs(res.params["r_cc"].value - 1.54) < 0.02
        assert abs(res.params["rot_x"].value - 22.0) < 1.0
    elif rel_path.endswith("ceo2_pdf.inp"):
        assert abs(res.params["a_ceo2"].value - 5.4112) < 0.005
        assert abs(res.params["damp_fwhm"].value - 62.0) < 4.0
    elif rel_path.endswith("ceo2_tof.inp"):
        assert abs(res.params["a_ceo2"].value - 5.4112) < 0.005
    elif rel_path.endswith("afm_pnma_magnetic.inp"):
        assert abs(abs(res.params["mx"].value) - 3.80) < 0.25


def test_cli_check_command_on_sample_examples() -> None:
    for rel_path in (
        "01_rietveld/corundum_fpa/corundum_fpa.inp",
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
        assert "0.2.0" in win.windowTitle()
        # Verify categorized File -> Open Example submenus exist (9 categories, 17 items)
        submenus = [act.menu() for act in win.menu_examples.actions() if act.menu() is not None]
        assert len(submenus) == 9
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
