"""Standalone verification suite for Crystra v0.1.0 public release."""

from __future__ import annotations

import os
from pathlib import Path
import shutil

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"


def test_version_and_cli_info(capsys: pytest.CaptureFixture[str]) -> None:
    import crystra
    from crystra.cli.main import main

    assert crystra.__version__ == "0.1.0"
    rc = main(["info"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Crystra 0.1.0" in out


def test_corundum_fpa_rietveld(tmp_path: Path) -> None:
    from crystra.solver.runner import run_inp

    work = tmp_path / "corundum"
    shutil.copytree(EXAMPLES_DIR / "corundum_fpa", work)
    res = run_inp(work / "corundum_fpa.inp", write_outputs=True)
    assert res.r_wp < 15.0
    assert (work / "corundum_fpa.out").is_file()


def test_multiphase_qpa(tmp_path: Path) -> None:
    from crystra.solver.runner import run_inp

    work = tmp_path / "qpa"
    shutil.copytree(EXAMPLES_DIR / "multiphase_qpa", work)
    res = run_inp(work / "multiphase_quant.inp", write_outputs=True)
    assert res.converged
    assert res.r_wp < 30.0
    assert (work / "multiphase_quant.out").is_file()


def test_pawley_decomposition(tmp_path: Path) -> None:
    from crystra.solver.runner import run_inp

    work = tmp_path / "pawley"
    shutil.copytree(EXAMPLES_DIR / "pawley_decomposition", work)
    res = run_inp(work / "corundum_pawley.inp", write_outputs=False)
    assert res.r_wp < 15.0


def test_powder_indexing(tmp_path: Path) -> None:
    from crystra.solver.runner import run_inp

    work = tmp_path / "indexing"
    shutil.copytree(EXAMPLES_DIR / "powder_indexing", work)
    res = run_inp(work / "silicon_indexing.inp", write_outputs=False)
    assert res.mode == "indexing"


@pytest.mark.parametrize(
    "snippet,expected_tag",
    [
        ("pdf_data\n", "Pair Distribution Function"),
        ("charge_flipping\n    flip_equation = 1;\n", "Charge Flipping"),
        ("str\n    space_group P1\n    mag_space_group \"P1\"\n", "Magnetic"),
        ("Auto_T(5)\ncontinue_after_convergence\n", "Simulated Annealing"),
        ("generate_stack_sequences { }\n", "Stacking-Faults"),
        ("str\n    space_group P1\n    WPPM_ft_conv = 1;\n", "WPPM"),
    ],
)
def test_v01_feature_gate_blocks_deferred_modes(
    tmp_path: Path, snippet: str, expected_tag: str
) -> None:
    from crystra._feature_gate import UnsupportedInV01Error
    from crystra.solver.runner import run_inp

    inp = tmp_path / "deferred.inp"
    inp.write_text(snippet, encoding="utf-8")
    with pytest.raises(UnsupportedInV01Error, match=expected_tag):
        run_inp(inp, write_outputs=False)


def test_pure_python_fallback_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    from crystra._native import is_disabled_by_env

    monkeypatch.setenv("CRYSTRA_DISABLE_NATIVE", "1")
    assert is_disabled_by_env() is True


def test_cli_check_example() -> None:
    from crystra.cli.main import main

    rc = main(["check", str(EXAMPLES_DIR / "corundum_fpa" / "corundum_fpa.inp")])
    assert rc == 0


def test_gui_headless_smoke() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from crystra.gui.app import create_app
    from crystra.gui.rigid_editor import RigidBodyEditorDialog

    app, win = create_app()
    assert "Crystra" in win.windowTitle()
    win.load_inp(EXAMPLES_DIR / "corundum_fpa" / "corundum_fpa.inp")
    dlg = RigidBodyEditorDialog(win, win)
    dlg._active_cell()
    dlg.close()
    win.close()
    app.processEvents()
