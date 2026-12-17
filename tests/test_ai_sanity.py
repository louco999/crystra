"""Tests for deterministic physical sanity, BVS, unindexed peaks, and error diagnostics."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from crystra.ai.error_diagnostics import diagnose_error
from crystra.ai.sanity import evaluate_physical_sanity
from crystra.ai.tools import HeadlessWorkspaceAdapter
from crystra.solver.runner import PatternResult, RefinementResult


REPO_ROOT = Path(__file__).resolve().parent.parent
CORUNDUM_INP = REPO_ROOT / "examples" / "01_rietveld" / "corundum_fpa" / "corundum_fpa.inp"
TRAP_INP = REPO_ROOT / "examples" / "11_ai_coach_demo" / "corundum_ai_coach_trap" / "corundum_ai_trap.inp"


def test_corundum_converged_passes_sanity_and_bvs() -> None:
    ws = HeadlessWorkspaceAdapter(inp_path=CORUNDUM_INP)
    ok, msg, res = ws.run_refinement()
    assert ok, msg
    assert res is not None

    rep = evaluate_physical_sanity(ws.get_doc(), res)
    assert rep.overall_status == "PASS", rep.to_markdown()
    assert rep.n_fail == 0
    assert rep.bvs_summaries, "Expected Brown-Altermatt BVS summary for Al3+ in corundum"

    al_bvs = next(b for b in rep.bvs_summaries if "Al" in b.site or "Al" in b.species)
    assert al_bvs.cn == 6
    assert abs(al_bvs.bvs - 3.0) <= 0.25, f"Unexpected Al3+ BVS: {al_bvs}"
    assert 1.80 <= al_bvs.mean_dist_a <= 2.05
    assert al_bvs.shannon_expected_a is not None
    assert abs(al_bvs.shannon_expected_a - 1.915) < 0.05


def test_corundum_trap_flags_negative_beq_occ_beq_and_zero_shift() -> None:
    ws = HeadlessWorkspaceAdapter(inp_path=TRAP_INP)
    rep = evaluate_physical_sanity(ws.get_doc(), None)

    assert rep.overall_status == "FAIL"
    cats = {(it.category, it.status, it.metric) for it in rep.items}
    assert any(c == "Thermal (Beq)" and s == "FAIL" for c, s, _ in cats), rep.to_markdown()
    assert any(c == "Occupancy" and s == "WARN" and "occ + Beq" in m for c, s, m in cats), rep.to_markdown()
    assert any(c == "Instrument / Bkg" and s == "WARN" and "Zero" in m for c, s, m in cats), rep.to_markdown()


def test_high_bkg_and_unphysical_occupancy_and_unindexed_spike() -> None:
    inp = """
    xdd dummy.xy
       bkg @ 10 0 0 0 0 0 0 0 0 0 0 0
       STR(R_-3_c, TestPhase)
          Hexagonal(4.758, 12.991)
          site Al z 0.352 occ Al+3 1.35 beq 0.5
          site O  x 0.306 z 0.25 occ O-2 1.0 beq 0.6
    """
    ws = HeadlessWorkspaceAdapter(inp_text=inp)
    rep_pre = evaluate_physical_sanity(ws.get_doc(), None)
    assert rep_pre.overall_status == "FAIL"
    assert any(it.category == "Occupancy" and it.status == "FAIL" for it in rep_pre.items)
    assert any(it.category == "Instrument / Bkg" and it.status == "WARN" and "Background" in it.metric for it in rep_pre.items)

    # Inject a synthetic unindexed impurity spike at 2theta = 31.5 deg into a PatternResult
    x = np.linspace(20.0, 60.0, 401)
    y_calc = np.full_like(x, 100.0)
    y_obs = y_calc.copy()
    # Add a sharp impurity peak at 31.5 deg (height +450 counts vs sigma ~10 -> >40 sigma)
    y_obs += 450.0 * np.exp(-0.5 * ((x - 31.5) / 0.12) ** 2)
    pat = PatternResult(x=x, y_obs=y_obs, y_calc=y_calc, sigma=np.sqrt(y_obs))
    fake_res = RefinementResult(
        r_wp=12.0, r_p=9.0, r_exp=5.0, gof=2.4, mode="rietveld", patterns=[pat]
    )
    rep_spike = evaluate_physical_sanity(None, fake_res)
    assert rep_spike.unindexed_peaks, "Expected unindexed spike detector to find peak at 31.5 deg"
    assert abs(rep_spike.unindexed_peaks[0].x_pos - 31.5) < 0.25
    assert any(it.category == "Residual / Peaks" for it in rep_spike.items)


def test_error_diagnostics_classifies_key_failure_modes() -> None:
    sample_inp = "xdd missing.xye\nstr ' Pbnm\n   site Fe1 x 0 y 0 z 0 occ Fe99 1.0 beq 0.5\n"

    d1 = diagnose_error("Scan file not found: missing.xye", sample_inp)
    assert "Missing Data" in d1.category

    d2 = diagnose_error("Unknown space group on line 2", sample_inp)
    assert "Space Group" in d2.category
    assert d2.error_line == 2
    assert ">>    2 | str ' Pbnm" in d2.code_snippet

    d3 = diagnose_error("Parse error at line 2: unexpected token", sample_inp)
    assert "Syntax" in d3.category

    d4 = diagnose_error("Division by zero in VM expression", sample_inp)
    assert "Expression" in d4.category

    d5 = diagnose_error("Singular matrix encountered in Cholesky least squares", sample_inp)
    assert "Divergence" in d5.category

    d6 = diagnose_error("Unknown scattering species 'Fe99'", sample_inp)
    assert "Species" in d6.category
