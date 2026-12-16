"""Refinement session lifecycle, cooperative controls, mode registry, and output pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Protocol, Sequence
import warnings

import numpy as np

if TYPE_CHECKING:
    from crystra.crystal.hkl import HklTable, UnitCell
    from crystra.crystal.structure_factor import SiteModel, StructureFactorResult
    from crystra.crystal.symmetry import SpaceGroup
from crystra.data.registry import DataRegistry, get_default_registry
from crystra.inp.ast_nodes import (
    AstNode,
    ChargeFlippingNode,
    DIsNode,
    DirectiveNode,
    FitObjNode,
    HklIsNode,
    IndexingNode,
    InpDocument,
    OutNode,
    ParamDef,
    StrNode,
    XddNode,
    XddScrNode,
    XoIsNode,
)
from crystra.inp.parser import parse_inp
from crystra.inp.preprocessor import preprocess_inp
from crystra.solver.lsq_lm import run_lm
from crystra.solver.problem import (
    IterationSnapshot,
    OptimizationProblem,
    ParamResult,
    SolveResult,
    SolverCancelled,
    SolverConfig,
    build_scoped_eval_context,
    validate_param_equations,
)


# ---------------------------------------------------------------------------
# Public Result & Event Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class StructureResult:
    """Refined phase/structure summary compatible with GUI, M5 modules, and `out_writer`."""

    phase_idx: int
    phase_name: str = ""
    phase_type: str = "str"
    is_dummy: bool = False
    r_bragg: float | None = None
    a: float | None = None
    b: float | None = None
    c: float | None = None
    al: float | None = None
    be: float | None = None
    ga: float | None = None
    cell_volume: float | None = None
    cell_volume_esd: float | None = None
    cell_mass: float | None = None
    weight_percent: float | None = None
    weight_percent_esd: float | None = None
    corrected_weight_percent: float | None = None
    corrected_weight_percent_esd: float | None = None
    phase_MAC: float | None = None
    Phase_LAC_1_on_cm: float | None = None
    Phase_Density_g_on_cm3: float | None = None
    esds: dict[str, float] = field(default_factory=dict)
    sp_grp_char: str = ""
    sp_xyzs_txt: str = ""
    sp_xyzs_txt_with_id: str = ""
    cif_bonds_angles: str = ""
    elemental_composition: Any = None
    append_bond_lengths: list[str] | str | None = None
    append_cartesian: list[str] | str | None = None
    append_fractional: list[str] | str | None = None
    atoms: list[dict[str, Any]] = field(default_factory=list)
    reflections: list[dict[str, Any]] = field(default_factory=list)
    fourier_maps: list[Any] = field(default_factory=list)
    bonds: list[Any] = field(default_factory=list)
    angles: list[Any] = field(default_factory=list)
    auto_generated_hkls: bool = False
    hkl_prefix: str | None = None
    is_lebail: bool = False
    cell_obj: UnitCell | None = None
    sg_obj: SpaceGroup | None = None
    hkl_table: HklTable | None = None
    wavelength: float | None = None

    @property
    def volume(self) -> float | None:
        return self.cell_volume

    @property
    def sites(self) -> list[dict[str, Any]]:
        return self.atoms

    @property
    def fractional(self) -> list[str] | str | None:
        return self.append_fractional

    @property
    def cartesian(self) -> list[str] | str | None:
        return self.append_cartesian

    @property
    def bond_lengths(self) -> list[str] | str | None:
        return self.append_bond_lengths


@dataclass
class PatternResult:
    """Simulated vs observed diffraction pattern data and per-pattern fit metrics."""

    xdd_idx: int = 0
    filename: str = ""
    x: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    y_obs: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    y_calc: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    y_diff: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    bkg: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    sigma: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    fit_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    phase_curves: dict[int | str, np.ndarray] = field(default_factory=dict)
    hkl_ticks: dict[int, np.ndarray] = field(default_factory=dict)
    cum_chi2: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    r_wp: float = 0.0
    r_p: float = 0.0
    r_exp: float = 0.0
    gof: float = 1.0

    @property
    def residual(self) -> np.ndarray:
        return self.y_diff

    @property
    def tick_positions(self) -> dict[int, np.ndarray]:
        return self.hkl_ticks

    @property
    def yobs(self) -> np.ndarray:
        return self.y_obs

    @property
    def ycalc(self) -> np.ndarray:
        return self.y_calc

    @property
    def sigma_yobs(self) -> np.ndarray:
        return self.sigma


@dataclass(frozen=True)
class IterationEvent:
    """Live iteration event emitted to observers/UI threads during refinement."""

    cycle: int
    iteration: int
    chi2: float
    r_wp: float
    r_p: float
    r_exp: float
    gof: float
    lam: float
    step_norm: float
    accepted: bool
    theta: np.ndarray
    params_snapshot: dict[str, float]
    patterns_snapshot: list[PatternResult] | None = None
    temperature: float | None = None

    @property
    def iter(self) -> int:
        return self.iteration

    @property
    def rwp(self) -> float:
        return self.r_wp


@dataclass
class RefinementResult:
    """Top-level refinement output matching `PROJECT.md` and `out_writer._ResultView`."""

    converged: bool = False
    stop_reason: str = ""
    iters_run: int = 0
    cycles_run: int = 1
    r_wp: float = 0.0
    r_p: float = 0.0
    r_exp: float = 0.0
    gof: float = 0.0
    chi2: float = 0.0
    chi2_data: float = 0.0
    r_bragg_by_phase: dict[int, float] = field(default_factory=dict)
    weighted_dw: float = 0.0
    r_wp_dash: float | None = None
    r_p_dash: float | None = None
    r_exp_dash: float | None = None
    theta: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    params: dict[int | str, ParamResult] = field(default_factory=dict)
    esds: dict[int | str, float] = field(default_factory=dict)
    limits: dict[int | str, tuple[str, float]] = field(default_factory=dict)
    cov_matrix: np.ndarray | None = None
    c_matrix: np.ndarray | None = None
    corr_matrix: np.ndarray | None = None
    corr_labels: list[str] = field(default_factory=list)
    a_matrix: np.ndarray | None = None
    a_matrix_normalized: np.ndarray | None = None
    patterns: list[PatternResult] = field(default_factory=list)
    structures: list[StructureResult] = field(default_factory=list)
    reflections: list[list[dict[str, Any]]] = field(default_factory=list)
    fourier_maps: list[Any] = field(default_factory=list)
    bonds: list[Any] = field(default_factory=list)
    angles: list[Any] = field(default_factory=list)
    quant_summary: dict[str, Any] | None = None
    indexing_solutions: list[Any] = field(default_factory=list)
    cf_result: Any = None
    messages: list[str] = field(default_factory=list)
    prm_history: list[dict[str, Any]] = field(default_factory=list)
    rwp_history: list[float] = field(default_factory=list)
    written_files: list[Path] = field(default_factory=list)
    mode: str = "rietveld"
    out_path: Path | None = None
    extra_state: dict[str, Any] = field(default_factory=dict)
    callbacks: dict[str, Any] = field(default_factory=dict)

    @property
    def corr_matrix_normalized(self) -> np.ndarray | None:
        return self.corr_matrix

    @property
    def C_matrix_normalized(self) -> np.ndarray | None:
        return self.corr_matrix

    @property
    def C_matrix(self) -> np.ndarray | None:
        return self.c_matrix

    @property
    def A_matrix(self) -> np.ndarray | None:
        return self.a_matrix

    @property
    def A_matrix_normalized(self) -> np.ndarray | None:
        return self.a_matrix_normalized

    @property
    def weighted_Durbin_Watson(self) -> float:
        return self.weighted_dw

    @property
    def iters(self) -> int:
        return self.iters_run

    @classmethod
    def from_solve_result(
        cls,
        solve_res: SolveResult,
        *,
        mode: str = "rietveld",
        patterns: list[PatternResult] | None = None,
        structures: list[StructureResult] | None = None,
        r_bragg_by_phase: dict[int, float] | None = None,
        quant_summary: dict[str, Any] | None = None,
        messages: list[str] | None = None,
    ) -> RefinementResult:
        """Promote a `SolveResult` into a full `RefinementResult`."""
        structs = list(structures or [])
        refls = [list(s.reflections) for s in structs]
        rb_map = dict(r_bragg_by_phase or {})
        if not rb_map:
            for s in structs:
                if s.r_bragg is not None:
                    rb_map[s.phase_idx] = float(s.r_bragg)
        return cls(
            converged=bool(solve_res.converged),
            stop_reason=str(solve_res.stop_reason),
            iters_run=int(solve_res.iters_run),
            cycles_run=int(solve_res.cycles_run),
            r_wp=float(solve_res.r_wp),
            r_p=float(solve_res.r_p),
            r_exp=float(solve_res.r_exp),
            gof=float(solve_res.gof),
            chi2=float(solve_res.chi2),
            chi2_data=float(solve_res.chi2_data),
            r_bragg_by_phase=rb_map,
            weighted_dw=float(solve_res.weighted_dw),
            r_wp_dash=solve_res.r_wp_dash,
            r_p_dash=solve_res.r_p_dash,
            r_exp_dash=solve_res.r_exp_dash,
            theta=np.asarray(solve_res.theta, dtype=np.float64),
            params=dict(solve_res.params),
            esds=dict(solve_res.esds),
            limits=dict(solve_res.limits),
            cov_matrix=solve_res.cov_matrix,
            c_matrix=solve_res.c_matrix,
            corr_matrix=solve_res.corr_matrix_normalized,
            corr_labels=list(solve_res.corr_labels),
            a_matrix=solve_res.a_matrix,
            a_matrix_normalized=solve_res.a_matrix_normalized,
            patterns=list(patterns or []),
            structures=structs,
            reflections=refls,
            quant_summary=quant_summary,
            messages=list(messages or []),
            prm_history=list(solve_res.prm_history),
            rwp_history=list(solve_res.rwp_history),
            mode=mode,
            extra_state=dict(solve_res.extra_state),
            callbacks=dict(solve_res.callbacks),
        )


# ---------------------------------------------------------------------------
# Cooperative Cancellation & Step/Pause Controls
# ---------------------------------------------------------------------------


class IterationControlToken:
    """Thread-safe cooperative pause/resume/step/stop/break-cycle token."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._paused: bool = False
        self._step_credits: int = 0
        self._stop_requested: bool = False
        self._break_cycle_requested: bool = False

    def reset(self) -> None:
        with self._cond:
            self._paused = False
            self._step_credits = 0
            self._stop_requested = False
            self._break_cycle_requested = False
            self._cond.notify_all()

    def start_run(self) -> None:
        """Reset stop/break flags for a new run while preserving pre-armed pause/step state."""
        with self._cond:
            self._stop_requested = False
            self._break_cycle_requested = False
            self._cond.notify_all()

    @property
    def is_paused(self) -> bool:
        with self._cond:
            return self._paused

    @property
    def is_stopped(self) -> bool:
        with self._cond:
            return self._stop_requested

    @property
    def break_cycle_requested(self) -> bool:
        with self._cond:
            return self._break_cycle_requested

    def pause(self) -> None:
        with self._cond:
            self._paused = True
            self._cond.notify_all()

    def resume(self) -> None:
        with self._cond:
            self._paused = False
            self._step_credits = 0
            self._cond.notify_all()

    def step(self) -> None:
        with self._cond:
            self._paused = True
            self._step_credits += 1
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            self._stop_requested = True
            self._paused = False
            self._cond.notify_all()

    def break_cycle(self) -> None:
        with self._cond:
            self._break_cycle_requested = True
            self._paused = False
            self._cond.notify_all()

    def consume_break_cycle(self) -> bool:
        with self._cond:
            val = self._break_cycle_requested
            self._break_cycle_requested = False
            return val

    def wait_if_paused_and_check_continue(self) -> bool:
        """Block while paused (unless stepped, broken, or stopped); return False iff stopped."""
        with self._cond:
            while (
                self._paused
                and self._step_credits <= 0
                and not self._stop_requested
                and not self._break_cycle_requested
            ):
                self._cond.wait(timeout=0.05)
            if self._stop_requested:
                return False
            if self._step_credits > 0:
                self._step_credits -= 1
            return True


# ---------------------------------------------------------------------------
# Pluggable Mode Dispatcher & Registry
# ---------------------------------------------------------------------------


@dataclass
class SessionContext:
    """Context passed to registered mode handlers by `RefinementSession`."""

    doc: InpDocument
    base_dir: Path
    config: SolverConfig
    mode: str
    zoomed_range: tuple[float, float] | None
    control_token: IterationControlToken
    on_iteration_snapshot: Callable[[IterationSnapshot], bool | None]
    data_reg: DataRegistry
    extra: dict[str, Any] = field(default_factory=dict)


class ModeHandler(Protocol):
    def __call__(self, session_ctx: SessionContext) -> RefinementResult: ...


_MODE_REGISTRY: dict[str, ModeHandler] = {}

_LAZY_MODE_MODULES: dict[str, str] = {
    "rietveld": "crystra.solver.rietveld",
    "pawley": "crystra.solver.pawley_lebail",
    "lebail": "crystra.solver.pawley_lebail",
    "d_is": "crystra.solver.pawley_lebail",
    "xo_is": "crystra.solver.fit_modes",
    "fit_obj": "crystra.solver.fit_modes",
    "yobs_eqn": "crystra.solver.fit_modes",
    "fourier_map": "crystra.solver.fourier",
    "quant": "crystra.modules.quant",
    "indexing": "crystra.modules.indexing",
    "charge_flipping": "crystra.modules.charge_flipping",
    "pdf": "crystra.modules.pdf",
    "stacking_faults": "crystra.modules.stacking_faults",
    "magnetic": "crystra.modules.magnetic",
    "single_crystal": "crystra.modules.single_crystal",
    "laue": "crystra.modules.tof_laue_edxrd",
    "tof": "crystra.modules.tof_laue_edxrd",
    "edxrd": "crystra.modules.tof_laue_edxrd",
    "grs_md": "crystra.modules.grs_md",
}


def register_mode(mode: str, handler: ModeHandler) -> None:
    """Register a pluggable refinement mode handler."""
    _MODE_REGISTRY[str(mode).strip().lower()] = handler


def get_mode_handler(mode: str) -> ModeHandler | None:
    """Look up a registered mode handler, lazily importing known solver/module packages."""
    key = str(mode).strip().lower()
    if key in _MODE_REGISTRY:
        return _MODE_REGISTRY[key]
    mod_path = _LAZY_MODE_MODULES.get(key)
    if mod_path is not None:
        try:
            importlib.import_module(mod_path)
        except ImportError:
            pass
    return _MODE_REGISTRY.get(key)


def detect_mode(doc: InpDocument, mode_override: str | None = None) -> str:
    """Detect the primary refinement/analysis mode from `InpDocument` AST nodes."""
    if mode_override is not None and str(mode_override).strip():
        return str(mode_override).strip().lower()

    has_cf = False
    has_idx = False
    has_pdf = False
    has_md = False
    has_grs = False
    has_xdd_scr = False
    is_laue = False
    has_mag = False
    has_tof = False
    has_edxrd = False
    has_neutron = False
    has_pk_xo = False
    has_edxrd_energy = False
    has_str = False
    has_hkl_is = False
    has_lebail = False
    has_d_is = False
    has_xo_is = False
    has_fit_obj = False
    has_yobs_eqn = False

    for node in doc.root.iter_subtree():
        if "neutron_data" in node.attrs or getattr(node, "is_neutron", False):
            has_neutron = True
        if "gui_tof_t0" in node.node_params or "gui_tof_t1" in node.node_params or "gui_tof_t0" in node.attrs or "gui_tof_t1" in node.attrs:
            has_tof = True
        if "pk_xo" in node.node_params or "pk_xo" in node.attrs:
            has_pk_xo = True
        if "d_spacing_to_energy_in_eV_for_f1_f11" in node.node_params or "d_spacing_to_energy_in_eV_for_f1_f11" in node.attrs:
            has_edxrd_energy = True
        if getattr(node, "data_format", None) in ("tof_xye", "tof_gsas"):
            has_tof = True

        if isinstance(node, ChargeFlippingNode) or node.node_type == "charge_flipping":
            has_cf = True
        elif isinstance(node, IndexingNode) or node.node_type == "indexing":
            has_idx = True
        elif (
            any(
                k in node.attrs
                for k in (
                    "index_d",
                    "index_th2",
                    "index_peaks",
                    "index_x0",
                    "index_x0_list",
                    "indexing_solutions_input",
                    "try_space_groups",
                    "try_space_groups_list",
                    "index_lam",
                )
            )
            or "index_lam" in node.node_params
            or "index_x0" in node.node_params
        ):
            has_idx = True
        elif isinstance(node, DirectiveNode) and node.keyword in ("pdf_data", "pdf_generate"):
            has_pdf = True
        elif "pdf_data" in node.attrs or "pdf_generate" in node.attrs:
            has_pdf = True
        elif "molecular_dynamics" in node.attrs or "molecular_dynamics" in node.node_params:
            has_md = True
        elif node.node_type == "restraint" and getattr(node, "kind", None) == "grs_interaction":
            has_grs = True
        elif isinstance(node, XddScrNode) or node.node_type == "xdd_scr":
            has_xdd_scr = True
            fp = str(getattr(node, "file_path", "") or "").strip().lower()
            if fp.endswith(".hkl-lam"):
                is_laue = True
        elif isinstance(node, StrNode) and not node.is_dummy:
            has_str = True
            if node.mag_space_group or node.attrs.get("mag_space_group"):
                has_mag = True
        elif isinstance(node, HklIsNode):
            has_hkl_is = True
            lb_p = node.node_params.get("lebail")
            if isinstance(lb_p, ParamDef) and lb_p.expr is None and abs(lb_p.initial_value - 1.0) < 1e-6:
                has_lebail = True
        elif isinstance(node, DIsNode):
            has_d_is = True
        elif isinstance(node, XoIsNode):
            has_xo_is = True
        elif isinstance(node, FitObjNode):
            has_fit_obj = True
        if "yobs_eqn" in node.attrs:
            has_yobs_eqn = True

    if has_xdd_scr and not is_laue:
        if "Laue_Lam" in (doc.source_text or ""):
            is_laue = True

    if not has_tof and has_neutron and has_pk_xo and (has_str or has_hkl_is or has_d_is):
        has_tof = True
    if not has_tof and (has_pk_xo or has_edxrd_energy) and (has_str or has_hkl_is or has_d_is):
        has_edxrd = True

    if has_cf:
        return "charge_flipping"
    if has_idx:
        return "indexing"
    if has_pdf:
        return "pdf"
    if has_md:
        return "grs_md"
    if has_grs and not doc.xdds and not has_yobs_eqn and not has_xdd_scr and not has_hkl_is and not has_d_is and not has_xo_is and not has_fit_obj:
        return "grs_md"
    has_powder_xdd = any(isinstance(n, XddNode) or getattr(n, "node_type", "") == "xdd" for n in doc.xdds)
    if has_xdd_scr and not has_powder_xdd:
        return "laue" if is_laue else "single_crystal"
    if has_tof:
        return "tof"
    if has_edxrd:
        return "edxrd"
    if has_mag:
        return "magnetic"
    if has_str:
        return "rietveld"
    if has_hkl_is:
        return "lebail" if has_lebail else "pawley"
    if has_d_is:
        return "d_is"
    if has_xo_is:
        return "xo_is"
    if has_fit_obj:
        return "fit_obj"
    if has_yobs_eqn:
        return "yobs_eqn"
    return "generic"


# ---------------------------------------------------------------------------
# Generic Fallback Driver (Standalone OptimizationProblem / fit_obj / penalties)
# ---------------------------------------------------------------------------


def _run_generic_fallback(session_ctx: SessionContext) -> RefinementResult:
    doc = session_ctx.doc
    cfg = session_ctx.config

    if doc.xdds and not cfg.only_penalties and not any(n.node_type == "restraint" for n in doc.root.iter_subtree()):
        from crystra.solver.fit_modes import solve_fit_obj

        _sres, rres = solve_fit_obj(
            doc,
            base_dir=session_ctx.base_dir,
            config=cfg,
            zoomed_range=session_ctx.zoomed_range,
            on_iteration=session_ctx.on_iteration_snapshot,
            data_reg=session_ctx.data_reg,
            control_token=session_ctx.control_token,
        )
        rres.mode = session_ctx.mode
        return rres

    x_grid: np.ndarray | None = None
    y_obs_data: np.ndarray | None = None
    weights_data: np.ndarray | None = None
    if doc.xdds:
        from crystra.solver.pawley_lebail import safe_build_xdd_context

        xctx = safe_build_xdd_context(doc, doc.xdds[0], base_dir=session_ctx.base_dir, data_reg=session_ctx.data_reg)
        mask = xctx.window.fit_mask.copy() if xctx.window is not None else np.ones(xctx.x_grid.shape, dtype=bool)
        if session_ctx.zoomed_range is not None:
            lo, hi = session_ctx.zoomed_range
            mask &= (xctx.x_grid >= float(lo)) & (xctx.x_grid <= float(hi))
        x_grid = xctx.x_grid[mask]
        if xctx.y_obs is not None:
            y_obs_data = xctx.y_obs[mask]
        if xctx.sigma is not None and xctx.is_xye_weighting:
            s_m = np.where(xctx.sigma[mask] > 0.0, xctx.sigma[mask], 1.0)
            weights_data = 1.0 / (s_m * s_m)

    problem = OptimizationProblem.from_inp(
        doc,
        x_grid=x_grid,
        y_obs_data=y_obs_data,
        weights_data=weights_data,
        config=cfg,
    )

    orig_apply = problem.apply_updates_and_check_stop

    def _wrapped_apply(th: np.ndarray, prev_th: np.ndarray, reserved: Any = None, rng: Any = None):
        new_th, stop_req, reason = orig_apply(th, prev_th, reserved=reserved, rng=rng)
        if session_ctx.control_token.consume_break_cycle():
            problem.last_break_cycle_requested = True
            reason = reason or "break_cycle"
        return new_th, stop_req, reason

    problem.should_stop = lambda tok=session_ctx.control_token: bool(tok.is_stopped)
    problem.apply_updates_and_check_stop = _wrapped_apply  # type: ignore[method-assign]

    if cfg.temperature_schedule or cfg.temperature is not None or cfg.auto_t:
        from crystra.solver.sa import run_simulated_annealing

        solve_res = run_simulated_annealing(
            problem,
            cfg,
            on_iteration=session_ctx.on_iteration_snapshot,
        )
    else:
        solve_res = run_lm(
            problem,
            cfg,
            on_iteration=session_ctx.on_iteration_snapshot,
        )
    return RefinementResult.from_solve_result(solve_res, mode=session_ctx.mode)


# ---------------------------------------------------------------------------
# System Hooks & Post-OUT Patching Helpers
# ---------------------------------------------------------------------------


def _run_system_hooks(
    doc: InpDocument,
    hook_keyword: str,
    base_dir: Path,
    *,
    allow_system_hooks: bool,
    system_hook_runner: Callable[[str, str, Path], None] | None,
    result: RefinementResult,
) -> None:
    nodes = [
        ch
        for ch in doc.root.children
        if isinstance(ch, DirectiveNode) and ch.keyword == hook_keyword
    ]
    if not nodes:
        return

    for node in nodes:
        cmd = str(node.args[0] if node.args else "").strip()
        if not cmd:
            continue
        if not allow_system_hooks:
            skipped = result.extra_state.setdefault("skipped_system_hooks", [])
            skipped.append((hook_keyword, cmd))
            continue
        if system_hook_runner is not None:
            system_hook_runner(hook_keyword, cmd, base_dir)
            recorded = result.extra_state.setdefault("system_hook_results", [])
            recorded.append((hook_keyword, cmd, 0, "", ""))
            continue
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(base_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        recorded = result.extra_state.setdefault("system_hook_results", [])
        recorded.append((hook_keyword, cmd, proc.returncode, proc.stdout, proc.stderr))


def _patch_out_text_for_generated_blocks(
    out_path: Path,
    doc: InpDocument,
    result: RefinementResult,
) -> None:
    """Insert auto-generated `load hkl_m_d_th2 I` blocks into `.out` when absent from `.inp`."""
    need_hkl_insert = [
        s
        for s in result.structures
        if s.phase_type == "hkl_Is" and s.auto_generated_hkls and s.reflections
    ]
    if not need_hkl_insert or not out_path.is_file():
        return

    from crystra.solver.pawley_lebail import format_hkl_m_d_th2_block

    text = out_path.read_text(encoding="utf-8", errors="replace")

    # Find each `hkl_Is` section and append `load hkl_m_d_th2 I { ... }` after its `space_group` line (or block end)
    hkl_nodes = [n for n in doc.root.iter_subtree() if isinstance(n, HklIsNode)]
    if not hkl_nodes:
        return

    struct_by_idx = {s.phase_idx: s for s in result.structures}
    all_phases = [
        n for n in doc.root.iter_subtree() if isinstance(n, (StrNode, HklIsNode, DIsNode, XoIsNode))
    ]

    # Locate `hkl_Is` keyword positions in text in order
    hkl_spans = [m.start() for m in re.finditer(r"\bhkl_Is\b", text)]
    if not hkl_spans:
        return

    insertions: list[tuple[int, str]] = []
    hkl_seq_idx = 0
    for p_idx, pnode in enumerate(all_phases):
        if not isinstance(pnode, HklIsNode):
            continue
        if hkl_seq_idx >= len(hkl_spans):
            break
        start_pos = hkl_spans[hkl_seq_idx]
        next_pos = hkl_spans[hkl_seq_idx + 1] if (hkl_seq_idx + 1 < len(hkl_spans)) else len(text)
        section = text[start_pos:next_pos]
        st = struct_by_idx.get(p_idx)
        if st is None or not st.auto_generated_hkls or not st.reflections or "load hkl_m_d_th2" in section:
            hkl_seq_idx += 1
            continue
        sg_m = re.search(r"^\s*space_group\b[^\n]*", section, re.MULTILINE)
        block_str = format_hkl_m_d_th2_block(
            st.reflections,
            prefix=st.hkl_prefix,
            refined=not st.is_lebail,
        )
        if sg_m is not None:
            ins_at = start_pos + sg_m.end()
            insertions.append((ins_at, "\n" + block_str))
        else:
            ins_at = next_pos
            prefix_nl = "" if text[:ins_at].endswith("\n") else "\n"
            insertions.append((ins_at, prefix_nl + block_str + "\n"))
        hkl_seq_idx += 1

    if insertions:
        for ins_at, payload in sorted(insertions, key=lambda x: x[0], reverse=True):
            text = text[:ins_at] + payload + text[ins_at:]
        out_path.write_text(text, encoding="utf-8")


def _has_fourier_map_directives(doc: InpDocument) -> bool:
    return any(
        isinstance(n, StrNode)
        and not n.is_dummy
        and ("fourier_map" in n.attrs or "fourier_map" in n.node_params)
        for n in doc.root.iter_subtree()
    )


def _is_enabled_fourier_map_line(trailing: str) -> bool:
    """Return False if `fourier_map` line carries an explicit zero/disabled literal."""
    arg_str = trailing.split("'", 1)[0].strip()
    if not arg_str:
        return True
    tok0 = arg_str.split()[0]
    if tok0.startswith("!"):
        tok0 = tok0[1:]
    try:
        return abs(float(tok0)) > 1e-12
    except ValueError:
        return True


def _patch_out_text_for_fourier_maps(
    out_path: Path,
    result: RefinementResult,
    doc: InpDocument | None = None,
) -> None:
    """Append commented `fourier_map` peak coordinates after each enabled `fourier_map` block in `.out`."""
    maps = list(getattr(result, "fourier_maps", ()) or ())
    if not maps or not out_path.is_file():
        return

    from crystra.solver.fourier import format_fourier_peaks_comment

    text = out_path.read_text(encoding="utf-8", errors="replace")
    phase_header_re = re.compile(r"(?m)^[ \t]*(dummy_str|str|hkl_Is|d_Is|xo_Is)\b")
    fm_line_re = re.compile(r"(?m)^[ \t]*fourier_map\b([^\n]*)")
    sub_kw_re = re.compile(
        r"(?m)^[ \t]*(?:fourier_map(?:_formula)?|min_grid_spacing|extend_calculated_sphere_to|"
        r"correct_for_atomic_scattering_factors|f_atom_type|f_atom_quantity)\b[^\n]*"
    )
    boundary_re = re.compile(r"(?m)^[ \t]*(?:dummy_str|str|hkl_Is|d_Is|xo_Is|xdd|site|rigid|occ_merge)\b")

    phase_headers = list(phase_header_re.finditer(text))
    all_phases = (
        [
            n
            for n in doc.root.iter_subtree()
            if n.node_type in ("str", "hkl_Is", "d_Is", "xo_Is")
        ]
        if doc is not None
        else []
    )
    use_phase_idx_match = doc is not None and len(phase_headers) == len(all_phases)

    def _inside_dummy_str(pos: int) -> bool:
        last_kw: str | None = None
        for ph in phase_headers:
            if ph.start() > pos:
                break
            last_kw = ph.group(1)
        return last_kw == "dummy_str"

    enabled_fm_spans: list[tuple[int, int]] = []
    all_fm_matches = [
        m
        for m in fm_line_re.finditer(text)
        if _is_enabled_fourier_map_line(m.group(1)) and not _inside_dummy_str(m.start())
    ]
    for i, fm_m in enumerate(all_fm_matches):
        nxt = all_fm_matches[i + 1].start() if (i + 1 < len(all_fm_matches)) else len(text)
        enabled_fm_spans.append((fm_m.start(), nxt))

    insertions: list[tuple[int, str]] = []
    tail_blocks: list[str] = []

    for idx, fm in enumerate(maps):
        comment_blk = format_fourier_peaks_comment(fm)
        span_pair: tuple[int, int] | None = None
        if use_phase_idx_match and 0 <= fm.phase_idx < len(phase_headers):
            p_start = phase_headers[fm.phase_idx].start()
            p_end = (
                phase_headers[fm.phase_idx + 1].start()
                if (fm.phase_idx + 1 < len(phase_headers))
                else len(text)
            )
            if phase_headers[fm.phase_idx].group(1) != "dummy_str":
                for fm_m in fm_line_re.finditer(text, p_start, p_end):
                    if _is_enabled_fourier_map_line(fm_m.group(1)):
                        span_pair = (fm_m.start(), p_end)
                        break
        elif idx < len(enabled_fm_spans):
            span_pair = enabled_fm_spans[idx]

        if span_pair is not None:
            start_pos, next_limit = span_pair
            bnd_m = boundary_re.search(text, start_pos + 1, next_limit)
            end_limit = bnd_m.start() if bnd_m is not None else next_limit
            section = text[start_pos:end_limit]
            last_end = 0
            for sm in sub_kw_re.finditer(section):
                last_end = max(last_end, sm.end())
            # Also include braced `load f_atom_type ... { ... }` block if present in section
            f_load_m = re.search(r"(?s)\bload\s+f_atom_type\b.*?\{.*?\}", section)
            if f_load_m is not None:
                last_end = max(last_end, f_load_m.end())
            ins_at = start_pos + last_end
            line_nl = text.find("\n", ins_at)
            if line_nl != -1 and line_nl < end_limit:
                ins_at = line_nl
            insertions.append((ins_at, "\n" + comment_blk))
        else:
            tail_blocks.append(comment_blk)

    if insertions:
        for ins_at, payload in sorted(insertions, key=lambda x: x[0], reverse=True):
            text = text[:ins_at] + payload + text[ins_at:]
    if tail_blocks:
        if text and not text.endswith("\n"):
            text += "\n"
        text += "\n".join(tail_blocks) + "\n"
    if insertions or tail_blocks:
        out_path.write_text(text, encoding="utf-8")


def _patch_out_text_for_charge_flipping(
    out_path: Path,
    doc: InpDocument,
    result: RefinementResult,
) -> None:
    """Emit picked Charge Flipping `site` blocks and R-factor readback comment into `.out`."""
    cf_res = result.cf_result
    if cf_res is None or not out_path.is_file():
        return
    picked = getattr(cf_res, "picked_sites", ()) or ()
    lines_to_add: list[str] = [f"\t' R_factor = {float(cf_res.r_factor):.5f}"]
    for pk in picked:
        lines_to_add.append(
            f"\tsite {pk.label} num_posns {int(pk.multiplicity)} "
            f"x {float(pk.x):.5f} y {float(pk.y):.5f} z {float(pk.z):.5f} "
            f"occ {pk.element} {float(pk.occ):.4f} beq {float(pk.beq):.4f}"
        )
    text = out_path.read_text(encoding="utf-8", errors="replace")
    if text and not text.endswith("\n"):
        text += "\n"
    text += "\n".join(lines_to_add) + "\n"
    out_path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Crystal Output Export Helpers
# ---------------------------------------------------------------------------


def export_phase_cif(
    path: Path | str,
    structure: StructureResult,
    *,
    include_adps: bool = True,
    include_bonds_angles: bool = False,
    data_name: str = "phase",
    with_id: bool = False,
) -> Path:
    """Write CIF structure (and optional ADPs / bonds-angles) from a `StructureResult`."""
    if structure.cell_obj is None or structure.sg_obj is None:
        raise ValueError("StructureResult must carry cell_obj and sg_obj for CIF export.")
    from crystra.crystal.structure_factor import SiteModel

    site_models: list[SiteModel] = []
    site_esds: dict[str, dict[str, float]] = {}
    adp_esds: dict[str, dict[str, float]] = {}
    for a in structure.atoms:
        lbl = str(a.get("site", "X"))
        sp = str(a.get("atom", "X"))
        xyz = (float(a["x"]), float(a["y"]), float(a["z"]))
        occ = float(a.get("occ", 1.0))
        beq = float(a.get("beq", 0.0))
        u6 = None
        if a.get("has_adps"):
            u6 = (
                float(a.get("u11", 0.0)),
                float(a.get("u22", 0.0)),
                float(a.get("u33", 0.0)),
                float(a.get("u12", 0.0)),
                float(a.get("u13", 0.0)),
                float(a.get("u23", 0.0)),
            )
        site_models.append(SiteModel(xyz=xyz, occupancies=((sp, occ),), beq=beq, u6=u6, label=lbl))
        s_e: dict[str, float] = {}
        for k in ("x", "y", "z", "occ", "beq"):
            ev = a.get(f"{k}_esd")
            if ev is not None:
                s_e[k] = float(ev)
        if s_e:
            site_esds[lbl] = s_e
        if u6 is not None:
            a_e: dict[str, float] = {}
            for k in ("u11", "u22", "u33", "u12", "u13", "u23"):
                ev = a.get(f"{k}_esd")
                if ev is not None:
                    a_e[k] = float(ev)
            if a_e:
                adp_esds[lbl] = a_e

    from crystra.crystal import io_formats as _crystal_io

    p = _crystal_io.write_cif_str(
        path,
        structure.cell_obj,
        structure.sg_obj,
        site_models,
        phase_name=structure.phase_name or None,
        data_name=data_name,
        cell_esds=structure.esds,
        site_esds=site_esds or None,
        with_id=with_id,
    )
    if include_adps and any(sm.u6 is not None for sm in site_models):
        _crystal_io.write_cif_adps(p, site_models, adp_esds=adp_esds or None, append=True)
    if include_bonds_angles and site_models:
        _crystal_io.write_cif_bonds_angles(p, structure.cell_obj, structure.sg_obj, site_models, append=True)
    return p


def export_phase_fcf(path: Path | str, structure: StructureResult, *, data_name: str = "refinement") -> Path:
    """Write `.fcf` reflection table from a `StructureResult`."""
    if structure.cell_obj is None or structure.sg_obj is None or structure.hkl_table is None:
        raise ValueError("StructureResult must carry cell_obj, sg_obj, and hkl_table for FCF export.")
    refls = structure.reflections
    hkls_arg: Any = structure.hkl_table
    if refls and len(refls) != len(structure.hkl_table):
        hkls_arg = [(int(r["H"]), int(r["K"]), int(r["L"])) for r in refls]
    f2_calc = np.array([float(r.get("I_no_scale_pks", r.get("Fcalc", 0.0) ** 2)) for r in refls], dtype=np.float64)
    f2_meas = np.array([float(r.get("Iobs_no_scale_pks", 0.0)) for r in refls], dtype=np.float64)
    f2_sig = np.array([float(r.get("Iobs_no_scale_pks_err", 0.0)) for r in refls], dtype=np.float64)
    from crystra.crystal import io_formats as _crystal_io

    return _crystal_io.write_fcf(
        path,
        structure.cell_obj,
        structure.sg_obj,
        hkls_arg,
        f2_calc,
        f2_meas,
        f2_sig,
        data_name=data_name,
    )


def export_phase_ticks(
    path: Path | str,
    structure: StructureResult,
    *,
    x_min: float | None = None,
    x_max: float | None = None,
) -> Path:
    """Write `ticks.txt` reflection table from a `StructureResult`."""
    if structure.hkl_table is None or structure.wavelength is None:
        raise ValueError("StructureResult must carry hkl_table and wavelength for ticks export.")
    intens = np.array([float(r.get("I_after_scale_pks", 0.0)) for r in structure.reflections], dtype=np.float64)
    if intens.size != len(structure.hkl_table):
        intens = None  # type: ignore[assignment]
    from crystra.crystal import io_formats as _crystal_io

    return _crystal_io.write_ticks(
        path,
        structure.hkl_table,
        float(structure.wavelength),
        intens,
        x_min=x_min,
        x_max=x_max,
    )


# ---------------------------------------------------------------------------
# RefinementSession
# ---------------------------------------------------------------------------


def _normalize_callbacks(
    observer: Callable[[IterationEvent], Any] | None,
    callbacks: Any,
) -> list[Callable[[IterationEvent], Any]]:
    listeners: list[Callable[[IterationEvent], Any]] = []
    if observer is not None:
        listeners.append(observer)
    if callbacks is None:
        return listeners
    if callable(callbacks):
        listeners.append(callbacks)
    elif isinstance(callbacks, Mapping):
        for key in ("on_iteration", "observer", "iteration"):
            cb = callbacks.get(key)
            if callable(cb):
                listeners.append(cb)
    elif isinstance(callbacks, Sequence) and not isinstance(callbacks, (str, bytes)):
        for item in callbacks:
            if callable(item):
                listeners.append(item)
    return listeners


def _fill_topnode_xdd_out_if_empty(
    doc: InpDocument,
    result: RefinementResult,
    *,
    base_dir: Path,
) -> None:
    """Handle `xdd_out` on `yobs_eqn` documents without an explicit `xdd` block."""
    if doc.xdds or not result.patterns:
        return
    pat = result.patterns[0]
    xs = list(pat.x) if pat.x is not None else []
    if not xs:
        return
    yobs = list(pat.y_obs) if pat.y_obs is not None else []
    ycalc = list(pat.y_calc) if pat.y_calc is not None else []
    sigma = list(pat.sigma) if pat.sigma is not None else []
    bkg = list(pat.bkg) if pat.bkg is not None else []

    from crystra.inp import out_writer as _out_writer

    view = _out_writer._ResultView.from_raw(result)
    phases = _out_writer._phase_nodes(doc)
    md_alias_map = _out_writer._build_md_alias_map(doc)
    state, id_vals, id_esds = _out_writer._build_global_state(doc, view, md_alias_map)

    for node in doc.root.iter_subtree():
        if not isinstance(node, OutNode) or node.out_kind != "xdd_out" or not node.file_path:
            continue
        target = _out_writer._resolve_output_target(doc, node.file_path, base_dir)
        if target.exists() and target.stat().st_size > 0:
            continue
        parent_scope = node.parent or doc.root
        x1, x2 = float(xs[0]), float(xs[-1])
        cbs = {
            "Yobs_at": lambda xq, _xs=xs, _ys=yobs: _out_writer._interp_array_at(_xs, _ys, float(xq)),
            "Ycalc_at": lambda xq, _xs=xs, _ys=ycalc: _out_writer._interp_array_at(_xs, _ys, float(xq)),
            "Bkg_at": lambda xq, _xs=xs, _ys=bkg: _out_writer._interp_array_at(_xs, _ys, float(xq)),
            "Yobs_Sigma_at": lambda xq, _xs=xs, _ys=sigma: _out_writer._interp_array_at(_xs, _ys, float(xq)),
        }
        ctx = _out_writer._make_scoped_eval_context(
            doc, parent_scope, view, state, id_vals, id_esds, phases, callbacks=cbs
        )
        parts: list[str] = []
        for idx, xv in enumerate(xs):
            ctx.reserved.update(
                {
                    "X": float(xv),
                    "Xi": float(idx),
                    "X1": x1,
                    "X2": x2,
                    "Yobs": float(yobs[idx]) if idx < len(yobs) else 0.0,
                    "Ycalc": float(ycalc[idx]) if idx < len(ycalc) else 0.0,
                    "SigmaYobs": float(sigma[idx]) if idx < len(sigma) else 0.0,
                }
            )
            parts.append(_out_writer._eval_records(doc, node.records, ctx, parent_scope, id_esds))
        target.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(parts)
        if node.append and target.exists():
            with target.open("a", encoding="utf-8") as fh:
                fh.write(text)
        else:
            target.write_text(text, encoding="utf-8")


def _has_output_directives(doc: InpDocument) -> bool:
    for node in doc.root.iter_subtree():
        if isinstance(node, DirectiveNode) and node.keyword in (
            "out_prm_vals_on_convergence",
            "out_prm_vals_per_iteration",
            "system_before_save_OUT",
            "system_after_save_OUT",
        ):
            return True
        if node.node_type in ("out", "xdd_out", "phase_out", "atom_out"):
            return True
        for k in ("out_file", "out_rwp", "out_prm_vals_on_convergence", "out_prm_vals_per_iteration"):
            if k in node.attrs:
                return True
    return False


class _SnapshotDispatcher:
    """Callable wrapper exposing dynamic `animate_enabled` gate to `lsq_lm.run_lm`."""

    __slots__ = ("_session",)

    def __init__(self, session: RefinementSession) -> None:
        self._session = session

    @property
    def animate_enabled(self) -> bool:
        return self._session.should_capture_pattern_snapshot()

    @property
    def needs_snapshots(self) -> bool:
        return self._session.needs_iteration_snapshots()

    def __call__(self, snap: IterationSnapshot) -> bool | None:
        return self._session._on_iteration_snapshot(snap)


class RefinementSession:
    """Unified session controller driving refinement modes, cooperative controls, and outputs."""

    def __init__(
        self,
        doc: InpDocument,
        observer: Optional[Callable[[IterationEvent], Any]] = None,
        *,
        base_dir: Path | str | None = None,
        out_path: Path | str | None = None,
        original_text: str | None = None,
        callbacks: Any = None,
        mode: str | None = None,
        allow_system_hooks: bool = True,
        system_hook_runner: Callable[[str, str, Path], None] | None = None,
        write_outputs: bool = True,
        data_reg: DataRegistry | None = None,
        animate_patterns: bool = False,
        animate_min_interval_s: float = 0.10,
        interactive_continue: bool = False,
    ) -> None:
        self._doc = doc
        self._listeners = _normalize_callbacks(observer, callbacks)
        self._base_dir = self._resolve_base_dir(doc, base_dir)
        self._out_path = Path(out_path) if out_path is not None else None
        self._original_text = original_text
        self._mode_override = mode
        self._allow_system_hooks = bool(allow_system_hooks)
        self._system_hook_runner = system_hook_runner
        self._write_outputs = bool(write_outputs)
        self._data_reg = data_reg if data_reg is not None else get_default_registry()
        self._animate_patterns = bool(animate_patterns)
        self._animate_min_interval_s = max(0.0, float(animate_min_interval_s))
        self._interactive_continue = bool(interactive_continue)
        self._last_pattern_emit_ts: float = -1.0

        self._control_token = IterationControlToken()
        self._state_lock = threading.Lock()
        self._is_running: bool = False
        self._last_result: RefinementResult | None = None

    @staticmethod
    def _resolve_base_dir(doc: InpDocument, base_dir: Path | str | None) -> Path:
        if base_dir is not None:
            return Path(base_dir)
        if doc.source_name and doc.source_name not in ("<inline>", "<lam>"):
            p = Path(doc.source_name)
            if p.parent.exists():
                return p.parent
        return Path.cwd()

    @property
    def doc(self) -> InpDocument:
        return self._doc

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    @property
    def control_token(self) -> IterationControlToken:
        return self._control_token

    @property
    def is_paused(self) -> bool:
        return self._control_token.is_paused

    @property
    def is_stopped(self) -> bool:
        return self._control_token.is_stopped

    @property
    def is_running(self) -> bool:
        with self._state_lock:
            return self._is_running

    @property
    def last_result(self) -> RefinementResult | None:
        with self._state_lock:
            return self._last_result

    def pause(self) -> None:
        self._control_token.pause()

    def resume(self) -> None:
        self._control_token.resume()

    def step(self) -> None:
        self._control_token.step()

    def stop(self) -> None:
        self._control_token.stop()

    def break_cycle(self) -> None:
        self._control_token.break_cycle()

    def add_observer(self, observer: Callable[[IterationEvent], Any]) -> None:
        if callable(observer) and observer not in self._listeners:
            self._listeners.append(observer)

    @property
    def animate_patterns(self) -> bool:
        return self._animate_patterns

    def set_animate_patterns(self, enabled: bool) -> None:
        self._animate_patterns = bool(enabled)

    def needs_iteration_snapshots(self) -> bool:
        return any(getattr(cb, "needs_snapshots", True) for cb in self._listeners)

    def should_capture_pattern_snapshot(self) -> bool:
        if not self._animate_patterns or not self._listeners:
            return False
        if self._control_token.is_paused:
            return True
        if self._last_pattern_emit_ts < 0.0:
            return True
        return (time.monotonic() - self._last_pattern_emit_ts) >= self._animate_min_interval_s

    def _on_iteration_snapshot(self, snap: IterationSnapshot) -> bool | None:
        if not self._control_token.wait_if_paused_and_check_continue():
            return False

        pats_snap: list[PatternResult] | None = None
        if snap.patterns_snapshot:
            pats_snap = [
                PatternResult(
                    xdd_idx=int(pf.xdd_idx),
                    x=pf.x,
                    y_obs=pf.y_obs,
                    y_calc=pf.y_calc,
                    y_diff=pf.y_diff,
                )
                for pf in snap.patterns_snapshot
            ]
            self._last_pattern_emit_ts = time.monotonic()

        _need_snap = self.needs_iteration_snapshots()
        ev = IterationEvent(
            cycle=int(snap.cycle),
            iteration=int(snap.iter),
            chi2=float(snap.chi2),
            r_wp=float(snap.r_wp),
            r_p=float(snap.r_p),
            r_exp=float(snap.r_exp),
            gof=float(snap.gof),
            lam=float(snap.marquardt_lambda),
            step_norm=float(snap.step_norm),
            accepted=bool(snap.accepted),
            theta=(
                (np.asarray(snap.theta, dtype=np.float64) if snap.theta is not None else np.zeros(0, dtype=np.float64))
                if _need_snap
                else np.empty(0, dtype=np.float64)
            ),
            params_snapshot=dict(snap.params) if _need_snap else {},
            patterns_snapshot=pats_snap,
            temperature=snap.temperature,
        )
        for cb in list(self._listeners):
            try:
                res = cb(ev)
                if res is False:
                    return False
            except Exception:
                # Listener UI exceptions must not abort the solver thread
                pass
        if self._control_token.is_stopped:
            return False
        return True

    def run(
        self,
        iters_override: int | None = None,
        zoomed_range: tuple[float, float] | None = None,
    ) -> RefinementResult:
        """Execute refinement and run the 5-stage output pipeline if configured."""
        self._control_token.start_run()
        self._last_pattern_emit_ts = -1.0
        prev_run_idx = getattr(self._doc, "_run_idx", 0)
        with self._state_lock:
            self._is_running = True
        run_messages: list[str] = []

        try:
            cfg = SolverConfig.from_inp(self._doc)
            if iters_override is not None:
                cfg.iters = int(iters_override)
                cfg.iters_explicit = True
                cfg.validate()
            elif (
                self._interactive_continue
                and cfg.continue_after_convergence
                and not cfg.iters_explicit
            ):
                cfg.interactive_continue = True

            mode = detect_mode(self._doc, self._mode_override)
            n_runs = 1 if cfg.num_runs is None else max(0, int(cfg.num_runs))
            if n_runs == 0:
                empty_res = RefinementResult(
                    converged=False,
                    stop_reason="num_runs_0",
                    iters_run=0,
                    cycles_run=0,
                    r_wp=0.0,
                    r_p=0.0,
                    r_exp=0.0,
                    gof=0.0,
                    chi2=0.0,
                    chi2_data=0.0,
                    mode=mode,
                )
                with self._state_lock:
                    self._last_result = empty_res
                return empty_res

            init_param_vals = (
                {p.id: float(p.initial_value) for p in self._doc.params.all_params if p.expr is None}
                if n_runs > 1
                else {}
            )
            result: RefinementResult | None = None
            from crystra.inp import out_writer as _out_writer
            rietveld_model_cache: dict[str, Any] | None = (
                {} if n_runs > 1 else None
            )

            try:
                for run_idx in range(n_runs):
                    if self._control_token.is_stopped:
                        break
                    if run_idx > 0:
                        if not cfg.continue_after_convergence:
                            for p in self._doc.params.all_params:
                                if p.expr is None and p.id in init_param_vals:
                                    p.initial_value = init_param_vals[p.id]
                        else:
                            # Apply val_on_continue on carry-over parameters when present
                            voc_id_vals = {
                                p.id: float(p.initial_value)
                                for p in self._doc.params.all_params
                                if p.expr is None
                            }
                            for p in self._doc.params.all_params:
                                voc_attr = p.attrs.get("val_on_continue")
                                if voc_attr is not None and getattr(voc_attr, "expr", None) is not None:
                                    voc_ctx = build_scoped_eval_context(
                                        self._doc,
                                        voc_id_vals,
                                        scope_node=p.owner_node or p.scope_node or self._doc.root,
                                    )
                                    p.initial_value = float(voc_attr.expr.eval_float(voc_ctx))
                                    voc_id_vals[p.id] = p.initial_value
                    setattr(self._doc, "_run_idx", run_idx)
                    if run_idx == 0:
                        pre_id_values = {
                            p.id: float(p.initial_value) for p in self._doc.params.all_params if p.expr is None
                        }
                        val_eval_cache: dict[int, float] = {}
                        val_ctx_cache: dict[int, Any] = {}
                        val_reserved = {
                            "Peak_Calculation_Step": 0.01,
                            "X1": 10.0,
                            "X2": 90.0,
                            "Run_Number": float(run_idx),
                        }

                        def _get_val_ctx(pdef: ParamDef) -> Any:
                            sc = pdef.owner_node or pdef.scope_node or self._doc.root
                            sc_id = id(sc)
                            cached_ctx = val_ctx_cache.get(sc_id)
                            if cached_ctx is None:
                                cached_ctx = build_scoped_eval_context(
                                    self._doc,
                                    pre_id_values,
                                    scope_node=sc,
                                    reserved=val_reserved,
                                    eval_cache=val_eval_cache,
                                    shared_eval_cache=True,
                                )
                                val_ctx_cache[sc_id] = cached_ctx
                            return cached_ctx

                        validate_param_equations(
                            self._doc,
                            _get_val_ctx,
                            allow_deferred_callbacks=True,
                            should_stop=lambda: self._control_token.is_stopped,
                        )
                    session_extra: dict[str, Any] = {
                        "write_outputs": self._write_outputs,
                        "run_idx": run_idx,
                    }
                    if rietveld_model_cache is not None:
                        session_extra["_rietveld_model_cache"] = rietveld_model_cache
                    session_ctx = SessionContext(
                        doc=self._doc,
                        base_dir=self._base_dir,
                        config=cfg,
                        mode=mode,
                        zoomed_range=zoomed_range,
                        control_token=self._control_token,
                        on_iteration_snapshot=_SnapshotDispatcher(self),
                        data_reg=self._data_reg,
                        extra=session_extra,
                    )

                    handler = get_mode_handler(mode)
                    if handler is not None:
                        result = handler(session_ctx)
                    elif mode == "generic":
                        result = _run_generic_fallback(session_ctx)
                    else:
                        if mode in ("rietveld", "pawley", "lebail", "d_is"):
                            raise NotImplementedError(f"Mode handler {mode!r} is not registered.")
                        # Fallback to generic driver if a specialized module is not loaded yet
                        result = _run_generic_fallback(session_ctx)

                    result.mode = mode
                    for _rm in getattr(result, "messages", ()) or ():
                        if _rm not in run_messages:
                            run_messages.append(_rm)

                    view = _out_writer._ResultView.from_raw(result)
                    phases = _out_writer._phase_nodes(self._doc)
                    md_alias_map = _out_writer._build_md_alias_map(self._doc)
                    post_state, post_id_vals, post_id_esds = _out_writer._build_global_state(
                        self._doc, view, md_alias_map
                    )
                    post_cache: dict[int, float] = {}
                    post_ctx_by_scope: dict[int, Any] = {}
                    def _get_post_ctx(pdef: Any) -> Any:
                        sc_p = pdef.owner_node or pdef.scope_node
                        k_p = id(sc_p) if sc_p is not None else 0
                        c_hit = post_ctx_by_scope.get(k_p)
                        if c_hit is None:
                            c_hit = _out_writer._make_scoped_eval_context(
                                self._doc,
                                sc_p,
                                view,
                                post_state,
                                post_id_vals,
                                post_id_esds,
                                phases,
                                eval_cache=post_cache,
                            )
                            post_ctx_by_scope[k_p] = c_hit
                        return c_hit

                    has_cov = bool(
                        result.corr_matrix is not None
                        or any(getattr(pr, "esd", None) is not None for pr in result.params.values())
                    )
                    if result.stop_reason != "cancelled":
                        validate_param_equations(
                            self._doc,
                            _get_post_ctx,
                            allow_deferred_callbacks=False,
                            has_covariance=has_cov,
                            should_stop=lambda: self._control_token.is_stopped,
                        )
                    if _has_fourier_map_directives(self._doc):
                        from crystra.solver.fourier import apply_fourier_maps

                        apply_fourier_maps(
                            self._doc,
                            result,
                            base_dir=self._base_dir,
                            data_reg=self._data_reg,
                        )
                    if self._write_outputs:
                        self._execute_output_pipeline(result, append_out=False)
            finally:
                if rietveld_model_cache is not None:
                    rietveld_model_cache.clear()

            if result is None:
                result = RefinementResult(
                    converged=False,
                    stop_reason="cancelled",
                    iters_run=0,
                    cycles_run=0,
                    r_wp=0.0,
                    r_p=0.0,
                    r_exp=0.0,
                    gof=0.0,
                    chi2=0.0,
                    chi2_data=0.0,
                    mode=mode,
                )
            for _rm in run_messages:
                if _rm not in result.messages:
                    result.messages.append(_rm)
            with self._state_lock:
                self._last_result = result
            return result
        except SolverCancelled:
            if result is not None:
                with self._state_lock:
                    self._last_result = result
                return result
            cancelled_res = RefinementResult(
                converged=False,
                stop_reason="cancelled",
                iters_run=0,
                cycles_run=0,
                r_wp=0.0,
                r_p=0.0,
                r_exp=0.0,
                gof=0.0,
                chi2=0.0,
                chi2_data=0.0,
                messages=list(run_messages),
                mode=mode,
            )
            with self._state_lock:
                self._last_result = cancelled_res
            return cancelled_res
        finally:
            setattr(self._doc, "_run_idx", prev_run_idx)
            with self._state_lock:
                self._is_running = False

    def _execute_output_pipeline(self, result: RefinementResult, *, append_out: bool = False) -> None:
        has_real_src = bool(self._doc.source_name and self._doc.source_name not in ("<inline>", "<lam>"))
        has_out_file_attr = any("out_file" in n.attrs for n in self._doc.root.iter_subtree())
        should_write_out = (
            self._out_path is not None
            or has_real_src
            or has_out_file_attr
        )
        has_custom = _has_output_directives(self._doc)

        if not should_write_out and not has_custom:
            return

        from crystra.inp.out_writer import (
            resolve_out_path,
            write_custom_outputs,
            write_out,
            write_prm_vals,
        )

        # Stage 1: system_before_save_OUT
        _run_system_hooks(
            self._doc,
            "system_before_save_OUT",
            self._base_dir,
            allow_system_hooks=self._allow_system_hooks,
            system_hook_runner=self._system_hook_runner,
            result=result,
        )

        # Stage 2: resolve_out_path + write_out + generated HKL block insertion
        if should_write_out:
            if self._out_path is not None:
                default_out = self._out_path
            elif has_real_src:
                src_p = Path(self._doc.source_name)
                if not src_p.is_absolute():
                    src_p = self._base_dir / src_p
                default_out = src_p.with_suffix(".out")
            else:
                default_out = self._base_dir / "refinement.out"

            resolved_out = resolve_out_path(self._doc, default_out, result)
            if resolved_out.parent.exists():
                written_out = write_out(
                    self._doc,
                    result,
                    resolved_out,
                    original_text=self._original_text,
                )
                _patch_out_text_for_generated_blocks(written_out, self._doc, result)
                _patch_out_text_for_fourier_maps(written_out, result, self._doc)
                _patch_out_text_for_charge_flipping(written_out, self._doc, result)
                result.out_path = written_out
                if written_out not in result.written_files:
                    result.written_files.append(written_out)

                # Emit indexing .ndx / .det or charge-flipping .Fc alongside .out
                if result.mode == "indexing":
                    idx_res = result.extra_state.get("indexing_result")
                    if idx_res is not None:
                        best_name = next(
                            (
                                str(n.attrs["file_name_for_best_solutions"]).strip()
                                for n in self._doc.root.iter_subtree()
                                if n.attrs.get("file_name_for_best_solutions")
                            ),
                            None,
                        )
                        if getattr(idx_res, "det_text", ""):
                            det_p = resolved_out.with_suffix(".det")
                            det_p.write_text(idx_res.det_text, encoding="utf-8")
                            idx_res.det_path = det_p
                            if det_p not in result.written_files:
                                result.written_files.append(det_p)
                        elif getattr(idx_res, "ndx_text", ""):
                            if best_name:
                                ndx_p = Path(best_name)
                                if not ndx_p.is_absolute():
                                    ndx_p = resolved_out.parent / ndx_p
                            else:
                                ndx_p = resolved_out.with_suffix(".ndx")
                            ndx_p.parent.mkdir(parents=True, exist_ok=True)
                            ndx_p.write_text(idx_res.ndx_text, encoding="utf-8")
                            idx_res.ndx_path = ndx_p
                            if ndx_p not in result.written_files:
                                result.written_files.append(ndx_p)
                elif result.mode == "charge_flipping" and result.cf_result is not None:
                    from crystra.modules.charge_flipping import _build_cf_config, write_fc_file

                    cf_res = result.cf_result
                    cf_cfg = _build_cf_config(self._doc, base_dir=self._base_dir, data_reg=self._data_reg)
                    out_fc = cf_cfg.out_fc_path or resolved_out.with_suffix(".Fc")
                    write_fc_file(out_fc, cf_res.hkls, cf_res.f_real, cf_res.f_imag)
                    cf_res.fc_path = out_fc
                    if out_fc not in result.written_files:
                        result.written_files.append(out_fc)
                    if cf_cfg.mirror_data_fc_path is not None and cf_cfg.mirror_data_fc_path != out_fc:
                        write_fc_file(cf_cfg.mirror_data_fc_path, cf_res.hkls, cf_res.f_real, cf_res.f_imag)
                        cf_res.mirror_fc_path = cf_cfg.mirror_data_fc_path
                        if cf_cfg.mirror_data_fc_path not in result.written_files:
                            result.written_files.append(cf_cfg.mirror_data_fc_path)

        # Stage 3: system_after_save_OUT
        _run_system_hooks(
            self._doc,
            "system_after_save_OUT",
            self._base_dir,
            allow_system_hooks=self._allow_system_hooks,
            system_hook_runner=self._system_hook_runner,
            result=result,
        )

        # Stage 4: write_custom_outputs (out, xdd_out, phase_out, phase_out_X, atom_out, Out_CIF_*, Out_FCF, etc.)
        reparented: list[tuple[OutNode, AstNode, int]] = []
        containers = [
            n
            for n in self._doc.root.iter_subtree()
            if isinstance(n, (XddNode, XddScrNode, ChargeFlippingNode, StrNode, HklIsNode, DIsNode, XoIsNode))
        ]
        phase_out_files = {
            ch.file_path
            for ch in self._doc.root.children
            if isinstance(ch, OutNode)
            and ch.out_kind in ("phase_out", "phase_out_X", "atom_out", "mag_atom_out")
            and ch.file_path
        }
        for ch in list(self._doc.root.children):
            if (
                isinstance(ch, OutNode)
                and (
                    ch.out_kind in ("xdd_out", "phase_out", "phase_out_X", "atom_out", "mag_atom_out")
                    or (ch.out_kind == "out" and ch.file_path in phase_out_files)
                )
                and ch.source_line is not None
            ):
                target_cont: AstNode | None = None
                best_line = -1
                for cont in containers:
                    if ch.out_kind == "xdd_out" and not isinstance(cont, (XddNode, XddScrNode)):
                        continue
                    c_line = cont.source_line or 0
                    if c_line <= ch.source_line and c_line >= best_line:
                        best_line = c_line
                        target_cont = cont
                if target_cont is not None and (
                    ch.out_kind != "out" or isinstance(target_cont, (StrNode, HklIsNode, DIsNode, XoIsNode, XddNode, XddScrNode, ChargeFlippingNode))
                ):
                    orig_idx = self._doc.root.children.index(ch)
                    self._doc.root.children.pop(orig_idx)
                    target_cont.add_child(ch)
                    reparented.append((ch, target_cont, orig_idx))
        try:
            custom_paths = write_custom_outputs(self._doc, result, base_dir=self._base_dir, append_out=append_out)
        finally:
            for ch, target_phase, orig_idx in reversed(reparented):
                if ch in target_phase.children:
                    target_phase.children.remove(ch)
                ch.parent = self._doc.root
                self._doc.root.children.insert(min(orig_idx, len(self._doc.root.children)), ch)
        _fill_topnode_xdd_out_if_empty(self._doc, result, base_dir=self._base_dir)
        for cp in custom_paths:
            if cp not in result.written_files:
                result.written_files.append(cp)

        # Stage 5: write_prm_vals with include_per_iteration=True
        prm_paths = write_prm_vals(
            self._doc,
            result,
            base_dir=self._base_dir,
            include_per_iteration=True,
        )
        for pp in prm_paths:
            if pp not in result.written_files:
                result.written_files.append(pp)


def clear_transient_session_caches() -> None:
    """Clear session-bound module and native caches after a run to prevent cumulative leak/slowdown."""

    def _clear_mod_attrs(mod_name: str, *attr_names: str, lock_name: str | None = None) -> None:
        mod = sys.modules.get(mod_name)
        if mod is None:
            return
        ns = vars(mod)
        lock = ns.get(lock_name) if lock_name is not None else None
        if lock is not None:
            with lock:
                for aname in attr_names:
                    obj = ns.get(aname)
                    if isinstance(obj, (dict, set)):
                        obj.clear()
        else:
            for aname in attr_names:
                obj = ns.get(aname)
                if isinstance(obj, (dict, set)):
                    obj.clear()

    try:
        from crystra.inp._vm_bridge import clear_transient_vm_caches

        clear_transient_vm_caches()
    except Exception:
        pass
    try:
        from crystra.inp.expr import clear_fast_expr_caches

        clear_fast_expr_caches()
    except Exception:
        pass
    try:
        _clear_mod_attrs("crystra.inp.lexer", "_LEX_STR_CACHE", "_LEX_LARGE_CACHE")
        _clear_mod_attrs(
            "crystra.inp.out_writer",
            "_TOKENIZE_OUT_CACHE",
            "_TOK_MASKED_LINE_CACHE",
            "_FORMAT_SPEC_CACHE",
        )
    except Exception:
        pass
    try:
        from crystra.physics._native_bridge import clear_native_bridge_caches

        clear_native_bridge_caches()
    except Exception:
        pass
    try:
        from crystra.physics.simulator import clear_simulator_caches

        clear_simulator_caches()
    except Exception:
        pass
    try:
        _clear_mod_attrs("crystra.physics.background", "_USER_Y_INTERP_CACHE")
        _clear_mod_attrs(
            "crystra.physics.texture",
            "_MD_BASE_CACHE",
            "_MD_COS2_CACHE",
            "_SH_PARSED_TERMS_CACHE",
            "_SH_BYTES_CACHE",
            lock_name="_MD_CACHE_LOCK",
        )
    except Exception:
        pass
    try:
        _clear_mod_attrs("crystra.solver.rietveld", "_PP_NODES_CACHE")
        _clear_mod_attrs("crystra.solver.rigid_body", "_NORM_EXPR_CACHE")
        _clear_mod_attrs("crystra.solver.pawley_lebail", "_PACKED_UNBUF_GLOBAL_CACHE", "_BASIS_GRID_CACHE")
        _clear_mod_attrs("crystra.solver.restraints", "_TRIPLE_IDX_CACHE", "_SHIFTS_CACHE")
    except Exception:
        pass
    try:
        from crystra.crystal.structure_factor import clear_structure_factor_caches

        clear_structure_factor_caches()
    except Exception:
        pass
    try:
        from crystra.crystal.wyckoff import clear_wyckoff_caches

        clear_wyckoff_caches()
    except Exception:
        pass
    try:
        _clear_mod_attrs("crystra.crystal.scattering", "_GLOBAL_RESOLVE_ATOM_CACHE")
    except Exception:
        pass
    try:
        _clear_mod_attrs(
            "crystra.modules.magnetic",
            "_MAG_HKL_CACHE",
            "_MAG_HKL_ORBIT_SUPERSET_CACHE",
            lock_name="_MAG_HKL_CACHE_LOCK",
        )
        _clear_mod_attrs("crystra.modules.quant", "_PHASE_CHEM_CACHE")
        _clear_mod_attrs("crystra.modules.pdf", "_PDF_CONSTRAIN_SITE_CACHE")
        _clear_mod_attrs("crystra.modules.tof_laue_edxrd", "_EXPR_REF_NAME_CACHE")
        _clear_mod_attrs("crystra.modules._native_bridge", "_RPN_CACHE", lock_name="_RPN_CACHE_LOCK")
    except Exception:
        pass


def run_inp(
    inp_path: Path | str,
    *,
    iters_override: int | None = None,
    zoomed_range: tuple[float, float] | None = None,
    out_path: Path | str | None = None,
    observer: Callable[[IterationEvent], Any] | None = None,
    extra_macros: Mapping[str, str] | Sequence[str] | None = None,
    allow_system_hooks: bool = True,
    write_outputs: bool = True,
) -> RefinementResult:
    """Preprocess, parse, and execute an `.inp` file via `RefinementSession`."""
    p = Path(inp_path)
    original_text = p.read_text(encoding="utf-8", errors="replace")
    prep = preprocess_inp(p, extra_macros=extra_macros)
    doc = parse_inp(prep)
    sess = RefinementSession(
        doc,
        observer=observer,
        base_dir=p.parent,
        out_path=out_path,
        original_text=original_text,
        allow_system_hooks=allow_system_hooks,
        write_outputs=write_outputs,
    )
    try:
        return sess.run(iters_override=iters_override, zoomed_range=zoomed_range)
    finally:
        clear_transient_session_caches()


def emit_feature_warning(messages: list[str], msg: str) -> None:
    """Append an explicit capability/runtime warning to `messages` and emit a `UserWarning`."""
    if msg not in messages:
        messages.append(msg)
    warnings.warn(msg, UserWarning, stacklevel=2)


def run_file(
    inp_path: Path | str,
    **kwargs: Any,
) -> RefinementResult:
    """Alias for `run_inp`."""
    return run_inp(inp_path, **kwargs)


__all__ = [
    "IterationControlToken",
    "IterationEvent",
    "ModeHandler",
    "ParamResult",
    "PatternResult",
    "RefinementResult",
    "RefinementSession",
    "SessionContext",
    "StructureResult",
    "detect_mode",
    "emit_feature_warning",
    "export_phase_cif",
    "export_phase_fcf",
    "export_phase_ticks",
    "get_mode_handler",
    "register_mode",
    "run_file",
    "run_inp",
]
