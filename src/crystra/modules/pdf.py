"""PDF Generation (`pdf_generate`) and Real-Space PDF Refinement (`pdf_data`) — Feature #17."""

from __future__ import annotations

from dataclasses import dataclass, field
import functools
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from crystra.modules._native_bridge import get_native_domain

_numba_prange: Any = range


def _has_numba_pdf() -> bool:
    g = globals()
    if "_HAS_NUMBA" in g:
        return bool(g["_HAS_NUMBA"])
    try:
        import numba  # type: ignore[import-untyped]  # noqa: F401
        res = True
    except ImportError:  # pragma: no cover
        res = False
    g["_HAS_NUMBA"] = res
    return res


def __getattr__(name: str) -> Any:
    if name == "_HAS_NUMBA":
        return _has_numba_pdf()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"_HAS_NUMBA"})


def _lazy_pdf_njit(*njit_args: Any, **njit_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Defer ``import numba`` until first fallback invocation while preserving ``.py_func``."""

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        compiled: Any = None

        @functools.wraps(fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            nonlocal compiled
            if compiled is None:
                try:
                    from numba import njit as _nb_njit, prange as _nb_prange  # type: ignore[import-untyped]

                    global _numba_prange
                    _numba_prange = _nb_prange
                    compiled = _nb_njit(*njit_args, **njit_kwargs)(fn)
                except ImportError:  # pragma: no cover
                    compiled = fn
                globals()[fn.__name__] = compiled
            return compiled(*args, **kwargs)

        _wrapper.py_func = fn  # type: ignore[attr-defined]
        return _wrapper

    return _decorator

from crystra.crystal.hkl import UnitCell
from crystra.crystal.scattering import AtomAnomOverride, ScatteringFactorProvider
from crystra.crystal.structure_factor import SiteModel
from crystra.crystal.symmetry import SpaceGroup
from crystra.crystal.wyckoff import constrain_site, site_multiplicity

_PDF_CONSTRAIN_SITE_CACHE: dict[tuple[int, str, int, tuple[float, float, float], float], Any] = {}


def _constrain_site_cached(sg: SpaceGroup, xyz: Sequence[float], tol: float = 1e-6) -> Any:
    key = (
        id(sg),
        str(getattr(sg, "hm_symbol", "")),
        len(sg.ops),
        (float(xyz[0]), float(xyz[1]), float(xyz[2])),
        float(tol),
    )
    hit = _PDF_CONSTRAIN_SITE_CACHE.get(key)
    if hit is not None:
        return hit
    res = constrain_site(sg, (float(xyz[0]), float(xyz[1]), float(xyz[2])), tol=tol)
    if len(_PDF_CONSTRAIN_SITE_CACHE) >= 4096:
        _PDF_CONSTRAIN_SITE_CACHE.clear()
    _PDF_CONSTRAIN_SITE_CACHE[key] = res
    return res
from crystra.data.registry import DataRegistry, get_default_registry
from crystra.inp.expr import eval_expr_vectorized
from crystra.inp.ast_nodes import (
    AstNode,
    BinaryOpNode,
    BkgNode,
    CallNode,
    ConstantNode,
    ConvNode,
    DirectiveNode,
    ExprNode,
    InpDocument,
    ParamDef,
    RestraintNode,
    RigidNode,
    ScopedExprNode,
    SiteNode,
    StrNode,
    UnaryOpNode,
    VarNode,
    XddNode,
)
from crystra.inp.expr import (
    AssignNode,
    BlockExprNode,
    DefStmt,
    EvalContext,
    ExprEvalError,
    IfBlockStmt,
    LocalFnStmt,
    ReturnStmt,
)
from crystra.physics.background import evaluate_background
from crystra.physics.corrections import (
    CorrectionsSpec,
    evaluate_phase_scale_x,
    extract_corrections_from_ast,
)
from crystra.physics.simulator import (
    _build_unit_cell_from_phase,
    _compute_fit_weights,
    _extract_atom_overrides,
    _extract_site_models,
)
from crystra.solver.lsq_lm import SolveResult, run_lm
from crystra.solver.occ_merge import OccMergeCoordinator
from crystra.solver.pawley_lebail import (
    safe_build_param_specs,
    safe_build_xdd_context,
    safe_eval_ast_params,
)
from crystra.solver.problem import (
    ActiveParamSpec,
    OptimizationProblem,
    ParamResult,
    SolverConfig,
    SolverError,
    build_scoped_eval_context,
    compute_fit_stats,
)
from crystra.solver.restraints import PhaseStructureRef, RestraintSystem, match_site_pattern
from crystra.solver.rigid_body import PhaseRigidCoordinator
from crystra.solver.rietveld import (
    _build_site_atoms_list,
    _with_doc_eval_env,
)
from crystra.solver.runner import (
    PatternResult,
    RefinementResult,
    SessionContext,
    StructureResult,
    emit_feature_warning,
    register_mode,
)
from crystra.solver.sa import run_simulated_annealing

_SQRT_2PI = math.sqrt(2.0 * math.pi)
_TWO_SQRT_2LN2 = 2.0 * math.sqrt(2.0 * math.log(2.0))
_EIGHT_PI2 = 8.0 * (math.pi ** 2)


class PdfError(SolverError):
    """Validation or execution error in PDF generation/refinement."""


@dataclass(frozen=True)
class PdfGenerateSpec:
    """Parsed `pdf_generate` configuration."""

    dr: float
    r_max: float
    gr_sst_path: Path | None = None
    gr_to_fq: bool = False
    lorch: bool = False
    q_min: float | None = None
    q_max: float | None = None
    min_r_for_fwhm: float | None = None
    single_unit_cell: bool = False


@dataclass(frozen=True)
class PdfPairRule:
    """Parsed `pdf_for_pairs` pair-broadening rule."""

    sites_1: str
    sites_2: str
    only_eq_0: bool = False
    gauss_fwhm_param: ParamDef | float | None = None
    scope_node: AstNode | None = None


@dataclass
class PdfPhaseSpec:
    """Resolved PDF simulation specification for a crystalline `str` phase."""

    phase_idx: int
    str_node: StrNode
    sg: SpaceGroup
    pair_rules: tuple[PdfPairRule, ...] = ()
    pdf_convolute_nodes: tuple[ConvNode, ...] = ()
    pdf_zero_param: ParamDef | None = None
    ymin_on_ymax_param: ParamDef | None = None
    pdf_scale_simple: bool = False
    pdf_info: bool = False
    partial_1: str | None = None
    partial_2: str | None = None
    partial_when: ParamDef | None = None
    corr_spec: CorrectionsSpec | None = None
    rigid_coord: PhaseRigidCoordinator | None = None
    occ_merge_coord: OccMergeCoordinator | None = None
    is_neutron: bool = False
    no_f11: bool = False
    nine_param: bool = False
    atom_overrides: dict[str, AtomAnomOverride | tuple[float | None, float | None, float | None]] | None = None
    min_r_for_fwhm_param: ParamDef | float | None = None
    single_unit_cell: bool = False


@dataclass
class PdfResult:
    """Typed output summary from PDF generation or refinement."""

    mode: str
    r_grid: np.ndarray
    gr: np.ndarray
    fq_grid: np.ndarray | None = None
    fq: np.ndarray | None = None
    gr_sst_path: Path | None = None
    pdf_info_blocks: dict[int, str] = field(default_factory=dict)
    r_wp: float = 0.0
    r_p: float = 0.0
    r_exp: float = 0.0
    gof: float = 1.0
    messages: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# AST / Expression Helpers
# ---------------------------------------------------------------------------


def _expr_references_var(expr: ExprNode | None, var_name: str) -> bool:
    if expr is None:
        return False
    if isinstance(expr, VarNode):
        return expr.name == var_name
    if isinstance(expr, UnaryOpNode):
        return _expr_references_var(expr.operand, var_name)
    if isinstance(expr, BinaryOpNode):
        return _expr_references_var(expr.left, var_name) or _expr_references_var(expr.right, var_name)
    if isinstance(expr, CallNode):
        return any(_expr_references_var(a, var_name) for a in expr.args)
    if isinstance(expr, ConstantNode):
        return _expr_references_var(expr.inner, var_name)
    if isinstance(expr, ScopedExprNode):
        return _expr_references_var(expr.inner, var_name)
    if isinstance(expr, BlockExprNode):
        return any(_expr_references_var(st, var_name) for st in expr.statements)
    if isinstance(expr, AssignNode):
        return _expr_references_var(expr.value, var_name)
    if isinstance(expr, ReturnStmt):
        return _expr_references_var(expr.value, var_name)
    if isinstance(expr, DefStmt):
        return any(_expr_references_var(init, var_name) for _, init in expr.declarations if init is not None)
    if isinstance(expr, LocalFnStmt):
        return _expr_references_var(expr.fn_def.body, var_name)
    if isinstance(expr, IfBlockStmt):
        return (
            _expr_references_var(expr.cond, var_name)
            or _expr_references_var(expr.then_expr, var_name)
            or _expr_references_var(expr.else_expr, var_name)
        )
    return False


def _expr_refs(expr: ExprNode | None) -> set[str]:
    out: set[str] = set()
    if expr is None:
        return out
    if isinstance(expr, VarNode):
        out.add(expr.name)
    elif isinstance(expr, UnaryOpNode):
        out.update(_expr_refs(expr.operand))
    elif isinstance(expr, BinaryOpNode):
        out.update(_expr_refs(expr.left))
        out.update(_expr_refs(expr.right))
    elif isinstance(expr, CallNode):
        for a in expr.args:
            out.update(_expr_refs(a))
    elif isinstance(expr, (ConstantNode, ScopedExprNode)):
        out.update(_expr_refs(expr.inner))
    elif isinstance(expr, BlockExprNode):
        for st in expr.statements:
            out.update(_expr_refs(st))
    elif isinstance(expr, (AssignNode, ReturnStmt)):
        out.update(_expr_refs(expr.value))
    elif isinstance(expr, DefStmt):
        for _, init in expr.declarations:
            if init is not None:
                out.update(_expr_refs(init))
    elif isinstance(expr, LocalFnStmt):
        out.update(_expr_refs(expr.fn_def.body))
    elif isinstance(expr, IfBlockStmt):
        out.update(_expr_refs(expr.cond))
        out.update(_expr_refs(expr.then_expr))
        out.update(_expr_refs(expr.else_expr))
    return out


def _eval_param_scalar_pdf(
    raw: Any,
    doc: InpDocument,
    scope_node: AstNode,
    eval_ctx: EvalContext | None = None,
    *,
    x_val: float | None = None,
) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, ParamDef):
        if raw.expr is None:
            if eval_ctx is not None:
                id_vals_m = getattr(eval_ctx, "_solver_id_values", None)
                if isinstance(id_vals_m, Mapping) and raw.id in id_vals_m:
                    return float(id_vals_m[raw.id])
            return float(raw.initial_value)
        ctx = eval_ctx
        if ctx is None:
            id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
            ctx = build_scoped_eval_context(doc, id_vals, scope_node=raw.owner_node or raw.scope_node or scope_node)
        prev_x = ctx.reserved.get("X")
        if x_val is not None:
            ctx.reserved["X"] = float(x_val)
            ctx.reserved["Xo"] = float(x_val)
        elif "X" not in ctx.reserved:
            ctx.reserved["X"] = 1.0
        try:
            if ctx.eval_in_scope is not None:
                return float(ctx.eval_in_scope(raw.expr, raw.owner_node or raw.scope_node or scope_node, ctx))
            return float(raw.expr.eval_float(ctx))
        finally:
            if x_val is not None:
                if prev_x is None:
                    ctx.reserved.pop("X", None)
                else:
                    ctx.reserved["X"] = prev_x
    if isinstance(raw, ExprNode):
        ctx = eval_ctx
        if ctx is None:
            id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
            ctx = build_scoped_eval_context(doc, id_vals, scope_node=scope_node)
        if x_val is not None:
            ctx.reserved["X"] = float(x_val)
        elif "X" not in ctx.reserved:
            ctx.reserved["X"] = 1.0
        return float(raw.eval_float(ctx))
    return None


def _eval_param_vec_pdf(
    raw: ParamDef | ExprNode,
    doc: InpDocument,
    scope_node: AstNode,
    eval_ctx: EvalContext | None,
    x_arr: np.ndarray,
) -> np.ndarray | None:
    expr = raw.expr if isinstance(raw, ParamDef) else raw
    if expr is None:
        return None
    target_sc = (raw.owner_node or raw.scope_node or scope_node) if isinstance(raw, ParamDef) else scope_node
    id_vals: Mapping[int, float] | None = None
    scalar_res: dict[str, float] = {}
    callbacks = None
    if eval_ctx is not None:
        raw_id = getattr(eval_ctx, "_solver_id_values", None)
        if isinstance(raw_id, Mapping):
            id_vals = raw_id
        for k, v in eval_ctx.reserved.items():
            if k not in ("X", "Xo") and isinstance(v, (int, float)) and not isinstance(v, bool):
                scalar_res[k] = float(v)
        callbacks = eval_ctx.callbacks
    if id_vals is None:
        id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
    res = eval_expr_vectorized(
        expr,
        doc,
        scope_node=target_sc,
        state=id_vals,
        array_vars={"X": x_arr, "Xo": x_arr},
        scalar_reserved=scalar_res,
        callbacks=callbacks,
    )
    if res is None:
        return None
    arr = np.asarray(res, dtype=np.float64)
    if arr.shape != x_arr.shape or not np.all(np.isfinite(arr)):
        return None
    return arr


@_lazy_pdf_njit(parallel=True, cache=True)
def _count_pairs_njit(
    cart_flat: np.ndarray,
    same_atom_flat: np.ndarray,
    all_sh: np.ndarray,
    is_zero_sh: np.ndarray,
    r2_max: float,
) -> np.ndarray:
    m_sh = all_sh.shape[0]
    n_p = cart_flat.shape[0]
    counts = np.zeros(m_sh, dtype=np.int64)
    for s_idx in _numba_prange(m_sh):
        sx = all_sh[s_idx, 0]
        sy = all_sh[s_idx, 1]
        sz = all_sh[s_idx, 2]
        z_sh = is_zero_sh[s_idx]
        cnt = 0
        for p_idx in range(n_p):
            if z_sh and same_atom_flat[p_idx]:
                continue
            dx = cart_flat[p_idx, 0] + sx
            dy = cart_flat[p_idx, 1] + sy
            dz = cart_flat[p_idx, 2] + sz
            d2 = dx * dx + dy * dy + dz * dz
            if 1e-10 < d2 <= r2_max:
                cnt += 1
        counts[s_idx] = cnt
    return counts


@_lazy_pdf_njit(parallel=True, cache=True)
def _fill_pairs_njit(
    cart_flat: np.ndarray,
    bb_flat: np.ndarray,
    si_flat: np.ndarray,
    sj_flat: np.ndarray,
    same_atom_flat: np.ndarray,
    same_op_flat: np.ndarray,
    all_sh: np.ndarray,
    is_zero_sh: np.ndarray,
    offsets: np.ndarray,
    r2_max: float,
    r_out: np.ndarray,
    bb_out: np.ndarray,
    si_out: np.ndarray,
    sj_out: np.ndarray,
    eq0_out: np.ndarray,
) -> None:
    m_sh = all_sh.shape[0]
    n_p = cart_flat.shape[0]
    for s_idx in _numba_prange(m_sh):
        sx = all_sh[s_idx, 0]
        sy = all_sh[s_idx, 1]
        sz = all_sh[s_idx, 2]
        z_sh = is_zero_sh[s_idx]
        pos = offsets[s_idx]
        for p_idx in range(n_p):
            if z_sh and same_atom_flat[p_idx]:
                continue
            dx = cart_flat[p_idx, 0] + sx
            dy = cart_flat[p_idx, 1] + sy
            dz = cart_flat[p_idx, 2] + sz
            d2 = dx * dx + dy * dy + dz * dz
            if 1e-10 < d2 <= r2_max:
                r_out[pos] = math.sqrt(d2)
                bb_out[pos] = bb_flat[p_idx]
                si_out[pos] = si_flat[p_idx]
                sj_out[pos] = sj_flat[p_idx]
                eq0_out[pos] = z_sh and same_op_flat[p_idx]
                pos += 1


@_lazy_pdf_njit(parallel=True, cache=True)
def _eval_peak_term_exact_njit(
    r_sorted: np.ndarray,
    rk_s_grp: np.ndarray,
    shell_r: np.ndarray,
    shell_sig: np.ndarray,
    shell_cut: np.ndarray,
    shell_amp: np.ndarray,
    max_cut: float,
    acc: np.ndarray,
) -> None:
    n_pts = r_sorted.shape[0]
    n_sh = shell_r.shape[0]
    for k in _numba_prange(n_pts):
        rv = r_sorted[k]
        lo_key = rv - max_cut - 1e-4
        hi_key = rv + max_cut + 1e-4
        # Lower bound
        l0 = 0
        r0 = n_sh
        while l0 < r0:
            mid = (l0 + r0) >> 1
            if rk_s_grp[mid] < lo_key:
                l0 = mid + 1
            else:
                r0 = mid
        # Upper bound
        l1 = l0
        r1 = n_sh
        while l1 < r1:
            mid = (l1 + r1) >> 1
            if rk_s_grp[mid] <= hi_key:
                l1 = mid + 1
            else:
                r1 = mid
        tot = 0.0
        for s in range(l0, l1):
            dr = rv - shell_r[s]
            if abs(dr) <= shell_cut[s]:
                u = dr / shell_sig[s]
                tot += shell_amp[s] * math.exp(-0.5 * u * u)
        acc[k] = tot


@_lazy_pdf_njit(cache=True)
def _bin_shells_2d_njit(
    shell_r: np.ndarray,
    shell_sig: np.ndarray,
    shell_amp: np.ndarray,
    sig_min: float,
    inv_dsig: float,
    inv_dr: float,
    h_grid: np.ndarray,
) -> None:
    n_sig_bins = h_grid.shape[0]
    n_fine = h_grid.shape[1]
    n_sh = shell_r.shape[0]
    sqrt_2pi = 2.5066282746310002
    for s in range(n_sh):
        rv = shell_r[s]
        sig = shell_sig[s]
        w = shell_amp[s] * (sqrt_2pi * sig)
        if w == 0.0:
            continue
        fr = rv * inv_dr
        b0 = int(math.floor(fr))
        if b0 < 0 or b0 + 1 >= n_fine:
            continue
        wb1 = fr - b0
        wb0 = 1.0 - wb1
        if n_sig_bins <= 1:
            h_grid[0, b0] += w * wb0
            h_grid[0, b0 + 1] += w * wb1
        else:
            fs = (sig - sig_min) * inv_dsig
            if fs <= 0.0:
                q0 = 0
                wq1 = 0.0
            elif fs >= n_sig_bins - 1:
                q0 = n_sig_bins - 2
                wq1 = 1.0
            else:
                q0 = int(fs)
                wq1 = fs - q0
            wq0 = 1.0 - wq1
            h_grid[q0, b0] += w * wq0 * wb0
            h_grid[q0, b0 + 1] += w * wq0 * wb1
            h_grid[q0 + 1, b0] += w * wq1 * wb0
            h_grid[q0 + 1, b0 + 1] += w * wq1 * wb1


@_lazy_pdf_njit(cache=True)
def _bin_raw_pairs_2d_njit(
    r_pairs: np.ndarray,
    sig_pairs: np.ndarray,
    w_pairs: np.ndarray,
    denom_bb: float,
    sig_min: float,
    inv_dsig: float,
    inv_dr: float,
    h_grid: np.ndarray,
) -> None:
    n_sig_bins = h_grid.shape[0]
    n_fine = h_grid.shape[1]
    n_pr = r_pairs.shape[0]
    inv_denom = 1.0 / denom_bb
    for s in range(n_pr):
        w = w_pairs[s] * inv_denom
        if w == 0.0:
            continue
        rv = r_pairs[s]
        fr = rv * inv_dr
        b0 = int(math.floor(fr))
        if b0 < 0 or b0 + 1 >= n_fine:
            continue
        wb1 = fr - b0
        wb0 = 1.0 - wb1
        if n_sig_bins <= 1:
            h_grid[0, b0] += w * wb0
            h_grid[0, b0 + 1] += w * wb1
        else:
            fs = (sig_pairs[s] - sig_min) * inv_dsig
            if fs <= 0.0:
                q0 = 0
                wq1 = 0.0
            elif fs >= n_sig_bins - 1:
                q0 = n_sig_bins - 2
                wq1 = 1.0
            else:
                q0 = int(fs)
                wq1 = fs - q0
            wq0 = 1.0 - wq1
            h_grid[q0, b0] += w * wq0 * wb0
            h_grid[q0, b0 + 1] += w * wq0 * wb1
            h_grid[q0 + 1, b0] += w * wq1 * wb0
            h_grid[q0 + 1, b0 + 1] += w * wq1 * wb1


@_lazy_pdf_njit(parallel=True, cache=True)
def _stream_pdf_hist_njit(
    cart_flat: np.ndarray,
    bb_flat: np.ndarray,
    pair_type: np.ndarray,
    pair_keep_flat: np.ndarray,
    all_sh: np.ndarray,
    is_zero_sh: np.ndarray,
    r2_split: float,
    r2_max: float,
    r_lut_0: float,
    inv_dr_lut: float,
    pair_sigma_lut: np.ndarray,
    inv_dr_fine: float,
    sig_min: float,
    inv_dsig: float,
    h_chunks: np.ndarray,
) -> None:
    n_chunks = h_chunks.shape[0]
    n_sig_bins = h_chunks.shape[1]
    n_fine = h_chunks.shape[2]
    n_lut = pair_sigma_lut.shape[1]
    m_sh = all_sh.shape[0]
    n_p = cart_flat.shape[0]
    for ch in _numba_prange(n_chunks):
        s_start = (m_sh * ch) // n_chunks
        s_end = (m_sh * (ch + 1)) // n_chunks
        for s_idx in range(s_start, s_end):
            if is_zero_sh[s_idx]:
                continue
            sx = all_sh[s_idx, 0]
            sy = all_sh[s_idx, 1]
            sz = all_sh[s_idx, 2]
            for p_idx in range(n_p):
                if not pair_keep_flat[p_idx]:
                    continue
                dx = cart_flat[p_idx, 0] + sx
                dy = cart_flat[p_idx, 1] + sy
                dz = cart_flat[p_idx, 2] + sz
                d2 = dx * dx + dy * dy + dz * dz
                if r2_split < d2 <= r2_max:
                    rv = math.sqrt(d2)
                    # LUT sigma interpolation
                    u_lut = (rv - r_lut_0) * inv_dr_lut
                    if u_lut <= 0.0:
                        sig = pair_sigma_lut[pair_type[p_idx], 0]
                    elif u_lut >= n_lut - 1:
                        sig = pair_sigma_lut[pair_type[p_idx], n_lut - 1]
                    else:
                        i_lut = int(u_lut)
                        f_lut = u_lut - i_lut
                        pt = pair_type[p_idx]
                        sig = (1.0 - f_lut) * pair_sigma_lut[pt, i_lut] + f_lut * pair_sigma_lut[pt, i_lut + 1]
                    # CIC deposit on fine grid and sigma bins
                    fb = rv * inv_dr_fine
                    b0 = int(fb)
                    if b0 < 0:
                        b0 = 0
                        wb1 = 0.0
                    elif b0 >= n_fine - 1:
                        b0 = n_fine - 2
                        wb1 = 1.0
                    else:
                        wb1 = fb - b0
                    wb0 = 1.0 - wb1
                    w = bb_flat[p_idx]
                    if n_sig_bins <= 1:
                        h_chunks[ch, 0, b0] += w * wb0
                        h_chunks[ch, 0, b0 + 1] += w * wb1
                    else:
                        fs = (sig - sig_min) * inv_dsig
                        if fs <= 0.0:
                            q0 = 0
                            wq1 = 0.0
                        elif fs >= n_sig_bins - 1:
                            q0 = n_sig_bins - 2
                            wq1 = 1.0
                        else:
                            q0 = int(fs)
                            wq1 = fs - q0
                        wq0 = 1.0 - wq1
                        h_chunks[ch, q0, b0] += w * wq0 * wb0
                        h_chunks[ch, q0, b0 + 1] += w * wq0 * wb1
                        h_chunks[ch, q0 + 1, b0] += w * wq1 * wb0
                        h_chunks[ch, q0 + 1, b0 + 1] += w * wq1 * wb1


def _find_attr_or_param(chain: Sequence[AstNode], key: str) -> Any:
    for node in chain:
        if key in node.node_params:
            return node.node_params[key]
        if key in node.attrs:
            return node.attrs[key]
    return None


def _has_flag_in_chain(chain: Sequence[AstNode], key: str) -> bool:
    for node in chain:
        if node.attrs.get(key) is True:
            return True
        if key in node.node_params:
            p = node.node_params[key]
            if isinstance(p, ParamDef) and p.expr is None and p.initial_value != 0.0:
                return True
    return False


def _node_scope_chain(doc: InpDocument, phase_node: AstNode, xdd_node: AstNode | None) -> list[AstNode]:
    chain: list[AstNode] = [phase_node]
    cur = phase_node.parent
    while cur is not None:
        chain.append(cur)
        cur = cur.parent
    if xdd_node is not None and xdd_node not in chain:
        chain.append(xdd_node)
    if doc.root not in chain:
        chain.append(doc.root)
    return chain


def _resolve_species_scattering_length(
    species: str,
    provider: ScatteringFactorProvider,
    *,
    is_neutron: bool,
    atom_overrides: Mapping[str, AtomAnomOverride | tuple[float | None, float | None, float | None]] | None = None,
) -> float:
    if not atom_overrides:
        b_cache = getattr(provider, "_pdf_b_sp_cache", None)
        if b_cache is None:
            b_cache = {}
            try:
                setattr(provider, "_pdf_b_sp_cache", b_cache)
            except Exception:
                b_cache = None
        if b_cache is not None:
            ck = (species, bool(is_neutron))
            hit = b_cache.get(ck)
            if hit is not None:
                return hit
            val = float(provider.neutron_b(species).b_coh) if is_neutron else float(provider.xray_f0(species, 0.0, nine_param=False))
            b_cache[ck] = val
            return val
    ov = provider._lookup_override(species, atom_overrides) if atom_overrides else None
    if ov is not None and ov.f0 is not None:
        return float(ov.f0)
    if is_neutron:
        return float(provider.neutron_b(species).b_coh)
    return float(provider.xray_f0(species, 0.0, nine_param=False))


def _resolve_site_beq_params(doc: InpDocument, str_node: StrNode) -> list[ParamDef | None]:
    """Return one representative `beq` ParamDef (or None) per SiteNode in `str_node`."""
    out: list[ParamDef | None] = []
    for ch in str_node.children:
        if not isinstance(ch, SiteNode):
            continue
        beq_p = ch.node_params.get("beq")
        if not isinstance(beq_p, ParamDef):
            site_params = [p for p in doc.params.all_params if p.owner_node is ch and p.keyword == "beq"]
            beq_p = site_params[-1] if site_params else None
        out.append(beq_p if isinstance(beq_p, ParamDef) else None)
    return out


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _match_site_patterns(label: str, pattern_expr: str) -> bool:
    """Match a site label against one or more space-separated TOPAS wildcard patterns."""
    tokens = [tok for tok in str(pattern_expr).split() if tok]
    if not tokens:
        return False
    return any(match_site_pattern(label, tok) for tok in tokens)


def validate_pdf_inp(
    doc: InpDocument,
    *,
    base_dir: Path | None = None,
    data_reg: DataRegistry | None = None,
) -> None:
    """Validate PDF directives, bounds, site rules, and structure phases."""
    _ = base_dir, data_reg
    id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}

    def _eval_scalar(node: AstNode, key: str) -> float | None:
        raw = node.node_params.get(key, node.attrs.get(key))
        if raw is None or isinstance(raw, bool):
            return None
        ev = build_scoped_eval_context(doc, id_vals, scope_node=node)
        try:
            return _eval_param_scalar_pdf(raw, doc, node, ev)
        except ExprEvalError:
            return None

    for node in doc.root.iter_subtree():
        if (isinstance(node, DirectiveNode) and node.keyword == "pdf_generate") or "pdf_generate" in node.attrs:
            for k in ("dr", "pdf_r_step"):
                val = _eval_scalar(node, k)
                if val is not None and (not math.isfinite(val) or val <= 0.0):
                    raise PdfError(f"pdf_generate {k} must be > 0, got {val!r}.")
            for k in ("r_max", "pdf_r_max"):
                val = _eval_scalar(node, k)
                if val is not None and (not math.isfinite(val) or val <= 0.0):
                    raise PdfError(f"pdf_generate {k} must be > 0, got {val!r}.")
            min_r = _eval_scalar(node, "pdf_min_r_for_fwhm")
            if min_r is not None and (not math.isfinite(min_r) or min_r < 0.0):
                raise PdfError(f"pdf_generate pdf_min_r_for_fwhm must be >= 0, got {min_r!r}.")

        if "pdf_ymin_on_ymax" in node.node_params or "pdf_ymin_on_ymax" in node.attrs:
            py = _eval_scalar(node, "pdf_ymin_on_ymax")
            if py is not None and (not math.isfinite(py) or py < 0.0 or py > 1.0):
                raise PdfError(f"pdf_ymin_on_ymax must be in [0, 1], got {py!r}.")

    # Validate StrNodes under pdf_data containers
    containers: list[AstNode] = [xn for xn in doc.xdds if isinstance(xn, XddNode)]
    if not containers:
        containers = [doc.root]

    for cont in containers:
        cont_has_pdf_data = bool(
            "pdf_data" in cont.attrs
            or "pdf_data" in cont.node_params
            or "pdf_data" in doc.root.attrs
            or "pdf_data" in doc.root.node_params
        )
        for ch in cont.iter_subtree():
            if not isinstance(ch, StrNode) or ch.is_dummy:
                continue
            has_pdf = cont_has_pdf_data or "pdf_data" in ch.attrs or "pdf_data" in ch.node_params
            if not has_pdf:
                continue
            min_r_s = _eval_scalar(ch, "pdf_min_r_for_fwhm")
            if min_r_s is not None and (not math.isfinite(min_r_s) or min_r_s < 0.0):
                raise PdfError(f"pdf_min_r_for_fwhm must be >= 0, got {min_r_s!r}.")
            site_nodes = [s for s in ch.children if isinstance(s, SiteNode)]
            if not site_nodes:
                raise PdfError("PDF structure phase has no atomic sites.")
            site_names = [s.site_name for s in site_nodes]
            for sub in ch.children:
                if isinstance(sub, DirectiveNode) and sub.keyword == "pdf_for_pairs":
                    if len(sub.args) < 2:
                        raise PdfError("pdf_for_pairs requires two site-pattern arguments.")
                    pat1 = str(sub.args[0])
                    pat2 = str(sub.args[1])
                    if not any(_match_site_patterns(sn, pat1) for sn in site_names):
                        raise PdfError(f"pdf_for_pairs references unknown site pattern {pat1!r}.")
                    if not any(_match_site_patterns(sn, pat2) for sn in site_names):
                        raise PdfError(f"pdf_for_pairs references unknown site pattern {pat2!r}.")


# ---------------------------------------------------------------------------
# Fourier Sine Transforms (F(Q) <-> G(r))
# ---------------------------------------------------------------------------


def transform_fq_to_gr(
    q: np.ndarray | Sequence[float],
    fq: np.ndarray | Sequence[float],
    r_grid: np.ndarray | Sequence[float],
    *,
    q_min: float | None = None,
    q_max: float | None = None,
    lorch: bool = False,
) -> np.ndarray:
    """Transform reduced structure function $F(Q)$ to $G(r) = (2/\\pi)\\int F(Q)\\sin(Qr)M(Q)\\,dQ$."""
    q_arr = np.asarray(q, dtype=np.float64)
    fq_arr = np.asarray(fq, dtype=np.float64)
    r_arr = np.asarray(r_grid, dtype=np.float64)
    if q_arr.ndim != 1 or fq_arr.ndim != 1 or q_arr.shape != fq_arr.shape:
        raise PdfError("q and fq must be 1D arrays of identical shape.")
    if r_arr.ndim != 1 or r_arr.size == 0:
        raise PdfError("r_grid must be a non-empty 1D array.")
    if q_arr.size < 2:
        return np.zeros_like(r_arr, dtype=np.float64)

    order = np.argsort(q_arr)
    q_s = q_arr[order]
    fq_s = fq_arr[order]
    mask = np.isfinite(q_s) & np.isfinite(fq_s)
    if q_min is not None:
        mask &= q_s >= float(q_min)
    if q_max is not None:
        mask &= q_s <= float(q_max)
    q_w = q_s[mask]
    fq_w = fq_s[mask]
    if q_w.size < 2:
        return np.zeros_like(r_arr, dtype=np.float64)

    if lorch:
        q_lim = float(q_max) if q_max is not None else float(q_w[-1])
        if q_lim > 0.0:
            # np.sinc(x) = sin(pi*x)/(pi*x); Lorch window is sin(pi*Q/Q_max)/(pi*Q/Q_max) = sinc(Q/Q_max)
            fq_w = fq_w * np.sinc(q_w / q_lim)

    integrand = fq_w[None, :] * np.sin(r_arr[:, None] * q_w[None, :])
    gr = (2.0 / math.pi) * np.trapezoid(integrand, q_w, axis=1)
    gr = np.where(r_arr == 0.0, 0.0, gr)
    return gr


def transform_gr_to_fq(
    r: np.ndarray | Sequence[float],
    gr: np.ndarray | Sequence[float],
    q_grid: np.ndarray | Sequence[float],
    *,
    r_min: float | None = None,
    r_max: float | None = None,
) -> np.ndarray:
    """Inverse sine transform $F(Q) = \\int G(r)\\sin(Qr)\\,dr$."""
    r_arr = np.asarray(r, dtype=np.float64)
    gr_arr = np.asarray(gr, dtype=np.float64)
    q_arr = np.asarray(q_grid, dtype=np.float64)
    if r_arr.ndim != 1 or gr_arr.ndim != 1 or r_arr.shape != gr_arr.shape:
        raise PdfError("r and gr must be 1D arrays of identical shape.")
    if q_arr.ndim != 1 or q_arr.size == 0:
        raise PdfError("q_grid must be a non-empty 1D array.")
    if r_arr.size < 2:
        return np.zeros_like(q_arr, dtype=np.float64)

    order = np.argsort(r_arr)
    r_s = r_arr[order]
    gr_s = gr_arr[order]
    mask = np.isfinite(r_s) & np.isfinite(gr_s)
    if r_min is not None:
        mask &= r_s >= float(r_min)
    if r_max is not None:
        mask &= r_s <= float(r_max)
    r_w = r_s[mask]
    gr_w = gr_s[mask]
    if r_w.size < 2:
        return np.zeros_like(q_arr, dtype=np.float64)

    integrand = gr_w[None, :] * np.sin(q_arr[:, None] * r_w[None, :])
    return np.trapezoid(integrand, r_w, axis=1)


# ---------------------------------------------------------------------------
# pdf_info Matrix Builder
# ---------------------------------------------------------------------------


def build_pdf_info_table(
    site_names: Sequence[str],
    pair_rules: Sequence[PdfPairRule],
) -> str:
    """Format TOPAS-compatible `pdf_info` pair-coverage matrix block."""
    names = list(site_names)
    width = max([len(n) for n in names] + [4])
    lines = [
        "pdf_info",
        "{",
        "- = No pdf_for_pairs defined",
        "0 = pdf_for_pairs defined with pdf_only_eq_0",
        "1 = pdf_for_pairs defined without pdf_only_eq_0",
        "2 = two pdf_for_pairs defined, one with pdf_only_eq_0 and one without pdf_only_eq_0",
    ]
    for si in names:
        chars: list[str] = []
        for sj in names:
            has_eq0 = False
            has_gen = False
            for rule in pair_rules:
                m = (_match_site_patterns(si, rule.sites_1) and _match_site_patterns(sj, rule.sites_2)) or (
                    _match_site_patterns(sj, rule.sites_1) and _match_site_patterns(si, rule.sites_2)
                )
                if m:
                    if rule.only_eq_0:
                        has_eq0 = True
                    else:
                        has_gen = True
            if has_eq0 and has_gen:
                chars.append("2")
            elif has_eq0:
                chars.append("0")
            elif has_gen:
                chars.append("1")
            else:
                chars.append("-")
        lines.append(f"   {si:<{width}}    {''.join(chars)}")
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Real-Space Pair Geometry & G(r) Evaluator
# ---------------------------------------------------------------------------


def _build_pair_geometry(
    cell: UnitCell,
    sg: SpaceGroup,
    sites: Sequence[SiteModel],
    r_max: float,
    *,
    is_neutron: bool,
    provider: ScatteringFactorProvider,
    atom_overrides: Mapping[str, AtomAnomOverride | tuple[float | None, float | None, float | None]] | None = None,
    site_labels: Sequence[str] = (),
    geom_meta_out: dict[str, Any] | None = None,
    unmerged_sites: frozenset[int] = frozenset(),
) -> tuple[
    float,
    float,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[str, float, float, float]],
]:
    """Enumerate periodic pairs up to `r_max` using metric tensor and Wyckoff orbits.

    Returns
    -------
    n_p, b_mean, rho_0, r_ij, w_bb, site_i_arr, site_j_arr, is_eq_0_arr, site_meta
    """
    n_sites = len(sites)
    if n_sites == 0:
        raise PdfError("PDF structure phase has no atomic sites.")

    ops = sg.ops
    _rt_cached = getattr(sg, "_pdf_rt_cache", None)
    if _rt_cached is None or len(_rt_cached) < 5:
        r_all = np.stack([op.R for op in ops], axis=0)  # (|G|, 3, 3)
        t_all = np.stack([op.t for op in ops], axis=0)  # (|G|, 3)
        eye3 = np.eye(3, dtype=np.int64)
        eye_idx = -1
        for _gi, op in enumerate(ops):
            if np.array_equal(op.R, eye3) and np.all(np.abs(op.t) < 1e-12):
                eye_idx = _gi
                break
        is_p1_id = len(ops) == 1 and eye_idx == 0
        non_id_mask = np.ones(len(ops), dtype=bool)
        if eye_idx >= 0:
            non_id_mask[eye_idx] = False
        _ops_seq = tuple(range(len(ops)))
        try:
            setattr(sg, "_pdf_rt_cache", (r_all, t_all, is_p1_id, eye_idx, non_id_mask, _ops_seq))
        except Exception:
            pass
    else:
        r_all, t_all, is_p1_id, eye_idx, non_id_mask, _ops_seq = _rt_cached

    atom_xyzs: list[np.ndarray] = []
    atom_b: list[float] = []
    atom_occ: list[float] = []
    atom_site_idx: list[int] = []
    atom_op_idx: list[int] = []
    site_meta: list[tuple[str, float, float, float]] = []

    n_p = 0.0
    sum_b_eff = 0.0

    for s_idx, sm in enumerate(sites):
        lbl = str(site_labels[s_idx]) if s_idx < len(site_labels) else (sm.label or f"site_{s_idx}")
        b_site = 0.0
        occ_site = 0.0
        for sp, ov in sm.occupancies:
            ov_f = float(ov)
            if ov_f == 0.0:
                continue
            b_sp = _resolve_species_scattering_length(
                sp, provider, is_neutron=is_neutron, atom_overrides=atom_overrides
            )
            b_site += ov_f * b_sp
            occ_site += ov_f
        u6_beq = 0.0
        if sm.u6 is not None:
            u6_beq = (_EIGHT_PI2 / 3.0) * float(sm.u6[0] + sm.u6[1] + sm.u6[2])
        beq_val = float(sm.beq) if sm.beq != 0.0 else u6_beq
        site_meta.append((lbl, b_site, occ_site, beq_val))

        if occ_site == 0.0 and b_site == 0.0:
            continue

        if s_idx in unmerged_sites:
            _v0 = float(sm.xyz[0]) % 1.0
            _v1 = float(sm.xyz[1]) % 1.0
            _v2 = float(sm.xyz[2]) % 1.0
            _hi_sn = 1.0 - 1e-12
            _w0 = 0.0 if (_v0 < 1e-12 or _v0 > _hi_sn) else _v0
            _w1 = 0.0 if (_v1 < 1e-12 or _v1 > _hi_sn) else _v1
            _w2 = 0.0 if (_v2 < 1e-12 or _v2 > _hi_sn) else _v2
            _fast_gen_ok = False
            if eye_idx >= 0 and len(ops) > 1:
                _xw = np.array((_w0, _w1, _w2), dtype=np.float64)
                _sym_p = (r_all @ _xw) + t_all
                _d_ni = _sym_p[non_id_mask] - _xw
                _d_ni -= np.round(_d_ni)
                if float(np.min(np.max(np.abs(_d_ni), axis=1))) >= 1e-12:
                    orbit = np.mod(_sym_p, 1.0)
                    orbit[(orbit < 1e-12) | (orbit > _hi_sn)] = 0.0
                    cached_ops = _ops_seq
                    _fast_gen_ok = True
            elif eye_idx == 0 and len(ops) == 1:
                orbit = np.array(((_w0, _w1, _w2),), dtype=np.float64)
                cached_ops = _ops_seq
                _fast_gen_ok = True
            if _fast_gen_ok:
                occ_eff = occ_site
                b_eff = b_site
                site_meta[-1] = (lbl, b_eff, occ_eff, beq_val)
                n_p += occ_eff * float(orbit.shape[0])
                sum_b_eff += b_eff * float(orbit.shape[0])
            else:
                s_res = _constrain_site_cached(sg, (_w0, _w1, _w2), tol=1e-12)
                orbit = np.asarray(s_res.orbit, dtype=np.float64)
                xyz_p = np.asarray(s_res.xyz_projected, dtype=np.float64)
                mult_ratio = float(len(ops)) / float(max(1, orbit.shape[0]))
                occ_eff = occ_site * mult_ratio
                b_eff = b_site * mult_ratio
                site_meta[-1] = (lbl, b_eff, occ_eff, beq_val)
                n_p += occ_eff * float(orbit.shape[0])
                sum_b_eff += b_eff * float(orbit.shape[0])
                cached_ops = getattr(s_res, "_pdf_op_indices", None)
                if cached_ops is None:
                    imgs = (r_all @ xyz_p) + t_all
                    diffs = imgs[:, None, :] - orbit[None, :, :]
                    diffs -= np.round(diffs)
                    cached_ops = tuple(int(v) for v in np.argmin(np.max(np.abs(diffs), axis=2), axis=0))
                    try:
                        object.__setattr__(s_res, "_pdf_op_indices", cached_ops)
                    except Exception:
                        pass
            m_orb_u = int(orbit.shape[0])
            atom_xyzs.append(orbit)
            atom_b.extend([b_eff] * m_orb_u)
            atom_occ.extend([occ_eff] * m_orb_u)
            atom_site_idx.extend([s_idx] * m_orb_u)
            atom_op_idx.extend(cached_ops)
            continue

        if is_p1_id:
            xyz_p = np.mod(np.asarray(sm.xyz, dtype=np.float64), 1.0)
            n_p += occ_site
            sum_b_eff += b_site
            atom_xyzs.append(xyz_p.reshape(1, 3))
            atom_b.append(b_site)
            atom_occ.append(occ_site)
            atom_site_idx.append(s_idx)
            atom_op_idx.append(0)
            continue

        s_res = _constrain_site_cached(sg, sm.xyz, tol=1e-6)
        orbit = np.asarray(s_res.orbit, dtype=np.float64)  # (M, 3)
        xyz_p = np.asarray(s_res.xyz_projected, dtype=np.float64)
        m_orb = int(orbit.shape[0])
        n_p += occ_site * float(m_orb)
        sum_b_eff += b_site * float(m_orb)
        if m_orb == 1:
            op_idxs_site = (0,)
        else:
            op_idxs_site = getattr(s_res, "_pdf_op_indices", None)
            if op_idxs_site is None:
                imgs = (r_all @ xyz_p) + t_all  # (|G|, 3)
                diffs_m = imgs[:, None, :] - orbit[None, :, :]
                diffs_m -= np.round(diffs_m)
                op_idxs_site = tuple(int(v) for v in np.argmin(np.max(np.abs(diffs_m), axis=2), axis=0))
                try:
                    object.__setattr__(s_res, "_pdf_op_indices", op_idxs_site)
                except Exception:
                    pass
        atom_xyzs.append(orbit)
        atom_b.extend([b_site] * m_orb)
        atom_occ.extend([occ_site] * m_orb)
        atom_site_idx.extend([s_idx] * m_orb)
        atom_op_idx.extend(op_idxs_site)

    if n_p <= 0.0 or not atom_xyzs:
        raise PdfError("PDF phase has zero total atomic occupancy (N_p <= 0).")

    b_mean = sum_b_eff / n_p
    if abs(b_mean) < 1e-12:
        raise PdfError("PDF phase has zero mean scattering length <b>.")

    vol = float(cell.volume)
    if vol <= 0.0:
        raise PdfError(f"Invalid unit cell volume {vol}.")
    rho_0 = n_p / vol

    xyz_mat = np.concatenate(atom_xyzs, axis=0) if len(atom_xyzs) > 1 else np.ascontiguousarray(atom_xyzs[0], dtype=np.float64)  # (N_at, 3)
    b_vec = np.asarray(atom_b, dtype=np.float64)  # (N_at,)
    sidx_vec = np.asarray(atom_site_idx, dtype=np.int64)
    op_vec = np.asarray(atom_op_idx, dtype=np.int64)
    n_at = xyz_mat.shape[0]

    _cell_cache = globals().setdefault("_PDF_PAIR_CELL_CACHE", {})
    _cell_key = (
        float(cell.a),
        float(cell.b),
        float(cell.c),
        float(cell.al),
        float(cell.be),
        float(cell.ga),
        float(r_max),
    )
    _cell_hit = _cell_cache.get(_cell_key)
    if _cell_hit is not None:
        nx_max, ny_max, nz_max, L_chol, _sh_cache_key = _cell_hit
    else:
        G = np.asarray(cell.metric_tensor, dtype=np.float64)
        G_inv = np.linalg.inv(G)
        n_bounds = np.ceil(r_max * np.sqrt(np.maximum(np.diag(G_inv), 1e-12))).astype(np.int64) + 2
        nx_max, ny_max, nz_max = int(n_bounds[0]), int(n_bounds[1]), int(n_bounds[2])
        L_chol = np.linalg.cholesky(G).T
        _sh_cache_key = (
            tuple(round(float(v), 11) for v in L_chol.ravel()),
            round(float(r_max), 9),
        )
        if len(_cell_cache) > 64:
            _cell_cache.clear()
        _cell_cache[_cell_key] = (nx_max, ny_max, nz_max, L_chol, _sh_cache_key)

    _triu_cache = globals().setdefault("_PDF_PAIR_TRIU_CACHE", {})
    _triu_hit = _triu_cache.get(n_at)
    if _triu_hit is not None:
        iu_p, ju_p, w_mul_p, same_atom_flat = _triu_hit
    else:
        iu_p, ju_p = np.triu_indices(n_at)
        w_mul_p = np.where(iu_p == ju_p, 1.0, 2.0)
        same_atom_flat = np.ascontiguousarray(iu_p == ju_p, dtype=bool)
        if len(_triu_cache) > 64:
            _triu_cache.clear()
        _triu_cache[n_at] = (iu_p, ju_p, w_mul_p, same_atom_flat)

    df_flat = xyz_mat[ju_p] - xyz_mat[iu_p]
    bb_flat = (b_vec[iu_p] * b_vec[ju_p]) * w_mul_p
    si_flat = sidx_vec[iu_p]
    sj_flat = sidx_vec[ju_p]
    same_op_flat = (op_vec[iu_p] == op_vec[ju_p])

    r2_max = float(r_max) ** 2
    r_chunks: list[np.ndarray] = []
    bb_chunks: list[np.ndarray] = []
    si_chunks: list[np.ndarray] = []
    sj_chunks: list[np.ndarray] = []
    eq0_chunks: list[np.ndarray] = []
    _sh_cache = globals().setdefault("_PDF_PAIR_SHIFTS_CACHE", {})
    _sh_hit = _sh_cache.get(_sh_cache_key)
    if _sh_hit is not None:
        all_sh, is_zero_sh, sh_list, z_list = _sh_hit
    else:
        ny_rng = np.arange(-ny_max, ny_max + 1, dtype=np.float64)
        nz_rng = np.arange(-nz_max, nz_max + 1, dtype=np.float64)
        ny_grid, nz_grid = np.meshgrid(ny_rng, nz_rng, indexing="ij")
        nyz_shifts = np.column_stack((ny_grid.ravel(), nz_grid.ravel()))  # (M_yz, 2)

        shift_y_vec = L_chol[:, 1]
        shift_z_vec = L_chol[:, 2]
        yz_cart = nyz_shifts[:, 0:1] * shift_y_vec[None, :] + nyz_shifts[:, 1:2] * shift_z_vec[None, :]  # (M_yz, 3)
        a_vec = L_chol[:, 0]

        # Pre-filter (ny, nz) shifts per nx using bounding box of unit-cell diff (~[-1, 1])
        cell_diag = float(np.sqrt(np.max(np.sum((L_chol @ np.array([[1,1,1],[-1,1,1],[1,-1,1],[1,1,-1]], dtype=np.float64).T)**2, axis=0))))
        r_bound = float(r_max) + cell_diag + 0.5

        sh_list: list[np.ndarray] = []
        z_list: list[np.ndarray] = []
        r_bound_sq = r_bound * r_bound
        for nx in range(-nx_max, nx_max + 1):
            nx_cart = float(nx) * a_vec[None, :] + yz_cart  # (M_yz, 3)
            norms2 = np.sum(nx_cart * nx_cart, axis=1)
            keep_yz = norms2 <= r_bound_sq
            if not np.any(keep_yz):
                continue
            shifts_kept = nx_cart[keep_yz]
            nyz_kept = nyz_shifts[keep_yz]
            sh_list.append(shifts_kept)
            if nx == 0:
                z_list.append((nyz_kept[:, 0] == 0.0) & (nyz_kept[:, 1] == 0.0))
            else:
                z_list.append(np.zeros(shifts_kept.shape[0], dtype=bool))

        if not sh_list:
            empty_f = np.empty(0, dtype=np.float64)
            empty_i = np.empty(0, dtype=np.int64)
            empty_b = np.empty(0, dtype=bool)
            return n_p, b_mean, rho_0, empty_f, empty_f, empty_i, empty_i, empty_b, site_meta

        all_sh = np.ascontiguousarray(np.vstack(sh_list), dtype=np.float64)
        is_zero_sh = np.ascontiguousarray(np.concatenate(z_list), dtype=bool)
        if len(_sh_cache) > 64:
            _sh_cache.clear()
        _sh_cache[_sh_cache_key] = (all_sh, is_zero_sh, sh_list, z_list)

    # Precompute base Cartesian coordinates
    cart_flat = df_flat @ L_chol.T  # (N_at^2, 3)

    dom = get_native_domain()
    if dom is not None:
        r_out, bb_out, si_out, sj_out, eq0_out = dom.build_pairs_native(
            np.ascontiguousarray(cart_flat, dtype=np.float64),
            np.ascontiguousarray(bb_flat, dtype=np.float64),
            np.ascontiguousarray(si_flat, dtype=np.int64),
            np.ascontiguousarray(sj_flat, dtype=np.int64),
            np.ascontiguousarray(same_atom_flat, dtype=bool),
            np.ascontiguousarray(same_op_flat, dtype=bool),
            all_sh,
            is_zero_sh,
            float(r2_max),
        )
        if geom_meta_out is not None:
            geom_meta_out["xyz_mat"] = xyz_mat
            geom_meta_out["b_vec"] = b_vec
            geom_meta_out["sidx_vec"] = sidx_vec
            geom_meta_out["op_vec"] = op_vec
            geom_meta_out["L_chol"] = L_chol
            geom_meta_out["all_sh"] = all_sh
            geom_meta_out["is_zero_sh"] = is_zero_sh
            geom_meta_out["r2_max"] = float(r2_max)
            geom_meta_out["r_all"] = r_all
            geom_meta_out["t_all"] = t_all
        return n_p, b_mean, rho_0, r_out, bb_out, si_out, sj_out, eq0_out, site_meta

    if _has_numba_pdf():
        cart_c = np.ascontiguousarray(cart_flat, dtype=np.float64)
        bb_c = np.ascontiguousarray(bb_flat, dtype=np.float64)
        si_c = np.ascontiguousarray(si_flat, dtype=np.int64)
        sj_c = np.ascontiguousarray(sj_flat, dtype=np.int64)
        sa_c = np.ascontiguousarray(same_atom_flat, dtype=bool)
        so_c = np.ascontiguousarray(same_op_flat, dtype=bool)
        counts = _count_pairs_njit(cart_c, sa_c, all_sh, is_zero_sh, float(r2_max))
        offsets = np.zeros(all_sh.shape[0] + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        total_pairs = int(offsets[-1])
        if total_pairs == 0:
            empty_f = np.empty(0, dtype=np.float64)
            empty_i = np.empty(0, dtype=np.int64)
            empty_b = np.empty(0, dtype=bool)
            return n_p, b_mean, rho_0, empty_f, empty_f, empty_i, empty_i, empty_b, site_meta
        r_out = np.empty(total_pairs, dtype=np.float64)
        bb_out = np.empty(total_pairs, dtype=np.float64)
        si_out = np.empty(total_pairs, dtype=np.int64)
        sj_out = np.empty(total_pairs, dtype=np.int64)
        eq0_out = np.empty(total_pairs, dtype=bool)
        _fill_pairs_njit(
            cart_c, bb_c, si_c, sj_c, sa_c, so_c,
            all_sh, is_zero_sh, offsets, float(r2_max),
            r_out, bb_out, si_out, sj_out, eq0_out,
        )
        return n_p, b_mean, rho_0, r_out, bb_out, si_out, sj_out, eq0_out, site_meta

    for shifts_kept, z_sh_vec in zip(sh_list, z_list):
        # Batch over shifts_kept to cap memory (~4M floats per batch)
        batch_sz = max(1, min(shifts_kept.shape[0], 2_000_000 // max(1, cart_flat.shape[0])))
        for b0 in range(0, shifts_kept.shape[0], batch_sz):
            b1 = min(shifts_kept.shape[0], b0 + batch_sz)
            sh_b = shifts_kept[b0:b1]  # (B, 3)
            z_b = z_sh_vec[b0:b1]

            diff_c = cart_flat[None, :, :] + sh_b[:, None, :]  # (B, N_at^2, 3)
            d2 = np.sum(diff_c * diff_c, axis=2)  # (B, N_at^2)
            mask = (d2 > 1e-10) & (d2 <= r2_max)
            if np.any(z_b):
                mask[z_b, :] &= ~same_atom_flat[None, :]

            b_idx, p_idx = np.nonzero(mask)
            if b_idx.size == 0:
                continue
            r_vals = np.sqrt(d2[b_idx, p_idx])
            r_chunks.append(r_vals)
            bb_chunks.append(bb_flat[p_idx])
            si_chunks.append(si_flat[p_idx])
            sj_chunks.append(sj_flat[p_idx])
            if np.any(z_b):
                eq0_chunks.append(z_b[b_idx] & same_op_flat[p_idx])
            else:
                eq0_chunks.append(np.zeros(b_idx.size, dtype=bool))

    if not r_chunks:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        empty_b = np.empty(0, dtype=bool)
        return n_p, b_mean, rho_0, empty_f, empty_f, empty_i, empty_i, empty_b, site_meta

    return (
        n_p,
        b_mean,
        rho_0,
        np.concatenate(r_chunks),
        np.concatenate(bb_chunks),
        np.concatenate(si_chunks),
        np.concatenate(sj_chunks),
        np.concatenate(eq0_chunks),
        site_meta,
    )


def _resolve_scoped_eval_ctx(
    target_node: AstNode,
    doc: InpDocument | None,
    scope_chain: Sequence[AstNode],
    eval_ctx: EvalContext | None,
    *,
    prm_only_nodes: Sequence[AstNode] = (),
) -> EvalContext | None:
    """Build a scoped EvalContext shadowing `prm`/`local` declarations in `scope_chain` via `reserved` only."""
    if doc is None:
        return eval_ctx
    base_id_vals: dict[int, float] = {}
    if eval_ctx is not None:
        raw_id = getattr(eval_ctx, "_solver_id_values", None)
        if isinstance(raw_id, Mapping):
            base_id_vals = {int(k): float(v) for k, v in raw_id.items()}
    if not base_id_vals:
        base_id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}

    ordered_specs: list[tuple[AstNode, bool]] = []
    seen_ids: set[int] = set()
    # Add scope_chain[0] (outer phase_node), then prm_only_nodes (unbraced sibling prms), then remaining scope_chain
    if scope_chain:
        first_sn = scope_chain[0]
        if first_sn is not None:
            seen_ids.add(id(first_sn))
            ordered_specs.append((first_sn, True))
    for pn in prm_only_nodes:
        if pn is not None and id(pn) not in seen_ids:
            seen_ids.add(id(pn))
            ordered_specs.append((pn, False))
    for sn in scope_chain[1:]:
        if sn is not None and id(sn) not in seen_ids:
            seen_ids.add(id(sn))
            ordered_specs.append((sn, True))

    params_by_owner: dict[int, list[ParamDef]] = {}
    for pdef in doc.params.all_params:
        if (
            not pdef.is_anonymous
            and pdef.keyword in ("prm", "local", "prm_with_error")
            and pdef.name
            and pdef.owner_node is not None
            and id(pdef.owner_node) in seen_ids
        ):
            params_by_owner.setdefault(id(pdef.owner_node), []).append(pdef)

    local_overrides: dict[str, float] = {}
    eq_dependents: list[tuple[AstNode, ParamDef]] = []

    # Pass 1: constants & solver-updated IDs (outer-to-inner so inner shadows outer)
    for sn, allow_locals in ordered_specs:
        for pdef in params_by_owner.get(id(sn), ()):
            if not allow_locals and pdef.is_local:
                continue
            if pdef.id in base_id_vals:
                local_overrides[pdef.name] = float(base_id_vals[pdef.id])
            elif pdef.expr is None:
                local_overrides[pdef.name] = float(pdef.initial_value)
            else:
                eq_dependents.append((sn, pdef))

    res_base = dict(eval_ctx.reserved) if eval_ctx is not None else {"X": 1.0}
    res_merged = {**res_base, **local_overrides}

    # Pass 2: equation prm/local dependents (excluding X-dependent formulas)
    for sn, pdef in eq_dependents:
        if pdef.expr is None or _expr_references_var(pdef.expr, "X"):
            continue
        sub_ctx = build_scoped_eval_context(
            doc,
            base_id_vals,
            scope_node=sn,
            reserved=res_merged,
        )
        try:
            val = float(pdef.expr.eval_float(sub_ctx))
        except ExprEvalError:
            continue
        if math.isfinite(val):
            local_overrides[pdef.name] = val
            res_merged[pdef.name] = val

    # Pass reserved-only overrides (no name_overrides) so Get(a) still resolves lattice attributes
    return build_scoped_eval_context(
        doc,
        base_id_vals,
        scope_node=target_node,
        reserved=res_merged,
    )


def _resolve_conv_eval_ctx(
    cn: ConvNode,
    doc: InpDocument | None,
    scope_node: AstNode,
    eval_ctx: EvalContext | None,
) -> EvalContext | None:
    prm_children = [
        ch
        for ch in getattr(scope_node, "children", ())
        if isinstance(ch, DirectiveNode) and ch.keyword == "pdf_for_pairs" and ch is not cn.parent
    ]
    chain: list[AstNode] = [scope_node]
    if cn.parent is not None:
        chain.append(cn.parent)
    chain.append(cn)
    return _resolve_scoped_eval_ctx(cn, doc, chain, eval_ctx, prm_only_nodes=prm_children)


def _eval_conv_node_bounds(
    cnode: ConvNode,
    doc: InpDocument | None,
    scope_node: AstNode,
    eval_ctx: EvalContext | None,
) -> tuple[float, float]:
    c_ctx = _resolve_conv_eval_ctx(cnode, doc, scope_node, eval_ctx)
    min_x = 0.0
    max_x = 0.0
    for key, default in (("min_X", 0.0), ("max_X", 0.0)):
        raw = cnode.attrs.get(key)
        if raw is None:
            raw = cnode.node_params.get(key)
        if isinstance(raw, tuple) and len(raw) == 2:
            raw = raw[1]
        if raw is not None and doc is not None:
            v = _eval_param_scalar_pdf(raw, doc, cnode, c_ctx)
            if v is not None and math.isfinite(v):
                if key == "min_X":
                    min_x = float(v)
                else:
                    max_x = float(v)
        elif isinstance(raw, (int, float)):
            if key == "min_X":
                min_x = float(raw)
            else:
                max_x = float(raw)
        else:
            if key == "min_X":
                min_x = default
            else:
                max_x = default
    if max_x < min_x:
        min_x, max_x = max_x, min_x
    return min_x, max_x


def _apply_pdf_convolutions(
    r_grid: np.ndarray,
    eval_peak_sum_fn: Callable[[np.ndarray], np.ndarray],
    convolute_nodes: Sequence[ConvNode],
    *,
    doc: InpDocument | None,
    scope_node: AstNode,
    eval_ctx: EvalContext | None,
    conv_kernels_out: dict[str, Any] | None = None,
) -> np.ndarray:
    """Evaluate pair-peak term on extended grid, apply `pdf_convolute` kernels, and return on `r_grid`."""
    if not convolute_nodes:
        return eval_peak_sum_fn(r_grid)

    r_arr = np.asarray(r_grid, dtype=np.float64)
    if r_arr.size >= 2:
        diffs = np.diff(np.sort(r_arr))
        pos_diffs = diffs[diffs > 1e-9]
        dr = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.01
    else:
        dr = 0.01
    dr = max(1e-4, dr)

    bounds: list[tuple[ConvNode, float, float]] = []
    pad_left = 0.0
    pad_right = 0.0
    for cn in convolute_nodes:
        mn, mx = _eval_conv_node_bounds(cn, doc, scope_node, eval_ctx)
        bounds.append((cn, mn, mx))
        pad_left = max(pad_left, max(0.0, -mn))
        pad_right = max(pad_right, max(0.0, mx))

    r_min = float(np.min(r_arr))
    r_max = float(np.max(r_arr))
    n_left = min(int(math.floor(max(0.0, r_min - dr) / dr)), int(math.ceil(pad_left / dr)) + 1)
    n_right = int(math.ceil(pad_right / dr)) + 2
    ext_lo = max(dr, r_min - n_left * dr)
    n_ext = max(2, int(round((r_max + n_right * dr - ext_lo) / dr)) + 1)
    r_ext = ext_lo + np.arange(n_ext, dtype=np.float64) * dr

    y_ext = eval_peak_sum_fn(r_ext)
    conv_ops_recorded: list[tuple[np.ndarray, np.ndarray, int]] = []

    for cn, mn, mx in bounds:
        p_conv = cn.node_params.get("pdf_convolute") or cn.node_params.get(cn.conv_kind)
        if not isinstance(p_conv, ParamDef):
            continue
        if p_conv.expr is None:
            continue
        if doc is None:
            continue
        sc = p_conv.owner_node or cn
        ctx = _resolve_conv_eval_ctx(cn, doc, scope_node, eval_ctx)
        if ctx is None:
            id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
            ctx = build_scoped_eval_context(doc, id_vals, scope_node=sc)

        def _kern_fn(x_val: float, _expr: ExprNode = p_conv.expr, _sc: AstNode = sc, _ctx: EvalContext = ctx) -> float:
            prev = _ctx.reserved.get("X")
            _ctx.reserved["X"] = float(x_val)
            try:
                if _ctx.eval_in_scope is not None:
                    return float(_ctx.eval_in_scope(_expr, _sc, _ctx))
                return float(_expr.eval_float(_ctx))
            finally:
                if prev is None:
                    _ctx.reserved.pop("X", None)
                else:
                    _ctx.reserved["X"] = prev

        k_lo = int(math.ceil(mn / dr - 1e-9))
        k_hi = int(math.floor(mx / dr + 1e-9))
        if k_hi < k_lo:
            continue
        ks = np.arange(k_lo, k_hi + 1, dtype=np.int64)
        u_vals = ks.astype(np.float64) * dr
        w_raw = _eval_param_vec_pdf(p_conv, doc, sc, ctx, u_vals)
        if w_raw is None:
            w_raw = np.array([_kern_fn(float(uv)) for uv in u_vals], dtype=np.float64)
        w_sum = float(np.sum(w_raw))
        if abs(w_sum) <= 1e-30:
            continue
        w_norm = w_raw / w_sum
        if conv_kernels_out is not None:
            conv_ops_recorded.append((ks, w_norm, k_hi))
        m_len = y_ext.size
        if ks.size <= 128:
            y_new = np.zeros_like(y_ext)
            for k_int, wk in zip(ks.tolist(), w_norm.tolist()):
                if k_int == 0:
                    y_new += wk * y_ext
                elif k_int > 0:
                    if k_int < m_len:
                        y_new[: m_len - k_int] += wk * y_ext[k_int:]
                else:
                    sh = -k_int
                    if sh < m_len:
                        y_new[sh:] += wk * y_ext[: m_len - sh]
            y_ext = y_new
        else:
            from scipy.signal import fftconvolve

            full = fftconvolve(y_ext, w_norm[::-1], mode="full")
            start = int(k_hi)
            end = start + m_len
            if start < 0 or end > full.size:
                y_new = np.zeros_like(y_ext)
                src_lo = max(0, start)
                src_hi = min(full.size, end)
                dst_lo = src_lo - start
                dst_hi = dst_lo + (src_hi - src_lo)
                if src_hi > src_lo:
                    y_new[dst_lo:dst_hi] = full[src_lo:src_hi]
                y_ext = y_new
            else:
                y_ext = np.ascontiguousarray(full[start:end], dtype=np.float64)

    if conv_kernels_out is not None:
        conv_kernels_out["r_ext"] = r_ext
        conv_kernels_out["ops"] = conv_ops_recorded
    return np.interp(r_arr, r_ext, y_ext, left=0.0, right=0.0)


def evaluate_pdf_gr(
    r_grid: np.ndarray | Sequence[float],
    cell: UnitCell,
    sg: SpaceGroup,
    sites: Sequence[SiteModel],
    *,
    scale: float = 1.0,
    is_neutron: bool = False,
    data_reg: DataRegistry | None = None,
    pair_rules: Sequence[PdfPairRule] = (),
    site_beq_params: Sequence[ParamDef | None] = (),
    site_labels: Sequence[str] = (),
    pdf_zero: float | np.ndarray = 0.0,
    scale_x: float | np.ndarray = 1.0,
    ymin_on_ymax: float = 1e-5,
    pdf_scale_simple: bool = False,
    partial_1: str | None = None,
    partial_2: str | None = None,
    partial_active: bool = False,
    convolute_nodes: Sequence[ConvNode] = (),
    doc: InpDocument | None = None,
    phase_node: AstNode | None = None,
    eval_ctx: EvalContext | None = None,
    atom_overrides: Mapping[str, AtomAnomOverride | tuple[float | None, float | None, float | None]] | None = None,
    pair_cache: dict[Any, Any] | None = None,
    min_r_for_fwhm: float | None = None,
    single_unit_cell: bool = False,
    inc_capture: dict[str, Any] | None = None,
    unmerged_sites: frozenset[int] = frozenset(),
) -> np.ndarray:
    """Evaluate exact TOPAS V6 real-space PDF $G(r)$ on `r_grid`."""
    r_arr = np.asarray(r_grid, dtype=np.float64)
    if r_arr.ndim != 1 or r_arr.size == 0:
        raise PdfError("r_grid must be a non-empty 1D array.")

    reg = data_reg if data_reg is not None else get_default_registry()
    provider = getattr(reg, "_cached_sf_provider", None)
    if provider is None:
        provider = ScatteringFactorProvider(reg)
        try:
            setattr(reg, "_cached_sf_provider", provider)
        except Exception:
            pass

    zero_arr = np.broadcast_to(np.asarray(pdf_zero, dtype=np.float64), r_arr.shape)
    scale_x_arr = np.broadcast_to(np.asarray(scale_x, dtype=np.float64), r_arr.shape)
    r_max_val = float(np.max(r_arr)) if r_arr.size > 0 else 0.0
    r_eff_max = max(r_max_val, float(np.max(r_arr - zero_arr)) if r_arr.size > 0 else 0.0)
    if r_max_val <= 0.0:
        return np.zeros_like(r_arr, dtype=np.float64)

    if r_arr.size >= 2:
        _dx_hit = pair_cache.get("_r_grid_dx_cache") if pair_cache is not None else None
        _dx_bytes = (
            r_arr.tobytes()
            if (pair_cache is not None and r_arr.flags.writeable and r_arr.size <= 8192)
            else None
        )
        if _dx_hit is not None and (
            (not r_arr.flags.writeable and _dx_hit[0] is r_arr)
            or (_dx_bytes is not None and _dx_hit[1] == _dx_bytes)
        ):
            dx_simple = _dx_hit[2]
        else:
            diffs_s = np.diff(np.sort(r_arr))
            pos_diffs_s = diffs_s[diffs_s > 1e-9]
            dx_simple = float(np.median(pos_diffs_s)) if pos_diffs_s.size > 0 else 0.01
            if pair_cache is not None:
                pair_cache["_r_grid_dx_cache"] = (r_arr, _dx_bytes, dx_simple)
    else:
        dx_simple = 0.01

    min_r_eff: float | None = None
    if min_r_for_fwhm is not None:
        mr_f = float(min_r_for_fwhm)
        if math.isfinite(mr_f) and mr_f > 0.0:
            min_r_eff = mr_f

    # Extra radius padding for Gaussian tails and convolution kernels
    if convolute_nodes and doc is not None and phase_node is not None:
        conv_pad = 1.0
        for cn in convolute_nodes:
            mn, mx = _eval_conv_node_bounds(cn, doc, phase_node, eval_ctx)
            conv_pad = max(conv_pad, abs(mn) + 1.0, abs(mx) + 1.0)
        r_search_max = r_eff_max + 2.0 + conv_pad
    elif (
        not any(getattr(sm, "u6", None) is not None for sm in sites)
        and not any(
            getattr(p, "refined", False) or getattr(p, "expr", None) is not None
            for p in site_beq_params
            if p is not None
        )
    ):
        _max_b = max(
            (float(sm.beq) for sm in sites if math.isfinite(float(sm.beq)) and float(sm.beq) >= 0.0),
            default=2.0,
        )
        _max_sig = math.sqrt(max(0.01, _max_b) / (4.0 * math.pi * math.pi))
        r_search_max = r_eff_max + min(3.0, max(1.5, 8.0 * _max_sig))
    else:
        r_search_max = r_eff_max + 3.0

    labels_eff = [
        str(site_labels[idx]) if idx < len(site_labels) else (sm.label or f"site_{idx}")
        for idx, sm in enumerate(sites)
    ]

    anom_key: tuple[tuple[str, tuple[float | None, float | None, float | None]], ...] = ()
    if atom_overrides:
        anom_items: list[tuple[str, tuple[float | None, float | None, float | None]]] = []
        for k_ov, v_ov in atom_overrides.items():
            if hasattr(v_ov, "f0"):
                f0_v = getattr(v_ov, "f0")
                f1_v = getattr(v_ov, "f1")
                f11_v = getattr(v_ov, "f11")
            else:
                f0_v, f1_v, f11_v = v_ov[0], v_ov[1], v_ov[2]
            anom_items.append(
                (
                    str(k_ov),
                    (
                        round(float(f0_v), 10) if f0_v is not None else None,
                        round(float(f1_v), 10) if f1_v is not None else None,
                        round(float(f11_v), 10) if f11_v is not None else None,
                    ),
                )
            )
        anom_items.sort(key=lambda item: item[0])
        anom_key = tuple(anom_items)

    geom_key = (
        (round(cell.a, 10), round(cell.b, 10), round(cell.c, 10), round(cell.al, 10), round(cell.be, 10), round(cell.ga, 10)),
        sg.hm_symbol,
        bool(is_neutron),
        tuple((sm.xyz, sm.occupancies, labels_eff[idx]) for idx, sm in enumerate(sites)),
        anom_key,
        tuple(sorted(unmerged_sites)),
    )

    # Streaming large-r_max mode to avoid multi-MB/GB allocations on dense/large-r_max PDFs
    est_pairs = 0.0
    if not single_unit_cell and float(r_search_max) > 25.0 and cell.volume > 1e-6:
        max_at_ub = len(sites) * len(sg.ops)
        est_ub = 0.5 * (4.0 / 3.0) * math.pi * (float(r_search_max) ** 3) * (max_at_ub * max_at_ub / float(cell.volume))
        if est_ub > 100_000.0:
            _est_key = (
                sg.hm_symbol,
                tuple((round(float(sm.xyz[0]), 3), round(float(sm.xyz[1]), 3), round(float(sm.xyz[2]), 3), idx in unmerged_sites) for idx, sm in enumerate(sites)),
            )
            _est_cache = pair_cache.setdefault("_est_nat_cache", {}) if pair_cache is not None else None
            n_at_est = _est_cache.get(_est_key) if _est_cache is not None else None
            if n_at_est is None:
                n_at_est = sum(
                    site_multiplicity(sg, sm.xyz, tol=(1e-12 if idx in unmerged_sites else 1e-6))
                    for idx, sm in enumerate(sites)
                )
                if _est_cache is not None:
                    if len(_est_cache) > 128:
                        _est_cache.clear()
                    _est_cache[_est_key] = n_at_est
            est_pairs = 0.5 * (4.0 / 3.0) * math.pi * (float(r_search_max) ** 3) * (n_at_est * n_at_est / float(cell.volume))

    dom = get_native_domain()
    _bx_cache = pair_cache.setdefault("_any_beq_x_cache", {}) if pair_cache is not None else None
    _bx_key = tuple(id(p) for p in site_beq_params) if site_beq_params else ()
    _any_beq_x_pre = _bx_cache.get(_bx_key) if _bx_cache is not None else None
    if _any_beq_x_pre is None:
        _any_beq_x_pre = bool(
            site_beq_params
            and doc is not None
            and any(p is not None and _expr_references_var(p.expr, "X") for p in site_beq_params)
        )
        if _bx_cache is not None:
            if len(_bx_cache) > 16:
                _bx_cache.clear()
            _bx_cache[_bx_key] = _any_beq_x_pre
    use_streaming = bool(
        (dom is not None or _has_numba_pdf())
        and not single_unit_cell
        and (
            (float(r_search_max) > 60.0 and est_pairs > 2_000_000.0)
            or (
                not convolute_nodes
                and not pair_rules
                and float(r_search_max) > 25.0
                and est_pairs > 200_000.0
            )
        )
    )
    r_exact_max = float(r_search_max)
    if use_streaming:
        if not convolute_nodes and not pair_rules:
            r_exact_max = min(float(r_search_max), max(6.0, float(max(cell.a, cell.b, cell.c))))
        else:
            cell_diag_est = float(cell.a + cell.b + cell.c)
            r_exact_max = min(float(r_search_max), max(25.0, cell_diag_est + 1.0))

    cached = pair_cache.get(geom_key) if pair_cache is not None else None
    geom_meta_local: dict[str, Any] | None = None
    if cached is not None and float(cached[0]) >= float(r_exact_max) - 1e-9:
        cached_r_max, n_p, b_mean, rho_0, r_ij, w_bb, si_arr, sj_arr, eq0_arr, site_meta = cached
        if (inc_capture is not None or use_streaming) and pair_cache is not None and abs(float(cached_r_max) - float(r_exact_max)) <= 1e-9:
            geom_meta_local = pair_cache.get(("_meta", geom_key))
        if float(cached_r_max) > float(r_exact_max) + 1e-9:
            r_bound_mask = r_ij <= float(r_exact_max)
            r_ij = r_ij[r_bound_mask]
            w_bb = w_bb[r_bound_mask]
            si_arr = si_arr[r_bound_mask]
            sj_arr = sj_arr[r_bound_mask]
            eq0_arr = eq0_arr[r_bound_mask]
    else:
        geom_meta_tmp: dict[str, Any] = {}
        geom = _build_pair_geometry(
            cell,
            sg,
            sites,
            r_exact_max,
            is_neutron=is_neutron,
            provider=provider,
            atom_overrides=atom_overrides,
            site_labels=labels_eff,
            geom_meta_out=geom_meta_tmp if (inc_capture is not None or use_streaming) else None,
            unmerged_sites=unmerged_sites,
        )
        n_p, b_mean, rho_0, r_ij, w_bb, si_arr, sj_arr, eq0_arr, site_meta = geom
        if geom_meta_tmp:
            geom_meta_local = geom_meta_tmp
        if pair_cache is not None:
            _geom_lru = pair_cache.setdefault("_geom_lru_keys", [])
            _geom_lru.append(geom_key)
            while len(_geom_lru) > 64:
                _old_gk = _geom_lru.pop(0)
                pair_cache.pop(_old_gk, None)
                pair_cache.pop(("_meta", _old_gk), None)
            pair_cache[geom_key] = (float(r_exact_max), *geom)
            if geom_meta_local is not None:
                pair_cache[("_meta", geom_key)] = geom_meta_local

    n_sites = len(sites)

    # Partial PDF filtering (`pdf_partial_1`, `pdf_partial_2`, `pdf_partial_when`)
    baseline_frac = 1.0
    pair_mask: np.ndarray | None = None
    if partial_active and (partial_1 or partial_2):
        # Match against site label OR base element symbols on that site
        site_species: list[list[str]] = []
        for idx, sm in enumerate(sites):
            sp_list = [labels_eff[idx]]
            for sp, _ in sm.occupancies:
                sp_list.append(sp)
            site_species.append(sp_list)

        def _site_matches(idx: int, pat: str | None) -> bool:
            if not pat:
                return True
            return any(match_site_pattern(tok, pat) for tok in site_species[idx])

        m1 = np.array([_site_matches(i, partial_1) for i in range(n_sites)], dtype=bool)
        m2 = np.array([_site_matches(i, partial_2) for i in range(n_sites)], dtype=bool)
        if partial_1 and partial_2:
            pair_mask = (m1[si_arr] & m2[sj_arr]) | (m2[si_arr] & m1[sj_arr])
        elif partial_1:
            pair_mask = m1[si_arr] | m1[sj_arr]
        else:
            pair_mask = m2[si_arr] | m2[sj_arr]

        # Partial baseline weight fraction: sum_{(u,v) matched} b_u b_v / (sum_u b_u)^2
        # using unit-cell multiplicities from constrained sites
        sg_mults = [
            float(_constrain_site_cached(sg, sm.xyz, tol=(1e-12 if i in unmerged_sites else 1e-6)).orbit.shape[0])
            for i, sm in enumerate(sites)
        ]
        b_tot_vec = np.array([site_meta[i][1] * sg_mults[i] for i in range(n_sites)], dtype=np.float64)
        total_b_sum = float(np.sum(b_tot_vec))
        if abs(total_b_sum) > 1e-12:
            b_mat = b_tot_vec[:, None] * b_tot_vec[None, :]
            if partial_1 and partial_2:
                sm_mat = (m1[:, None] & m2[None, :]) | (m2[:, None] & m1[None, :])
            elif partial_1:
                sm_mat = m1[:, None] | m1[None, :]
            else:
                sm_mat = m2[:, None] | m2[None, :]
            baseline_frac = float(np.sum(b_mat[sm_mat])) / (total_b_sum * total_b_sum)
        else:
            baseline_frac = 0.0

    if partial_active and (partial_1 or partial_2):
        r_ij_m = r_ij[pair_mask]
        w_bb_m = w_bb[pair_mask]
        si_m = si_arr[pair_mask]
        sj_m = sj_arr[pair_mask]
        eq0_m = eq0_arr[pair_mask]
    else:
        r_ij_m = r_ij
        w_bb_m = w_bb
        si_m = si_arr
        sj_m = sj_arr
        eq0_m = eq0_arr
    if single_unit_cell and r_ij_m.size > 0:
        r_ij_m = r_ij_m[eq0_m]
        w_bb_m = w_bb_m[eq0_m]
        si_m = si_m[eq0_m]
        sj_m = sj_m[eq0_m]
        eq0_m = eq0_m[eq0_m]

    if r_ij_m.size == 0:
        if pdf_scale_simple:
            return np.zeros_like(r_arr, dtype=np.float64)
        pos_mask = r_arr > 0.0
        base_line = np.where(pos_mask, -4.0 * math.pi * rho_0 * r_arr * baseline_frac, 0.0)
        return scale * scale_x_arr * base_line

    # Resolve per-pair sigma_ij
    # 1) Thermal beq per site (check if X-dependent)
    _id_vals_pdf = getattr(eval_ctx, "_solver_id_values", None) if eval_ctx is not None else None
    _sbx_key = tuple(id(p) for p in site_beq_params) if site_beq_params else ()
    _sbx_cache = pair_cache.setdefault("_site_beq_is_x_cache", {}) if pair_cache is not None else None
    site_beq_is_x = _sbx_cache.get(_sbx_key) if _sbx_cache is not None else None
    if site_beq_is_x is None:
        site_beq_is_x = [
            (
                i < len(site_beq_params)
                and site_beq_params[i] is not None
                and site_beq_params[i].expr is not None
                and _expr_references_var(site_beq_params[i].expr, "X")
            )
            for i in range(n_sites)
        ]
        if _sbx_cache is not None:
            if len(_sbx_cache) > 32:
                _sbx_cache.clear()
            _sbx_cache[_sbx_key] = site_beq_is_x
    site_beq_const = np.zeros(n_sites, dtype=np.float64)
    for i in range(n_sites):
        if not site_beq_is_x[i]:
            bp_c = site_beq_params[i] if i < len(site_beq_params) else None
            if bp_c is not None and doc is not None:
                if bp_c.expr is None:
                    if _id_vals_pdf is not None and bp_c.id in _id_vals_pdf:
                        site_beq_const[i] = float(_id_vals_pdf[bp_c.id])
                    else:
                        site_beq_const[i] = float(bp_c.initial_value)
                else:
                    bv = _eval_param_scalar_pdf(bp_c, doc, phase_node or doc.root, eval_ctx)
                    site_beq_const[i] = float(bv) if bv is not None else float(site_meta[i][3])
            else:
                site_beq_const[i] = float(site_meta[i][3])

    any_beq_x = bool(any(site_beq_is_x) and doc is not None)
    _owner_has_extra_prms: set[int] = set()
    _expr_val_cache: dict[tuple[str, int], np.ndarray] = {}

    def _eval_bp_vec_or_scalar(bp_arg: ParamDef, x_pts: np.ndarray) -> np.ndarray:
        assert doc is not None
        v_arr = _eval_param_vec_pdf(bp_arg, doc, phase_node or doc.root, eval_ctx, x_pts)
        if v_arr is not None:
            return np.asarray(v_arr, dtype=np.float64)
        return np.array(
            [
                float(
                    _eval_param_scalar_pdf(
                        bp_arg, doc, phase_node or doc.root, eval_ctx, x_val=float(xv)
                    )
                    or 0.0
                )
                for xv in x_pts
            ],
            dtype=np.float64,
        )

    def _site_bp_dep_sig(bp_arg: ParamDef) -> tuple[Any, ...] | None:
        if doc is None or bp_arg.expr is None or eval_ctx is None:
            return None
        ref_cache = pair_cache.setdefault("_site_bp_refs", {}) if pair_cache is not None else {}
        ek = id(bp_arg.expr)
        ref_names = ref_cache.get(ek)
        if ref_names is None:
            ref_names = tuple(sorted(v for v in bp_arg.expr.referenced_vars(doc.functions) if v != "X"))
            if len(ref_cache) > 256:
                ref_cache.clear()
            ref_cache[ek] = (bp_arg.expr, ref_names)
        else:
            if ref_names[0] is not bp_arg.expr:
                ref_names = tuple(sorted(v for v in bp_arg.expr.referenced_vars(doc.functions) if v != "X"))
                ref_cache[ek] = (bp_arg.expr, ref_names)
            else:
                ref_names = ref_names[1]
        sc_n = bp_arg.scope_node or bp_arg.owner_node or phase_node or doc.root
        id_vals = getattr(eval_ctx, "_solver_id_values", None)
        vals_l: list[Any] = []
        for vn in ref_names:
            pd_v = doc._lookup_param_in_scope(vn, sc_n)
            if pd_v is not None:
                if id_vals is not None and pd_v.id in id_vals:
                    vals_l.append(float(id_vals[pd_v.id]))
                elif pd_v.expr is None:
                    vals_l.append(float(pd_v.initial_value))
                else:
                    return None
            elif vn in eval_ctx.params:
                vals_l.append(float(eval_ctx.params[vn]))
            else:
                return None
        if bp_arg.owner_node is not None and hasattr(bp_arg.owner_node, "node_params"):
            for _lp_k, _lp in bp_arg.owner_node.node_params.items():
                if _lp is bp_arg:
                    continue
                if _lp_k not in ref_names and (not _lp.name or _lp.name not in ref_names):
                    continue
                if id_vals is not None and _lp.id in id_vals:
                    vals_l.append((int(_lp.id), float(id_vals[_lp.id])))
                elif _lp.expr is None:
                    vals_l.append((int(_lp.id), float(_lp.initial_value)))
                else:
                    return None
        return tuple(vals_l)

    def _eval_site_bp_cached(bp_arg: ParamDef, s_i: int, r_lo_v: float, r_hi_v: float, x_pts: np.ndarray) -> np.ndarray:
        assert doc is not None
        if pair_cache is not None and bp_arg.expr is not None:
            dep_sig = _site_bp_dep_sig(bp_arg)
            if dep_sig is not None:
                sc_id = id(bp_arg.scope_node or bp_arg.owner_node or phase_node or doc.root)
                bp_lut_cache = pair_cache.setdefault("_site_bp_lut", {})
                oid_chk = id(bp_arg.owner_node) if bp_arg.owner_node is not None else 0
                use_expr_repr = oid_chk not in _owner_has_extra_prms
                expr_key: Any = id(bp_arg.expr)
                ckey = (-1 if use_expr_repr else s_i, expr_key, sc_id, r_lo_v, r_hi_v, int(x_pts.size), dep_sig)
                hit = bp_lut_cache.get(ckey)
                if hit is not None and hit[0] is bp_arg.expr:
                    return hit[1]
                res_v = _eval_bp_vec_or_scalar(bp_arg, x_pts)
                if len(bp_lut_cache) > 512:
                    bp_lut_cache.clear()
                bp_lut_cache[ckey] = (bp_arg.expr, res_v)
                return res_v
        oid = id(bp_arg.owner_node) if bp_arg.owner_node is not None else 0
        if oid not in _owner_has_extra_prms and bp_arg.expr is not None:
            sc_id = id(bp_arg.scope_node or phase_node or doc.root)
            ckey = (repr(bp_arg.expr), sc_id)
            hit = _expr_val_cache.get(ckey)
            if hit is not None:
                return hit
            res_v = _eval_bp_vec_or_scalar(bp_arg, x_pts)
            _expr_val_cache[ckey] = res_v
            return res_v
        return _eval_bp_vec_or_scalar(bp_arg, x_pts)

    if any_beq_x and doc is not None:
        for _p in doc.params.all_params:
            if _p.owner_node is not None and _p.is_local:
                _owner_has_extra_prms.add(id(_p.owner_node))

    sigma_ij: np.ndarray | None = None
    sigma_native_args: tuple[Any, ...] | None = None
    _sig_lut_const: np.ndarray | None = None
    _sig_const_skip_full: bool = False
    _r_mm_hit = pair_cache.get("_r_ij_mm_cache") if pair_cache is not None else None
    if _r_mm_hit is not None and _r_mm_hit[0] is r_ij_m:
        _r_min_raw, _r_max_raw = _r_mm_hit[1], _r_mm_hit[2]
    else:
        _r_min_raw = float(np.min(r_ij_m))
        _r_max_raw = float(np.max(r_ij_m))
        if pair_cache is not None:
            pair_cache["_r_ij_mm_cache"] = (r_ij_m, _r_min_raw, _r_max_raw)
    _sig_minmax_cached: tuple[float, float] | None = None
    _inc_small_ok = bool(inc_capture is not None and not single_unit_cell and r_ij_m.size > 1500)
    if (
        not any_beq_x
        and not pair_rules
        and not partial_active
        and r_ij_m.size > 12_500
        and r_arr.size >= 100
        and dom is not None
        and hasattr(dom, "bin_raw_pairs_site_const_native")
    ):
        _act_sites = np.array(
            [abs(float(site_meta[i][1])) > 0.0 and float(site_meta[i][2]) > 0.0 for i in range(n_sites)],
            dtype=bool,
        )
        if np.any(_act_sites):
            _sig_lut_const = np.ascontiguousarray(
                np.sqrt(np.maximum(site_beq_const[:, None] + site_beq_const[None, :], 1e-8) / _EIGHT_PI2),
                dtype=np.float64,
            )
            _act_sub = _sig_lut_const[np.ix_(_act_sites, _act_sites)]
            _smin_l = float(np.min(_act_sub))
            _smax_l = float(np.max(_act_sub))
            if _smin_l >= 0.025 and r_ij_m.size > 12_500 and r_arr.size >= 100 and dom is not None:
                _sig_minmax_cached = (_smin_l, _smax_l)
                _sig_const_skip_full = True
                sigma_ij = np.empty(0, dtype=np.float64)
                sigma_native_args = (
                    np.ascontiguousarray(site_beq_const[:, None], dtype=np.float64),
                    float(_r_min_raw),
                    0.0,
                    float(_EIGHT_PI2),
                    float(_TWO_SQRT_2LN2),
                    1e-8,
                    np.empty((0, n_sites), dtype=np.uint8),
                    np.empty((0, n_sites), dtype=np.uint8),
                    np.empty(0, dtype=np.uint8),
                    np.empty(0, dtype=np.uint8),
                    np.empty(0, dtype=np.float64),
                    np.empty((0, 1), dtype=np.float64),
                    np.empty(0, dtype=np.float64),
                    np.empty(0, dtype=np.float64),
                )
            else:
                _sig_lut_const = None
    if not _sig_const_skip_full and (r_ij_m.size > 4096 or (_inc_small_ok and not any_beq_x)) and dom is not None and hasattr(dom, "compute_pdf_sigma_native"):
        n_grid_sig = 4096 if any_beq_x else 1
        if any_beq_x:
            r_lo_sig = float(_r_min_raw)
            r_hi_sig = float(_r_max_raw)
            u_r = np.linspace(r_lo_sig, r_hi_sig, n_grid_sig) if r_hi_sig > r_lo_sig else np.array([r_lo_sig])
            x_u = np.maximum(u_r, min_r_eff) if min_r_eff is not None else u_r
            v_mat_sig = np.empty((n_sites, u_r.size), dtype=np.float64)
            for i in range(n_sites):
                if not site_beq_is_x[i]:
                    v_mat_sig[i, :] = site_beq_const[i]
                else:
                    bp = site_beq_params[i]
                    assert bp is not None
                    v_mat_sig[i, :] = _eval_site_bp_cached(bp, i, r_lo_sig, r_hi_sig, x_u)
            inv_du_sig = (float(u_r.size - 1) / (r_hi_sig - r_lo_sig)) if (u_r.size > 1 and r_hi_sig > r_lo_sig) else 0.0
        else:
            r_lo_sig = _r_min_raw
            r_hi_sig = _r_max_raw
            v_mat_sig = np.ascontiguousarray(site_beq_const[:, None], dtype=np.float64)
            inv_du_sig = 0.0

        native_rules_ok = True
        rules_ordered_sig: list[PdfPairRule] = []
        if pair_rules:
            rules_ordered_sig = [r for r in pair_rules if not r.only_eq_0 and r.gauss_fwhm_param is not None] + [
                r for r in pair_rules if r.only_eq_0 and r.gauss_fwhm_param is not None
            ]
        n_rules_sig = len(rules_ordered_sig)
        if n_rules_sig > 0:
            n_pr_g = 2048
            labels_key_s = tuple(labels_eff)
            _pat_mask_c_sig: dict[str, np.ndarray] = {}

            def _get_pm_sig(pat: str) -> np.ndarray:
                mk = _pat_mask_c_sig.get(pat)
                if mk is None:
                    mk = np.array([_match_site_patterns(lbl, pat) for lbl in labels_key_s], dtype=bool)
                    _pat_mask_c_sig[pat] = mk
                return mk

            r_m1_mat = np.zeros((n_rules_sig, n_sites), dtype=np.uint8)
            r_m2_mat = np.zeros((n_rules_sig, n_sites), dtype=np.uint8)
            r_eq0_v = np.zeros(n_rules_sig, dtype=np.uint8)
            r_isx_v = np.zeros(n_rules_sig, dtype=np.uint8)
            r_cst_v = np.zeros(n_rules_sig, dtype=np.float64)
            r_luts_m = np.zeros((n_rules_sig, n_pr_g), dtype=np.float64)
            r_rlo_v = np.full(n_rules_sig, r_lo_sig, dtype=np.float64)
            r_idu_v = np.zeros(n_rules_sig, dtype=np.float64)
            for rl_i, rule in enumerate(rules_ordered_sig):
                pm1_b = _get_pm_sig(rule.sites_1)
                pm2_b = _get_pm_sig(rule.sites_2)
                r_m1_mat[rl_i] = pm1_b.view(np.uint8)
                r_m2_mat[rl_i] = pm2_b.view(np.uint8)
                r_eq0_v[rl_i] = 1 if rule.only_eq_0 else 0
                gp = rule.gauss_fwhm_param
                if isinstance(gp, (int, float)):
                    r_cst_v[rl_i] = float(gp)
                elif isinstance(gp, ParamDef):
                    if gp.expr is not None and _expr_references_var(gp.expr, "X") and doc is not None:
                        rmask_rl = (pm1_b[si_m] & pm2_b[sj_m]) | (pm2_b[si_m] & pm1_b[sj_m])
                        if rule.only_eq_0:
                            rmask_rl &= eq0_m
                        r_vals_rl = r_ij_m[rmask_rl]
                        if r_vals_rl.size == 0:
                            continue
                        if r_vals_rl.size <= 4096:
                            native_rules_ok = False
                            break
                        r_lo_rl = float(np.min(r_vals_rl))
                        r_hi_rl = float(np.max(r_vals_rl))
                        u_pr_rl = np.linspace(r_lo_rl, r_hi_rl, n_pr_g) if r_hi_rl > r_lo_rl else np.array([r_lo_rl])
                        x_pr_rl = np.maximum(u_pr_rl, min_r_eff) if min_r_eff is not None else u_pr_rl
                        sc = rule.scope_node or phase_node or doc.root
                        pair_chain = [pn for pn in (phase_node, sc) if pn is not None]
                        pair_ctx = _resolve_scoped_eval_ctx(sc, doc, pair_chain, eval_ctx)
                        fwhm_u = _eval_param_vec_pdf(gp, doc, sc, pair_ctx, x_pr_rl)
                        if fwhm_u is None:
                            native_rules_ok = False
                            break
                        r_isx_v[rl_i] = 1
                        r_rlo_v[rl_i] = r_lo_rl
                        r_idu_v[rl_i] = (float(u_pr_rl.size - 1) / (r_hi_rl - r_lo_rl)) if (u_pr_rl.size > 1 and r_hi_rl > r_lo_rl) else 0.0
                        r_luts_m[rl_i, : u_pr_rl.size] = np.asarray(fwhm_u, dtype=np.float64)
                    elif doc is not None:
                        sc = rule.scope_node or phase_node or doc.root
                        pair_chain = [pn for pn in (phase_node, sc) if pn is not None]
                        pair_ctx = _resolve_scoped_eval_ctx(sc, doc, pair_chain, eval_ctx)
                        fv = _eval_param_scalar_pdf(gp, doc, sc, pair_ctx)
                        r_cst_v[rl_i] = float(fv) if fv is not None else float(gp.initial_value)
                    else:
                        r_cst_v[rl_i] = float(gp.initial_value)
        else:
            r_m1_mat = np.empty((0, n_sites), dtype=np.uint8)
            r_m2_mat = np.empty((0, n_sites), dtype=np.uint8)
            r_eq0_v = np.empty(0, dtype=np.uint8)
            r_isx_v = np.empty(0, dtype=np.uint8)
            r_cst_v = np.empty(0, dtype=np.float64)
            r_luts_m = np.empty((0, 1), dtype=np.float64)
            r_rlo_v = np.empty(0, dtype=np.float64)
            r_idu_v = np.empty(0, dtype=np.float64)

        if native_rules_ok:
            v_bytes = v_mat_sig.tobytes()
            sig_key = (
                int(r_ij_m.size),
                round(float(r_lo_sig), 10),
                round(float(inv_du_sig), 10),
                v_bytes,
                r_m1_mat.tobytes() if pair_rules else b"",
                r_m2_mat.tobytes() if pair_rules else b"",
                r_eq0_v.tobytes() if pair_rules else b"",
                r_isx_v.tobytes() if pair_rules else b"",
                r_cst_v.tobytes() if pair_rules else b"",
                r_luts_m.tobytes() if pair_rules else b"",
                r_rlo_v.tobytes() if pair_rules else b"",
                r_idu_v.tobytes() if pair_rules else b"",
            )
            _sig_hit = pair_cache.get("_last_sig_eval") if pair_cache is not None else None
            _sig_args_hit = pair_cache.get("_last_sig_args") if pair_cache is not None else None
            if (
                _sig_hit is not None
                and _sig_hit[0] is r_ij_m
                and _sig_hit[1] == sig_key
                and _sig_args_hit is not None
            ):
                sigma_ij = _sig_hit[2]
                _sig_minmax_cached = (_sig_hit[3], _sig_hit[4])
                sigma_native_args = _sig_args_hit
            else:
                r_ij_c = np.ascontiguousarray(r_ij_m, dtype=np.float64)
                si_c = np.ascontiguousarray(si_m, dtype=np.int64)
                sj_c = np.ascontiguousarray(sj_m, dtype=np.int64)
                eq0_u8 = np.ascontiguousarray(eq0_m, dtype=np.bool_).view(np.uint8)
                v_mat_sig_c = np.ascontiguousarray(v_mat_sig, dtype=np.float64)
                sigma_native_args = (
                    v_mat_sig_c,
                    float(r_lo_sig),
                    float(inv_du_sig),
                    float(_EIGHT_PI2),
                    float(_TWO_SQRT_2LN2),
                    1e-8,
                    r_m1_mat,
                    r_m2_mat,
                    r_eq0_v,
                    r_isx_v,
                    r_cst_v,
                    r_luts_m,
                    r_rlo_v,
                    r_idu_v,
                )
                sigma_ij = dom.compute_pdf_sigma_native(r_ij_c, si_c, sj_c, eq0_u8, *sigma_native_args)
                _smin_c = float(np.min(sigma_ij))
                _smax_c = float(np.max(sigma_ij))
                _sig_minmax_cached = (_smin_c, _smax_c)
                if pair_cache is not None:
                    pair_cache["_last_sig_eval"] = (r_ij_m, sig_key, sigma_ij, _smin_c, _smax_c)
                    pair_cache["_last_sig_args"] = sigma_native_args

    if sigma_ij is None:
        b_i = site_beq_const[si_m]
        b_j = site_beq_const[sj_m]
        if any_beq_x and doc is not None:
            if r_ij_m.size > 4096:
                n_grid = 4096
                r_lo_s = float(np.min(r_ij_m))
                r_hi_s = float(np.max(r_ij_m))
                u_r = np.linspace(r_lo_s, r_hi_s, n_grid) if r_hi_s > r_lo_s else np.array([r_lo_s])
                x_u = np.maximum(u_r, min_r_eff) if min_r_eff is not None else u_r
                v_mat = np.empty((n_sites, u_r.size), dtype=np.float64)
                for i in range(n_sites):
                    if not site_beq_is_x[i]:
                        v_mat[i, :] = site_beq_const[i]
                    else:
                        bp = site_beq_params[i]
                        assert bp is not None
                        v_mat[i, :] = _eval_site_bp_cached(bp, i, float(r_lo_s), float(r_hi_s), x_u)
                if u_r.size == 1:
                    b_i = v_mat[si_m, 0]
                    b_j = v_mat[sj_m, 0]
                else:
                    inv_du = float(n_grid - 1) / (r_hi_s - r_lo_s)
                    pos = np.clip((r_ij_m - r_lo_s) * inv_du, 0.0, float(n_grid - 1))
                    k_u = np.minimum(pos.astype(np.intp), n_grid - 2)
                    t_u = pos - k_u
                    dv_mat = np.diff(v_mat, axis=1)
                    b_i = v_mat[si_m, k_u] + t_u * dv_mat[si_m, k_u]
                    b_j = v_mat[sj_m, k_u] + t_u * dv_mat[sj_m, k_u]
            else:
                r_round = np.round(r_ij_m, 5)
                u_r, inv_r = np.unique(r_round, return_inverse=True)
                x_u = np.maximum(u_r, min_r_eff) if min_r_eff is not None else u_r
                for i in range(n_sites):
                    if not site_beq_is_x[i]:
                        continue
                    bp = site_beq_params[i]
                    assert bp is not None
                    m_si = si_m == i
                    m_sj = sj_m == i
                    if not (np.any(m_si) or np.any(m_sj)):
                        continue
                    v_u = _eval_bp_vec_or_scalar(bp, x_u)
                    if np.any(m_si):
                        b_i[m_si] = v_u[inv_r[m_si]]
                    if np.any(m_sj):
                        b_j[m_sj] = v_u[inv_r[m_sj]]

        sigma_ij = np.sqrt(np.maximum(b_i + b_j, 1e-8) / _EIGHT_PI2)

        # 2) Override with pdf_for_pairs rules (only_eq_0 > general > thermal)
        if pair_rules:
            general_rules = [r for r in pair_rules if not r.only_eq_0]
            eq0_rules = [r for r in pair_rules if r.only_eq_0]
            labels_key = tuple(labels_eff)
            _pat_mask_cache: dict[str, np.ndarray] = {}

            def _get_pat_mask(pat: str) -> np.ndarray:
                mk = _pat_mask_cache.get(pat)
                if mk is None:
                    mk = np.array([_match_site_patterns(lbl, pat) for lbl in labels_key], dtype=bool)
                    _pat_mask_cache[pat] = mk
                return mk

            def _apply_rule_list(rules: list[PdfPairRule], only_eq0: bool) -> None:
                for rule in rules:
                    if rule.gauss_fwhm_param is None:
                        continue
                    m1 = _get_pat_mask(rule.sites_1)
                    m2 = _get_pat_mask(rule.sites_2)
                    rmask = (m1[si_m] & m2[sj_m]) | (m2[si_m] & m1[sj_m])
                    if only_eq0:
                        rmask &= eq0_m
                    if not np.any(rmask):
                        continue
                    gp = rule.gauss_fwhm_param
                    if isinstance(gp, (int, float)):
                        sigma_ij[rmask] = max(1e-5, float(gp) / _TWO_SQRT_2LN2)
                    elif isinstance(gp, ParamDef):
                        if gp.expr is not None and _expr_references_var(gp.expr, "X") and doc is not None:
                            sc = rule.scope_node or phase_node or doc.root
                            pair_chain = [pn for pn in (phase_node, sc) if pn is not None]
                            pair_ctx = _resolve_scoped_eval_ctx(sc, doc, pair_chain, eval_ctx)
                            r_vals_m = r_ij_m[rmask]
                            if r_vals_m.size > 4096:
                                r_lo_s = float(np.min(r_vals_m))
                                r_hi_s = float(np.max(r_vals_m))
                                n_pr_grid = 2048
                                u_r = np.linspace(r_lo_s, r_hi_s, n_pr_grid) if r_hi_s > r_lo_s else np.array([r_lo_s])
                                x_sub = np.maximum(u_r, min_r_eff) if min_r_eff is not None else u_r
                                fwhm_u = _eval_param_vec_pdf(gp, doc, sc, pair_ctx, x_sub)
                                if fwhm_u is not None:
                                    if u_r.size == 1:
                                        fwhm_vals = fwhm_u
                                    else:
                                        inv_du_pr = float(n_pr_grid - 1) / (r_hi_s - r_lo_s)
                                        pos_pr = np.clip((r_vals_m - r_lo_s) * inv_du_pr, 0.0, float(n_pr_grid - 1))
                                        idx_pr = np.minimum(pos_pr.astype(np.intp), n_pr_grid - 2)
                                        t_pr = pos_pr - idx_pr
                                        fwhm_vals = fwhm_u[idx_pr] + t_pr * (fwhm_u[idx_pr + 1] - fwhm_u[idx_pr])
                                    sigma_ij[rmask] = np.maximum(1e-5, fwhm_vals / _TWO_SQRT_2LN2)
                                    continue
                            r_sub = np.round(r_vals_m, 5)
                            u_r, inv_r = np.unique(r_sub, return_inverse=True)
                            x_sub = np.maximum(u_r, min_r_eff) if min_r_eff is not None else u_r
                            fwhm_u = _eval_param_vec_pdf(gp, doc, sc, pair_ctx, x_sub)
                            if fwhm_u is None:
                                fwhm_u = np.array(
                                    [
                                        (1e-4 if _fv is None else float(_fv))
                                        for xv in x_sub
                                        for _fv in (
                                            _eval_param_scalar_pdf(
                                                gp,
                                                doc,
                                                sc,
                                                pair_ctx,
                                                x_val=float(xv),
                                            ),
                                        )
                                    ],
                                    dtype=np.float64,
                                )
                            sigma_ij[rmask] = np.maximum(1e-5, fwhm_u[inv_r] / _TWO_SQRT_2LN2)
                        elif doc is not None:
                            sc = rule.scope_node or phase_node or doc.root
                            pair_chain = [pn for pn in (phase_node, sc) if pn is not None]
                            pair_ctx = _resolve_scoped_eval_ctx(sc, doc, pair_chain, eval_ctx)
                            fv = _eval_param_scalar_pdf(gp, doc, sc, pair_ctx)
                            fwhm_v = float(fv) if fv is not None else float(gp.initial_value)
                            sigma_ij[rmask] = max(1e-5, fwhm_v / _TWO_SQRT_2LN2)
                        else:
                            sigma_ij[rmask] = max(1e-5, float(gp.initial_value) / _TWO_SQRT_2LN2)

            _apply_rule_list(general_rules, only_eq0=False)
            _apply_rule_list(eq0_rules, only_eq0=True)

    denom_bb = n_p * (b_mean * b_mean)
    cut_factor = math.sqrt(-2.0 * math.log(max(min(float(ymin_on_ymax), 0.5), 1e-8)))
    if _sig_minmax_cached is not None:
        min_sig_all = float(_sig_minmax_cached[0])
    else:
        min_sig_all = float(np.min(sigma_ij)) if sigma_ij.size > 0 else 0.0
    _can_hist_base = bool(
        (dom is not None or _has_numba_pdf())
        and r_ij_m.size > 12_500
        and r_arr.size >= 100
    )
    fast_raw_hist = bool(_can_hist_base and min_sig_all >= 0.025)
    wide_r_ij = r_ij_m
    wide_sigma_ij = sigma_ij
    wide_w_bb = w_bb_m
    if not fast_raw_hist and _can_hist_base and dom is not None:
        wide_mask = sigma_ij >= 0.025
        n_wide = int(np.count_nonzero(wide_mask))
        if n_wide > 12_500:
            fast_raw_hist = True
            wide_r_ij = np.ascontiguousarray(r_ij_m[wide_mask], dtype=np.float64)
            wide_sigma_ij = np.ascontiguousarray(sigma_ij[wide_mask], dtype=np.float64)
            wide_w_bb = np.ascontiguousarray(w_bb_m[wide_mask], dtype=np.float64)
            narrow_mask = ~wide_mask
            shell_r, shell_rk, shell_sig, shell_cut, shell_amp_exact_r, max_shell_cut = dom.group_shells_native(
                np.ascontiguousarray(r_ij_m[narrow_mask], dtype=np.float64),
                np.ascontiguousarray(sigma_ij[narrow_mask], dtype=np.float64),
                np.ascontiguousarray(w_bb_m[narrow_mask], dtype=np.float64),
                float(denom_bb),
                float(cut_factor),
            )
    if fast_raw_hist and wide_r_ij is r_ij_m:
        shell_r = np.empty(0, dtype=np.float64)
        shell_rk = np.empty(0, dtype=np.float64)
        shell_sig = np.empty(0, dtype=np.float64)
        shell_cut = np.empty(0, dtype=np.float64)
        shell_amp_exact_r = np.empty(0, dtype=np.float64)
        max_shell_cut = 0.0
    elif not fast_raw_hist and dom is not None:
        _gs_ck = (id(r_ij_m), id(sigma_ij), id(w_bb_m), float(denom_bb), float(cut_factor))
        _gs_hit = pair_cache.get("_gs_cache") if pair_cache is not None else None
        if _gs_hit is not None and _gs_hit[0] == _gs_ck and _gs_hit[1] is r_ij_m and _gs_hit[2] is sigma_ij and _gs_hit[3] is w_bb_m:
            shell_r, shell_rk, shell_sig, shell_cut, shell_amp_exact_r, max_shell_cut = _gs_hit[4]
        else:
            shell_r, shell_rk, shell_sig, shell_cut, shell_amp_exact_r, max_shell_cut = dom.group_shells_native(
                np.ascontiguousarray(r_ij_m, dtype=np.float64),
                np.ascontiguousarray(sigma_ij, dtype=np.float64),
                np.ascontiguousarray(w_bb_m, dtype=np.float64),
                float(denom_bb),
                float(cut_factor),
            )
            if pair_cache is not None:
                pair_cache["_gs_cache"] = (
                    _gs_ck, r_ij_m, sigma_ij, w_bb_m,
                    (shell_r, shell_rk, shell_sig, shell_cut, shell_amp_exact_r, max_shell_cut),
                )
    else:
        # Group identical (r_ij, sigma_ij) shells to collapse symmetric multiplicities
        r_key = np.round(r_ij_m, 6)
        s_key = np.round(sigma_ij, 6)
        order = np.lexsort((s_key, r_key))
        rk_s = r_key[order]
        sk_s = s_key[order]
        rij_s = r_ij_m[order]
        sig_s = sigma_ij[order]
        w_s = w_bb_m[order]

        is_new = np.empty(rk_s.size, dtype=bool)
        is_new[0] = True
        is_new[1:] = (rk_s[1:] != rk_s[:-1]) | (sk_s[1:] != sk_s[:-1])
        grp_starts = np.flatnonzero(is_new)

        shell_r = rij_s[grp_starts]
        shell_rk = rk_s[grp_starts]
        shell_sig = sig_s[grp_starts]
        shell_w = np.add.reduceat(w_s, grp_starts)

        # Precompute shell amplitude factor: w_shell / (N_p * <b>^2) / (sqrt(2*pi) * sigma_ij)
        shell_cut = shell_sig * cut_factor
        max_shell_cut = float(np.max(shell_cut)) if shell_cut.size > 0 else 0.0
        shell_amp_exact_r = (shell_w / denom_bb) / (_SQRT_2PI * shell_sig)

    # Optional streaming tail (r_exact_max < r_ij <= r_search_max) via CIC histogram + FFT Gaussian conv
    stream_r_fine: np.ndarray | None = None
    stream_conv_acc: np.ndarray | None = None
    if use_streaming and float(r_search_max) > float(r_exact_max) + 1e-6:
        if (
            geom_meta_local is not None
            and "xyz_mat" in geom_meta_local
            and "b_vec" in geom_meta_local
            and "sidx_vec" in geom_meta_local
        ):
            st_xyz = np.asarray(geom_meta_local["xyz_mat"], dtype=np.float64)
            st_b = np.asarray(geom_meta_local["b_vec"], dtype=np.float64)
            st_si = np.asarray(geom_meta_local["sidx_vec"], dtype=np.int64)
            st_nat = int(st_xyz.shape[0])
        else:
            # Build unit-cell atom array & pair LUT
            st_atom_xyz: list[np.ndarray] = []
            st_atom_b: list[float] = []
            st_atom_si: list[int] = []
            for s_idx, sm in enumerate(sites):
                b_site = float(site_meta[s_idx][1])
                occ_site = float(site_meta[s_idx][2])
                if occ_site == 0.0 and b_site == 0.0:
                    continue
                s_res = _constrain_site_cached(sg, sm.xyz, tol=(1e-12 if s_idx in unmerged_sites else 1e-6))
                orbit = np.asarray(s_res.orbit, dtype=np.float64)
                for e_idx in range(orbit.shape[0]):
                    st_atom_xyz.append(orbit[e_idx])
                    st_atom_b.append(b_site)
                    st_atom_si.append(s_idx)
            st_xyz = np.asarray(st_atom_xyz, dtype=np.float64)
            st_b = np.asarray(st_atom_b, dtype=np.float64)
            st_si = np.asarray(st_atom_si, dtype=np.int64)
            st_nat = st_xyz.shape[0]
        _st_cell_key = (
            (
                round(float(cell.a), 10),
                round(float(cell.b), 10),
                round(float(cell.c), 10),
                round(float(cell.al), 10),
                round(float(cell.be), 10),
                round(float(cell.ga), 10),
                round(float(r_exact_max), 8),
                round(float(r_search_max), 8),
                round(float(min_r_eff), 10) if min_r_eff is not None else None,
            )
            if pair_cache is not None
            else None
        )
        _st_cell_hit = pair_cache.get("_st_shell_cache") if (pair_cache is not None and _st_cell_key is not None) else None
        if _st_cell_hit is not None and _st_cell_hit[0] == _st_cell_key:
            _, L_st, all_sh_st, is_z_st, r_lut, dr_lut, x_lut = _st_cell_hit
        else:
            G_st = np.asarray(cell.metric_tensor, dtype=np.float64)
            G_inv_st = np.linalg.inv(G_st)
            L_st = np.linalg.cholesky(G_st).T
            n_bounds_st = np.ceil(float(r_search_max) * np.sqrt(np.maximum(np.diag(G_inv_st), 1e-12))).astype(np.int64) + 2
            nx_m, ny_m, nz_m = int(n_bounds_st[0]), int(n_bounds_st[1]), int(n_bounds_st[2])
            ny_r = np.arange(-ny_m, ny_m + 1, dtype=np.float64)
            nz_r = np.arange(-nz_m, nz_m + 1, dtype=np.float64)
            ny_g, nz_g = np.meshgrid(ny_r, nz_r, indexing="ij")
            nyz_st = np.column_stack((ny_g.ravel(), nz_g.ravel()))
            yz_c = nyz_st[:, 0:1] * L_st[:, 1][None, :] + nyz_st[:, 1:2] * L_st[:, 2][None, :]
            a_v = L_st[:, 0]
            c_diag = float(np.sqrt(np.max(np.sum((L_st @ np.array([[1,1,1],[-1,1,1],[1,-1,1],[1,1,-1]], dtype=np.float64).T)**2, axis=0))))
            rb_hi2 = (float(r_search_max) + c_diag + 0.5) ** 2
            rb_lo = max(0.0, float(r_exact_max) - c_diag - 0.5)
            rb_lo2 = rb_lo * rb_lo
            sh_l: list[np.ndarray] = []
            zh_l: list[np.ndarray] = []
            for nx in range(-nx_m, nx_m + 1):
                nxc = float(nx) * a_v[None, :] + yz_c
                n2 = np.sum(nxc * nxc, axis=1)
                kp = (n2 <= rb_hi2) & (n2 >= rb_lo2)
                if not np.any(kp):
                    continue
                sk = nxc[kp]
                nyk = nyz_st[kp]
                sh_l.append(sk)
                if nx == 0:
                    zh_l.append((nyk[:, 0] == 0.0) & (nyk[:, 1] == 0.0))
                else:
                    zh_l.append(np.zeros(sk.shape[0], dtype=bool))
            if sh_l:
                all_sh_st = np.ascontiguousarray(np.vstack(sh_l), dtype=np.float64)
                is_z_st = np.ascontiguousarray(np.concatenate(zh_l), dtype=bool)
            else:
                all_sh_st = np.empty((0, 3), dtype=np.float64)
                is_z_st = np.empty(0, dtype=bool)
            n_lut = 512
            r_lut = np.linspace(float(r_exact_max), float(r_search_max), n_lut)
            dr_lut = float(r_lut[1] - r_lut[0])
            x_lut = np.maximum(r_lut, min_r_eff) if min_r_eff is not None else r_lut
            if pair_cache is not None and _st_cell_key is not None:
                pair_cache["_st_shell_cache"] = (_st_cell_key, L_st, all_sh_st, is_z_st, r_lut, dr_lut, x_lut)

        _st_pair_k = (
            (
                geom_key,
                bool(partial_active),
                partial_1,
                partial_2,
                st_xyz.tobytes() if pair_cache is not None else None,
            )
            if pair_cache is not None
            else None
        )
        _st_pair_hit = pair_cache.get("_st_pair_cache") if (pair_cache is not None and _st_pair_k is not None) else None
        if _st_pair_hit is not None and _st_pair_hit[0] == _st_pair_k:
            _, st_si_u, pt_st, pk_st, iu_h, ju_h, idx_h, w_mul_h, cart_st_triu, pt_st_triu, pk_st_triu = _st_pair_hit
        else:
            _st_tpl_k = (
                st_si.tobytes(),
                bool(partial_active),
                partial_1,
                partial_2,
                tuple(labels_eff) if (partial_active and (partial_1 or partial_2)) else (),
            )
            _st_tpl_cache = pair_cache.setdefault("_st_tpl_cache", {}) if pair_cache is not None else None
            _st_tpl_hit = _st_tpl_cache.get(_st_tpl_k) if _st_tpl_cache is not None else None
            if _st_tpl_hit is not None:
                pt_st, pk_st, iu_h, ju_h, idx_h, w_mul_h, pt_st_triu, pk_st_triu = _st_tpl_hit
            else:
                si_st = np.repeat(st_si, st_nat)
                sj_st = np.tile(st_si, st_nat)
                pt_st = np.ascontiguousarray(si_st * n_sites + sj_st, dtype=np.int64)
                if partial_active and (partial_1 or partial_2):
                    if partial_1 and partial_2:
                        pk_st = (m1[si_st] & m2[sj_st]) | (m2[si_st] & m1[sj_st])
                    elif partial_1:
                        pk_st = m1[si_st] | m1[sj_st]
                    else:
                        pk_st = m2[si_st] | m2[sj_st]
                else:
                    pk_st = np.ones(pt_st.shape[0], dtype=bool)
                pk_st = np.ascontiguousarray(pk_st, dtype=bool)
                iu_h, ju_h = np.triu_indices(st_nat)
                idx_h = iu_h * st_nat + ju_h
                w_mul_h = np.where(iu_h == ju_h, 1.0, 2.0)
                pt_st_triu = np.ascontiguousarray(pt_st[idx_h], dtype=np.int64)
                pk_st_triu = np.ascontiguousarray(pk_st[idx_h], dtype=bool)
                if _st_tpl_cache is not None:
                    if len(_st_tpl_cache) > 16:
                        _st_tpl_cache.clear()
                    _st_tpl_cache[_st_tpl_k] = (pt_st, pk_st, iu_h, ju_h, idx_h, w_mul_h, pt_st_triu, pk_st_triu)
            if dom is not None:
                cart_st_triu = np.ascontiguousarray((st_xyz[ju_h] - st_xyz[iu_h]) @ L_st.T, dtype=np.float64)
            else:
                df_st = (st_xyz[None, :, :] - st_xyz[:, None, :]).reshape(-1, 3)
                cart_st = np.ascontiguousarray(df_st @ L_st.T, dtype=np.float64)
                cart_st_triu = np.ascontiguousarray(cart_st[idx_h], dtype=np.float64)
            if pair_cache is not None and _st_pair_k is not None:
                pair_cache["_st_pair_cache"] = (
                    _st_pair_k,
                    st_si,
                    pt_st,
                    pk_st,
                    iu_h,
                    ju_h,
                    idx_h,
                    w_mul_h,
                    cart_st_triu,
                    pt_st_triu,
                    pk_st_triu,
                )
        bb_triu_st = np.ascontiguousarray((st_b[iu_h] * st_b[ju_h]) * w_mul_h, dtype=np.float64)
        bb_st = (
            np.ascontiguousarray((st_b[:, None] * st_b[None, :]).reshape(-1), dtype=np.float64)
            if dom is None
            else None
        )

        if all_sh_st.shape[0] > 0:
            stream_native_meta: tuple[Any, ...] | None = None

            # Build (n_sites * n_sites, n_lut) sigma LUT over [r_exact_max, r_search_max]
            if not any_beq_x and not pair_rules:
                _sbc_bytes = site_beq_const.tobytes()
                _sl_cache = pair_cache.setdefault("_const_sig_lut_cache", {}) if pair_cache is not None else None
                _sl_hit = _sl_cache.get(_sbc_bytes) if _sl_cache is not None else None
                if _sl_hit is not None:
                    n_lut_eff, pair_sigma_lut, sig_min, sig_max, n_sig_bins, inv_dsig, sig_nodes, _lut_bytes_cached = _sl_hit
                else:
                    n_lut_eff = 1
                    pair_sigma_lut = np.ascontiguousarray(
                        np.sqrt(np.maximum(site_beq_const[:, None] + site_beq_const[None, :], 1e-8) / _EIGHT_PI2).reshape(n_sites * n_sites, 1),
                        dtype=np.float64,
                    )
                    sig_min = float(np.min(pair_sigma_lut))
                    sig_max = float(np.max(pair_sigma_lut))
                    n_sig_bins = (
                        1
                        if sig_max <= sig_min * 1.001
                        else min(32, max(8, int(math.ceil((sig_max - sig_min) / max(0.05 * sig_min, 0.004))) + 1))
                    )
                    inv_dsig = (float(n_sig_bins - 1) / max(sig_max - sig_min, 1e-12)) if n_sig_bins > 1 else 0.0
                    sig_nodes = np.array([sig_min], dtype=np.float64) if n_sig_bins == 1 else np.linspace(sig_min, sig_max, n_sig_bins)
                    _lut_bytes_cached = pair_sigma_lut.tobytes()
                    if _sl_cache is not None:
                        if len(_sl_cache) > 16:
                            _sl_cache.clear()
                        _sl_cache[_sbc_bytes] = (
                            n_lut_eff, pair_sigma_lut, sig_min, sig_max, n_sig_bins, inv_dsig, sig_nodes, _lut_bytes_cached
                        )
                r_lut0_eff = float(r_lut[0])
                inv_dr_lut_eff = 0.0
            else:
                n_lut_eff = 512
                site_beq_lut = np.broadcast_to(site_beq_const[:, None], (n_sites, n_lut_eff)).copy()
                if doc is not None:
                    for i in range(n_sites):
                        if not site_beq_is_x[i]:
                            continue
                        bp = site_beq_params[i]
                        assert bp is not None
                        site_beq_lut[i] = _eval_site_bp_cached(bp, i, float(r_lut[0]), float(r_lut[-1]), x_lut)
                pair_sigma_lut = np.sqrt(np.maximum(site_beq_lut[:, None, :] + site_beq_lut[None, :, :], 1e-8) / _EIGHT_PI2).reshape(n_sites * n_sites, n_lut_eff)
                if pair_rules:
                    for rule in pair_rules:
                        if rule.only_eq_0 or rule.gauss_fwhm_param is None:
                            continue
                        rm1 = np.array([_match_site_patterns(lbl, rule.sites_1) for lbl in labels_eff], dtype=bool)
                        rm2 = np.array([_match_site_patterns(lbl, rule.sites_2) for lbl in labels_eff], dtype=bool)
                        rm_mat = ((rm1[:, None] & rm2[None, :]) | (rm2[:, None] & rm1[None, :])).reshape(-1)
                        if not np.any(rm_mat):
                            continue
                        gp = rule.gauss_fwhm_param
                        if isinstance(gp, (int, float)):
                            pair_sigma_lut[rm_mat] = max(1e-5, float(gp) / _TWO_SQRT_2LN2)
                        elif isinstance(gp, ParamDef):
                            if gp.expr is not None and _expr_references_var(gp.expr, "X") and doc is not None:
                                sc = rule.scope_node or phase_node or doc.root
                                pair_chain = [pn for pn in (phase_node, sc) if pn is not None]
                                pair_ctx = _resolve_scoped_eval_ctx(sc, doc, pair_chain, eval_ctx)
                                fw = _eval_param_vec_pdf(gp, doc, sc, pair_ctx, x_lut)
                                if fw is None:
                                    fw = np.array([(1e-4 if _fv is None else float(_fv)) for xv in x_lut for _fv in (_eval_param_scalar_pdf(gp, doc, sc, pair_ctx, x_val=float(xv)),)], dtype=np.float64)
                                pair_sigma_lut[rm_mat] = np.maximum(1e-5, fw[None, :] / _TWO_SQRT_2LN2)
                            elif doc is not None:
                                sc = rule.scope_node or phase_node or doc.root
                                pair_chain = [pn for pn in (phase_node, sc) if pn is not None]
                                pair_ctx = _resolve_scoped_eval_ctx(sc, doc, pair_chain, eval_ctx)
                                fv = _eval_param_scalar_pdf(gp, doc, sc, pair_ctx)
                                fwhm_v = float(fv) if fv is not None else float(gp.initial_value)
                                pair_sigma_lut[rm_mat] = max(1e-5, fwhm_v / _TWO_SQRT_2LN2)
                            else:
                                pair_sigma_lut[rm_mat] = max(1e-5, float(gp.initial_value) / _TWO_SQRT_2LN2)
                pair_sigma_lut = np.ascontiguousarray(pair_sigma_lut, dtype=np.float64)
                r_lut0_eff = float(r_lut[0])
                inv_dr_lut_eff = 1.0 / max(dr_lut, 1e-12)
                sig_min = float(np.min(pair_sigma_lut))
                sig_max = float(np.max(pair_sigma_lut))
                n_sig_bins = (
                    1
                    if sig_max <= sig_min * 1.001
                    else min(32, max(8, int(math.ceil((sig_max - sig_min) / max(0.05 * sig_min, 0.004))) + 1))
                )
                inv_dsig = (float(n_sig_bins - 1) / max(sig_max - sig_min, 1e-12)) if n_sig_bins > 1 else 0.0
                sig_nodes = np.array([sig_min], dtype=np.float64) if n_sig_bins == 1 else np.linspace(sig_min, sig_max, n_sig_bins)
                _lut_bytes_cached = None

            dr_arr_med = dx_simple
            _dr_f_scale = 1.0 if sig_min >= 0.09 else (0.75 if sig_min >= 0.055 else 0.5)
            _dr_f_cap = 0.02 if sig_min >= 0.09 else (0.015 if sig_min >= 0.055 else 0.01)
            _dr_f_base = max(0.0025, _dr_f_scale * abs(dr_arr_med))
            dr_fine = min(_dr_f_cap, _dr_f_base)
            r_grid_max = max(float(r_search_max), float(np.max(r_arr))) + 5.0 * sig_max + 0.5
            n_fine = int(math.ceil(r_grid_max / dr_fine)) + 2
            _srf_hit = pair_cache.get("_stream_r_fine_cache") if pair_cache is not None else None
            if _srf_hit is not None and _srf_hit[0] == n_fine and _srf_hit[1] == dr_fine:
                stream_r_fine = _srf_hit[2]
            else:
                stream_r_fine = np.arange(n_fine, dtype=np.float64) * dr_fine
                if pair_cache is not None:
                    pair_cache["_stream_r_fine_cache"] = (n_fine, dr_fine, stream_r_fine)

            if dom is not None:
                # Exploit centrosymmetry of `all_sh_st` (i<=j pairs with 2x weight for off-diagonal)
                # when `pk_st` is symmetric (always true for partial_active / non-partial).
                _st_conv_key = (
                    (
                        _st_pair_k,
                        st_b.tobytes(),
                        float(denom_bb),
                        _lut_bytes_cached if _lut_bytes_cached is not None else pair_sigma_lut.tobytes(),
                        float(dr_fine),
                        float(sig_min),
                        float(sig_max),
                        int(n_sig_bins),
                        int(n_fine),
                        float(cut_factor),
                    )
                    if (pair_cache is not None and _st_pair_k is not None)
                    else None
                )
                _st_conv_cache = pair_cache.setdefault("_st_conv_acc_cache", {}) if pair_cache is not None else None
                _st_conv_hit = _st_conv_cache.get(_st_conv_key) if (_st_conv_cache is not None and _st_conv_key is not None) else None
                if _st_conv_hit is not None:
                    stream_conv_acc = _st_conv_hit
                else:
                    stream_conv_acc = dom.build_pairs_and_hist_native(
                        cart_st_triu,
                        bb_triu_st,
                        pt_st_triu,
                        pk_st_triu,
                        all_sh_st,
                        is_z_st,
                        float(r_exact_max) ** 2,
                        float(r_search_max) ** 2,
                        r_lut0_eff,
                        inv_dr_lut_eff,
                        pair_sigma_lut,
                        float(dr_fine),
                        float(sig_min),
                        float(inv_dsig),
                        np.ascontiguousarray(sig_nodes, dtype=np.float64),
                        int(n_fine),
                        float(cut_factor),
                        float(denom_bb),
                    )
                    if _st_conv_cache is not None and _st_conv_key is not None:
                        if len(_st_conv_cache) > 16:
                            _st_conv_cache.clear()
                        _st_conv_cache[_st_conv_key] = stream_conv_acc
                if inc_capture is not None and not single_unit_cell and not convolute_nodes:
                    stream_native_meta = (
                        np.ascontiguousarray(st_xyz, dtype=np.float64),
                        np.ascontiguousarray(L_st, dtype=np.float64),
                        np.ascontiguousarray(st_b, dtype=np.float64),
                        np.ascontiguousarray(st_si, dtype=np.int64),
                        pk_st,
                        all_sh_st,
                        is_z_st,
                        float(r_exact_max) ** 2,
                        float(r_search_max) ** 2,
                        r_lut0_eff,
                        inv_dr_lut_eff,
                        pair_sigma_lut,
                        int(n_sites),
                        float(dr_fine),
                        float(sig_min),
                        float(inv_dsig),
                        np.ascontiguousarray(sig_nodes, dtype=np.float64),
                        int(n_fine),
                        float(cut_factor),
                        stream_r_fine,
                    )
            else:
                df_st_fb = (st_xyz[None, :, :] - st_xyz[:, None, :]).reshape(-1, 3)
                cart_st = np.ascontiguousarray(df_st_fb @ L_st.T, dtype=np.float64)
                n_chunks = 8
                h_chunks = np.zeros((n_chunks, n_sig_bins, n_fine), dtype=np.float64)
                _stream_pdf_hist_njit(
                    cart_st, bb_st, pt_st, pk_st,
                    all_sh_st, is_z_st,
                    float(r_exact_max) ** 2, float(r_search_max) ** 2,
                    float(r_lut[0]), 1.0 / max(dr_lut, 1e-12), pair_sigma_lut,
                    1.0 / dr_fine, sig_min, inv_dsig,
                    h_chunks,
                )
                h_tot = np.sum(h_chunks, axis=0)
                pad_k = int(math.ceil(cut_factor * sig_max / dr_fine)) + 2
                n_fft = 1 << (n_fine + 2 * pad_k).bit_length()
                conv_sum = np.zeros(n_fine, dtype=np.float64)
                for qb in range(n_sig_bins):
                    hq = h_tot[qb]
                    if not np.any(hq != 0.0):
                        continue
                    sq = float(sig_nodes[qb])
                    kq_max = int(math.ceil(cut_factor * sq / dr_fine)) + 1
                    ku = np.arange(-kq_max, kq_max + 1, dtype=np.float64) * dr_fine
                    kern = np.exp(-0.5 * (ku / sq) ** 2) / (_SQRT_2PI * sq)
                    kern_pad = np.zeros(n_fft, dtype=np.float64)
                    kern_pad[: kq_max + 1] = kern[kq_max:]
                    kern_pad[n_fft - kq_max :] = kern[:kq_max]
                    hq_pad = np.zeros(n_fft, dtype=np.float64)
                    hq_pad[:n_fine] = hq
                    conv_q = np.fft.irfft(np.fft.rfft(hq_pad) * np.fft.rfft(kern_pad), n=n_fft)[:n_fine]
                    conv_sum += conv_q
                stream_conv_acc = conv_sum / denom_bb

    zero_is_const = bool(zero_arr.size == 0 or np.all(zero_arr == zero_arr[0]))
    zero_const = float(zero_arr[0]) if zero_arr.size > 0 else 0.0
    if not zero_is_const and r_arr.size >= 2:
        _r_plus_z = r_arr + zero_arr
        _is_mono_z = bool(np.all(np.diff(_r_plus_z) > 0.0))
        _dz_dr_arr = np.gradient(zero_arr, r_arr)
    else:
        _r_plus_z = r_arr
        _is_mono_z = False
        _dz_dr_arr = np.zeros(0, dtype=np.float64)

    def _eval_peak_term_exact(r_eval: np.ndarray) -> np.ndarray:
        r_ev = np.asarray(r_eval, dtype=np.float64)
        out = np.zeros_like(r_ev, dtype=np.float64)
        pos = r_ev > 0.0
        if not np.any(pos) or (not fast_raw_hist and shell_r.size == 0 and stream_conv_acc is None):
            return out
        jac_ev: np.ndarray | None = None
        if zero_is_const:
            r_shifted = r_ev - zero_const
        elif _is_mono_z:
            r_shifted = np.interp(r_ev, _r_plus_z, r_arr)
            lo_m = r_ev < float(_r_plus_z[0])
            if np.any(lo_m):
                r_shifted[lo_m] = float(r_arr[0]) + (r_ev[lo_m] - float(_r_plus_z[0])) / max(
                    1.0 + float(_dz_dr_arr[0]), 1e-6
                )
            hi_m = r_ev > float(_r_plus_z[-1])
            if np.any(hi_m):
                r_shifted[hi_m] = float(r_arr[-1]) + (r_ev[hi_m] - float(_r_plus_z[-1])) / max(
                    1.0 + float(_dz_dr_arr[-1]), 1e-6
                )
            dz_ev = np.interp(
                r_shifted, r_arr, _dz_dr_arr, left=float(_dz_dr_arr[0]), right=float(_dz_dr_arr[-1])
            )
            jac_ev = 1.0 / np.maximum(1.0 + dz_ev, 1e-6)
        else:
            if r_ev.size == r_arr.size and np.array_equal(r_ev, r_arr):
                z_ev = zero_arr
            else:
                z_ev = np.interp(r_ev, r_arr, zero_arr, left=zero_const, right=float(zero_arr[-1]))
            r_shifted = r_ev - z_ev
            if _dz_dr_arr.size == r_arr.size and r_arr.size >= 2:
                dz_ev = np.interp(
                    r_ev, r_arr, _dz_dr_arr, left=float(_dz_dr_arr[0]), right=float(_dz_dr_arr[-1])
                )
                jac_ev = 1.0 / np.maximum(1.0 + dz_ev, 1e-6)

        if zero_is_const and r_ev is r_arr and pair_cache is not None:
            _rs_hit = pair_cache.get("_r_shifted_cache")
            if _rs_hit is not None and _rs_hit[0] is r_arr and _rs_hit[1] == zero_const:
                r_sorted_c, inv_sort, is_sorted = _rs_hit[2], _rs_hit[3], _rs_hit[4]
                r_sorted = r_sorted_c
            else:
                is_sorted = bool(r_shifted.size < 2 or np.all(np.diff(r_shifted) >= 0.0))
                if is_sorted:
                    r_sorted = r_shifted
                    inv_sort = None
                else:
                    s_idx = np.argsort(r_shifted)
                    r_sorted = r_shifted[s_idx]
                    inv_sort = np.empty_like(s_idx)
                    inv_sort[s_idx] = np.arange(s_idx.size)
                r_sorted_c = np.ascontiguousarray(r_sorted, dtype=np.float64)
                pair_cache["_r_shifted_cache"] = (r_arr, zero_const, r_sorted_c, inv_sort, is_sorted)
        else:
            is_sorted = bool(r_shifted.size < 2 or np.all(np.diff(r_shifted) >= 0.0))
            if is_sorted:
                r_sorted = r_shifted
                inv_sort = None
            else:
                s_idx = np.argsort(r_shifted)
                r_sorted = r_shifted[s_idx]
                inv_sort = np.empty_like(s_idx)
                inv_sort[s_idx] = np.arange(s_idx.size)
            r_sorted_c = None

        dom_ev = get_native_domain()
        acc = np.zeros_like(r_sorted, dtype=np.float64)
        if fast_raw_hist and r_sorted.size >= 100:
            if _sig_minmax_cached is not None and wide_sigma_ij is sigma_ij:
                sig_min_e, sig_max_e = _sig_minmax_cached
            else:
                sig_min_e = float(np.min(wide_sigma_ij))
                sig_max_e = float(np.max(wide_sigma_ij))
            dr_f_e = min(0.008, max(0.004, 0.12 * sig_min_e))
            n_sb_e = 1 if sig_max_e <= sig_min_e * 1.001 else 12
            inv_ds_e = (float(n_sb_e - 1) / max(sig_max_e - sig_min_e, 1e-12)) if n_sb_e > 1 else 0.0
            r_f_max = max(_r_max_raw, float(r_sorted[-1])) + 5.0 * sig_max_e + 1.0
            n_f_e = int(math.ceil(r_f_max / dr_f_e)) + 2
            if dom_ev is not None:
                if r_sorted_c is None:
                    r_sorted_c = np.ascontiguousarray(r_sorted, dtype=np.float64)
                if _sig_lut_const is not None and wide_r_ij is r_ij_m and hasattr(dom_ev, "bin_raw_pairs_site_const_native"):
                    acc = dom_ev.bin_raw_pairs_site_const_native(
                        np.ascontiguousarray(wide_r_ij, dtype=np.float64),
                        np.ascontiguousarray(si_m, dtype=np.int64),
                        np.ascontiguousarray(sj_m, dtype=np.int64),
                        np.ascontiguousarray(wide_w_bb, dtype=np.float64),
                        r_sorted_c,
                        _sig_lut_const,
                        float(denom_bb),
                        sig_min_e,
                        sig_max_e,
                        dr_f_e,
                        int(n_sb_e),
                        int(n_f_e),
                    )
                else:
                    acc = dom_ev.bin_raw_pairs_and_convolve_native(
                        np.ascontiguousarray(wide_r_ij, dtype=np.float64),
                        np.ascontiguousarray(wide_sigma_ij, dtype=np.float64),
                        np.ascontiguousarray(wide_w_bb, dtype=np.float64),
                        r_sorted_c,
                        float(denom_bb),
                        sig_min_e,
                        sig_max_e,
                        dr_f_e,
                        int(n_sb_e),
                        int(n_f_e),
                    )
                if shell_r.size > 0:
                    _pk_ex_ck = (id(r_sorted_c), id(shell_r), id(shell_sig), id(shell_amp_exact_r), float(max_shell_cut))
                    _pk_ex_hit = pair_cache.get("_pk_ex_cache") if pair_cache is not None else None
                    if (
                        _pk_ex_hit is not None
                        and _pk_ex_hit[0] == _pk_ex_ck
                        and _pk_ex_hit[1] is r_sorted_c
                        and _pk_ex_hit[2] is shell_r
                        and _pk_ex_hit[3] is shell_sig
                        and _pk_ex_hit[4] is shell_amp_exact_r
                    ):
                        _pk_ex_acc = _pk_ex_hit[5]
                    else:
                        _pk_ex_acc = dom_ev.eval_pdf_peaks_exact_native(
                            r_sorted_c,
                            np.ascontiguousarray(shell_rk, dtype=np.float64),
                            np.ascontiguousarray(shell_r, dtype=np.float64),
                            np.ascontiguousarray(shell_sig, dtype=np.float64),
                            np.ascontiguousarray(shell_cut, dtype=np.float64),
                            np.ascontiguousarray(shell_amp_exact_r, dtype=np.float64),
                            float(max_shell_cut),
                        )
                        if pair_cache is not None:
                            pair_cache["_pk_ex_cache"] = (_pk_ex_ck, r_sorted_c, shell_r, shell_sig, shell_amp_exact_r, _pk_ex_acc)
                    acc = acc + _pk_ex_acc
                if inc_capture is not None and not single_unit_cell:
                    inc_capture["peak_meta"] = (
                        r_ev,
                        pos,
                        r_sorted_c,
                        inv_sort,
                        float(sig_min_e),
                        float(sig_max_e),
                        float(dr_f_e),
                        int(n_sb_e),
                        int(n_f_e),
                        float(denom_bb),
                    )
                    if use_streaming and not convolute_nodes:
                        inc_capture["stream_shift"] = (r_shifted, jac_ev)
            else:
                h_grid_e = np.zeros((n_sb_e, n_f_e), dtype=np.float64)
                _bin_raw_pairs_2d_njit(
                    np.ascontiguousarray(r_ij_m, dtype=np.float64),
                    np.ascontiguousarray(sigma_ij, dtype=np.float64),
                    np.ascontiguousarray(w_bb_m, dtype=np.float64),
                    float(denom_bb),
                    sig_min_e,
                    inv_ds_e,
                    1.0 / dr_f_e,
                    h_grid_e,
                )
                pad_e = int(math.ceil(6.0 * sig_max_e / dr_f_e)) + 4
                n_fft_e = 1 << (n_f_e + 2 * pad_e).bit_length()
                kx_e = np.arange(-pad_e, pad_e + 1, dtype=np.float64) * dr_f_e
                sig_nodes_e = (
                    np.array([sig_min_e], dtype=np.float64)
                    if n_sb_e == 1
                    else np.linspace(sig_min_e, sig_max_e, n_sb_e)
                )
                kerns_raw = np.exp(-0.5 * (kx_e[None, :] / sig_nodes_e[:, None]) ** 2)
                kerns_e = kerns_raw / (np.sum(kerns_raw, axis=1, keepdims=True) * dr_f_e)
                spec_h = np.fft.rfft(h_grid_e, n_fft_e, axis=1)
                spec_k = np.fft.rfft(kerns_e, n_fft_e, axis=1)
                conv_rows = np.fft.irfft(spec_h * spec_k, n_fft_e, axis=1)[:, pad_e : pad_e + n_f_e]
                conv_tot_e = np.sum(conv_rows, axis=0)
                r_fine_e = np.arange(n_f_e, dtype=np.float64) * dr_f_e
                acc = np.interp(r_sorted, r_fine_e, conv_tot_e, left=0.0, right=0.0)
            acc_eff = acc if inv_sort is None else acc[inv_sort]
            if stream_conv_acc is not None and stream_r_fine is not None:
                acc_eff = acc_eff + np.interp(r_shifted, stream_r_fine, stream_conv_acc, left=0.0, right=0.0)
            if jac_ev is not None:
                acc_eff = acc_eff * jac_ev
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(pos, acc_eff / np.where(pos, r_ev, 1.0), 0.0)
        if shell_r.size > 0:
            if dom_ev is not None:
                _rs_use_ex = r_sorted_c if r_sorted_c is not None else np.ascontiguousarray(r_sorted, dtype=np.float64)
                _pk_ex_ck2 = (id(r_arr), float(zero_const) if zero_is_const else None, id(shell_r), id(shell_sig), id(shell_amp_exact_r), float(max_shell_cut))
                _pk_ex_hit2 = pair_cache.get("_pk_ex_cache2") if (pair_cache is not None and _pk_ex_ck2[1] is not None and r_ev is r_arr) else None
                if (
                    _pk_ex_hit2 is not None
                    and _pk_ex_hit2[0] == _pk_ex_ck2
                    and _pk_ex_hit2[1] is r_arr
                    and _pk_ex_hit2[2] is shell_r
                    and _pk_ex_hit2[3] is shell_sig
                    and _pk_ex_hit2[4] is shell_amp_exact_r
                ):
                    acc = _pk_ex_hit2[5]
                else:
                    acc = dom_ev.eval_pdf_peaks_exact_native(
                        _rs_use_ex,
                        np.ascontiguousarray(shell_rk, dtype=np.float64),
                        np.ascontiguousarray(shell_r, dtype=np.float64),
                        np.ascontiguousarray(shell_sig, dtype=np.float64),
                        np.ascontiguousarray(shell_cut, dtype=np.float64),
                        np.ascontiguousarray(shell_amp_exact_r, dtype=np.float64),
                        float(max_shell_cut),
                    )
                    if pair_cache is not None and _pk_ex_ck2[1] is not None and r_ev is r_arr:
                        pair_cache["_pk_ex_cache2"] = (_pk_ex_ck2, r_arr, shell_r, shell_sig, shell_amp_exact_r, acc)
            elif _has_numba_pdf():
                _eval_peak_term_exact_njit(
                    np.ascontiguousarray(r_sorted, dtype=np.float64),
                    np.ascontiguousarray(shell_rk, dtype=np.float64),
                    np.ascontiguousarray(shell_r, dtype=np.float64),
                    np.ascontiguousarray(shell_sig, dtype=np.float64),
                    np.ascontiguousarray(shell_cut, dtype=np.float64),
                    np.ascontiguousarray(shell_amp_exact_r, dtype=np.float64),
                    max_shell_cut,
                    acc,
                )
            else:
                lo_vals = np.maximum(1e-9, shell_r - shell_cut)
                hi_vals = shell_r + shell_cut
                i_los = np.searchsorted(r_sorted, lo_vals, side="left")
                i_his = np.searchsorted(r_sorted, hi_vals, side="right")
                active = np.flatnonzero(i_his > i_los)
                for sh_i in active:
                    i0 = int(i_los[sh_i])
                    i1 = int(i_his[sh_i])
                    dr_loc = r_sorted[i0:i1] - shell_r[sh_i]
                    sig = shell_sig[sh_i]
                    acc[i0:i1] += shell_amp_exact_r[sh_i] * np.exp(-0.5 * (dr_loc / sig) ** 2)
            if (
                inc_capture is not None
                and not single_unit_cell
                and dom_ev is not None
                and r_sorted.size >= 100
                and sigma_native_args is not None
                and min_sig_all >= 0.025
            ):
                if r_sorted_c is None:
                    r_sorted_c = np.ascontiguousarray(r_sorted, dtype=np.float64)
                if _sig_minmax_cached is not None:
                    sig_min_e, sig_max_e = _sig_minmax_cached
                else:
                    sig_min_e = float(np.min(sigma_ij))
                    sig_max_e = float(np.max(sigma_ij))
                dr_f_e = min(0.008, max(0.004, 0.12 * sig_min_e))
                n_sb_e = 1 if sig_max_e <= sig_min_e * 1.001 else 12
                r_f_max = max(_r_max_raw, float(r_sorted[-1])) + 5.0 * sig_max_e + 1.0
                n_f_e = int(math.ceil(r_f_max / dr_f_e)) + 2
                inc_capture["peak_meta"] = (
                    r_ev,
                    pos,
                    r_sorted_c,
                    inv_sort,
                    float(sig_min_e),
                    float(sig_max_e),
                    float(dr_f_e),
                    int(n_sb_e),
                    int(n_f_e),
                    float(denom_bb),
                )
                if use_streaming and not convolute_nodes:
                    inc_capture["stream_shift"] = (r_shifted, jac_ev)

        acc_eff = acc if inv_sort is None else acc[inv_sort]
        if stream_conv_acc is not None and stream_r_fine is not None:
            acc_eff = acc_eff + np.interp(r_shifted, stream_r_fine, stream_conv_acc, left=0.0, right=0.0)
        if jac_ev is not None:
            acc_eff = acc_eff * jac_ev
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(pos, acc_eff / np.where(pos, r_ev, 1.0), 0.0)

    conv_kernels_rec: dict[str, Any] = {}
    if convolute_nodes:
        peak_vals = _apply_pdf_convolutions(
            r_arr,
            _eval_peak_term_exact,
            convolute_nodes,
            doc=doc,
            scope_node=phase_node or doc.root,  # type: ignore[arg-type]
            eval_ctx=eval_ctx,
            conv_kernels_out=conv_kernels_rec if inc_capture is not None else None,
        )
    else:
        peak_vals = _eval_peak_term_exact(r_arr)

    pos_mask = r_arr > 0.0
    if pdf_scale_simple:
        gr_raw = np.where(pos_mask, peak_vals * (dx_simple * denom_bb), 0.0)
    else:
        gr_raw = np.where(pos_mask, peak_vals - 4.0 * math.pi * rho_0 * r_arr * baseline_frac, 0.0)
    if (
        inc_capture is not None
        and "peak_meta" in inc_capture
        and geom_meta_local is not None
        and sigma_native_args is not None
        and (not use_streaming or (all_sh_st.shape[0] > 0 and stream_native_meta is not None))
        and not single_unit_cell
    ):
        inc_capture["geom_meta"] = geom_meta_local
        inc_capture["pair_arrays"] = (r_ij_m, sigma_ij, w_bb_m, si_m, sj_m, eq0_m)
        if _sig_lut_const is not None:
            inc_capture["sig_lut_const"] = _sig_lut_const
        inc_capture["sigma_native_args"] = sigma_native_args
        inc_capture["stream_meta"] = stream_native_meta if use_streaming else None
        inc_capture["conv_kernels"] = conv_kernels_rec if convolute_nodes else None
        inc_capture["peak_vals"] = peak_vals
        inc_capture["site_meta"] = site_meta
        inc_capture["n_p"] = float(n_p)
        inc_capture["b_mean"] = float(b_mean)
        inc_capture["rho_0"] = float(rho_0)
        inc_capture["vol"] = float(cell.volume)
        inc_capture["baseline_frac"] = float(baseline_frac)
        inc_capture["site_beq_is_x"] = tuple(site_beq_is_x)
        inc_capture["scale"] = float(scale)
        inc_capture["scale_x_arr"] = scale_x_arr
        inc_capture["gr_raw"] = gr_raw
        inc_capture["pdf_scale_simple"] = bool(pdf_scale_simple)
        inc_capture["dx_simple"] = float(dx_simple)
        inc_capture["denom_bb"] = float(denom_bb)
        inc_capture["partial_active"] = bool(partial_active and (partial_1 or partial_2))
        inc_capture["partial_1"] = partial_1
        inc_capture["partial_2"] = partial_2
        inc_capture["labels_eff"] = labels_eff
        inc_capture["sg"] = sg
        inc_capture["sites"] = sites
        inc_capture["r_arr"] = r_arr
    return scale * scale_x_arr * gr_raw


# ---------------------------------------------------------------------------
# Spec Extraction
# ---------------------------------------------------------------------------


def _extract_pdf_generate_spec(
    doc: InpDocument,
    xnode: AstNode,
    *,
    base_dir: Path | None = None,
) -> PdfGenerateSpec | None:
    pg_node: DirectiveNode | None = None
    for ch in xnode.iter_subtree():
        if isinstance(ch, DirectiveNode) and ch.keyword == "pdf_generate":
            pg_node = ch
            break
    if pg_node is None and "pdf_generate" not in xnode.attrs:
        return None
    target = pg_node if pg_node is not None else xnode

    id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
    ev = build_scoped_eval_context(doc, id_vals, scope_node=target)

    dr_raw = (
        target.node_params.get("dr")
        or target.attrs.get("dr")
        or target.node_params.get("pdf_r_step")
        or target.attrs.get("pdf_r_step")
    )
    rmax_raw = (
        target.node_params.get("r_max")
        or target.attrs.get("r_max")
        or target.node_params.get("pdf_r_max")
        or target.attrs.get("pdf_r_max")
    )
    dr_v = _eval_param_scalar_pdf(dr_raw, doc, target, ev) if dr_raw is not None else 0.02
    rmax_v = _eval_param_scalar_pdf(rmax_raw, doc, target, ev) if rmax_raw is not None else 20.0
    dr_f = float(dr_v) if dr_v is not None else 0.02
    rmax_f = float(rmax_v) if rmax_v is not None else 20.0
    if not math.isfinite(dr_f) or dr_f <= 0.0:
        raise PdfError(f"pdf_generate dr must be > 0, got {dr_f!r}.")
    if not math.isfinite(rmax_f) or rmax_f <= 0.0:
        raise PdfError(f"pdf_generate r_max must be > 0, got {rmax_f!r}.")

    sst_raw = target.attrs.get("gr_sst_file")
    sst_path: Path | None = None
    if isinstance(sst_raw, str) and sst_raw.strip():
        fp = Path(sst_raw.strip())
        if not fp.is_absolute() and base_dir is not None:
            fp = base_dir / fp
        sst_path = fp

    gr_to_fq_raw = target.node_params.get("gr_to_fq", target.attrs.get("gr_to_fq"))
    gr_to_fq = False
    if gr_to_fq_raw is True:
        gr_to_fq = True
    elif gr_to_fq_raw is not None and gr_to_fq_raw is not False:
        gv = _eval_param_scalar_pdf(gr_to_fq_raw, doc, target, ev)
        gr_to_fq = bool(gv is not None and gv != 0.0)

    lorch = bool(target.attrs.get("lorch") or "lorch" in target.node_params)
    min_r_raw = target.node_params.get("pdf_min_r_for_fwhm", target.attrs.get("pdf_min_r_for_fwhm"))
    min_r = _eval_param_scalar_pdf(min_r_raw, doc, target, ev) if min_r_raw is not None else None
    suc_raw = target.node_params.get("pdf_single_unit_cell", target.attrs.get("pdf_single_unit_cell"))
    single_uc = False
    if suc_raw is True:
        single_uc = True
    elif suc_raw is not None and suc_raw is not False:
        sv = _eval_param_scalar_pdf(suc_raw, doc, target, ev)
        single_uc = bool(sv is not None and sv != 0.0)

    return PdfGenerateSpec(
        dr=dr_f,
        r_max=rmax_f,
        gr_sst_path=sst_path,
        gr_to_fq=gr_to_fq,
        lorch=lorch,
        min_r_for_fwhm=min_r,
        single_unit_cell=single_uc,
    )


def _extract_pdf_phase_spec(
    doc: InpDocument,
    xnode: AstNode,
    str_node: StrNode,
    phase_idx: int,
    *,
    data_reg: DataRegistry,
) -> PdfPhaseSpec:
    chain = _node_scope_chain(doc, str_node, xnode)
    sg_sym = str(str_node.space_group or str_node.attrs.get("space_group") or "P1").strip()
    sg = SpaceGroup.from_symbol(sg_sym, data_reg=data_reg)

    is_neutron = _has_flag_in_chain(chain, "neutron_data") or bool(getattr(xnode, "is_neutron", False))
    no_f11 = _has_flag_in_chain(chain, "no_f11")
    nine_param = _has_flag_in_chain(chain, "nine_param")

    pair_rules: list[PdfPairRule] = []
    conv_nodes: list[ConvNode] = []
    for ch in str_node.children:
        if isinstance(ch, DirectiveNode) and ch.keyword == "pdf_for_pairs":
            if len(ch.args) >= 2:
                s1 = str(ch.args[0])
                s2 = str(ch.args[1])
                only_eq_0 = bool(ch.attrs.get("pdf_only_eq_0") or "pdf_only_eq_0" in ch.node_params)
                gf_p = ch.node_params.get("pdf_gauss_fwhm", ch.attrs.get("pdf_gauss_fwhm"))
                pair_rules.append(
                    PdfPairRule(
                        sites_1=s1,
                        sites_2=s2,
                        only_eq_0=only_eq_0,
                        gauss_fwhm_param=gf_p if isinstance(gf_p, (ParamDef, float, int)) else None,
                        scope_node=ch,
                    )
                )
        elif isinstance(ch, ConvNode) and ch.conv_kind == "pdf_convolute":
            conv_nodes.append(ch)
    for ch in xnode.children:
        if isinstance(ch, ConvNode) and ch.conv_kind == "pdf_convolute":
            conv_nodes.append(ch)

    pdf_zero_p = _find_attr_or_param(chain, "pdf_zero")
    ymin_p = _find_attr_or_param(chain, "pdf_ymin_on_ymax")
    p1 = _find_attr_or_param(chain, "pdf_partial_1")
    p2 = _find_attr_or_param(chain, "pdf_partial_2")
    p_when = _find_attr_or_param(chain, "pdf_partial_when")
    raw_pss = str_node.node_params.get("pdf_scale_simple", str_node.attrs.get("pdf_scale_simple"))
    pdf_scale_simple = bool(
        raw_pss is True
        or (isinstance(raw_pss, ParamDef) and raw_pss.expr is None and raw_pss.initial_value != 0.0)
    )
    pdf_info = bool(str_node.attrs.get("pdf_info") or xnode.attrs.get("pdf_info"))

    min_r_raw = str_node.node_params.get("pdf_min_r_for_fwhm", str_node.attrs.get("pdf_min_r_for_fwhm"))
    min_r_param: ParamDef | float | None = (
        min_r_raw
        if isinstance(min_r_raw, ParamDef)
        else (float(min_r_raw) if isinstance(min_r_raw, (int, float)) and not isinstance(min_r_raw, bool) else None)
    )

    suc_raw = str_node.node_params.get("pdf_single_unit_cell", str_node.attrs.get("pdf_single_unit_cell"))
    single_uc = False
    if suc_raw is True:
        single_uc = True
    elif suc_raw is not None and suc_raw is not False:
        id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
        ev_s = build_scoped_eval_context(doc, id_vals, scope_node=str_node)
        sv = _eval_param_scalar_pdf(suc_raw, doc, str_node, ev_s)
        single_uc = bool(sv is not None and sv != 0.0)

    corr_spec = extract_corrections_from_ast(doc, phase_node=str_node, xdd_node=xnode, state={"X": 1.0})
    rc = PhaseRigidCoordinator.from_str_node(str_node, cell=str_node, data_reg=data_reg, doc=doc)
    rigid_coord = rc if rc.has_rigid_bodies else None
    occ_coord = OccMergeCoordinator.from_str_node(str_node, sg, doc=doc)
    atom_ov = _extract_atom_overrides(str_node, doc, state=None)

    return PdfPhaseSpec(
        phase_idx=phase_idx,
        str_node=str_node,
        sg=sg,
        pair_rules=tuple(pair_rules),
        pdf_convolute_nodes=tuple(conv_nodes),
        pdf_zero_param=pdf_zero_p if isinstance(pdf_zero_p, ParamDef) else None,
        ymin_on_ymax_param=ymin_p if isinstance(ymin_p, ParamDef) else None,
        pdf_scale_simple=pdf_scale_simple,
        pdf_info=pdf_info,
        partial_1=str(p1) if isinstance(p1, str) else None,
        partial_2=str(p2) if isinstance(p2, str) else None,
        partial_when=p_when if isinstance(p_when, ParamDef) else None,
        corr_spec=corr_spec,
        rigid_coord=rigid_coord,
        occ_merge_coord=occ_coord,
        is_neutron=is_neutron,
        no_f11=no_f11,
        nine_param=nine_param,
        atom_overrides=atom_ov,
        min_r_for_fwhm_param=min_r_param,
        single_unit_cell=single_uc,
    )


# ---------------------------------------------------------------------------
# PdfGenerator & PdfRefiner & Mode Handler
# ---------------------------------------------------------------------------


def _write_xy_file(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    try:
        lines = [f"{float(xv):12.6f} {float(yv):14.6f}\n" for xv, yv in zip(x, y)]
        path.write_text("".join(lines), encoding="utf-8")
    except OSError as exc:
        raise PdfError(f"Cannot write PDF output file {path}: {exc}") from exc


class PdfGenerator:
    """Generator for `pdf_generate` (`F(Q) <-> G(r)` and crystal `G(r)`)."""

    def __init__(self, data_reg: DataRegistry | None = None) -> None:
        self.data_reg = data_reg if data_reg is not None else get_default_registry()

    def run(
        self,
        doc: InpDocument,
        *,
        base_dir: Path | None = None,
        config: SolverConfig | None = None,
    ) -> tuple[PdfResult, RefinementResult]:
        validate_pdf_inp(doc, base_dir=base_dir, data_reg=self.data_reg)
        safe_eval_ast_params(doc)

        gen_warnings: list[str] = []
        cfg = config if config is not None else SolverConfig.from_inp(doc)
        if cfg.temperature_schedule or cfg.temperature is not None or cfg.auto_t:
            emit_feature_warning(
                gen_warnings,
                "Simulated annealing (temperature/Auto_T) is unsupported in pdf_generate and was ignored.",
            )
        if any(isinstance(n, RestraintNode) for n in doc.root.iter_subtree()):
            emit_feature_warning(
                gen_warnings,
                "Restraints / penalties are unsupported in pdf_generate and were ignored.",
            )
        if cfg.do_errors or cfg.bootstrap_errors:
            emit_feature_warning(
                gen_warnings,
                "Error estimation (do_errors/bootstrap_errors) is unsupported in pdf_generate and was ignored.",
            )

        target_xdds: list[AstNode] = list(doc.xdds) if doc.xdds else [doc.root]
        if not doc.xdds and "yobs_eqn" in doc.root.attrs:
            from crystra.solver.fit_modes import _synthesize_validated_yobs_eqn

            _synthesize_validated_yobs_eqn(doc, doc.root)

        with _with_doc_eval_env(doc, reserved={"X": 1.0, "X1": 0.0, "X2": 20.0, "Peak_Calculation_Step": 0.01}):
            xdd_contexts = [
                safe_build_xdd_context(doc, xn, base_dir=base_dir, data_reg=self.data_reg)
                for xn in target_xdds
            ]

        patterns_out: list[PatternResult] = []
        structures_out: list[StructureResult] = []
        pdf_info_blocks: dict[int, str] = {}
        last_r_grid = np.empty(0, dtype=np.float64)
        last_gr = np.empty(0, dtype=np.float64)
        last_fq_grid: np.ndarray | None = None
        last_fq: np.ndarray | None = None
        last_sst_path: Path | None = None

        id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
        global_p_idx = 0

        for x_idx, (xnode, xctx) in enumerate(zip(target_xdds, xdd_contexts)):
            pg_spec = _extract_pdf_generate_spec(doc, xnode, base_dir=base_dir)
            x_arr = np.asarray(xctx.x_grid, dtype=np.float64)
            y_obs = np.asarray(xctx.y_obs, dtype=np.float64) if xctx.y_obs is not None else np.zeros_like(x_arr)
            sig = np.asarray(xctx.sigma, dtype=np.float64) if xctx.sigma is not None else np.ones_like(x_arr)
            str_nodes = [ch for ch in xnode.children if isinstance(ch, StrNode) and not ch.is_dummy]

            if pg_spec is None:
                dr_eff = 0.02
                rmax_eff = float(np.max(x_arr)) if x_arr.size > 0 else 20.0
                r_gen = np.arange(dr_eff, rmax_eff + 0.5 * dr_eff, dr_eff, dtype=np.float64)
            else:
                dr_eff = pg_spec.dr
                rmax_eff = pg_spec.r_max
                n_gen = max(1, int(round(rmax_eff / dr_eff)))
                r_gen = np.arange(1, n_gen + 1, dtype=np.float64) * dr_eff

            if str_nodes:
                # Crystal -> G(r) (and optional G(r) -> F(Q))
                y_calc_x = np.zeros_like(x_arr, dtype=np.float64)
                gr_gen_tot = np.zeros_like(r_gen, dtype=np.float64)
                pair_cache: dict[Any, Any] = {}
                for snode in str_nodes:
                    p_spec = _extract_pdf_phase_spec(doc, xnode, snode, global_p_idx, data_reg=self.data_reg)
                    ev_ctx = build_scoped_eval_context(doc, id_vals, scope_node=snode, reserved={"X": 1.0})
                    cell = _build_unit_cell_from_phase(
                        snode, doc, sg=p_spec.sg, state=None, rs_mm=173.0, rp_mm=173.0, lam_a=xctx.lam_a
                    )
                    if cell is None:
                        raise PdfError("Invalid or missing unit cell in pdf_generate str phase.")
                    sites = _extract_site_models(snode, doc, state=None, cell=cell, rs_mm=173.0, rp_mm=173.0, lam_a=xctx.lam_a)
                    if not sites:
                        raise PdfError("PDF structure phase has no atomic sites.")
                    rpos_gen: dict[str, Any] = {}
                    if p_spec.rigid_coord is not None:
                        rpos_gen = p_spec.rigid_coord.resolve_site_positions(ev_ctx, cell=cell)
                        if rpos_gen:
                            resolved_sites: list[SiteModel] = []
                            for sm in sites:
                                if sm.label in rpos_gen:
                                    xr = tuple(float(v) for v in rpos_gen[sm.label])
                                    resolved_sites.append(
                                        SiteModel(
                                            xyz=(xr[0], xr[1], xr[2]),
                                            occupancies=sm.occupancies,
                                            beq=sm.beq,
                                            u6=sm.u6,
                                            label=sm.label,
                                        )
                                    )
                                else:
                                    resolved_sites.append(sm)
                            sites = tuple(resolved_sites)
                    site_nodes = [ch for ch in snode.children if isinstance(ch, SiteNode)]
                    site_labels = [sn.site_name for sn in site_nodes] if len(site_nodes) == len(sites) else [sm.label for sm in sites]
                    site_beqs = _resolve_site_beq_params(doc, snode) if len(site_nodes) == len(sites) else []
                    sc_val = _eval_param_scalar_pdf(snode.node_params.get("scale"), doc, snode, ev_ctx)
                    scale_f = float(sc_val) if sc_val is not None else 1.0
                    min_r_gen = (
                        _eval_param_scalar_pdf(p_spec.min_r_for_fwhm_param, doc, snode, ev_ctx)
                        if p_spec.min_r_for_fwhm_param is not None
                        else (pg_spec.min_r_for_fwhm if pg_spec is not None else None)
                    )
                    single_uc_gen = p_spec.single_unit_cell or (pg_spec.single_unit_cell if pg_spec is not None else False)

                    gr_phase_x = evaluate_pdf_gr(
                        x_arr,
                        cell,
                        p_spec.sg,
                        sites,
                        scale=scale_f,
                        is_neutron=p_spec.is_neutron,
                        data_reg=self.data_reg,
                        pair_rules=p_spec.pair_rules,
                        site_beq_params=site_beqs,
                        site_labels=site_labels,
                        pdf_scale_simple=p_spec.pdf_scale_simple,
                        convolute_nodes=p_spec.pdf_convolute_nodes,
                        doc=doc,
                        phase_node=snode,
                        eval_ctx=ev_ctx,
                        atom_overrides=p_spec.atom_overrides,
                        pair_cache=pair_cache,
                        min_r_for_fwhm=min_r_gen,
                        single_unit_cell=single_uc_gen,
                    )
                    y_calc_x += gr_phase_x
                    gr_phase_gen = evaluate_pdf_gr(
                        r_gen,
                        cell,
                        p_spec.sg,
                        sites,
                        scale=scale_f,
                        is_neutron=p_spec.is_neutron,
                        data_reg=self.data_reg,
                        pair_rules=p_spec.pair_rules,
                        site_beq_params=site_beqs,
                        site_labels=site_labels,
                        pdf_scale_simple=p_spec.pdf_scale_simple,
                        convolute_nodes=p_spec.pdf_convolute_nodes,
                        doc=doc,
                        phase_node=snode,
                        eval_ctx=ev_ctx,
                        atom_overrides=p_spec.atom_overrides,
                        pair_cache=pair_cache,
                        min_r_for_fwhm=min_r_gen,
                        single_unit_cell=single_uc_gen,
                    )
                    gr_gen_tot += gr_phase_gen

                    if p_spec.pdf_info:
                        pdf_info_blocks[global_p_idx] = build_pdf_info_table(site_labels, p_spec.pair_rules)

                    empty_sr = SolveResult(theta=np.empty(0, dtype=np.float64), converged=True, iters_run=0)
                    atoms_list = _build_site_atoms_list(snode, None, p_spec.sg, cell, empty_sr, id_vals, doc=doc)
                    if rpos_gen:
                        for ad in atoms_list:
                            lbl_a = str(ad.get("site") or ad.get("site_name") or ad.get("name") or "")
                            if lbl_a in rpos_gen:
                                xr_a = rpos_gen[lbl_a]
                                ad["x"] = float(xr_a[0])
                                ad["y"] = float(xr_a[1])
                                ad["z"] = float(xr_a[2])
                    structures_out.append(
                        StructureResult(
                            phase_idx=global_p_idx,
                            phase_name=str(snode.phase_name or snode.name or f"phase_{global_p_idx}"),
                            phase_type="str",
                            a=cell.a,
                            b=cell.b,
                            c=cell.c,
                            al=cell.al,
                            be=cell.be,
                            ga=cell.ga,
                            cell_volume=cell.volume,
                            sp_grp_char=p_spec.sg.hm_symbol,
                            atoms=atoms_list,
                            cell_obj=cell,
                            sg_obj=p_spec.sg,
                        )
                    )
                    global_p_idx += 1

                last_r_grid = r_gen
                last_gr = gr_gen_tot
                if pg_spec is not None and pg_spec.gr_to_fq:
                    q_grid = np.linspace(0.5, 25.0, 1000, dtype=np.float64)
                    last_fq_grid = q_grid
                    last_fq = transform_gr_to_fq(r_gen, gr_gen_tot, q_grid)
                if pg_spec is not None and pg_spec.gr_sst_path is not None:
                    _write_xy_file(pg_spec.gr_sst_path, r_gen, gr_gen_tot)
                    last_sst_path = pg_spec.gr_sst_path
            else:
                # Experimental F(Q) -> G(r) (or G(r) -> F(Q) if gr_to_fq is set without str)
                if pg_spec is not None and pg_spec.gr_to_fq:
                    q_grid = np.linspace(0.2, 30.0, 1000, dtype=np.float64)
                    fq_out = transform_gr_to_fq(x_arr, y_obs, q_grid)
                    last_r_grid = x_arr
                    last_gr = y_obs
                    last_fq_grid = q_grid
                    last_fq = fq_out
                    if pg_spec.gr_sst_path is not None:
                        _write_xy_file(pg_spec.gr_sst_path, q_grid, fq_out)
                        last_sst_path = pg_spec.gr_sst_path
                    y_calc_x = np.interp(x_arr, q_grid, fq_out, left=0.0, right=0.0)
                else:
                    gr_out = transform_fq_to_gr(
                        x_arr,
                        y_obs,
                        r_gen,
                        q_min=pg_spec.q_min if pg_spec else None,
                        q_max=pg_spec.q_max if pg_spec else None,
                        lorch=pg_spec.lorch if pg_spec else False,
                    )
                    last_r_grid = r_gen
                    last_gr = gr_out
                    last_fq_grid = x_arr
                    last_fq = y_obs
                    if pg_spec is not None and pg_spec.gr_sst_path is not None:
                        _write_xy_file(pg_spec.gr_sst_path, r_gen, gr_out)
                        last_sst_path = pg_spec.gr_sst_path
                    y_calc_x = np.interp(x_arr, r_gen, gr_out, left=0.0, right=0.0)

            x_min_b = (
                float(xctx.bkg_ctx.x_min)
                if (xctx.bkg_ctx and xctx.bkg_ctx.x_min is not None)
                else float(x_arr[0]) if x_arr.size else 0.0
            )
            x_max_b = (
                float(xctx.bkg_ctx.x_max)
                if (xctx.bkg_ctx and xctx.bkg_ctx.x_max is not None)
                else float(x_arr[-1]) if x_arr.size else 1.0
            )
            w_arr = _compute_fit_weights(
                y_obs,
                y_calc_x,
                sig,
                x_arr,
                x_min_b,
                x_max_b,
                is_xye=bool(getattr(xctx, "is_xye_weighting", False)),
                weighting_param=getattr(xctx, "weighting_param", None),
                doc=doc,
                scope_node=xnode,
                state=getattr(xctx, "state", None),
                lam_a=float(getattr(xctx, "lam_a", 1.5406)),
            )
            patterns_out.append(
                PatternResult(
                    xdd_idx=x_idx,
                    filename=str(getattr(xnode, "file_path", "") or ""),
                    x=x_arr,
                    y_obs=y_obs,
                    y_calc=y_calc_x,
                    y_diff=y_obs - y_calc_x,
                    bkg=np.zeros_like(x_arr),
                    sigma=sig,
                    weights=w_arr,
                    fit_mask=np.ones(x_arr.size, dtype=bool),
                )
            )

        pdf_res = PdfResult(
            mode="pdf_generate",
            r_grid=last_r_grid,
            gr=last_gr,
            fq_grid=last_fq_grid,
            fq=last_fq,
            gr_sst_path=last_sst_path,
            pdf_info_blocks=pdf_info_blocks,
        )
        solve_res = SolveResult(
            theta=np.empty(0, dtype=np.float64),
            r_wp=0.0,
            r_p=0.0,
            r_exp=0.0,
            gof=1.0,
            chi2=0.0,
            converged=True,
            iters_run=0,
            params={},
        )
        ref_res = RefinementResult.from_solve_result(
            solve_res,
            mode="pdf",
            patterns=patterns_out,
            structures=structures_out,
            messages=gen_warnings,
        )
        ref_res.extra_state["pdf_result"] = pdf_res
        if pdf_info_blocks:
            ref_res.extra_state["pdf_info_blocks"] = pdf_info_blocks
        return pdf_res, ref_res


class PdfRefiner:
    """Real-space PDF nonlinear least-squares / SA refiner (`pdf_data`)."""

    def __init__(self, data_reg: DataRegistry | None = None) -> None:
        self.data_reg = data_reg if data_reg is not None else get_default_registry()

    def run(
        self,
        doc: InpDocument,
        *,
        base_dir: Path | None = None,
        config: SolverConfig | None = None,
        iters_override: int | None = None,
        zoomed_range: tuple[float, float] | None = None,
        on_iteration: Any = None,
        control_token: Any = None,
    ) -> tuple[PdfResult, RefinementResult]:
        from crystra.modules.grs_md import validate_grs_md_inp

        validate_pdf_inp(doc, base_dir=base_dir, data_reg=self.data_reg)
        validate_grs_md_inp(doc)
        safe_eval_ast_params(doc)
        cfg = config if config is not None else SolverConfig.from_inp(doc)
        if iters_override is not None:
            from dataclasses import replace as _dc_replace

            cfg = _dc_replace(cfg, iters=int(iters_override))

        target_xdds: list[AstNode] = list(doc.xdds) if doc.xdds else [doc.root]
        if not doc.xdds and "yobs_eqn" in doc.root.attrs:
            from crystra.solver.fit_modes import _synthesize_validated_yobs_eqn

            _synthesize_validated_yobs_eqn(doc, doc.root)

        with _with_doc_eval_env(doc, reserved={"X": 1.0, "X1": 0.0, "X2": 40.0, "Peak_Calculation_Step": 0.01}):
            xdd_contexts = [
                safe_build_xdd_context(doc, xn, base_dir=base_dir, data_reg=self.data_reg)
                for xn in target_xdds
            ]

        active_specs, unrefined_specs = safe_build_param_specs(doc, xdd_contexts)

        # Build per-XDD phase specs
        xdd_phase_specs: list[list[PdfPhaseSpec]] = []
        all_phase_specs: list[PdfPhaseSpec] = []
        g_idx = 0
        for xnode in target_xdds:
            p_list: list[PdfPhaseSpec] = []
            for ch in xnode.children:
                if isinstance(ch, StrNode) and not ch.is_dummy:
                    ps = _extract_pdf_phase_spec(doc, xnode, ch, g_idx, data_reg=self.data_reg)
                    p_list.append(ps)
                    all_phase_specs.append(ps)
                    g_idx += 1
            xdd_phase_specs.append(p_list)

        phase_refs: list[PhaseStructureRef] = []
        with _with_doc_eval_env(doc, reserved={"X": 1.0, "X1": 0.0, "X2": 40.0, "Peak_Calculation_Step": 0.01}):
            for ps in all_phase_specs:
                snode = ps.str_node
                base_c = _build_unit_cell_from_phase(
                    snode,
                    doc,
                    sg=ps.sg,
                    state={"X": 1.0},
                    rs_mm=173.0,
                    rp_mm=173.0,
                    lam_a=1.5406,
                )
                if base_c is None:
                    continue
                site_nodes = {ch.site_name: ch for ch in snode.children if isinstance(ch, SiteNode)}
                cell_defs = {
                    ck: cp
                    for ck in ("a", "b", "c", "al", "be", "ga")
                    if (cp := snode.node_params.get(ck)) is not None
                }

                def _make_pdf_site_provider(
                    sn_map: dict[str, SiteNode] = site_nodes,
                    rigid: PhaseRigidCoordinator | None = ps.rigid_coord,
                    base_cell_obj: UnitCell = base_c,
                    sg_obj: SpaceGroup = ps.sg,
                    c_defs: dict[str, ParamDef] = cell_defs,
                ) -> Callable[[EvalContext], dict[str, np.ndarray]]:
                    sn_specs = tuple(
                        (
                            sname,
                            s_ast.node_params.get("x"),
                            s_ast.node_params.get("y"),
                            s_ast.node_params.get("z"),
                        )
                        for sname, s_ast in sn_map.items()
                    )
                    c_def_items = tuple(c_defs.items()) if c_defs else ()
                    last_cell_entry: list[Any] = [None, base_cell_obj]

                    def _provide(ctx: EvalContext) -> dict[str, np.ndarray]:
                        out_m: dict[str, np.ndarray] = {}
                        id_vals = getattr(ctx, "_solver_id_values", None)
                        has_id_map = isinstance(id_vals, Mapping)
                        for sname, px, py, pz in sn_specs:
                            arr = np.empty(3, dtype=np.float64)
                            for ax_i, pd in ((0, px), (1, py), (2, pz)):
                                if pd is None:
                                    arr[ax_i] = 0.0
                                elif pd.expr is not None:
                                    try:
                                        arr[ax_i] = float(pd.expr.eval_float(ctx))
                                    except Exception:
                                        arr[ax_i] = float(pd.initial_value)
                                elif has_id_map and pd.id in id_vals:
                                    arr[ax_i] = float(id_vals[pd.id])
                                else:
                                    arr[ax_i] = float(pd.initial_value)
                            out_m[sname] = arr
                        if rigid is not None:
                            live_c = base_cell_obj
                            if c_def_items:
                                c_vals: dict[str, float] = {}
                                c_sig_l: list[float] = []
                                for ck, cpd in c_def_items:
                                    if cpd.expr is not None:
                                        try:
                                            cv = float(cpd.expr.eval_float(ctx))
                                        except Exception:
                                            cv = float(cpd.initial_value)
                                    elif has_id_map and cpd.id in id_vals:
                                        cv = float(id_vals[cpd.id])
                                    else:
                                        cv = float(cpd.initial_value)
                                    c_vals[ck] = cv
                                    c_sig_l.append(cv)
                                c_sig = tuple(c_sig_l)
                                if last_cell_entry[0] == c_sig:
                                    live_c = last_cell_entry[1]
                                else:
                                    try:
                                        live_c = UnitCell.from_space_group(sg_obj, c_vals, use_system_angles=True)
                                    except Exception:
                                        live_c = base_cell_obj
                                    last_cell_entry[0] = c_sig
                                    last_cell_entry[1] = live_c
                            rpos = rigid.resolve_site_positions(ctx, cell=live_c)
                            for k, v in rpos.items():
                                out_m[k] = np.asarray(v, dtype=np.float64)
                        return out_m

                    return _provide

                phase_refs.append(
                    PhaseStructureRef(
                        phase_idx=ps.phase_idx,
                        str_node=snode,
                        space_group=ps.sg,
                        base_cell=base_c,
                        site_nodes=site_nodes,
                        site_multiplicities={sn: 1 for sn in site_nodes},
                        eval_site_fracs=_make_pdf_site_provider(),
                        cell_param_defs=cell_defs,
                        rigid_coordinator=ps.rigid_coord,
                    )
                )
        restraint_sys = RestraintSystem.from_ast(doc, phase_refs)

        pair_caches: list[dict[Any, Any]] = [{} for _ in all_phase_specs]

        # Prepare fitting masks and weights per XDD
        xdd_prep: list[dict[str, Any]] = []
        for x_idx, (xnode, xctx) in enumerate(zip(target_xdds, xdd_contexts)):
            x_arr = np.asarray(xctx.x_grid, dtype=np.float64)
            y_obs = np.asarray(xctx.y_obs, dtype=np.float64) if xctx.y_obs is not None else np.zeros_like(x_arr)
            sig = np.asarray(xctx.sigma, dtype=np.float64) if xctx.sigma is not None else np.ones_like(x_arr)
            if xctx.window is not None and xctx.window.fit_mask is not None:
                fit_mask = np.asarray(xctx.window.fit_mask, dtype=bool).copy()
            else:
                fit_mask = np.ones(x_arr.size, dtype=bool)
            if zoomed_range is not None:
                z_lo, z_hi = float(zoomed_range[0]), float(zoomed_range[1])
                z_mask = fit_mask & (x_arr >= z_lo) & (x_arr <= z_hi)
                if np.any(z_mask):
                    fit_mask = z_mask
            if not np.any(fit_mask):
                fit_mask = np.ones(x_arr.size, dtype=bool)
            x_min_b = float(xctx.bkg_ctx.x_min) if (xctx.bkg_ctx and xctx.bkg_ctx.x_min is not None) else float(x_arr[0])
            x_max_b = float(xctx.bkg_ctx.x_max) if (xctx.bkg_ctx and xctx.bkg_ctx.x_max is not None) else float(x_arr[-1])
            w_arr = _compute_fit_weights(
                y_obs,
                y_obs,
                sig if xctx.sigma is not None else None,
                x_arr,
                x_min_b,
                x_max_b,
                is_xye=bool(getattr(xctx, "is_xye_weighting", False)),
                weighting_param=getattr(xctx, "weighting_param", None),
                doc=doc,
                scope_node=xnode,
                state=getattr(xctx, "state", None),
                lam_a=float(getattr(xctx, "lam_a", 1.5406)),
            )
            xdd_prep.append(
                {
                    "xnode": xnode,
                    "xctx": xctx,
                    "x": x_arr,
                    "y_obs": y_obs,
                    "sigma": sig,
                    "weights": w_arr,
                    "fit_mask": fit_mask,
                    "x_fit": x_arr[fit_mask],
                    "y_fit": y_obs[fit_mask],
                    "w_fit": w_arr[fit_mask],
                    "bkg_x_min": x_min_b,
                    "bkg_x_max": x_max_b,
                }
            )

        _base_unref_id_vals: dict[int, float] = {}
        for sp in unrefined_specs:
            if sp.param_def is not None:
                if sp.param_def.expr is None:
                    sp.param_def.initial_value = float(sp.value)
                    _base_unref_id_vals[int(sp.param_def.id)] = float(sp.value)
            elif sp.param_id is not None:
                _base_unref_id_vals[int(sp.param_id)] = float(sp.initial_value)
        _active_id_targets: list[tuple[int, Any, int]] = []
        for j, sp in enumerate(active_specs):
            if sp.param_def is not None:
                _active_id_targets.append((j, sp.param_def, int(sp.param_def.id)))
            elif sp.param_id is not None:
                _active_id_targets.append((j, None, int(sp.param_id)))

        def _theta_to_id_values(theta: np.ndarray) -> dict[int, float]:
            id_vals = dict(_base_unref_id_vals)
            for j, pd_a, pid_a in _active_id_targets:
                val = float(theta[j])
                if pd_a is not None:
                    pd_a.initial_value = val
                id_vals[pid_a] = val
            return id_vals

        def _eval_xdd_bkg(
            x_arr: np.ndarray,
            xnode: AstNode,
            xctx: Any,
            id_vals: Mapping[int, float],
            bkg_x_min: float,
            bkg_x_max: float,
        ) -> np.ndarray:
            if xctx.bkg_ctx is None:
                return np.zeros_like(x_arr, dtype=np.float64)
            from dataclasses import replace as _dc_replace

            bkg_c0 = xctx.bkg_ctx
            cheb_coeffs: list[float] = []
            for ch in xnode.children:
                if isinstance(ch, BkgNode):
                    for pdef in ch.coeffs:
                        if pdef in bkg_c0.bkg_expr_nodes:
                            continue
                        if pdef.id in id_vals:
                            cheb_coeffs.append(float(id_vals[pdef.id]))
                        elif pdef.expr is not None:
                            ctx_b = build_scoped_eval_context(
                                doc,
                                id_vals,
                                scope_node=ch,
                                reserved={"X": 1.0, "X1": bkg_x_min, "X2": bkg_x_max, "Lam": xctx.lam_a},
                            )
                            cheb_coeffs.append(float(pdef.expr.eval_float(ctx_b)))
                        else:
                            cheb_coeffs.append(float(pdef.initial_value))
            bkg_c = _dc_replace(
                bkg_c0,
                chebyshev_coeffs=tuple(cheb_coeffs) if cheb_coeffs else bkg_c0.chebyshev_coeffs,
                state={**xctx.state, "X1": bkg_x_min, "X2": bkg_x_max},
            )
            return evaluate_background(x_arr, bkg_c, user_y_ctx=xctx.user_y_ctx)

        _active_pid_set_ev = {int(sp.param_id) for sp in active_specs if sp.param_id is not None}
        _eval_end_cache: dict[tuple[int, bool], tuple[int, np.ndarray]] = {}
        _phase_static_cache: dict[int, tuple[list[SiteNode], list[str], list[ParamDef | None], frozenset[int], bool, UnitCell | None, list[tuple[tuple[int | None, float], tuple[int | None, float], tuple[int | None, float], tuple[tuple[str, float], ...], float, Any, str]] | None]] = {}

        def _evaluate_all(
            theta: np.ndarray,
            inc_capture: dict[str, Any] | None = None,
            *,
            full_grid: bool = False,
        ) -> tuple[list[np.ndarray], list[np.ndarray], list[list[np.ndarray]], list[tuple[UnitCell, tuple[SiteModel, ...]]]]:
            id_vals = _theta_to_id_values(theta)
            # Apply rigid body start overrides if any
            if any(ps.rigid_coord is not None for ps in all_phase_specs):
                base_ev = build_scoped_eval_context(doc, id_vals, scope_node=doc.root, reserved={"X": 1.0})
                for ps in all_phase_specs:
                    if ps.rigid_coord is not None:
                        ps.rigid_coord.apply_start_value_overrides(base_ev)

            y_calc_all: list[np.ndarray] = []
            bkg_all: list[np.ndarray] = []
            pcurves_all: list[list[np.ndarray]] = []
            phase_geom_out: list[tuple[UnitCell, tuple[SiteModel, ...]]] = []

            for x_idx, xp in enumerate(xdd_prep):
                xnode = xp["xnode"]
                xctx = xp["xctx"]
                x_arr = xp["x"]
                fit_mask_x = xp["fit_mask"]
                _ee_key = (x_idx, full_grid)
                _ee_hit = _eval_end_cache.get(_ee_key)
                if _ee_hit is not None:
                    eval_end, x_eval = _ee_hit
                else:
                    eval_end = int(x_arr.size)
                    if not full_grid:
                        fit_idx = np.flatnonzero(fit_mask_x)
                        if fit_idx.size > 0:
                            fit_end = int(fit_idx[-1]) + 1
                            has_conv_x = any(bool(ps_x.pdf_convolute_nodes) for ps_x in xdd_phase_specs[x_idx])
                            if has_conv_x:
                                max_r_fit = float(x_arr[fit_end - 1])
                                cand_end = int(np.searchsorted(x_arr, max_r_fit + 20.0, side="right"))
                                eval_end = min(int(x_arr.size), max(fit_end, cand_end))
                            else:
                                eval_end = fit_end
                    x_eval = x_arr[:eval_end] if eval_end < int(x_arr.size) else x_arr
                    _eval_end_cache[_ee_key] = (eval_end, x_eval)
                y_tot = np.zeros_like(x_arr, dtype=np.float64)
                bkg_v = _eval_xdd_bkg(x_arr, xnode, xctx, id_vals, xp["bkg_x_min"], xp["bkg_x_max"])
                y_tot += bkg_v

                pcurves: list[np.ndarray] = []
                for ps in xdd_phase_specs[x_idx]:
                    snode = ps.str_node
                    _pst = _phase_static_cache.get(ps.phase_idx)
                    if _pst is None:
                        _sn_l = [ch for ch in snode.children if isinstance(ch, SiteNode)]
                        _sl_l = [sn.site_name for sn in _sn_l]
                        _sb_l = _resolve_site_beq_params(doc, snode)
                        _mg_i = ps.occ_merge_coord.merged_site_indices if ps.occ_merge_coord is not None else frozenset()
                        _cell_is_const = all(
                            (not isinstance(snode.node_params.get(ck), ParamDef))
                            or (
                                snode.node_params[ck].expr is None
                                and int(snode.node_params[ck].id) not in _active_pid_set_ev
                            )
                            for ck in ("a", "b", "c", "al", "be", "ga")
                        )
                        _cell_c0 = None
                        if _cell_is_const:
                            with _with_doc_eval_env(doc, reserved={"X": 1.0, "X1": xp["bkg_x_min"], "X2": xp["bkg_x_max"]}):
                                _cell_c0 = _build_unit_cell_from_phase(
                                    snode, doc, sg=ps.sg, state={"X": 1.0}, rs_mm=173.0, rp_mm=173.0, lam_a=xctx.lam_a
                                )
                        _fast_site_plan: list[tuple[tuple[int | None, float], tuple[int | None, float], tuple[int | None, float], tuple[tuple[str, float], ...], float, Any, str]] | None = None
                        if _cell_c0 is not None and ps.rigid_coord is None and len(_sn_l) > 0:
                            _can_fast_sites = True
                            for _sn_f in _sn_l:
                                for _ak_f in ("x", "y", "z"):
                                    _pf = _sn_f.node_params.get(_ak_f)
                                    if isinstance(_pf, ParamDef) and _pf.expr is not None:
                                        _can_fast_sites = False
                                        break
                                if not _can_fast_sites:
                                    break
                                for _pf2 in doc.params.params_by_owner(_sn_f):
                                    if _pf2.keyword in ("occ", "beq", "u11", "u22", "u33", "u12", "u13", "u23") and (
                                        _pf2.expr is not None or int(_pf2.id) in _active_pid_set_ev
                                    ):
                                        _can_fast_sites = False
                                        break
                                if not _can_fast_sites:
                                    break
                            if _can_fast_sites:
                                with _with_doc_eval_env(doc, reserved={"X": 1.0, "X1": xp["bkg_x_min"], "X2": xp["bkg_x_max"]}):
                                    _base_sm = list(
                                        _extract_site_models(
                                            snode, doc, state={"X": 1.0}, cell=_cell_c0, rs_mm=173.0, rp_mm=173.0, lam_a=xctx.lam_a
                                        )
                                    )
                                if len(_base_sm) == len(_sn_l):
                                    _fsp: list[tuple[tuple[int | None, float], tuple[int | None, float], tuple[int | None, float], tuple[tuple[str, float], ...], float, Any, str]] = []
                                    for _sn_f, _sm_f in zip(_sn_l, _base_sm):
                                        _xyz_refs = []
                                        for _ak_i, _ak_f in enumerate(("x", "y", "z")):
                                            _pf = _sn_f.node_params.get(_ak_f)
                                            if isinstance(_pf, ParamDef) and int(_pf.id) in _active_pid_set_ev:
                                                _xyz_refs.append((int(_pf.id), float(_sm_f.xyz[_ak_i])))
                                            else:
                                                _xyz_refs.append((None, float(_sm_f.xyz[_ak_i])))
                                        _fsp.append((
                                            _xyz_refs[0], _xyz_refs[1], _xyz_refs[2],
                                            _sm_f.occupancies, _sm_f.beq, _sm_f.u6, _sm_f.label
                                        ))
                                    _fast_site_plan = _fsp
                        _pst = (_sn_l, _sl_l, _sb_l, _mg_i, _cell_is_const, _cell_c0, _fast_site_plan)
                        _phase_static_cache[ps.phase_idx] = _pst
                    site_nodes, _cached_site_labels, _cached_site_beqs, merged_idx, _cell_is_const, _cell_c0, _fast_site_plan = _pst

                    ev_ctx = build_scoped_eval_context(
                        doc,
                        id_vals,
                        scope_node=snode,
                        reserved={"X": 1.0, "X1": xp["bkg_x_min"], "X2": xp["bkg_x_max"], "Lam": xctx.lam_a},
                    )
                    if _fast_site_plan is not None and _cell_c0 is not None:
                        cell = _cell_c0
                        raw_sites = [
                            SiteModel(
                                xyz=(
                                    id_vals[_xr0[0]] if _xr0[0] is not None else _xr0[1],
                                    id_vals[_xr1[0]] if _xr1[0] is not None else _xr1[1],
                                    id_vals[_xr2[0]] if _xr2[0] is not None else _xr2[1],
                                ),
                                occupancies=_occ_f,
                                beq=_beq_f,
                                u6=_u6_f,
                                label=_lbl_f,
                            )
                            for _xr0, _xr1, _xr2, _occ_f, _beq_f, _u6_f, _lbl_f in _fast_site_plan
                        ]
                    else:
                        with _with_doc_eval_env(doc, reserved={"X": 1.0, "X1": xp["bkg_x_min"], "X2": xp["bkg_x_max"]}):
                            cell = (
                                _cell_c0
                                if _cell_c0 is not None
                                else _build_unit_cell_from_phase(
                                    snode, doc, sg=ps.sg, state={"X": 1.0}, rs_mm=173.0, rp_mm=173.0, lam_a=xctx.lam_a
                                )
                            )
                            if cell is None:
                                raise PdfError("Invalid unit cell in pdf_data str phase.")
                            raw_sites = list(
                                _extract_site_models(
                                    snode, doc, state={"X": 1.0}, cell=cell, rs_mm=173.0, rp_mm=173.0, lam_a=xctx.lam_a
                                )
                            )

                    site_labels = _cached_site_labels if len(site_nodes) == len(raw_sites) else [sm.label for sm in raw_sites]
                    site_beqs = _cached_site_beqs if len(site_nodes) == len(raw_sites) else []

                    if ps.rigid_coord is not None:
                        rpos = ps.rigid_coord.resolve_site_positions(ev_ctx, cell=cell)
                        new_sites: list[SiteModel] = []
                        for sm in raw_sites:
                            if sm.label in rpos:
                                xr = tuple(float(v) for v in rpos[sm.label])
                                new_sites.append(
                                    SiteModel(
                                        xyz=(xr[0], xr[1], xr[2]),
                                        occupancies=sm.occupancies,
                                        beq=sm.beq,
                                        u6=sm.u6,
                                        label=sm.label,
                                    )
                                )
                            else:
                                new_sites.append(sm)
                        raw_sites = new_sites

                    constrained: list[SiteModel] = []
                    for idx_s, sm in enumerate(raw_sites):
                        if idx_s in merged_idx:
                            constrained.append(sm)
                            continue
                        xyz_u = sm.xyz
                        cs = _constrain_site_cached(ps.sg, xyz_u, tol=1e-6)
                        xyz_p = (float(cs.xyz_projected[0]), float(cs.xyz_projected[1]), float(cs.xyz_projected[2]))
                        if xyz_p == xyz_u:
                            constrained.append(sm)
                        else:
                            constrained.append(
                                SiteModel(
                                    xyz=xyz_p,
                                    occupancies=sm.occupancies,
                                    beq=sm.beq,
                                    u6=sm.u6,
                                    label=sm.label,
                                )
                            )

                    if ps.occ_merge_coord is not None and len(constrained) == len(site_nodes):
                        coords_arr = np.array([sm.xyz for sm in constrained], dtype=np.float64)
                        occ_map = ps.occ_merge_coord.compute_occupancies(cell, coords_arr, eval_ctx=ev_ctx)
                        updated_c: list[SiteModel] = []
                        for s_i, sm in enumerate(constrained):
                            if s_i in occ_map and sm.occupancies:
                                ov = float(occ_map[s_i])
                                updated_c.append(
                                    SiteModel(
                                        xyz=sm.xyz,
                                        occupancies=tuple(
                                            (sp, ov if sp_i == 0 else orig_ov)
                                            for sp_i, (sp, orig_ov) in enumerate(sm.occupancies)
                                        ),
                                        beq=sm.beq,
                                        u6=sm.u6,
                                        label=sm.label,
                                    )
                                )
                            else:
                                updated_c.append(sm)
                        constrained = updated_c

                    sc_p = snode.node_params.get("scale")
                    sc_v = _eval_param_scalar_pdf(sc_p, doc, snode, ev_ctx) if sc_p is not None else 1.0
                    scale_f = float(sc_v) if sc_v is not None else 1.0

                    # pdf_zero (scalar or X-dependent)
                    if ps.pdf_zero_param is not None:
                        if ps.pdf_zero_param.expr is not None and _expr_references_var(ps.pdf_zero_param.expr, "X"):
                            z_vec = _eval_param_vec_pdf(ps.pdf_zero_param, doc, snode, ev_ctx, x_arr)
                            if z_vec is not None:
                                z_arr = z_vec
                            else:
                                z_arr = np.array(
                                    [
                                        float(_eval_param_scalar_pdf(ps.pdf_zero_param, doc, snode, ev_ctx, x_val=float(rv)) or 0.0)
                                        for rv in x_arr
                                    ],
                                    dtype=np.float64,
                                )
                        else:
                            zv = _eval_param_scalar_pdf(ps.pdf_zero_param, doc, snode, ev_ctx)
                            z_arr = float(zv) if zv is not None else 0.0
                    else:
                        z_arr = 0.0

                    # ymin_on_ymax
                    ymin_v = 1e-5
                    if ps.ymin_on_ymax_param is not None:
                        yv = _eval_param_scalar_pdf(ps.ymin_on_ymax_param, doc, snode, ev_ctx)
                        if yv is not None and yv > 0.0:
                            ymin_v = float(yv)

                    # scale_phase_X
                    scale_x_arr: float | np.ndarray = 1.0
                    if ps.corr_spec is not None and ps.corr_spec.scale_phase_x_params:
                        with _with_doc_eval_env(doc, reserved={"X": 1.0, "X1": xp["bkg_x_min"], "X2": xp["bkg_x_max"]}):
                            scale_x_arr = evaluate_phase_scale_x(
                                ps.corr_spec,
                                x_arr,
                                doc,
                                phase_node=snode,
                                xdd_node=xnode,
                                state={
                                    **xctx.state,
                                    **{
                                        p.name: id_vals[p.id]
                                        for p in doc.params.all_params
                                        if p.id in id_vals and p.name and p.expr is None
                                    },
                                },
                            )

                    # partial_when
                    partial_active = False
                    if ps.partial_1 or ps.partial_2:
                        if ps.partial_when is not None:
                            pw_v = _eval_param_scalar_pdf(ps.partial_when, doc, snode, ev_ctx)
                            partial_active = bool(pw_v is not None and pw_v != 0.0)
                        else:
                            partial_active = True

                    min_r_ref = (
                        _eval_param_scalar_pdf(ps.min_r_for_fwhm_param, doc, snode, ev_ctx)
                        if ps.min_r_for_fwhm_param is not None
                        else None
                    )
                    z_eval = z_arr[:eval_end] if (isinstance(z_arr, np.ndarray) and eval_end < int(x_arr.size)) else z_arr
                    scale_x_eval = (
                        scale_x_arr[:eval_end]
                        if (isinstance(scale_x_arr, np.ndarray) and eval_end < int(x_arr.size))
                        else scale_x_arr
                    )
                    gr_phase_eval = evaluate_pdf_gr(
                        x_eval,
                        cell,
                        ps.sg,
                        constrained,
                        scale=scale_f,
                        is_neutron=ps.is_neutron,
                        data_reg=self.data_reg,
                        pair_rules=ps.pair_rules,
                        site_beq_params=site_beqs,
                        site_labels=site_labels,
                        pdf_zero=z_eval,
                        scale_x=scale_x_eval,
                        ymin_on_ymax=ymin_v,
                        pdf_scale_simple=ps.pdf_scale_simple,
                        partial_1=ps.partial_1,
                        partial_2=ps.partial_2,
                        partial_active=partial_active,
                        convolute_nodes=ps.pdf_convolute_nodes,
                        doc=doc,
                        phase_node=snode,
                        eval_ctx=ev_ctx,
                        atom_overrides=ps.atom_overrides,
                        pair_cache=pair_caches[ps.phase_idx],
                        min_r_for_fwhm=min_r_ref,
                        single_unit_cell=ps.single_unit_cell,
                        inc_capture=(inc_capture if (inc_capture is not None and len(xdd_prep) == 1 and len(xdd_phase_specs[x_idx]) == 1) else None),
                        unmerged_sites=merged_idx,
                    )
                    if eval_end < int(x_arr.size):
                        gr_phase = np.zeros_like(x_arr, dtype=np.float64)
                        gr_phase[:eval_end] = gr_phase_eval
                        if inc_capture is not None:
                            inc_capture["_clipped"] = True
                        if inc_capture is not None and len(xdd_prep) == 1 and len(xdd_phase_specs[x_idx]) == 1:
                            inc_capture["fit_mask_eval"] = fit_mask_x[:eval_end]
                    else:
                        gr_phase = gr_phase_eval
                        if inc_capture is not None and len(xdd_prep) == 1 and len(xdd_phase_specs[x_idx]) == 1:
                            inc_capture["fit_mask_eval"] = fit_mask_x
                    pcurves.append(gr_phase)
                    y_tot += gr_phase
                    phase_geom_out.append((cell, tuple(constrained)))

                y_calc_all.append(y_tot)
                bkg_all.append(bkg_v)
                pcurves_all.append(pcurves)
            return y_calc_all, bkg_all, pcurves_all, phase_geom_out

        _last_pdf_snap: list[Any] = [None]

        def _residual_fn(theta: np.ndarray) -> np.ndarray:
            inc_auto: dict[str, Any] = {}
            y_calc_all, bkg_all, pcurves_all, phase_geom_out = _evaluate_all(theta, inc_capture=inc_auto)
            if inc_auto:
                _last_pdf_snap[0] = (
                    np.asarray(theta, dtype=np.float64).tobytes(),
                    y_calc_all,
                    bkg_all,
                    pcurves_all,
                    phase_geom_out,
                    inc_auto,
                )
            else:
                _last_pdf_snap[0] = None
            parts: list[np.ndarray] = []
            for xp, yc in zip(xdd_prep, y_calc_all):
                yc_fit = yc[xp["fit_mask"]]
                parts.append(xp["y_fit"] - yc_fit)
            return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)

        w_fit_all = np.concatenate([xp["w_fit"] for xp in xdd_prep])
        y_fit_all = np.concatenate([xp["y_fit"] for xp in xdd_prep])

        def _eval_weights_fn() -> np.ndarray:
            return w_fit_all

        def _eval_yobs_fn() -> np.ndarray:
            return y_fit_all

        def _eval_bkg_fn(theta: np.ndarray | None = None) -> np.ndarray:
            id_vals = _theta_to_id_values(theta if theta is not None else theta0)
            b_parts: list[np.ndarray] = []
            for xp in xdd_prep:
                bv = _eval_xdd_bkg(
                    xp["x"],
                    xp["xnode"],
                    xp["xctx"],
                    id_vals,
                    xp["bkg_x_min"],
                    xp["bkg_x_max"],
                )
                b_parts.append(bv[xp["fit_mask"]])
            return np.concatenate(b_parts) if b_parts else np.zeros(0, dtype=np.float64)

        theta0 = np.array([float(sp.value) for sp in active_specs], dtype=np.float64)

        _pdf_eval_jac_fn: Callable[[np.ndarray], np.ndarray] | None = None
        _dom_pdf = get_native_domain()
        if (
            _dom_pdf is not None
            and len(xdd_prep) == 1
            and len(xdd_phase_specs[0]) == 1
            and not xdd_phase_specs[0][0].single_unit_cell
        ):
            _ps_only = xdd_phase_specs[0][0]
            _snode_only = _ps_only.str_node
            _site_nodes_only = [ch for ch in _snode_only.children if isinstance(ch, SiteNode)]
            _snode_idx_by_id = {id(sn): idx_s for idx_s, sn in enumerate(_site_nodes_only)}
            _merged_idx_set = (
                frozenset(_ps_only.occ_merge_coord.merged_site_indices)
                if _ps_only.occ_merge_coord is not None
                else frozenset()
            )
            _rigid_site_labels: set[str] = set()
            _rigid_ref_names: set[str] = set()
            _rigid_ref_ids: set[int] = set()
            if _ps_only.rigid_coord is not None:
                for _rm in getattr(_ps_only.rigid_coord, "models", ()):
                    _rigid_site_labels.update(getattr(_rm, "site_names", ()))
                    for _rop in getattr(_rm, "ops", ()):
                        for _rslot in getattr(_rop, "slots", ()):
                            _rpd = getattr(_rslot, "param_def", None)
                            if _rpd is not None and _rpd.id is not None:
                                _rigid_ref_ids.add(int(_rpd.id))
                            if _rpd is not None and _rpd.name:
                                _rigid_ref_names.add(str(_rpd.name))
                            _rexpr = getattr(_rslot, "expr", None)
                            if _rexpr is not None:
                                _rigid_ref_names.update(_expr_refs(_rexpr))
                        for _lat in getattr(_rop, "z_rows", ()):
                            for _attr_nm in dir(_lat):
                                _val_a = getattr(_lat, _attr_nm, None)
                                _rpd2 = getattr(_val_a, "param_def", None)
                                if _rpd2 is not None and _rpd2.id is not None:
                                    _rigid_ref_ids.add(int(_rpd2.id))
                                if _rpd2 is not None and _rpd2.name:
                                    _rigid_ref_names.add(str(_rpd2.name))
                                _rexpr2 = getattr(_val_a, "expr", None)
                                if _rexpr2 is not None:
                                    _rigid_ref_names.update(_expr_refs(_rexpr2))

            def _has_rigid_owner(node_o: Any) -> bool:
                cur_n = node_o
                while cur_n is not None:
                    if isinstance(cur_n, RigidNode):
                        return True
                    if isinstance(cur_n, StrNode):
                        break
                    cur_n = getattr(cur_n, "parent", None)
                return False

            _referenced_names: set[str] = set()
            _non_rigid_ref_names: set[str] = set()
            for _pd in doc.params.all_params:
                if _pd.expr is not None:
                    _refs = _expr_refs(_pd.expr)
                    _referenced_names.update(_refs)
                    if not _has_rigid_owner(_pd.owner_node) and not (
                        getattr(_pd.owner_node, "site_name", None) in _rigid_site_labels
                        and _pd.keyword in ("x", "y", "z")
                    ):
                        _non_rigid_ref_names.update(_refs)
            for _pd_nc in doc.params.all_params:
                if _pd_nc.expr is None and _pd_nc.keyword in ("a", "b", "c", "al", "be", "ga", "scale", "occ", "beq"):
                    if _pd_nc.name:
                        _non_rigid_ref_names.add(_pd_nc.name)

            _fast_site_cols: dict[int, tuple[int, int]] = {}
            _fast_occ_cols: dict[int, int] = {}
            _fast_beq_cols: dict[int, int] = {}
            _rigid_cols: set[int] = set()
            _scale_col_idx: int | None = None
            _scale_x_cols: list[int] = []
            _sc_p_only = _snode_only.node_params.get("scale")
            _ax_map = {"x": 0, "y": 1, "z": 2}

            _sx_only_pids: set[int] = set()
            _sx_only_names: set[str] = set()
            if _ps_only.corr_spec is not None and _ps_only.corr_spec.scale_phase_x_params:
                _fns_sx = doc.functions if doc is not None else {}
                _non_sx_pids: set[int] = set()
                _non_sx_names: set[str] = set()

                def _mark_non_sx_param(p_obj: Any) -> None:
                    if not isinstance(p_obj, ParamDef):
                        return
                    if p_obj.id is not None:
                        _non_sx_pids.add(int(p_obj.id))
                    if p_obj.name and not p_obj.is_anonymous and not p_obj.is_local:
                        _non_sx_names.add(p_obj.name)
                    if p_obj.expr is not None:
                        _non_sx_names.update(p_obj.expr.referenced_params(_fns_sx))

                _xnode_only = xdd_prep[0]["xnode"]
                for _pd_sx in doc.params.all_params:
                    _ow_sx = _pd_sx.owner_node
                    if _ow_sx is None:
                        continue
                    if _pd_sx.keyword in ("scale_phase_X", "prm", "local"):
                        continue
                    _mark_non_sx_param(_pd_sx)
                if restraint_sys is not None:
                    for _rt_t in getattr(restraint_sys, "objective_terms", ()):
                        _re_t = getattr(_rt_t, "expr", None)
                        if _re_t is not None:
                            _non_sx_names.update(_expr_refs(_re_t))
                for _sx_ch in _snode_only.iter_subtree():
                    for _ak_sx in ("equation", "eqn", "expr"):
                        _av_sx = getattr(_sx_ch, _ak_sx, None)
                        if _av_sx is not None and hasattr(_av_sx, "referenced_params"):
                            _non_sx_names.update(_expr_refs(_av_sx))
                _changed_sx = True
                while _changed_sx:
                    _changed_sx = False
                    for _rn_sx in list(_non_sx_names):
                        _pd_lk = doc._lookup_param_in_scope(_rn_sx, _snode_only) or doc._lookup_param_in_scope(_rn_sx, _xnode_only)
                        if isinstance(_pd_lk, ParamDef):
                            _prev_cnt = len(_non_sx_pids) + len(_non_sx_names)
                            _mark_non_sx_param(_pd_lk)
                            if len(_non_sx_pids) + len(_non_sx_names) != _prev_cnt:
                                _changed_sx = True
                # Also propagate through all expression-bearing params not solely serving scale_phase_X
                for _pd_sx2 in _ps_only.corr_spec.scale_phase_x_params:
                    if isinstance(_pd_sx2, ParamDef):
                        if _pd_sx2.id is not None:
                            _sx_only_pids.add(int(_pd_sx2.id))
                        if _pd_sx2.name:
                            _sx_only_names.add(_pd_sx2.name)
                        if _pd_sx2.expr is not None:
                            _sx_only_names.update(_pd_sx2.expr.referenced_params(_fns_sx))
                for _sx_nm in list(_sx_only_names):
                    _pd_lk2 = doc._lookup_param_in_scope(_sx_nm, _snode_only) or doc._lookup_param_in_scope(_sx_nm, _xnode_only)
                    if isinstance(_pd_lk2, ParamDef):
                        if _pd_lk2.id is not None:
                            _sx_only_pids.add(int(_pd_lk2.id))
                        if _pd_lk2.expr is not None:
                            _sx_only_names.update(_pd_lk2.expr.referenced_params(_fns_sx))
                _sx_only_pids -= _non_sx_pids
                _sx_only_names -= _non_sx_names

            for _j_sp, _sp in enumerate(active_specs):
                if _sp.param_def is None:
                    continue
                if _ps_only.rigid_coord is not None:
                    _is_rigid_owner = _has_rigid_owner(_sp.param_def.owner_node)
                    _is_rigid_ref = (
                        (_sp.param_def.id in _rigid_ref_ids)
                        or (bool(_sp.name) and _sp.name in _rigid_ref_names)
                    )
                    if (_is_rigid_owner or _is_rigid_ref) and not (
                        _sp.name and _sp.name in _non_rigid_ref_names
                    ):
                        _rigid_cols.add(_j_sp)
                        continue
                if (
                    (_sp.param_def.id is not None and int(_sp.param_def.id) in _sx_only_pids)
                    or (_sp.name and _sp.name in _sx_only_names)
                ):
                    _scale_x_cols.append(_j_sp)
                    continue
                if _sp.name and _sp.name in _referenced_names:
                    continue
                if (
                    _sp.keyword == "scale"
                    and _sc_p_only is not None
                    and id(_sp.param_def) == id(_sc_p_only)
                ):
                    _scale_col_idx = _j_sp
                    continue
                if _sp.param_def.expr is None:
                    _ow = _sp.param_def.owner_node
                    if _ow is not None and id(_ow) in _snode_idx_by_id:
                        _si_t = _snode_idx_by_id[id(_ow)]
                        _sn_t = _site_nodes_only[_si_t]
                        if _sp.keyword in _ax_map:
                            if (
                                _sn_t.site_name not in _rigid_site_labels
                                and all(
                                    _sn_t.node_params.get(_ak) is None or _sn_t.node_params.get(_ak).expr is None
                                    for _ak in ("x", "y", "z")
                                )
                            ):
                                _fast_site_cols[_j_sp] = (_si_t, _ax_map[_sp.keyword])
                        elif _sp.keyword == "occ" and _si_t not in _merged_idx_set:
                            _fast_occ_cols[_j_sp] = _si_t
                        elif _sp.keyword == "beq":
                            _fast_beq_cols[_j_sp] = _si_t

            if _fast_site_cols or _fast_occ_cols or _fast_beq_cols or _rigid_cols or _scale_col_idx is not None or _scale_x_cols:
                from crystra.solver.problem import _is_special_coord_val

                def _apply_conv_and_scale(
                    d_acc_1d: np.ndarray,
                    *,
                    pos_ev: np.ndarray,
                    safe_r_ev: np.ndarray,
                    inv_sort: np.ndarray | None,
                    conv_k: dict[str, Any] | None,
                    r_arr0: np.ndarray,
                    pdf_scale_simple_b: bool,
                    dx_simple_v: float,
                    denom_bb: float,
                    scale_v: float,
                    scale_x_arr: np.ndarray | float,
                    fit_mask0: np.ndarray,
                ) -> np.ndarray:
                    d_acc = d_acc_1d if inv_sort is None else d_acc_1d[inv_sort]
                    d_peak = np.where(pos_ev, d_acc / safe_r_ev, 0.0)
                    if conv_k is not None:
                        r_ext_k = conv_k["r_ext"]
                        y_ext_k = d_peak
                        for op_idx_k, (ks_k, w_norm_k, k_hi_k) in enumerate(conv_k["ops"]):
                            m_len_k = y_ext_k.size
                            if ks_k.size <= 128:
                                y_new_k = np.zeros_like(y_ext_k)
                                for k_int, wk in zip(ks_k.tolist(), w_norm_k.tolist()):
                                    if k_int == 0:
                                        y_new_k += wk * y_ext_k
                                    elif k_int > 0 and k_int < m_len_k:
                                        y_new_k[: m_len_k - k_int] += wk * y_ext_k[k_int:]
                                    elif k_int < 0 and (-k_int) < m_len_k:
                                        sh = -k_int
                                        y_new_k[sh:] += wk * y_ext_k[: m_len_k - sh]
                                y_ext_k = y_new_k
                            else:
                                w_len_k = w_norm_k.size
                                full_len_k = m_len_k + w_len_k - 1
                                fft_cache_k = conv_k.setdefault("_w_fft_cache", {})
                                ck_fft = (op_idx_k, full_len_k)
                                cached_fft_k = fft_cache_k.get(ck_fft)
                                if cached_fft_k is None:
                                    n_fft_k = 1 << (full_len_k - 1).bit_length()
                                    w_fft_k = np.fft.rfft(w_norm_k[::-1], n=n_fft_k)
                                    cached_fft_k = (n_fft_k, w_fft_k)
                                    fft_cache_k[ck_fft] = cached_fft_k
                                n_fft_k, w_fft_k = cached_fft_k
                                full_k = np.fft.irfft(np.fft.rfft(y_ext_k, n=n_fft_k) * w_fft_k, n=n_fft_k)[:full_len_k]
                                st_k = int(k_hi_k)
                                en_k = st_k + m_len_k
                                if st_k < 0 or en_k > full_k.size:
                                    y_new_k = np.zeros_like(y_ext_k)
                                    sl_k = max(0, st_k)
                                    sh_k = min(full_k.size, en_k)
                                    dl_k = sl_k - st_k
                                    if sh_k > sl_k:
                                        y_new_k[dl_k : dl_k + (sh_k - sl_k)] = full_k[sl_k:sh_k]
                                    y_ext_k = y_new_k
                                else:
                                    y_ext_k = np.ascontiguousarray(full_k[st_k:en_k], dtype=np.float64)
                        d_peak = np.interp(r_arr0, r_ext_k, y_ext_k, left=0.0, right=0.0)
                    if pdf_scale_simple_b:
                        d_gr = np.where(r_arr0 > 0.0, d_peak * (dx_simple_v * denom_bb), 0.0)
                    else:
                        d_gr = np.where(r_arr0 > 0.0, d_peak, 0.0)
                    return (scale_v * scale_x_arr * d_gr)[fit_mask0]

                def _pdf_eval_jacobian(th: np.ndarray) -> np.ndarray:
                    th_b = np.asarray(th, dtype=np.float64).tobytes()
                    snap = _last_pdf_snap[0]
                    if snap is not None and snap[0] == th_b:
                        y_calc_all, _, pcurves_all, phase_geom0, inc = snap[1], snap[2], snap[3], snap[4], snap[5]
                        _theta_to_id_values(th)
                    else:
                        inc = {}
                        y_calc_all, _, pcurves_all, phase_geom0 = _evaluate_all(th, inc_capture=inc)
                    xp0 = xdd_prep[0]
                    fit_mask0 = xp0["fit_mask"]
                    fit_mask_ev = inc.get("fit_mask_eval", fit_mask0)
                    base_r = xp0["y_fit"] - y_calc_all[0][fit_mask0]
                    m_pts = int(base_r.size)
                    p_cnt = len(active_specs)
                    jac = np.zeros((m_pts, p_cnt), dtype=np.float64)

                    can_inc = (
                        "geom_meta" in inc
                        and "peak_meta" in inc
                        and "pair_arrays" in inc
                        and "sigma_native_args" in inc
                        and len(inc["sites"]) == len(_site_nodes_only)
                    )

                    done_cols: set[int] = set()
                    if can_inc:
                        gm = inc["geom_meta"]
                        def _cf64(a: Any) -> np.ndarray:
                            return a if (isinstance(a, np.ndarray) and a.dtype == np.float64 and a.flags.c_contiguous) else np.ascontiguousarray(a, dtype=np.float64)
                        def _ci64(a: Any) -> np.ndarray:
                            return a if (isinstance(a, np.ndarray) and a.dtype == np.int64 and a.flags.c_contiguous) else np.ascontiguousarray(a, dtype=np.int64)
                        xyz_mat0 = _cf64(gm["xyz_mat"])
                        b_vec0 = _cf64(gm["b_vec"])
                        sidx_vec0 = _ci64(gm["sidx_vec"])
                        op_vec0 = _ci64(gm["op_vec"])
                        L_chol = _cf64(gm["L_chol"])
                        all_sh = _cf64(gm["all_sh"])
                        _z_sh_raw = gm["is_zero_sh"]
                        is_zero_sh = _z_sh_raw if (isinstance(_z_sh_raw, np.ndarray) and _z_sh_raw.dtype == np.bool_ and _z_sh_raw.flags.c_contiguous) else np.ascontiguousarray(_z_sh_raw, dtype=bool)
                        r2_max = float(gm["r2_max"])
                        r_all = gm["r_all"]
                        t_all = gm["t_all"]

                        r_ev, pos_ev, r_sorted_c, inv_sort, sig_min_e, sig_max_e, dr_f_e, n_sb_e, n_f_e, denom_bb = inc["peak_meta"]
                        dr_f_jac = float(dr_f_e)
                        n_sb_jac = int(n_sb_e)
                        n_f_jac = int(n_f_e)
                        r_ij_m, sigma_ij_m, w_bb_m, si_m, sj_m, eq0_m = inc["pair_arrays"]
                        sig_args = inc["sigma_native_args"]
                        _sig_lut_inc = inc.get("sig_lut_const")
                        def _get_sigma_ij_m() -> np.ndarray:
                            nonlocal sigma_ij_m
                            if sigma_ij_m.size == 0 and r_ij_m.size > 0:
                                if _sig_lut_inc is not None:
                                    sigma_ij_m = np.ascontiguousarray(_sig_lut_inc[si_m, sj_m], dtype=np.float64)
                                else:
                                    _dom_s = get_native_domain()
                                    if _dom_s is not None and hasattr(_dom_s, "compute_pdf_sigma_native"):
                                        sigma_ij_m = _dom_s.compute_pdf_sigma_native(
                                            np.ascontiguousarray(r_ij_m, dtype=np.float64),
                                            np.ascontiguousarray(si_m, dtype=np.int64),
                                            np.ascontiguousarray(sj_m, dtype=np.int64),
                                            np.ascontiguousarray(eq0_m, dtype=np.uint8),
                                            *sig_args,
                                        )
                            return sigma_ij_m
                        conv_k = inc["conv_kernels"]
                        stream_meta = inc.get("stream_meta")
                        stream_shift = inc.get("stream_shift")
                        scale_v = float(inc["scale"])
                        scale_x_arr = inc["scale_x_arr"]
                        pdf_scale_simple_b = bool(inc["pdf_scale_simple"])
                        dx_simple_v = float(inc["dx_simple"])
                        sg_obj = inc["sg"]
                        sites_cur = inc["sites"]
                        r_arr0 = inc["r_arr"]
                        peak_vals0 = inc.get("peak_vals")
                        site_meta0 = inc.get("site_meta")
                        n_p0 = float(inc.get("n_p", 0.0))
                        b_mean0 = float(inc.get("b_mean", 0.0))
                        rho_0_0 = float(inc.get("rho_0", 0.0))
                        vol_0 = float(inc.get("vol", 0.0))
                        baseline_frac0 = float(inc.get("baseline_frac", 1.0))
                        site_beq_is_x0 = inc.get("site_beq_is_x", ())
                        is_p1_sg = len(sg_obj.ops) == 1
                        safe_r_ev = np.where(pos_ev, r_ev, 1.0)
                        n_sites_c = len(sites_cur)

                        _p0_pair_cache = pair_caches[0] if pair_caches else None
                        _rbs_cache = xp0.setdefault("_rows_by_site_cache", {})
                        p_act = bool(inc["partial_active"])
                        p_mode = 0
                        _pm_hit = _rbs_cache.get("_partial_masks")
                        if _pm_hit is not None and _pm_hit[0] == (p_act, inc.get("partial_1"), inc.get("partial_2"), tuple(inc.get("labels_eff", ())), n_sites_c):
                            p_mode, p_m1_u8, p_m2_u8 = _pm_hit[1]
                        else:
                            p_m1_u8 = np.ones(n_sites_c, dtype=np.uint8)
                            p_m2_u8 = np.ones(n_sites_c, dtype=np.uint8)
                            if p_act:
                                p1_s = inc["partial_1"]
                                p2_s = inc["partial_2"]
                                lbls_s = inc["labels_eff"]
                                sp_lists = []
                                for idx_l, sm_l in enumerate(sites_cur):
                                    sl = [lbls_s[idx_l]]
                                    for sp_l, _ in sm_l.occupancies:
                                        sl.append(sp_l)
                                    sp_lists.append(sl)
                                m1_p = np.array([any(match_site_pattern(t, p1_s) for t in sl) if p1_s else True for sl in sp_lists], dtype=bool)
                                m2_p = np.array([any(match_site_pattern(t, p2_s) for t in sl) if p2_s else True for sl in sp_lists], dtype=bool)
                                if p1_s and p2_s:
                                    p_mode = 2
                                    p_m1_u8 = np.ascontiguousarray(m1_p, dtype=np.uint8)
                                    p_m2_u8 = np.ascontiguousarray(m2_p, dtype=np.uint8)
                                elif p1_s:
                                    p_mode = 1
                                    p_m1_u8 = np.ascontiguousarray(m1_p, dtype=np.uint8)
                                elif p2_s:
                                    p_mode = 1
                                    p_m1_u8 = np.ascontiguousarray(m2_p, dtype=np.uint8)
                            _rbs_cache["_partial_masks"] = (
                                (p_act, inc.get("partial_1"), inc.get("partial_2"), tuple(inc.get("labels_eff", ())), n_sites_c),
                                (p_mode, p_m1_u8, p_m2_u8),
                            )
                        _rbs_hit = _rbs_cache.get("exact")
                        if _rbs_hit is not None and _rbs_hit[0] is sidx_vec0:
                            rows_by_site = _rbs_hit[1]
                            rt_by_site = _rbs_hit[2]
                        else:
                            rows_by_site = [np.flatnonzero(sidx_vec0 == s_i) for s_i in range(n_sites_c)]
                            rt_by_site = [
                                (
                                    np.ascontiguousarray(r_all[op_vec0[ra]], dtype=np.float64),
                                    np.ascontiguousarray(t_all[op_vec0[ra]], dtype=np.float64),
                                )
                                if ra.size > 0
                                else (np.empty((0, 3, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64))
                                for ra in rows_by_site
                            ]
                            _rbs_cache["exact"] = (sidx_vec0, rows_by_site, rt_by_site)
                        site_idx_by_label = inc.get("site_idx_by_label")
                        if site_idx_by_label is None:
                            site_idx_by_label = {lbl: idx_l for idx_l, lbl in enumerate(inc["labels_eff"])}

                        # 1) Scale analytic column + collect batched coordinate perturbation columns
                        batch_cols: list[tuple[int, float]] = []
                        col_mod_offs = [0]
                        col_mod_atoms_list: list[np.ndarray] = []
                        col_mod_xyz_list: list[np.ndarray] = []
                        col_site_offs = [0]
                        col_site_ids_list: list[int] = []
                        col_occ_meta: list[tuple[np.ndarray, float, float] | None] = []
                        has_occ_merge_col = False

                        cell0 = phase_geom0[0][0] if phase_geom0 else None
                        _need_om_ctx = False
                        if _ps_only.occ_merge_coord is not None:
                            _om_plan_c = getattr(_ps_only.occ_merge_coord, "_disjoint_fast_plan", None)
                            _om_const_r = getattr(_ps_only.occ_merge_coord, "_disjoint_const_radii_arr", None)
                            if _om_plan_c is None or not _om_plan_c[4] or _om_const_r is None:
                                _need_om_ctx = True
                        id_vals0_c = _theta_to_id_values(th) if (_need_om_ctx or _rigid_cols) else {}
                        ev_ctx_shared0 = (
                            build_scoped_eval_context(
                                doc,
                                id_vals0_c,
                                scope_node=_snode_only,
                                reserved={"X": 1.0, "X1": xp0["bkg_x_min"], "X2": xp0["bkg_x_max"], "Lam": xp0["xctx"].lam_a},
                            )
                            if (_need_om_ctx or _rigid_cols)
                            else None
                        )
                        om_ev_ctx0 = ev_ctx_shared0 if _ps_only.occ_merge_coord is not None else None
                        coords0_om = (
                            np.array([sm.xyz for sm in sites_cur], dtype=np.float64)
                            if _ps_only.occ_merge_coord is not None
                            else np.zeros((0, 3), dtype=np.float64)
                        )
                        occ0_om = (
                            [float(sm.occupancies[0][1]) if sm.occupancies else 0.0 for sm in sites_cur]
                            if _ps_only.occ_merge_coord is not None
                            else []
                        )
                        st_rows_by_site: list[np.ndarray] | None = None
                        if stream_meta is not None:
                            st_si_m = stream_meta[3]
                            _strbs_hit = _rbs_cache.get("stream")
                            if _strbs_hit is not None and _strbs_hit[0] is st_si_m:
                                st_rows_by_site = _strbs_hit[1]
                            else:
                                st_rows_by_site = [np.flatnonzero(st_si_m == s_i) for s_i in range(n_sites_c)]
                                _rbs_cache["stream"] = (st_si_m, st_rows_by_site)

                        def _orbits_equal_pdf(cs_a: Any, cs_b: Any) -> bool:
                            oa = np.asarray(cs_a.orbit, dtype=np.float64) % 1.0
                            ob = np.asarray(cs_b.orbit, dtype=np.float64) % 1.0
                            if oa.shape != ob.shape:
                                return False
                            sa = sorted(tuple(float(v) for v in np.round(row, 8)) for row in oa)
                            sb = sorted(tuple(float(v) for v in np.round(row, 8)) for row in ob)
                            return sa == sb

                        _om_single_site_groups: set[int] = set()
                        if _ps_only.occ_merge_coord is not None:
                            _cached_ssg = getattr(_ps_only.occ_merge_coord, "_pdf_single_site_groups", None)
                            if _cached_ssg is not None:
                                _om_single_site_groups = _cached_ssg
                            elif hasattr(_ps_only.occ_merge_coord, "_rules_disjoint"):
                                if _ps_only.occ_merge_coord._rules_disjoint():
                                    _plan_om = getattr(_ps_only.occ_merge_coord, "_disjoint_fast_plan", None)
                                    if _plan_om is not None:
                                        _grp_om, _s2g_om = _plan_om[1], _plan_om[5]
                                        for _sk_om, _gi_om in _s2g_om.items():
                                            if len(_grp_om[_gi_om]) == 1:
                                                _om_single_site_groups.add(int(_sk_om))
                                try:
                                    setattr(_ps_only.occ_merge_coord, "_pdf_single_site_groups", _om_single_site_groups)
                                except Exception:
                                    pass
                        _om_col_cache: dict[tuple[int, tuple[float, float, float]], tuple[np.ndarray, float, float] | str | None] = {}
                        _om_single_occ_cache: dict[tuple[int, Any, tuple[float, float, float]], float] | None = None
                        _cell0_om_key: Any = None
                        if _ps_only.occ_merge_coord is not None and not _need_om_ctx and cell0 is not None:
                            _om_single_occ_cache = _rbs_cache.setdefault("_om_single_occ_cache", {})
                            if len(_om_single_occ_cache) > 4096:
                                _om_single_occ_cache.clear()
                            _cell0_om_key = (
                                float(cell0.a), float(cell0.b), float(cell0.c),
                                float(cell0.al), float(cell0.be), float(cell0.ga),
                            )

                        def _eval_om_col_meta(
                            updated_sites: dict[int, tuple[float, float, float]]
                        ) -> tuple[np.ndarray, float, float] | str | None:
                            if _ps_only.occ_merge_coord is None or cell0 is None or site_meta0 is None:
                                return None
                            if not any(s_k in _merged_idx_set for s_k in updated_sites):
                                return "UNCHANGED"
                            _single_key: tuple[int, tuple[float, float, float]] | None = None
                            if len(updated_sites) == 1:
                                _sk0, _xyz0 = next(iter(updated_sites.items()))
                                if _sk0 in _om_single_site_groups:
                                    _single_key = (int(_sk0), (float(_xyz0[0]), float(_xyz0[1]), float(_xyz0[2])))
                                    if _single_key in _om_col_cache:
                                        return _om_col_cache[_single_key]
                                    if _om_single_occ_cache is not None:
                                        _s_occ_key = (int(_sk0), _cell0_om_key, _single_key[1])
                                        _hit_ov = _om_single_occ_cache.get(_s_occ_key)
                                        if _hit_ov is not None:
                                            _ov_0_s = occ0_om[_sk0]
                                            if abs(_hit_ov - _ov_0_s) <= 1e-14:
                                                _om_col_cache[_single_key] = "UNCHANGED"
                                                return "UNCHANGED"
                            coords_p = coords0_om.copy()
                            for s_k, xyz_k in updated_sites.items():
                                coords_p[s_k] = xyz_k
                            om_coord = _ps_only.occ_merge_coord
                            if hasattr(om_coord, "compute_occupancies_subset"):
                                occ_p = om_coord.compute_occupancies_subset(
                                    cell0, coords_p, list(updated_sites.keys()), eval_ctx=om_ev_ctx0
                                )
                            else:
                                occ_p = om_coord.compute_occupancies(cell0, coords_p, eval_ctx=om_ev_ctx0)
                            if _single_key is not None and _om_single_occ_cache is not None and _single_key[0] in occ_p:
                                _om_single_occ_cache[(int(_single_key[0]), _cell0_om_key, _single_key[1])] = float(occ_p[_single_key[0]])
                            ratios = np.ones(n_sites_c, dtype=np.float64)
                            n_p_p = float(n_p0)
                            sum_b_p = float(n_p0 * b_mean0)
                            any_chg = False
                            for s_k, ov_p in occ_p.items():
                                if s_k >= n_sites_c or len(sites_cur[s_k].occupancies) != 1:
                                    if _single_key is not None:
                                        _om_col_cache[_single_key] = None
                                    return None
                                ov_0 = occ0_om[s_k]
                                if abs(float(ov_p) - ov_0) > 1e-14:
                                    any_chg = True
                                    r_k = float(ov_p) / max(ov_0, 1e-30)
                                    ratios[s_k] = r_k
                                    mult_k = float(rows_by_site[s_k].size)
                                    n_p_p += mult_k * (float(ov_p) - ov_0)
                                    sum_b_p += mult_k * float(site_meta0[s_k][1]) * (r_k - 1.0)
                            if not any_chg:
                                if _single_key is not None:
                                    _om_col_cache[_single_key] = "UNCHANGED"
                                return "UNCHANGED"
                            if n_p_p <= 0.0 or abs(sum_b_p) <= 1e-12 or vol_0 <= 0.0:
                                if _single_key is not None:
                                    _om_col_cache[_single_key] = None
                                return None
                            b_mean_p = sum_b_p / n_p_p
                            denom_bb_p = n_p_p * (b_mean_p * b_mean_p)
                            rho_0_p = n_p_p / vol_0
                            res_om = (ratios, denom_bb_p, rho_0_p)
                            if _single_key is not None:
                                _om_col_cache[_single_key] = res_om
                            return res_om
                        base_rpos: dict[str, np.ndarray] | None = None
                        if _rigid_cols and _ps_only.rigid_coord is not None and cell0 is not None:
                            ev_ctx0 = ev_ctx_shared0
                            assert ev_ctx0 is not None
                            _ps_only.rigid_coord.apply_start_value_overrides(ev_ctx0)
                            base_rpos = _ps_only.rigid_coord.resolve_site_positions(ev_ctx0, cell=cell0)

                        _cs0_cache: dict[tuple[int, tuple[float, float, float], float], tuple[Any, float]] = _rbs_cache.setdefault("_cs0_persist_cache", {})
                        if len(_cs0_cache) > 2048:
                            _cs0_cache.clear()
                        _sg_non_id_rt: tuple[np.ndarray, np.ndarray] | None = None
                        if not is_p1_sg and len(sg_obj.ops) > 1:
                            _sgrt_hit = _rbs_cache.get("_sg_non_id_rt")
                            if _sgrt_hit is not None and _sgrt_hit[0] == sg_obj.hm_symbol and _sgrt_hit[1] == len(sg_obj.ops):
                                _sg_non_id_rt = _sgrt_hit[2]
                            else:
                                _eye3_s = np.eye(3, dtype=np.int64)
                                _r_ni = [op.R for op in sg_obj.ops if not (np.array_equal(op.R, _eye3_s) and np.all(np.abs(op.t) < 1e-12))]
                                _t_ni = [op.t for op in sg_obj.ops if not (np.array_equal(op.R, _eye3_s) and np.all(np.abs(op.t) < 1e-12))]
                                if _r_ni:
                                    _sg_non_id_rt = (np.stack(_r_ni, axis=0), np.stack(_t_ni, axis=0))
                                _rbs_cache["_sg_non_id_rt"] = (sg_obj.hm_symbol, len(sg_obj.ops), _sg_non_id_rt)

                        class _FastMultOnly:
                            __slots__ = ("multiplicity",)
                            def __init__(self, m: int) -> None:
                                self.multiplicity = m

                        _gen_cs0_obj = _FastMultOnly(len(sg_obj.ops))

                        def _get_cs0_and_min_sym(s_idx_c: int, xyz_c: tuple[float, float, float], tol_c: float) -> tuple[Any, float]:
                            _xyz_t = (float(xyz_c[0]), float(xyz_c[1]), float(xyz_c[2]))
                            _ck = (id(sg_obj), _xyz_t, tol_c)
                            _hit = _cs0_cache.get(_ck)
                            if _hit is not None:
                                return _hit
                            min_d_sym = 0.0
                            if _sg_non_id_rt is not None:
                                _xa = np.asarray(_xyz_t, dtype=np.float64)
                                _diffs_s = (_sg_non_id_rt[0] @ _xa + _sg_non_id_rt[1]) - _xa[None, :]
                                _diffs_s -= np.round(_diffs_s)
                                min_d_sym = float(np.min(np.max(np.abs(_diffs_s), axis=1)))
                                if min_d_sym > 2.5 * tol_c:
                                    _res_c = (_gen_cs0_obj, min_d_sym)
                                    _cs0_cache[_ck] = _res_c
                                    return _res_c
                            if s_idx_c in _merged_idx_set:
                                cs0_v: Any = _FastMultOnly(site_multiplicity(sg_obj, _xyz_t, tol=tol_c))
                            else:
                                cs0_v = _constrain_site_cached(sg_obj, _xyz_t, tol=tol_c)
                            _res_c = (cs0_v, min_d_sym if cs0_v.multiplicity == len(sg_obj.ops) else 0.0)
                            _cs0_cache[_ck] = _res_c
                            return _res_c

                        def _col_step(j_idx: int, sp_obj: ActiveParamSpec) -> tuple[float, float] | None:
                            h_s = sp_obj.del_step
                            th_v = float(th[j_idx])
                            if cfg.del_approx is not None and cfg.del_approx > 0.0:
                                h_s = float(cfg.del_approx) * max(1.0, abs(th_v))
                            else:
                                h_s = max(h_s, 1e-8 * max(1.0, abs(th_v)))
                            step_s = h_s
                            if math.isfinite(sp_obj.max_val) and th_v + step_s > sp_obj.max_val:
                                if not math.isfinite(sp_obj.min_val) or th_v - h_s >= sp_obj.min_val:
                                    step_s = -h_s
                                else:
                                    avail_hi = sp_obj.max_val - th_v
                                    avail_lo = th_v - sp_obj.min_val
                                    step_s = avail_hi if avail_hi >= avail_lo else -avail_lo
                                    if abs(step_s) < 1e-14:
                                        return None
                            return step_s, th_v

                        _p0_pair_cache = pair_caches[0] if pair_caches else None
                        _ssc_key = (id(r_ij_m), int(r_ij_m.size), n_sites_c)
                        site_slice_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
                        if _p0_pair_cache is not None:
                            _ssc_pair = _p0_pair_cache.get("_jac_site_slice_cache")
                            if _ssc_pair is not None and _ssc_pair[0] == _ssc_key:
                                site_slice_cache = _ssc_pair[1]
                            else:
                                site_slice_cache = {}
                                _p0_pair_cache["_jac_site_slice_cache"] = (_ssc_key, site_slice_cache)
                        else:
                            site_slice_cache = {}

                        def _get_site_slices(s_i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                            slc = site_slice_cache.get(s_i)
                            if slc is None:
                                ms = (si_m == s_i) | (sj_m == s_i)
                                _sig_cur = _get_sigma_ij_m()
                                slc = (
                                    np.ascontiguousarray(r_ij_m[ms], dtype=np.float64),
                                    np.ascontiguousarray(_sig_cur[ms], dtype=np.float64),
                                    np.ascontiguousarray(w_bb_m[ms], dtype=np.float64),
                                    np.ascontiguousarray(si_m[ms], dtype=np.int64),
                                    np.ascontiguousarray(sj_m[ms], dtype=np.int64),
                                    np.ascontiguousarray(eq0_m[ms], dtype=np.bool_).view(np.uint8),
                                )
                                site_slice_cache[s_i] = slc
                            return slc

                        _rigid_col_pos: dict[int, int] = {}
                        _rigid_jacs_0: dict[str, np.ndarray] | None = None
                        if (
                            _rigid_cols
                            and _ps_only.rigid_coord is not None
                            and cell0 is not None
                            and base_rpos is not None
                        ):
                            try:
                                _r_sorted_cols = sorted(_rigid_cols)
                                ev_ctx_r0 = ev_ctx_shared0
                                assert ev_ctx_r0 is not None
                                _ps_only.rigid_coord.apply_start_value_overrides(ev_ctx_r0)
                                _rpos_chk_0, _rigid_jacs_0 = _ps_only.rigid_coord.evaluate_all_with_jacobian(
                                    ev_ctx_r0,
                                    param_specs=[active_specs[jr] for jr in _r_sorted_cols],
                                    cell=cell0,
                                    doc=doc,
                                )
                                _rigid_col_pos = {jr: cp_r for cp_r, jr in enumerate(_r_sorted_cols)}
                            except Exception:
                                _rigid_jacs_0 = None
                                _rigid_col_pos = {}

                        for j, spec in enumerate(active_specs):
                            if j == _scale_col_idx and abs(scale_v) > 1e-30:
                                jac[:, j] = -(pcurves_all[0][0][fit_mask0] / scale_v)
                                done_cols.add(j)
                                continue

                            st_res = _col_step(j, spec)
                            if st_res is None:
                                done_cols.add(j)
                                continue
                            step, th_j = st_res

                            if j in _fast_site_cols:
                                s_i, ax_i = _fast_site_cols[j]
                                xyz0 = sites_cur[s_i].xyz
                                is_merged_si = s_i in _merged_idx_set
                                if (not is_merged_si or len(sites_cur[s_i].occupancies) == 1) and rows_by_site[s_i].size > 0 and (
                                    st_rows_by_site is None or len(st_rows_by_site[s_i]) == int(rows_by_site[s_i].size)
                                ):
                                    rows_a = rows_by_site[s_i]
                                    xyz_p_trial = [float(xyz0[0]), float(xyz0[1]), float(xyz0[2])]
                                    xyz_p_trial[ax_i] += step
                                    if is_p1_sg:
                                        xp_proj_tup = (float(xyz_p_trial[0]), float(xyz_p_trial[1]), float(xyz_p_trial[2]))
                                        mod_xyz = np.mod(xyz_p_trial, 1.0)[None, :]
                                        mult_ok = True
                                    else:
                                        tol_s_j = 1e-12 if is_merged_si else 1e-6
                                        cs_0, min_d_sym0 = _get_cs0_and_min_sym(s_i, xyz0, tol_s_j)
                                        if (
                                            cs_0.multiplicity == len(sg_obj.ops)
                                            and min_d_sym0 > 2.5 * abs(step) + 4.0 * tol_s_j
                                        ):
                                            mult_ok = True
                                            xp_proj = np.asarray(xyz_p_trial, dtype=np.float64)
                                            xp_proj_tup = (float(xp_proj[0]), float(xp_proj[1]), float(xp_proj[2]))
                                            r_sa, t_sa = rt_by_site[s_i]
                                            imgs_a = (r_sa @ xp_proj) + t_sa
                                            mod_xyz = imgs_a - np.floor(imgs_a)
                                        else:
                                            if is_merged_si:
                                                _mp_m = site_multiplicity(sg_obj, xyz_p_trial, tol=tol_s_j)
                                                mult_ok = (_mp_m == cs_0.multiplicity)
                                                cs_p = None
                                            else:
                                                cs_p = _constrain_site_cached(sg_obj, xyz_p_trial, tol=tol_s_j)
                                                mult_ok = (cs_p.multiplicity == cs_0.multiplicity)
                                            if mult_ok:
                                                xp_proj = (
                                                    np.asarray(xyz_p_trial, dtype=np.float64)
                                                    if is_merged_si
                                                    else np.asarray(cs_p.xyz_projected, dtype=np.float64)
                                                )
                                                xp_proj_tup = (float(xp_proj[0]), float(xp_proj[1]), float(xp_proj[2]))
                                                r_sa, t_sa = rt_by_site[s_i]
                                                imgs_a = (r_sa @ xp_proj) + t_sa
                                                mod_xyz = imgs_a - np.floor(imgs_a)
                                            else:
                                                if cs_p is None:
                                                    cs_p = _constrain_site_cached(sg_obj, xyz_p_trial, tol=tol_s_j)
                                                xyz_n_trial = [float(xyz0[0]), float(xyz0[1]), float(xyz0[2])]
                                                xyz_n_trial[ax_i] -= step
                                                cs_n = _constrain_site_cached(sg_obj, xyz_n_trial, tol=tol_s_j)
                                                if _orbits_equal_pdf(cs_p, cs_n):
                                                    if not is_merged_si:
                                                        jac[:, j] = 0.0
                                                        done_cols.add(j)
                                                        continue
                                                    if (
                                                        _ps_only.occ_merge_coord is not None
                                                        and cell0 is not None
                                                        and _is_special_coord_val(float(th[j]))
                                                    ):
                                                        coords_cp = coords0_om.copy()
                                                        coords_cn = coords0_om.copy()
                                                        coords_cp[s_i] = tuple(float(v) for v in cs_p.xyz_projected)
                                                        coords_cn[s_i] = tuple(float(v) for v in cs_n.xyz_projected)
                                                        occ_cp = _ps_only.occ_merge_coord.compute_occupancies(cell0, coords_cp, eval_ctx=om_ev_ctx0)
                                                        occ_cn = _ps_only.occ_merge_coord.compute_occupancies(cell0, coords_cn, eval_ctx=om_ev_ctx0)
                                                        if occ_cp.keys() == occ_cn.keys() and all(
                                                            abs(float(occ_cp[sk]) - float(occ_cn[sk])) <= 1e-13 for sk in occ_cp
                                                        ):
                                                            jac[:, j] = 0.0
                                                            done_cols.add(j)
                                                            continue
                                    if mult_ok:
                                        om_meta_col = _eval_om_col_meta({s_i: xp_proj_tup}) if is_merged_si else None
                                        if om_meta_col == "UNCHANGED":
                                            om_meta_col = None
                                        elif is_merged_si and _ps_only.occ_merge_coord is not None and om_meta_col is None:
                                            mult_ok = False
                                        if mult_ok:
                                            batch_cols.append((j, step))
                                            col_mod_atoms_list.append(rows_a)
                                            col_mod_xyz_list.append(np.ascontiguousarray(mod_xyz, dtype=np.float64))
                                            col_mod_offs.append(col_mod_offs[-1] + int(rows_a.size))
                                            col_site_ids_list.append(s_i)
                                            col_site_offs.append(col_site_offs[-1] + 1)
                                            col_occ_meta.append(om_meta_col)
                                            if om_meta_col is not None:
                                                has_occ_merge_col = True
                                            done_cols.add(j)
                                            continue

                            if (
                                j in _rigid_cols
                                and _ps_only.rigid_coord is not None
                                and cell0 is not None
                                and base_rpos is not None
                            ):
                                _rc_pos = _rigid_col_pos.get(j)
                                if _rigid_jacs_0 is not None and _rc_pos is not None:
                                    rpos_p: dict[str, np.ndarray] = {}
                                    for lbl_r, base_xyz_r in base_rpos.items():
                                        j_mat_r = _rigid_jacs_0.get(lbl_r)
                                        if j_mat_r is not None:
                                            d_xyz_r = j_mat_r[:, _rc_pos]
                                            if np.any(d_xyz_r != 0.0):
                                                rpos_p[lbl_r] = np.asarray(base_xyz_r, dtype=np.float64) + step * d_xyz_r
                                else:
                                    th_p_r = th.copy()
                                    th_p_r[j] = th_j + step
                                    id_vals_r = _theta_to_id_values(th_p_r)
                                    ev_ctx_r = build_scoped_eval_context(
                                        doc,
                                        id_vals_r,
                                        scope_node=_snode_only,
                                        reserved={"X": 1.0, "X1": xp0["bkg_x_min"], "X2": xp0["bkg_x_max"], "Lam": xp0["xctx"].lam_a},
                                    )
                                    _ps_only.rigid_coord.apply_start_value_overrides(ev_ctx_r)
                                    rpos_p = _ps_only.rigid_coord.resolve_site_positions(ev_ctx_r, cell=cell0)
                                m_atoms_l: list[np.ndarray] = []
                                m_xyz_l: list[np.ndarray] = []
                                m_sids_l: list[int] = []
                                updated_om_r: dict[int, tuple[float, float, float]] = {}
                                mult_ok_r = True
                                for lbl_r, new_xyz in rpos_p.items():
                                    s_i_r = site_idx_by_label.get(lbl_r)
                                    if s_i_r is None:
                                        continue
                                    old_xyz = base_rpos.get(lbl_r)
                                    if old_xyz is not None and np.allclose(new_xyz, old_xyz, atol=1e-14, rtol=0.0):
                                        continue
                                    rows_r = rows_by_site[s_i_r]
                                    if rows_r.size == 0:
                                        continue
                                    is_merged_sr = s_i_r in _merged_idx_set
                                    if is_p1_sg:
                                        mod_xyz_r = np.mod(new_xyz, 1.0)[None, :]
                                        xp_proj_tup_r = (float(new_xyz[0]), float(new_xyz[1]), float(new_xyz[2]))
                                    else:
                                        tol_sr = 1e-12 if is_merged_sr else 1e-6
                                        cs_0_r, min_d_sym_r = _get_cs0_and_min_sym(s_i_r, sites_cur[s_i_r].xyz, tol_sr)
                                        _step_r_norm = float(np.max(np.abs(np.asarray(new_xyz, dtype=np.float64) - np.asarray(sites_cur[s_i_r].xyz, dtype=np.float64))))
                                        if (
                                            cs_0_r.multiplicity == len(sg_obj.ops)
                                            and min_d_sym_r > 2.5 * _step_r_norm + 4.0 * tol_sr
                                        ):
                                            xp_proj_r = np.asarray(new_xyz, dtype=np.float64)
                                        else:
                                            cs_p_r = _constrain_site_cached(sg_obj, new_xyz, tol=tol_sr)
                                            if cs_p_r.multiplicity != cs_0_r.multiplicity:
                                                mult_ok_r = False
                                                break
                                            xp_proj_r = (
                                                np.asarray(new_xyz, dtype=np.float64)
                                                if is_merged_sr
                                                else np.asarray(cs_p_r.xyz_projected, dtype=np.float64)
                                            )
                                        xp_proj_tup_r = (float(xp_proj_r[0]), float(xp_proj_r[1]), float(xp_proj_r[2]))
                                        r_sr, t_sr = rt_by_site[s_i_r]
                                        imgs_r = (r_sr @ xp_proj_r) + t_sr
                                        mod_xyz_r = imgs_r - np.floor(imgs_r)
                                    if is_merged_sr:
                                        updated_om_r[s_i_r] = xp_proj_tup_r
                                    m_atoms_l.append(rows_r)
                                    m_xyz_l.append(np.ascontiguousarray(mod_xyz_r, dtype=np.float64))
                                    m_sids_l.append(s_i_r)
                                if mult_ok_r:
                                    if not m_sids_l:
                                        jac[:, j] = 0.0
                                        done_cols.add(j)
                                        continue
                                    om_meta_r = _eval_om_col_meta(updated_om_r) if updated_om_r else None
                                    if om_meta_r == "UNCHANGED":
                                        om_meta_r = None
                                    elif updated_om_r and _ps_only.occ_merge_coord is not None and om_meta_r is None:
                                        mult_ok_r = False
                                if mult_ok_r:
                                    atoms_cat = np.concatenate(m_atoms_l)
                                    xyz_cat = np.vstack(m_xyz_l)
                                    batch_cols.append((j, step))
                                    col_mod_atoms_list.append(atoms_cat)
                                    col_mod_xyz_list.append(xyz_cat)
                                    col_mod_offs.append(col_mod_offs[-1] + int(atoms_cat.size))
                                    col_site_ids_list.extend(m_sids_l)
                                    col_site_offs.append(col_site_offs[-1] + len(m_sids_l))
                                    col_occ_meta.append(om_meta_r)
                                    if om_meta_r is not None:
                                        has_occ_merge_col = True
                                    done_cols.add(j)
                                    continue

                        # 1b) Incremental beq columns
                        if stream_meta is None and _fast_beq_cols and n_sb_jac > 1:
                            _beq_items: list[tuple[int, int, float, float]] = []
                            for j, s_i_b in _fast_beq_cols.items():
                                if j in done_cols or not (0 <= s_i_b < n_sites_c):
                                    continue
                                if site_beq_is_x0 and s_i_b < len(site_beq_is_x0) and site_beq_is_x0[s_i_b]:
                                    continue
                                st_res = _col_step(j, active_specs[j])
                                if st_res is None:
                                    done_cols.add(j)
                                    continue
                                step, th_j = st_res
                                _beq_items.append((j, int(s_i_b), float(step), float(th_j)))
                            if _beq_items and hasattr(_dom_pdf, "eval_pdf_beq_fd_cols_native"):
                                _b_cols = [it[0] for it in _beq_items]
                                _b_sids = np.array([it[1] for it in _beq_items], dtype=np.int64)
                                _b_news = np.array([it[3] + it[2] for it in _beq_items], dtype=np.float64)
                                _d_acc_beq = _dom_pdf.eval_pdf_beq_fd_cols_native(
                                    r_ij_m,
                                    _get_sigma_ij_m(),
                                    w_bb_m,
                                    si_m,
                                    sj_m,
                                    np.ascontiguousarray(eq0_m, dtype=np.bool_).view(np.uint8),
                                    *sig_args,
                                    r_sorted_c,
                                    denom_bb,
                                    sig_min_e,
                                    sig_max_e,
                                    dr_f_jac,
                                    n_sb_jac,
                                    n_f_jac,
                                    _b_sids,
                                    _b_news,
                                )
                                if not conv_k:
                                    _acc_mat_b = _d_acc_beq if inv_sort is None else _d_acc_beq[:, inv_sort]
                                    _fac_b = (scale_v * scale_x_arr) * np.where(
                                        pos_ev & (r_arr0 > 0.0),
                                        (dx_simple_v * denom_bb if pdf_scale_simple_b else 1.0) / safe_r_ev,
                                        0.0,
                                    )
                                    _dy_mat_b = (_acc_mat_b * _fac_b[None, :])[:, fit_mask_ev]
                                    for _bi, (_jb, _sb, _step_b, _th_b) in enumerate(_beq_items):
                                        jac[:, _jb] = -_dy_mat_b[_bi] / _step_b
                                        done_cols.add(_jb)
                                else:
                                    for _bi, (_jb, _sb, _step_b, _th_b) in enumerate(_beq_items):
                                        dy_col = _apply_conv_and_scale(
                                            _d_acc_beq[_bi],
                                            pos_ev=pos_ev,
                                            safe_r_ev=safe_r_ev,
                                            inv_sort=inv_sort,
                                            conv_k=conv_k,
                                            r_arr0=r_arr0,
                                            pdf_scale_simple_b=pdf_scale_simple_b,
                                            dx_simple_v=dx_simple_v,
                                            denom_bb=denom_bb,
                                            scale_v=scale_v,
                                            scale_x_arr=scale_x_arr,
                                            fit_mask0=fit_mask_ev,
                                        )
                                        jac[:, _jb] = -dy_col / _step_b
                                        done_cols.add(_jb)
                            else:
                                for j, s_i_b, step, th_j in _beq_items:
                                    r_bs, sig_bs, w_bs, si_bs, sj_bs, eq0_bs_u8 = _get_site_slices(s_i_b)
                                    if r_bs.size == 0:
                                        jac[:, j] = 0.0
                                        done_cols.add(j)
                                        continue
                                    v_mat_p = sig_args[0].copy()
                                    v_mat_p[s_i_b, :] = th_j + step
                                    sig_ps = _dom_pdf.compute_pdf_sigma_native(
                                        r_bs, si_bs, sj_bs, eq0_bs_u8, v_mat_p, *sig_args[1:]
                                    )
                                    chg = sig_ps != sig_bs
                                    if not np.any(chg):
                                        jac[:, j] = 0.0
                                        done_cols.add(j)
                                        continue
                                    r_c = np.concatenate((r_bs[chg], r_bs[chg]))
                                    sig_c = np.concatenate((sig_ps[chg], sig_bs[chg]))
                                    w_c = np.concatenate((w_bs[chg], -w_bs[chg]))
                                    smin_c = float(np.min(sig_c))
                                    smax_c = float(np.max(sig_c))
                                    if smax_c > smin_c:
                                        n_sb_c = 2 if (n_sb_e <= 1 or smax_c <= smin_c * 1.001) else n_sb_e
                                        r_c_max = max(float(r_sorted_c[-1]), float(np.max(r_c)))
                                        n_f_c = max(
                                            n_f_e,
                                            int(math.ceil((r_c_max + 5.0 * smax_c + 1.0) / dr_f_e)) + 2,
                                        )
                                        d_acc = _dom_pdf.bin_raw_pairs_and_convolve_native(
                                            r_c, sig_c, w_c, r_sorted_c, denom_bb, smin_c, smax_c, dr_f_e, n_sb_c, n_f_c
                                        )
                                    else:
                                        d_acc = np.zeros_like(r_sorted_c, dtype=np.float64)
                                    dy_col = _apply_conv_and_scale(
                                        d_acc,
                                        pos_ev=pos_ev,
                                        safe_r_ev=safe_r_ev,
                                        inv_sort=inv_sort,
                                        conv_k=conv_k,
                                        r_arr0=r_arr0,
                                        pdf_scale_simple_b=pdf_scale_simple_b,
                                        dx_simple_v=dx_simple_v,
                                        denom_bb=denom_bb,
                                        scale_v=scale_v,
                                        scale_x_arr=scale_x_arr,
                                        fit_mask0=fit_mask_ev,
                                    )
                                    jac[:, j] = -dy_col / step
                                    done_cols.add(j)

                        # 1c) Incremental occ columns (single-species sites when not partial PDF)
                        _can_stream_occ = (
                            stream_meta is not None
                            and stream_shift is not None
                            and not conv_k
                            and st_rows_by_site is not None
                            and len(stream_meta) >= 20
                            and int(stream_meta[12]) == n_sites_c
                            and hasattr(_dom_pdf, "eval_pdf_streaming_occ_fd_cols_native")
                        )
                        if (stream_meta is None or _can_stream_occ) and _fast_occ_cols and peak_vals0 is not None and site_meta0 is not None and not p_act and n_p0 > 0.0 and vol_0 > 0.0:
                            _occ_items: list[tuple[int, int, float, float, float, float]] = []
                            for j, s_i_o in _fast_occ_cols.items():
                                if j in done_cols or not (0 <= s_i_o < n_sites_c):
                                    continue
                                if len(sites_cur[s_i_o].occupancies) != 1:
                                    continue
                                occ_0 = float(site_meta0[s_i_o][2])
                                b_site_0 = float(site_meta0[s_i_o][1])
                                mult_i = float(rows_by_site[s_i_o].size)
                                if abs(occ_0) <= 1e-12 or mult_i <= 0.0:
                                    continue
                                st_res = _col_step(j, active_specs[j])
                                if st_res is None:
                                    done_cols.add(j)
                                    continue
                                step, _ = st_res
                                ratio_occ = (occ_0 + step) / occ_0
                                b_site_p = b_site_0 * ratio_occ
                                n_p_p = n_p0 + mult_i * step
                                sum_b_p = n_p0 * b_mean0 + mult_i * (b_site_p - b_site_0)
                                if n_p_p <= 0.0 or abs(sum_b_p) <= 1e-12:
                                    continue
                                b_mean_p = sum_b_p / n_p_p
                                denom_bb_p = n_p_p * (b_mean_p * b_mean_p)
                                rho_0_p = n_p_p / vol_0
                                _occ_items.append((j, int(s_i_o), float(step), float(ratio_occ), float(denom_bb_p), float(rho_0_p)))

                            if _occ_items and hasattr(_dom_pdf, "eval_pdf_occ_fd_cols_native"):
                                _o_sids = np.array([it[1] for it in _occ_items], dtype=np.int64)
                                _o_rats = np.array([it[3] for it in _occ_items], dtype=np.float64)
                                _o_dens = np.array([it[4] for it in _occ_items], dtype=np.float64)
                                _d_acc_occ = _dom_pdf.eval_pdf_occ_fd_cols_native(
                                    r_ij_m,
                                    _get_sigma_ij_m(),
                                    w_bb_m,
                                    si_m,
                                    sj_m,
                                    int(n_sites_c),
                                    r_sorted_c,
                                    sig_min_e,
                                    sig_max_e,
                                    dr_f_jac,
                                    n_sb_jac,
                                    n_f_jac,
                                    _o_sids,
                                    _o_rats,
                                    _o_dens,
                                )
                                _d_stream_occ = None
                                if _can_stream_occ:
                                    (
                                        st_xyz0_m, L_st_m, st_b0_m, st_si_m, pk_st_m,
                                        all_sh_st_m, is_z_st_m, r2_split_st, r2_max_st,
                                        r_lut0_st, inv_dr_lut_st, pair_sig_lut_st, n_sites_st,
                                        dr_fine_st, sig_min_st, inv_dsig_st, sig_nodes_st,
                                        n_fine_st, cut_fac_st, stream_r_fine_st,
                                    ) = stream_meta
                                    _d_stream_occ = _dom_pdf.eval_pdf_streaming_occ_fd_cols_native(
                                        st_xyz0_m, L_st_m, st_b0_m, st_si_m, pk_st_m,
                                        all_sh_st_m, is_z_st_m, r2_split_st, r2_max_st,
                                        r_lut0_st, inv_dr_lut_st, pair_sig_lut_st, n_sites_st,
                                        dr_fine_st, sig_min_st, inv_dsig_st, sig_nodes_st,
                                        n_fine_st, cut_fac_st,
                                        _o_sids, _o_rats, _o_dens,
                                    )
                                pos_r = r_arr0 > 0.0
                                if _d_stream_occ is None and not conv_k:
                                    _acc_mat_o = _d_acc_occ if inv_sort is None else _d_acc_occ[:, inv_sort]
                                    _d_peaks_o = np.where(pos_ev[None, :], _acc_mat_o / safe_r_ev[None, :], 0.0)
                                    for _oi_k, (j, s_i_o, step, ratio_occ, denom_bb_p, rho_0_p) in enumerate(_occ_items):
                                        dm_inv = denom_bb / denom_bb_p
                                        peak_p = dm_inv * peak_vals0 + _d_peaks_o[_oi_k]
                                        if pdf_scale_simple_b:
                                            d_gr_o = np.where(pos_r, (peak_p * denom_bb_p - peak_vals0 * denom_bb) * dx_simple_v, 0.0)
                                        else:
                                            d_gr_o = np.where(
                                                pos_r,
                                                (peak_p - peak_vals0) - 4.0 * math.pi * (rho_0_p - rho_0_0) * r_arr0 * baseline_frac0,
                                                0.0,
                                            )
                                        dy_col = (scale_v * scale_x_arr * d_gr_o)[fit_mask_ev]
                                        jac[:, j] = -dy_col / step
                                        done_cols.add(j)
                                else:
                                    for _oi_k, (j, s_i_o, step, ratio_occ, denom_bb_p, rho_0_p) in enumerate(_occ_items):
                                        dm_inv = denom_bb / denom_bb_p
                                        if _d_stream_occ is not None and stream_shift is not None:
                                            r_sh_st, jac_ev_st = stream_shift
                                            stream_r_fine_st = stream_meta[19]
                                            acc_ex_o = _d_acc_occ[_oi_k] if inv_sort is None else _d_acc_occ[_oi_k][inv_sort]
                                            acc_st_o = np.interp(r_sh_st, stream_r_fine_st, _d_stream_occ[_oi_k], left=0.0, right=0.0)
                                            acc_eff_o = acc_ex_o + acc_st_o
                                            if jac_ev_st is not None:
                                                acc_eff_o = acc_eff_o * jac_ev_st
                                            d_peak_s = np.where(pos_ev, acc_eff_o / safe_r_ev, 0.0)
                                        else:
                                            d_peak_s = _apply_conv_and_scale(
                                                _d_acc_occ[_oi_k],
                                                pos_ev=pos_ev,
                                                safe_r_ev=safe_r_ev,
                                                inv_sort=inv_sort,
                                                conv_k=conv_k,
                                                r_arr0=r_arr0,
                                                pdf_scale_simple_b=False,
                                                dx_simple_v=dx_simple_v,
                                                denom_bb=denom_bb_p,
                                                scale_v=1.0,
                                                scale_x_arr=1.0,
                                                fit_mask0=np.ones(r_arr0.size, dtype=bool),
                                            )
                                        peak_p = dm_inv * peak_vals0 + d_peak_s
                                        if pdf_scale_simple_b:
                                            d_gr_o = np.where(pos_r, (peak_p * denom_bb_p - peak_vals0 * denom_bb) * dx_simple_v, 0.0)
                                        else:
                                            d_gr_o = np.where(
                                                pos_r,
                                                (peak_p - peak_vals0) - 4.0 * math.pi * (rho_0_p - rho_0_0) * r_arr0 * baseline_frac0,
                                                0.0,
                                            )
                                        dy_col = (scale_v * scale_x_arr * d_gr_o)[fit_mask_ev]
                                        jac[:, j] = -dy_col / step
                                        done_cols.add(j)
                            elif stream_meta is None:
                                for j, s_i_o, step, ratio_occ, denom_bb_p, rho_0_p in _occ_items:
                                    dm_inv = denom_bb / denom_bb_p
                                    r_bs, sig_bs, w_bs, si_bs, sj_bs, _ = _get_site_slices(s_i_o)
                                    same_ss = (si_bs == s_i_o) & (sj_bs == s_i_o)
                                    w_factor = np.where(same_ss, ratio_occ * ratio_occ, ratio_occ) - 1.0
                                    dw_bs = np.ascontiguousarray(w_bs * w_factor, dtype=np.float64)
                                    d_acc_s = _dom_pdf.bin_raw_pairs_and_convolve_native(
                                        r_bs, sig_bs, dw_bs, r_sorted_c, denom_bb_p, sig_min_e, sig_max_e, dr_f_e, n_sb_e, n_f_e
                                    )
                                    d_peak_s = _apply_conv_and_scale(
                                        d_acc_s,
                                        pos_ev=pos_ev,
                                        safe_r_ev=safe_r_ev,
                                        inv_sort=inv_sort,
                                        conv_k=conv_k,
                                        r_arr0=r_arr0,
                                        pdf_scale_simple_b=False,
                                        dx_simple_v=dx_simple_v,
                                        denom_bb=denom_bb_p,
                                        scale_v=1.0,
                                        scale_x_arr=1.0,
                                        fit_mask0=np.ones(r_arr0.size, dtype=bool),
                                    )
                                    peak_p = dm_inv * peak_vals0 + d_peak_s
                                    pos_r = r_arr0 > 0.0
                                    if pdf_scale_simple_b:
                                        d_gr_o = np.where(pos_r, (peak_p * denom_bb_p - peak_vals0 * denom_bb) * dx_simple_v, 0.0)
                                    else:
                                        d_gr_o = np.where(
                                            pos_r,
                                            (peak_p - peak_vals0) - 4.0 * math.pi * (rho_0_p - rho_0_0) * r_arr0 * baseline_frac0,
                                            0.0,
                                        )
                                    dy_col = (scale_v * scale_x_arr * d_gr_o)[fit_mask_ev]
                                    jac[:, j] = -dy_col / step
                                    done_cols.add(j)

                        # 2) Execute batched OpenMP C++ evaluation for all site + rigid-body coord columns
                        if batch_cols:
                            if _rigid_cols:
                                # Re-apply baseline rigid state in case loop perturbed doc/eval caches
                                _theta_to_id_values(th)
                            c_mod_offs = np.asarray(col_mod_offs, dtype=np.int64)
                            c_mod_atoms = np.ascontiguousarray(
                                np.concatenate(col_mod_atoms_list) if col_mod_atoms_list else np.empty(0, dtype=np.int64),
                                dtype=np.int64,
                            )
                            c_mod_xyz = np.ascontiguousarray(
                                np.vstack(col_mod_xyz_list) if col_mod_xyz_list else np.empty((0, 3), dtype=np.float64),
                                dtype=np.float64,
                            )
                            c_site_offs = np.asarray(col_site_offs, dtype=np.int64)
                            c_site_ids = np.asarray(col_site_ids_list, dtype=np.int64)
                            col_b_vec_mat = None
                            col_st_b_mat = None
                            if has_occ_merge_col:
                                n_bc = len(batch_cols)
                                col_b_vec_mat = np.broadcast_to(b_vec0[None, :], (n_bc, b_vec0.size)).copy()
                                if stream_meta is not None:
                                    st_b0_m = stream_meta[2]
                                    st_si_m = stream_meta[3]
                                    col_st_b_mat = np.broadcast_to(st_b0_m[None, :], (n_bc, st_b0_m.size)).copy()
                                for c_bi, om_m in enumerate(col_occ_meta):
                                    if om_m is not None:
                                        r_vec = om_m[0]
                                        col_b_vec_mat[c_bi] *= r_vec[sidx_vec0]
                                        if col_st_b_mat is not None:
                                            col_st_b_mat[c_bi] *= r_vec[stream_meta[3]]
                            d_acc_mat = _dom_pdf.eval_pdf_site_fd_cols_native(
                                xyz_mat0,
                                L_chol,
                                b_vec0,
                                sidx_vec0,
                                op_vec0,
                                all_sh,
                                is_zero_sh,
                                r2_max,
                                _cf64(r_ij_m),
                                (
                                    sigma_ij_m
                                    if (sigma_ij_m.size == 0 and sig_args[0].shape[1] <= 1 and sig_args[8].size == 0)
                                    else _cf64(_get_sigma_ij_m())
                                ),
                                _cf64(w_bb_m),
                                _ci64(si_m),
                                _ci64(sj_m),
                                int(p_mode),
                                p_m1_u8,
                                p_m2_u8,
                                sig_args[0],
                                float(sig_args[1]),
                                float(sig_args[2]),
                                float(sig_args[3]),
                                float(sig_args[4]),
                                float(sig_args[5]),
                                sig_args[6],
                                sig_args[7],
                                sig_args[8],
                                sig_args[9],
                                sig_args[10],
                                sig_args[11],
                                sig_args[12],
                                sig_args[13],
                                r_sorted_c,
                                float(denom_bb),
                                float(sig_min_e),
                                float(sig_max_e),
                                float(dr_f_jac),
                                int(n_sb_jac),
                                int(n_f_jac),
                                c_mod_offs,
                                c_mod_atoms,
                                c_mod_xyz,
                                c_site_offs,
                                c_site_ids,
                                col_b_vec_mat,
                            )
                            d_stream_mat = None
                            if stream_meta is not None and st_rows_by_site is not None and hasattr(_dom_pdf, "eval_pdf_streaming_site_fd_cols_native"):
                                _st_ck = (id(stream_meta[3]), tuple(col_site_ids_list), tuple(col_site_offs))
                                _st_hit = _rbs_cache.get("_st_c_atoms_pack")
                                if _st_hit is not None and _st_hit[0] == _st_ck:
                                    st_c_offs_arr, st_c_atoms = _st_hit[1]
                                else:
                                    st_c_offs = [0]
                                    st_c_atoms_l: list[np.ndarray] = []
                                    for c_bi in range(len(batch_cols)):
                                        sb_l = c_site_offs[c_bi]
                                        sb_r = c_site_offs[c_bi + 1]
                                        cur_sz = 0
                                        for sk_p in range(sb_l, sb_r):
                                            arr_st = st_rows_by_site[col_site_ids_list[sk_p]]
                                            st_c_atoms_l.append(arr_st)
                                            cur_sz += int(arr_st.size)
                                        st_c_offs.append(st_c_offs[-1] + cur_sz)
                                    st_c_offs_arr = np.asarray(st_c_offs, dtype=np.int64)
                                    st_c_atoms = _ci64(np.concatenate(st_c_atoms_l)) if st_c_atoms_l else np.empty(0, dtype=np.int64)
                                    _rbs_cache["_st_c_atoms_pack"] = (_st_ck, (st_c_offs_arr, st_c_atoms))
                                (
                                    st_xyz0_m, L_st_m, st_b0_m, st_si_m, pk_st_m,
                                    all_sh_st_m, is_z_st_m, r2_split_st, r2_max_st,
                                    r_lut0_st, inv_dr_lut_st, pair_sig_lut_st, n_sites_st,
                                    dr_fine_st, sig_min_st, inv_dsig_st, sig_nodes_st,
                                    n_fine_st, cut_fac_st, stream_r_fine_st,
                                ) = stream_meta
                                d_stream_mat = _dom_pdf.eval_pdf_streaming_site_fd_cols_native(
                                    st_xyz0_m, L_st_m, st_b0_m, st_si_m, pk_st_m,
                                    all_sh_st_m, is_z_st_m, r2_split_st, r2_max_st,
                                    r_lut0_st, inv_dr_lut_st, pair_sig_lut_st, n_sites_st,
                                    dr_fine_st, sig_min_st, inv_dsig_st, sig_nodes_st,
                                    n_fine_st, cut_fac_st, float(denom_bb),
                                    st_c_offs_arr,
                                    st_c_atoms,
                                    c_mod_xyz,
                                    col_st_b_mat,
                                )
                            _stream_d_peaks_all = None
                            if d_stream_mat is not None and stream_shift is not None:
                                r_sh_st, jac_ev_st = stream_shift
                                stream_r_fine_st = stream_meta[19]
                                _sg_ck = (id(stream_r_fine_st), id(r_sh_st), id(fit_mask_ev), id(inv_sort), id(jac_ev_st), id(pos_ev), id(safe_r_ev), id(r_arr0))
                                _sg_hit = _rbs_cache.get("_stream_grid_meta")
                                if _sg_hit is not None and _sg_hit[0] == _sg_ck:
                                    r_sh_f, pos_ev_f, safe_r_f, _pos_r_f, _r_f, _inv_sort_f, _unif_st_pack, _jac_ev_f = _sg_hit[1]
                                else:
                                    r_sh_f = r_sh_st[fit_mask_ev]
                                    pos_ev_f = pos_ev[fit_mask_ev]
                                    safe_r_f = safe_r_ev[fit_mask_ev]
                                    _pos_r_f = (r_arr0 > 0.0)[fit_mask_ev]
                                    _r_f = r_arr0[fit_mask_ev]
                                    _inv_sort_f = None if inv_sort is None else inv_sort[fit_mask_ev]
                                    _jac_ev_f = None if jac_ev_st is None else jac_ev_st[fit_mask_ev]
                                    if stream_r_fine_st.size >= 2:
                                        _dr_st_u = float(stream_r_fine_st[1] - stream_r_fine_st[0])
                                        _r0_st_u = float(stream_r_fine_st[0])
                                        _pos_st = (r_sh_f - _r0_st_u) / _dr_st_u
                                        _oob_st = (r_sh_f < _r0_st_u) | (r_sh_f > float(stream_r_fine_st[-1]))
                                        _idx0_c = np.clip(np.floor(_pos_st).astype(np.int64), 0, stream_r_fine_st.size - 2)
                                        _w_st = np.clip(_pos_st - _idx0_c, 0.0, 1.0)
                                        _unif_st_pack = (_idx0_c, 1.0 - _w_st, _w_st, _oob_st if np.any(_oob_st) else None)
                                    else:
                                        _unif_st_pack = None
                                    _rbs_cache["_stream_grid_meta"] = (
                                        _sg_ck,
                                        (r_sh_f, pos_ev_f, safe_r_f, _pos_r_f, _r_f, _inv_sort_f, _unif_st_pack, _jac_ev_f),
                                    )
                                acc_ex_mat = d_acc_mat[:, fit_mask_ev] if _inv_sort_f is None else d_acc_mat[:, _inv_sort_f]
                                if _unif_st_pack is not None:
                                    _idx0_c, _omw_st, _w_st, _oob_st_m = _unif_st_pack
                                    acc_st_mat = d_stream_mat[:, _idx0_c] * _omw_st[None, :] + d_stream_mat[:, _idx0_c + 1] * _w_st[None, :]
                                    if _oob_st_m is not None:
                                        acc_st_mat[:, _oob_st_m] = 0.0
                                else:
                                    acc_st_mat = np.column_stack([
                                        np.interp(r_sh_f, stream_r_fine_st, d_stream_mat[ci], left=0.0, right=0.0)
                                        for ci in range(len(batch_cols))
                                    ]).T
                                acc_eff_mat = acc_ex_mat + acc_st_mat
                                if _jac_ev_f is not None:
                                    acc_eff_mat = acc_eff_mat * _jac_ev_f[None, :]
                                _stream_d_peaks_all = np.where(pos_ev_f[None, :], acc_eff_mat / safe_r_f[None, :], 0.0)
                                _sx_f = scale_v * (scale_x_arr[fit_mask_ev] if isinstance(scale_x_arr, np.ndarray) else scale_x_arr)
                                _pv0_f = peak_vals0[fit_mask_ev] if peak_vals0 is not None else None
                            for c_idx, (col_j, step) in enumerate(batch_cols):
                                om_m = col_occ_meta[c_idx]
                                if _stream_d_peaks_all is not None:
                                    d_peak_f = _stream_d_peaks_all[c_idx]
                                    if om_m is None:
                                        if pdf_scale_simple_b:
                                            dy_col = np.where(_pos_r_f, _sx_f * (d_peak_f * (dx_simple_v * denom_bb)), 0.0)
                                        else:
                                            dy_col = np.where(_pos_r_f, _sx_f * d_peak_f, 0.0)
                                    else:
                                        _, denom_bb_p, rho_0_p = om_m
                                        peak_p_f = (denom_bb / denom_bb_p) * (_pv0_f + d_peak_f)
                                        if pdf_scale_simple_b:
                                            dy_col = np.where(_pos_r_f, _sx_f * (peak_p_f * denom_bb_p - _pv0_f * denom_bb) * dx_simple_v, 0.0)
                                        else:
                                            dy_col = np.where(
                                                _pos_r_f,
                                                _sx_f * ((peak_p_f - _pv0_f) - 4.0 * math.pi * (rho_0_p - rho_0_0) * _r_f * baseline_frac0),
                                                0.0,
                                            )
                                elif om_m is not None and peak_vals0 is not None:
                                    _, denom_bb_p, rho_0_p = om_m
                                    d_peak_c = _apply_conv_and_scale(
                                        d_acc_mat[c_idx],
                                        pos_ev=pos_ev,
                                        safe_r_ev=safe_r_ev,
                                        inv_sort=inv_sort,
                                        conv_k=conv_k,
                                        r_arr0=r_arr0,
                                        pdf_scale_simple_b=False,
                                        dx_simple_v=dx_simple_v,
                                        denom_bb=denom_bb,
                                        scale_v=1.0,
                                        scale_x_arr=1.0,
                                        fit_mask0=np.ones(r_arr0.size, dtype=bool),
                                    )
                                    peak_p_c = (denom_bb / denom_bb_p) * (peak_vals0 + d_peak_c)
                                    if pdf_scale_simple_b:
                                        d_gr_c = np.where(r_arr0 > 0.0, (peak_p_c * denom_bb_p - peak_vals0 * denom_bb) * dx_simple_v, 0.0)
                                    else:
                                        d_gr_c = np.where(
                                            r_arr0 > 0.0,
                                            (peak_p_c - peak_vals0) - 4.0 * math.pi * (rho_0_p - rho_0_0) * r_arr0 * baseline_frac0,
                                            0.0,
                                        )
                                    dy_col = (scale_v * scale_x_arr * d_gr_c)[fit_mask_ev]
                                else:
                                    dy_col = _apply_conv_and_scale(
                                        d_acc_mat[c_idx],
                                        pos_ev=pos_ev,
                                        safe_r_ev=safe_r_ev,
                                        inv_sort=inv_sort,
                                        conv_k=conv_k,
                                        r_arr0=r_arr0,
                                        pdf_scale_simple_b=pdf_scale_simple_b,
                                        dx_simple_v=dx_simple_v,
                                        denom_bb=denom_bb,
                                        scale_v=scale_v,
                                        scale_x_arr=scale_x_arr,
                                        fit_mask0=fit_mask_ev,
                                    )
                                jac[:, col_j] = -dy_col / step

                        # 1d) Analytic/fast scale_phase_X perturbation columns
                        if _scale_x_cols and "gr_raw" in inc and _ps_only.corr_spec is not None:
                            _gr_raw0 = inc["gr_raw"]
                            _sx_id_vals0 = _theta_to_id_values(th)
                            _sx_base_st = dict(xp0["xctx"].state)
                            for _p_sx0 in doc.params.all_params:
                                if _p_sx0.id in _sx_id_vals0 and _p_sx0.name and _p_sx0.expr is None:
                                    _sx_base_st[_p_sx0.name] = _sx_id_vals0[_p_sx0.id]
                            for _j_sx in _scale_x_cols:
                                if _j_sx in done_cols:
                                    continue
                                _st_sx = _col_step(_j_sx, active_specs[_j_sx])
                                if _st_sx is None:
                                    done_cols.add(_j_sx)
                                    continue
                                _step_sx, _th_sx = _st_sx
                                _sp_sx = active_specs[_j_sx]
                                _st_map_sx = dict(_sx_base_st)
                                _sx_id_p = dict(_sx_id_vals0)
                                if _sp_sx.param_id is not None:
                                    _sx_id_p[int(_sp_sx.param_id)] = _th_sx + _step_sx
                                if _sp_sx.name:
                                    _st_map_sx[_sp_sx.name] = _th_sx + _step_sx
                                _orig_pd_sx = _sp_sx.param_def.initial_value if _sp_sx.param_def is not None else None
                                if _sp_sx.param_def is not None:
                                    _sp_sx.param_def.initial_value = _th_sx + _step_sx
                                try:
                                    with _with_doc_eval_env(
                                        doc,
                                        reserved={"X": 1.0, "X1": xp0["bkg_x_min"], "X2": xp0["bkg_x_max"]},
                                    ):
                                        _sx_p_arr = evaluate_phase_scale_x(
                                            _ps_only.corr_spec,
                                            r_arr0,
                                            doc,
                                            phase_node=_snode_only,
                                            xdd_node=xp0["xnode"],
                                            state=_st_map_sx,
                                        )
                                finally:
                                    if _sp_sx.param_def is not None and _orig_pd_sx is not None:
                                        _sp_sx.param_def.initial_value = _orig_pd_sx
                                _dy_sx = (scale_v * (_sx_p_arr - scale_x_arr) * _gr_raw0)[fit_mask_ev]
                                jac[:, _j_sx] = -_dy_sx / _step_sx
                                done_cols.add(_j_sx)

                    # 3) Standard FD fallback for any remaining columns
                    need_restore = False
                    for j, spec in enumerate(active_specs):
                        if j in done_cols:
                            continue

                        h = spec.del_step
                        if cfg.del_approx is not None and cfg.del_approx > 0.0:
                            h = float(cfg.del_approx) * max(1.0, abs(float(th[j])))
                        else:
                            h = max(h, 1e-8 * max(1.0, abs(float(th[j]))))

                        th_j = float(th[j])
                        step = h
                        if math.isfinite(spec.max_val) and th_j + step > spec.max_val:
                            if not math.isfinite(spec.min_val) or th_j - h >= spec.min_val:
                                step = -h
                            else:
                                avail_hi = spec.max_val - th_j
                                avail_lo = th_j - spec.min_val
                                step = avail_hi if avail_hi >= avail_lo else -avail_lo
                                if abs(step) < 1e-14:
                                    continue

                        need_restore = True
                        if (
                            j in _fast_site_cols
                            and not (can_inc and is_p1_sg)
                            and _is_special_coord_val(th_j)
                            and (not math.isfinite(spec.min_val) or th_j - h >= spec.min_val)
                            and (not math.isfinite(spec.max_val) or th_j + h <= spec.max_val)
                        ):
                            th_pos = th.copy()
                            th_neg = th.copy()
                            th_pos[j] += h
                            th_neg[j] -= h
                            r_pos = _residual_fn(th_pos)
                            r_neg = _residual_fn(th_neg)
                            jac[:, j] = (r_pos - r_neg) / (2.0 * h)
                        else:
                            th_p = th.copy()
                            th_p[j] += step
                            r_p = _residual_fn(th_p)
                            jac[:, j] = (r_p - base_r) / step

                    if need_restore:
                        _theta_to_id_values(th)
                    return jac

                _pdf_eval_jac_fn = _pdf_eval_jacobian

        pattern_meta: list[tuple[int, int, int, np.ndarray]] = []
        off_p = 0
        for x_i, xp in enumerate(xdd_prep):
            n_fit = int(xp["y_fit"].size)
            if n_fit > 0:
                fmask = xp["fit_mask"]
                xg = xp["x"]
                x_fit = xg if bool(np.all(fmask)) else xg[fmask]
                pattern_meta.append((x_i, off_p, off_p + n_fit, x_fit))
                off_p += n_fit

        problem = OptimizationProblem(
            params=active_specs,
            eval_residuals=_residual_fn,
            eval_weights=_eval_weights_fn,
            eval_yobs=_eval_yobs_fn,
            eval_bkg=_eval_bkg_fn,
            eval_jacobian=_pdf_eval_jac_fn,
            doc=doc,
            config=cfg,
            unrefined_params=unrefined_specs,
            x_range=(
                (float(xdd_prep[0]["bkg_x_min"]), float(xdd_prep[0]["bkg_x_max"]))
                if xdd_prep
                else None
            ),
            default_reserved={"X": 1.0},
            pattern_plot_meta=pattern_meta,
        )
        if restraint_sys is not None:
            restraint_sys.bind_to_problem(problem)
        if control_token is not None:
            problem.should_stop = lambda tok=control_token: bool(tok.is_stopped)
            orig_apply = problem.apply_updates_and_check_stop

            def _wrapped_apply(th: np.ndarray, prev_th: np.ndarray, reserved: Any = None, rng: Any = None):
                new_th, stop_req, reason = orig_apply(th, prev_th, reserved=reserved, rng=rng)
                if control_token.consume_break_cycle():
                    problem.last_break_cycle_requested = True
                    reason = reason or "break_cycle"
                return new_th, stop_req, reason

            problem.apply_updates_and_check_stop = _wrapped_apply  # type: ignore[method-assign]

        if cfg.temperature_schedule or cfg.temperature is not None or cfg.auto_t:
            solve_res = run_simulated_annealing(problem, cfg, on_iteration=on_iteration, initial_theta=theta0)
        else:
            solve_res = run_lm(problem, cfg, on_iteration=on_iteration, initial_theta=theta0)

        if restraint_sys is not None:
            restraint_sys.populate_solve_result(solve_res, active_specs, unrefined_specs)

        # Final evaluation (reuse _last_pdf_snap if theta matches and no fit_mask clipping occurred)
        _fin_th_bytes = np.asarray(solve_res.theta, dtype=np.float64).tobytes()
        _snap_fin = _last_pdf_snap[0]
        if (
            _snap_fin is not None
            and _snap_fin[0] == _fin_th_bytes
            and not _snap_fin[5].get("_clipped", False)
        ):
            _, y_calc_all, bkg_all, pcurves_all, phase_geom_out, _ = _snap_fin
        else:
            y_calc_all, bkg_all, pcurves_all, phase_geom_out = _evaluate_all(solve_res.theta, full_grid=True)
        id_vals_final = _theta_to_id_values(solve_res.theta)

        # Compute R-factors across all fitting points
        y_obs_cat = np.concatenate([xp["y_fit"] for xp in xdd_prep])
        y_calc_cat = np.concatenate([yc[xp["fit_mask"]] for xp, yc in zip(xdd_prep, y_calc_all)])
        bkg_cat = np.concatenate([bv[xp["fit_mask"]] for xp, bv in zip(xdd_prep, bkg_all)])
        w_cat = np.concatenate([xp["w_fit"] for xp in xdd_prep])
        st_all = compute_fit_stats(y_obs_cat, y_obs_cat - y_calc_cat, w_cat, len(active_specs), bkg=bkg_cat)
        solve_res.r_wp = float(st_all.r_wp)
        solve_res.r_p = float(st_all.r_p)
        solve_res.r_exp = float(st_all.r_exp)
        solve_res.gof = float(st_all.gof)

        patterns_out: list[PatternResult] = []
        for x_idx, (xp, yc, bkg_v, pcurves) in enumerate(zip(xdd_prep, y_calc_all, bkg_all, pcurves_all)):
            m_x = xp["fit_mask"]
            st_x = compute_fit_stats(xp["y_fit"], xp["y_fit"] - yc[m_x], xp["w_fit"], len(active_specs), bkg=bkg_v[m_x])
            patterns_out.append(
                PatternResult(
                    xdd_idx=x_idx,
                    filename=str(getattr(xp["xnode"], "file_path", "") or ""),
                    x=xp["x"],
                    y_obs=xp["y_obs"],
                    y_calc=yc,
                    y_diff=xp["y_obs"] - yc,
                    bkg=bkg_v,
                    sigma=xp["sigma"],
                    weights=xp["weights"],
                    fit_mask=xp["fit_mask"],
                    phase_curves={ps.phase_idx: pc for ps, pc in zip(xdd_phase_specs[x_idx], pcurves)},
                    r_wp=float(st_x.r_wp),
                    r_p=float(st_x.r_p),
                    r_exp=float(st_x.r_exp),
                    gof=float(st_x.gof),
                )
            )

        structures_out: list[StructureResult] = []
        pdf_info_blocks: dict[int, str] = {}
        for ps, (cell_f, sites_f) in zip(all_phase_specs, phase_geom_out):
            snode = ps.str_node
            site_nodes = [ch for ch in snode.children if isinstance(ch, SiteNode)]
            site_labels = [sn.site_name for sn in site_nodes] if len(site_nodes) == len(sites_f) else [sm.label for sm in sites_f]
            if ps.pdf_info:
                pdf_info_blocks[ps.phase_idx] = build_pdf_info_table(site_labels, ps.pair_rules)

            # Propagate rigid ESDs if rigid body used
            rigid_esds = None
            if ps.rigid_coord is not None and solve_res.cov_matrix is not None:
                ev_esd = build_scoped_eval_context(doc, id_vals_final, scope_node=snode, reserved={"X": 1.0})
                rigid_esds = ps.rigid_coord.propagate_all_site_esds(
                    ev_esd,
                    solve_res.cov_matrix,
                    [sp.name for sp in active_specs],
                    [sp.param_id for sp in active_specs],
                    cell=cell_f,
                    doc=doc,
                )

            atoms_list = _build_site_atoms_list(
                snode, None, ps.sg, cell_f, solve_res, id_vals_final, rigid_esds=rigid_esds, doc=doc
            )
            cell_esds: dict[str, float] = {}
            for ck in ("a", "b", "c", "al", "be", "ga"):
                cp = snode.node_params.get(ck)
                if isinstance(cp, ParamDef) and cp.id in solve_res.params and solve_res.params[cp.id].esd is not None:
                    cell_esds[ck] = float(solve_res.params[cp.id].esd)  # type: ignore[arg-type]

            structures_out.append(
                StructureResult(
                    phase_idx=ps.phase_idx,
                    phase_name=str(snode.phase_name or snode.name or f"phase_{ps.phase_idx}"),
                    phase_type="str",
                    a=cell_f.a,
                    b=cell_f.b,
                    c=cell_f.c,
                    al=cell_f.al,
                    be=cell_f.be,
                    ga=cell_f.ga,
                    cell_volume=cell_f.volume,
                    esds=cell_esds,
                    sp_grp_char=ps.sg.hm_symbol,
                    atoms=atoms_list,
                    cell_obj=cell_f,
                    sg_obj=ps.sg,
                )
            )

        pdf_res = PdfResult(
            mode="pdf_data",
            r_grid=xdd_prep[0]["x"] if xdd_prep else np.empty(0, dtype=np.float64),
            gr=y_calc_all[0] if y_calc_all else np.empty(0, dtype=np.float64),
            pdf_info_blocks=pdf_info_blocks,
            r_wp=float(st_all.r_wp),
            r_p=float(st_all.r_p),
            r_exp=float(st_all.r_exp),
            gof=float(st_all.gof),
        )
        ref_res = RefinementResult.from_solve_result(
            solve_res,
            mode="pdf",
            patterns=patterns_out,
            structures=structures_out,
        )
        ref_res.extra_state["pdf_result"] = pdf_res
        if pdf_info_blocks:
            ref_res.extra_state["pdf_info_blocks"] = pdf_info_blocks
        return pdf_res, ref_res


def handle_pdf(session_ctx: SessionContext) -> RefinementResult:
    """ModeHandler entry point registered as `pdf`."""
    doc = session_ctx.doc
    has_pdf_data = any(
        (isinstance(n, DirectiveNode) and n.keyword == "pdf_data") or ("pdf_data" in n.attrs)
        for n in doc.root.iter_subtree()
    )
    has_pdf_gen = any(
        (isinstance(n, DirectiveNode) and n.keyword == "pdf_generate") or ("pdf_generate" in n.attrs)
        for n in doc.root.iter_subtree()
    )
    if has_pdf_gen and not has_pdf_data:
        _pdf_res, ref_res = PdfGenerator(session_ctx.data_reg).run(
            doc, base_dir=session_ctx.base_dir, config=session_ctx.config
        )
        return ref_res

    _pdf_res, ref_res = PdfRefiner(session_ctx.data_reg).run(
        doc,
        base_dir=session_ctx.base_dir,
        config=session_ctx.config,
        zoomed_range=session_ctx.zoomed_range,
        on_iteration=session_ctx.on_iteration_snapshot,
        control_token=session_ctx.control_token,
    )
    return ref_res


register_mode("pdf", handle_pdf)

__all__ = [
    "PdfError",
    "PdfGenerateSpec",
    "PdfGenerator",
    "PdfPairRule",
    "PdfPhaseSpec",
    "PdfRefiner",
    "PdfResult",
    "build_pdf_info_table",
    "evaluate_pdf_gr",
    "handle_pdf",
    "transform_fq_to_gr",
    "transform_gr_to_fq",
    "validate_pdf_inp",
]
