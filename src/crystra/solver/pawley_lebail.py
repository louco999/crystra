"""Pawley (`hkl_Is` / `d_Is`) and Le Bail (`lebail 1`) intensity extraction and basis evaluation."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from crystra.crystal.hkl import HklTable, UnitCell, generate_hkls
from crystra.crystal.io_formats import parse_inline_xdd, read_xdd
from crystra.crystal.symmetry import SpaceGroup
from crystra.data.registry import DataRegistry
from crystra.inp.ast_nodes import (
    AstNode,
    DIsNode,
    DirectiveNode,
    HklIsNode,
    InpDocument,
    ParamAttr,
    ParamDef,
    SiteNode,
    TopNode,
    XddNode,
    get_default_bounds,
)
from crystra.inp.expr import (
    AssignNode,
    BinaryOpNode,
    BlockExprNode,
    CallNode,
    ConstantNode,
    DefStmt,
    EvalContext,
    ExprEvalError,
    ExprNode,
    IfBlockStmt,
    LiteralNode,
    LocalFnStmt,
    ReturnStmt,
    ScopedExprNode,
    UnaryOpNode,
    VarNode,
)
from crystra.physics.corrections import (
    evaluate_phase_scale_pks,
    evaluate_phase_scale_pks_batch,
    evaluate_phase_scale_x,
    evaluate_phase_th2_offset,
    evaluate_phase_th2_offset_batch,
)
from crystra.physics.emission import EmissionProfile
from crystra.physics.fpa_conv import (
    AxialConvOp,
    CapillaryConvOp,
    CirclesConvOp,
    ConvOp,
    ExpConvConstOp,
    FtConvOp,
    GaussConvOp,
    HatConvOp,
    LorConvOp,
    LpsdConvOp,
    ModifyPeakOp,
    OneOnXConvOp,
    PeakBuffer,
    StackOp,
    StackedHatsConvOp,
    UserDefinedConvOp,
    _estimate_op_half_width,
    convolve_peak_pipeline,
)
from crystra.physics.microstructure import WppmConvOp, extract_wppm_ops_from_ast
from crystra.physics.peak_types import PeakTypeSpec
from crystra.physics.simulator import (
    PhaseContext,
    XddContext,
    _accumulate_reflection_with_absorption_edge,
    _accumulate_reflection_with_modify_peak,
    _approx_peak_fwhm,
    _build_line_peak_buffers,
    _build_lookup_chain,
    _compute_cluster_ymin_ref_peak_max,
    _compute_single_line_ymin_ref_peak_max,
    _convolve_peak_pipeline_fast,
    _estimate_local_half_window,
    _eval_param,
    _eval_pk_xo_for_hkls,
    _eval_reflection_pk_step,
    _absorb_lg_conv_ops,
    _eval_unconvolved_peak_profile,
    _evaluate_line_with_wppm,
    _extract_conv_ops_with_defaults,
    _fast_bounds,
    _find_param_in_chain,
    _grid_uniform_params,
    _has_dynamic_peak_calc_step,
    _local_grid_dx,
    _peak_buffer_based_on_uses_idl,
    _project_emission_for_reflection,
    _raw_val,
    _resolve_pk_xo_d_bounds,
    _resolve_radii_from_chain,
    _scope_has_hkl_dependence,
    _should_eval_unconvolved,
    _should_normalize_peak_output,
)
from crystra.physics.texture import (
    evaluate_march_dollase_values,
    evaluate_spherical_harmonics_values,
)
from crystra.solver.problem import (
    ActiveParamSpec,
    OptimizationProblem,
    SolveResult,
    SolverConfig,
    SolverConfigError,
    annotate_aliased_param_specs,
    build_scoped_eval_context,
)
from crystra.solver.sparse_a import write_a_matrix_file


_DYNAMIC_EXPR_VARS: frozenset[str] = frozenset(
    {
        "X",
        "Xi",
        "Xo",
        "2Th",
        "Th",
        "D_spacing",
        "H",
        "K",
        "L",
        "M",
        "Mobs",
        "Lam",
        "A_star",
        "B_star",
        "C_star",
        "A01",
        "A11",
        "B01",
        "B11",
        "I_no_scale_pks",
        "I_after_scale_pks",
        "Iobs_no_scale_pks",
        "Iobs_no_scale_pks_err",
        "Fcalc",
        "Fobs",
        "Yobs",
        "Ycalc",
        "SigmaYobs",
        "Val",
        "Change",
        "Iter",
        "Cycle",
        "Cycle_Iter",
        "T",
        "r_wp",
        "r_p",
        "r_exp",
        "gof",
        "r_wp_dash",
        "r_p_dash",
        "r_exp_dash",
        "weighted_Durbin_Watson",
    }
)


def _expr_references_x_var(expr: ExprNode | None) -> bool:
    if expr is None:
        return False
    if isinstance(expr, VarNode):
        return expr.name in ("X", "Xo", "2Th", "Th")
    if isinstance(expr, CallNode):
        return any(_expr_references_x_var(a) for a in expr.args)
    if isinstance(expr, BinaryOpNode):
        return _expr_references_x_var(expr.left) or _expr_references_x_var(expr.right)
    if isinstance(expr, UnaryOpNode):
        return _expr_references_x_var(expr.operand)
    if isinstance(expr, ConstantNode):
        return _expr_references_x_var(expr.inner)
    if isinstance(expr, ScopedExprNode):
        return _expr_references_x_var(expr.inner)
    return False


def _rebin_variable_dx_linear_avg(
    x_orig: np.ndarray,
    y_orig: np.ndarray,
    sigma_orig: np.ndarray | None,
    eval_dx: Callable[[float], float],
    *,
    start_x: float | None = None,
    finish_x: float | None = None,
    rebin_start_at: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Rebin `(x_orig, y_orig[, sigma_orig])` with an X-dependent step size `dx(X)`."""
    x_o = np.asarray(x_orig, dtype=np.float64)
    y_o = np.asarray(y_orig, dtype=np.float64)
    if x_o.size < 2:
        return x_o, y_o, sigma_orig
    if x_o[-1] < x_o[0]:
        x_o = x_o[::-1]
        y_o = y_o[::-1]
        if sigma_orig is not None:
            sigma_orig = sigma_orig[::-1]

    x_lo_lim = max(float(x_o[0]), float(start_x)) if start_x is not None else float(x_o[0])
    x_hi_lim = min(float(x_o[-1]), float(finish_x)) if finish_x is not None else float(x_o[-1])

    x_cur = float(rebin_start_at) if rebin_start_at is not None else x_lo_lim
    dx_init = float(eval_dx(x_cur))
    if not math.isfinite(dx_init) or dx_init <= 0.0:
        return x_o, y_o, sigma_orig
    if rebin_start_at is None:
        x_cur = x_lo_lim + dx_init

    centers: list[float] = []
    dxs: list[float] = []
    max_pts = max(10000, x_o.size * 4)
    while x_cur <= x_hi_lim + 1e-12 and len(centers) < max_pts:
        dx_k = float(eval_dx(x_cur))
        if not math.isfinite(dx_k) or dx_k <= 1e-12:
            break
        if x_cur - 0.5 * dx_k >= x_o[0] - 1e-12 and x_cur + 0.5 * dx_k <= x_o[-1] + 1e-12:
            if x_cur >= x_lo_lim - 1e-12 and x_cur <= x_hi_lim + 1e-12:
                centers.append(x_cur)
                dxs.append(dx_k)
        x_cur += dx_k

    if not centers:
        return x_o, y_o, sigma_orig

    xk = np.asarray(centers, dtype=np.float64)
    dx_arr = np.asarray(dxs, dtype=np.float64)

    dx_orig = np.diff(x_o)
    safe_dx = np.where(dx_orig > 0.0, dx_orig, 1.0)
    slopes = np.diff(y_o) / safe_dx
    antideriv = np.zeros_like(y_o, dtype=np.float64)
    antideriv[1:] = np.cumsum(0.5 * (y_o[:-1] + y_o[1:]) * dx_orig)

    def _eval_antideriv(xq: np.ndarray) -> np.ndarray:
        xq_c = np.clip(xq, x_o[0], x_o[-1])
        idx = np.clip(np.searchsorted(x_o, xq_c, side="right") - 1, 0, x_o.size - 2)
        t = xq_c - x_o[idx]
        return antideriv[idx] + y_o[idx] * t + 0.5 * slopes[idx] * t * t

    a = np.maximum(xk - 0.5 * dx_arr, x_o[0])
    b = np.minimum(xk + 0.5 * dx_arr, x_o[-1])
    span = np.maximum(b - a, 1e-12)
    yk = (_eval_antideriv(b) - _eval_antideriv(a)) / span

    sig_k: np.ndarray | None = None
    if sigma_orig is not None:
        s_o = np.asarray(sigma_orig, dtype=np.float64)
        var_o = s_o * s_o
        if safe_dx.size >= 2:
            d0 = float(safe_dx[0])
            if d0 > 0.0 and float(np.min(safe_dx)) >= d0 * (1.0 - 1e-7) and float(np.max(safe_dx)) <= d0 * (1.0 + 1e-7):
                dx_med = d0
            else:
                dx_med = float(np.median(safe_dx))
        else:
            dx_med = float(safe_dx[0]) if safe_dx.size == 1 else 0.01
        scale_var = np.minimum(1.0, dx_med / dx_arr)
        sig_k = np.sqrt(np.maximum(np.interp(xk, x_o, var_o) * scale_var, 0.0))

    return xk, yk, sig_k


def safe_eval_ast_params(doc: InpDocument) -> None:
    """Safely evaluate static parameter equations in dependency order, including anonymous `b = Get(a)`."""
    id_values: dict[int, float] = {}
    for pdef in doc.params.all_params:
        if pdef.expr is None:
            id_values[pdef.id] = float(pdef.initial_value)

    visiting: set[int] = set()
    evaluated: set[int] = set()
    eval_cache: dict[int, float] = {}
    constants_cache: dict[int, float] = {}
    root_ctx_cache: dict[int, Any] = {}
    sub_ctx_cache: dict[int, Any] = {}

    def _try_eval(pdef: ParamDef) -> None:
        if pdef.id in evaluated or pdef.expr is None:
            evaluated.add(pdef.id)
            return
        if pdef.id in visiting:
            return
        visiting.add(pdef.id)
        try:
            scope = pdef.owner_node or pdef.scope_node or doc.root
            sid = id(scope)
            ctx = root_ctx_cache.get(sid)
            if ctx is None:
                ctx = build_scoped_eval_context(
                    doc,
                    id_values,
                    scope_node=scope,
                    eval_cache=eval_cache,
                    shared_eval_cache=True,
                    constants_cache=constants_cache,
                    _scope_ctx_cache=sub_ctx_cache,
                )
                root_ctx_cache[sid] = ctx
            val = float(pdef.expr.eval_float(ctx))
            if math.isfinite(val):
                pdef.initial_value = val
                id_values[pdef.id] = val
        except (ExprEvalError, TypeError, ZeroDivisionError, ValueError):
            pass
        finally:
            visiting.discard(pdef.id)
            evaluated.add(pdef.id)

    for pdef in doc.params.all_params:
        if pdef.expr is not None:
            _try_eval(pdef)


def safe_build_xdd_context(
    doc: InpDocument,
    xdd_node: AstNode | None,
    *,
    base_dir: Path | None = None,
    data_reg: DataRegistry | None = None,
    use_peak_buffer: bool | None = None,
    include_phases: bool = True,
) -> XddContext:
    """Build `XddContext` cleanly, handling X-dependent `rebin_with_dx_of` and `omit_hkls`."""
    target_xdd = xdd_node if xdd_node is not None else doc.root
    xdd_chain = _build_lookup_chain(doc, phase_node=None, xdd_node=target_xdd)

    # Guard `omit_hkls` ParamDef on phase nodes so simulator doesn't iterate a ParamDef
    saved_omit: list[tuple[AstNode, Any]] = []
    for n in target_xdd.iter_subtree():
        if "omit_hkls" in n.attrs and isinstance(n.attrs["omit_hkls"], ParamDef):
            saved_omit.append((n, n.attrs["omit_hkls"]))
            n.attrs["omit_hkls"] = []

    # Check for X-dependent `rebin_with_dx_of`
    rebin_p = _find_param_in_chain(xdd_chain, "rebin_with_dx_of")
    has_x_rebin = (
        rebin_p is not None
        and rebin_p.expr is not None
        and _expr_references_x_var(rebin_p.expr)
        and isinstance(target_xdd, XddNode)
        and (target_xdd.inline_data is not None or target_xdd.file_path is not None)
    )

    saved_rebin: list[tuple[AstNode, ParamDef]] = []
    x_obs_override: np.ndarray | None = None
    y_obs_override: np.ndarray | None = None
    sigma_override: np.ndarray | None = None

    try:
        if has_x_rebin and rebin_p is not None and isinstance(target_xdd, XddNode):
            resolved_dir = base_dir
            if resolved_dir is None and doc.source_name and doc.source_name not in ("<inline>", "<lam>"):
                cand = Path(doc.source_name).parent
                if cand.exists():
                    resolved_dir = cand
            if target_xdd.inline_data is not None:
                pd = parse_inline_xdd(
                    target_xdd.inline_data,
                    fmt=target_xdd.data_format,
                    range_idx=target_xdd.range_idx,
                )
            else:
                assert target_xdd.file_path is not None
                fpath = Path(target_xdd.file_path)
                if not fpath.is_absolute() and resolved_dir is not None:
                    cand_file = resolved_dir / fpath
                    if cand_file.is_file():
                        fpath = cand_file
                pd = read_xdd(fpath, fmt=target_xdd.data_format, range_idx=target_xdd.range_idx)

            start_p = _find_param_in_chain(xdd_chain, "start_X")
            finish_p = _find_param_in_chain(xdd_chain, "finish_X")
            reb_start_p = _find_param_in_chain(xdd_chain, "rebin_start_x_at")

            def _eval_opt(p: ParamDef | None) -> float | None:
                if p is None:
                    return None
                if p.expr is not None:
                    ctx = doc.make_eval_context(scope_node=p.owner_node or target_xdd)
                    return float(p.expr.eval_float(ctx))
                return float(p.initial_value)

            def _eval_dx_at(xv: float) -> float:
                ctx = doc.make_eval_context(scope_node=rebin_p.owner_node or target_xdd)
                ctx.reserved["X"] = float(xv)
                ctx.reserved["Xo"] = float(xv)
                ctx.reserved["2Th"] = float(xv)
                ctx.reserved["Th"] = math.radians(0.5 * float(xv))
                assert rebin_p.expr is not None
                return float(rebin_p.expr.eval_float(ctx))

            x_obs_override, y_obs_override, sigma_override = _rebin_variable_dx_linear_avg(
                np.asarray(pd.x, dtype=np.float64),
                np.asarray(pd.y, dtype=np.float64),
                np.asarray(pd.sigma, dtype=np.float64) if pd.sigma is not None else None,
                _eval_dx_at,
                start_x=_eval_opt(start_p),
                finish_x=_eval_opt(finish_p),
                rebin_start_at=_eval_opt(reb_start_p),
            )

            for node in xdd_chain:
                if "rebin_with_dx_of" in node.node_params:
                    saved_rebin.append((node, node.node_params.pop("rebin_with_dx_of")))

        return XddContext.from_ast(
            doc,
            xdd_node=xdd_node,
            base_dir=base_dir,
            state={
                "D_spacing": 1.5,
                "Th": 0.5,
                "Xo": 30.0,
                "2Th": 30.0,
                "Peak_Calculation_Step": 0.01,
            },
            x_obs=x_obs_override,
            y_obs=y_obs_override,
            sigma=sigma_override,
            data_reg=data_reg,
            use_peak_buffer=use_peak_buffer,
            include_phases=include_phases,
        )
    finally:
        for node, pdef in saved_rebin:
            node.node_params["rebin_with_dx_of"] = pdef
        for node, orig_omit in saved_omit:
            node.attrs["omit_hkls"] = orig_omit


def _prepare_yobs_dx_grid(ctx: XddContext) -> tuple[np.ndarray, np.ndarray] | None:
    xg = np.sort(np.asarray(ctx.x_grid, dtype=np.float64))
    if xg.size < 2:
        return None
    diffs = np.diff(xg)
    dx_pts = np.empty_like(xg)
    dx_pts[:-1] = diffs
    dx_pts[-1] = diffs[-1]
    return (xg, dx_pts)


def make_yobs_dx_callback(
    xdd_contexts: Sequence[XddContext],
    *,
    prepared_grids: Sequence[tuple[np.ndarray, np.ndarray] | None] | None = None,
) -> Callable[[float], float]:
    """Create `Yobs_dx_at(x)` lookup callback across XDD grids."""
    if prepared_grids is not None:
        grids = [g for g in prepared_grids if g is not None]
    else:
        grids = []
        for ctx in xdd_contexts:
            g = _prepare_yobs_dx_grid(ctx)
            if g is not None:
                grids.append(g)

    def _yobs_dx_at(xq: float) -> float:
        if not grids:
            return 0.01
        xv = float(xq)
        for xg, dx_pts in grids:
            if xg[0] - 1e-9 <= xv <= xg[-1] + 1e-9:
                return float(np.interp(xv, xg, dx_pts))
        xg, dx_pts = grids[0]
        return float(np.interp(xv, xg, dx_pts))

    return _yobs_dx_at


def _find_xdd_for_scope(doc: InpDocument, scope: AstNode | None, xdd_contexts: Sequence[XddContext]) -> XddContext | None:
    cur = scope
    while cur is not None:
        if isinstance(cur, XddNode):
            for xctx in xdd_contexts:
                if xctx.xdd_node is cur:
                    return xctx
        cur = cur.parent
    return xdd_contexts[0] if xdd_contexts else None


def _expr_has_dynamic_call(expr: ExprNode) -> bool:
    if isinstance(expr, CallNode):
        if expr.func in ("Get", "Get_From_String", "Error", "Get_Prm_Error", "Rand", "Rand_Normal"):
            return True
        return any(_expr_has_dynamic_call(a) for a in expr.args)
    if isinstance(expr, UnaryOpNode):
        return _expr_has_dynamic_call(expr.operand)
    if isinstance(expr, BinaryOpNode):
        return _expr_has_dynamic_call(expr.left) or _expr_has_dynamic_call(expr.right)
    if isinstance(expr, (ConstantNode, ScopedExprNode)):
        return _expr_has_dynamic_call(expr.inner)
    if isinstance(expr, BlockExprNode):
        return True
    return False


def _resolve_static_xgrid_expr(expr: ExprNode | None, ctx: EvalContext) -> ExprNode | None:
    """Fold constant x-grid quantities (`X1`, `X2`, static `Yobs_dx_at(...)`) to `LiteralNode`s."""
    if expr is None:
        return None
    if isinstance(expr, LiteralNode):
        return expr
    if isinstance(expr, VarNode):
        if expr.name in ("X1", "X2") and expr.name in ctx.reserved:
            val = float(ctx.reserved[expr.name])
            if math.isfinite(val):
                return LiteralNode(val, expr.source_file, expr.source_line)
        return expr
    if isinstance(expr, UnaryOpNode):
        return UnaryOpNode(
            expr.op,
            _resolve_static_xgrid_expr(expr.operand, ctx),  # type: ignore[arg-type]
            expr.source_file,
            expr.source_line,
            bang_candidate_name=expr.bang_candidate_name,
        )
    if isinstance(expr, BinaryOpNode):
        return BinaryOpNode(
            expr.op,
            _resolve_static_xgrid_expr(expr.left, ctx),  # type: ignore[arg-type]
            _resolve_static_xgrid_expr(expr.right, ctx),  # type: ignore[arg-type]
            expr.source_file,
            expr.source_line,
        )
    if isinstance(expr, CallNode):
        new_args = [_resolve_static_xgrid_expr(a, ctx) for a in expr.args]
        if expr.func in ("Yobs_dx_at", "Yobs_dx_at_2") and all(
            a is not None and not a.referenced_vars() and not _expr_has_dynamic_call(a)
            for a in new_args
        ):
            try:
                folded = float(
                    CallNode(
                        expr.func,
                        new_args,  # type: ignore[arg-type]
                        expr.source_file,
                        expr.source_line,
                    ).eval_float(ctx)
                )
                if math.isfinite(folded):
                    return LiteralNode(folded, expr.source_file, expr.source_line)
            except Exception:
                pass
        return CallNode(
            expr.func,
            new_args,  # type: ignore[arg-type]
            expr.source_file,
            expr.source_line,
            is_percent_concat=expr.is_percent_concat,
        )
    if isinstance(expr, ConstantNode):
        return ConstantNode(
            _resolve_static_xgrid_expr(expr.inner, ctx),  # type: ignore[arg-type]
            expr.source_file,
            expr.source_line,
        )
    if isinstance(expr, ScopedExprNode):
        return ScopedExprNode(
            _resolve_static_xgrid_expr(expr.inner, ctx),  # type: ignore[arg-type]
            expr.scope_node,
            expr.source_file,
            expr.source_line,
        )
    if isinstance(expr, ReturnStmt):
        return ReturnStmt(
            _resolve_static_xgrid_expr(expr.value, ctx),  # type: ignore[arg-type]
            expr.source_file,
            expr.source_line,
        )
    if isinstance(expr, AssignNode):
        return AssignNode(
            expr.name,
            expr.op,
            _resolve_static_xgrid_expr(expr.value, ctx),  # type: ignore[arg-type]
            expr.source_file,
            expr.source_line,
        )
    if isinstance(expr, DefStmt):
        return DefStmt(
            [
                (n, _resolve_static_xgrid_expr(e, ctx) if e is not None else None)
                for n, e in expr.declarations
            ],
            expr.source_file,
            expr.source_line,
        )
    if isinstance(expr, IfBlockStmt):
        return IfBlockStmt(
            [
                (
                    _resolve_static_xgrid_expr(c, ctx),  # type: ignore[arg-type]
                    [_resolve_static_xgrid_expr(s, ctx) for s in stmts],  # type: ignore[misc]
                )
                for c, stmts in expr.branches
            ],
            [_resolve_static_xgrid_expr(s, ctx) for s in expr.else_stmts],  # type: ignore[misc]
            expr.source_file,
            expr.source_line,
        )
    if isinstance(expr, BlockExprNode):
        return BlockExprNode(
            [_resolve_static_xgrid_expr(s, ctx) for s in expr.stmts],  # type: ignore[misc]
            dict(expr.local_functions),
            expr.source_file,
            expr.source_line,
            is_function_body=expr.is_function_body,
        )
    if isinstance(expr, LocalFnStmt):
        return expr
    return expr


def safe_build_param_specs(
    doc: InpDocument,
    xdd_contexts: Sequence[XddContext],
    *,
    extra_params: Sequence[ActiveParamSpec] = (),
    exclude_param_ids: frozenset[int] = frozenset(),
) -> tuple[list[ActiveParamSpec], list[ActiveParamSpec]]:
    """Build `(active_specs, unrefined_specs)` safely without Table 2-1 or Yobs_dx_at failures."""
    safe_eval_ast_params(doc)

    yobs_dx_cb = make_yobs_dx_callback(xdd_contexts)
    yobs_dx_cb_by_xctx: dict[int, Callable[[float], float]] = {
        id(xc): make_yobs_dx_callback([xc] + [c for c in xdd_contexts if c is not xc])
        for xc in xdd_contexts
    }
    id_values = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}

    active_specs: list[ActiveParamSpec] = []
    unrefined_specs: list[ActiveParamSpec] = []

    xctx_grid_stats: dict[int, tuple[float, float, float]] = {}
    for xc in xdd_contexts:
        xg = np.asarray(xc.x_grid, dtype=np.float64)
        if xg.size > 0:
            x_lo_c = float(np.min(xg))
            x_hi_c = float(np.max(xg))
            pk_step_c = 0.01
            if xg.size >= 2:
                xg_s = xg if not np.any(np.diff(xg) < 0.0) else np.sort(xg)
                pos_d = np.diff(xg_s)
                if pos_d.size > 0:
                    d0 = float(pos_d[0])
                    if d0 > 0.0 and float(np.min(pos_d)) >= d0 * (1.0 - 1e-7) and float(np.max(pos_d)) <= d0 * (1.0 + 1e-7):
                        pk_step_c = d0
                    else:
                        pos_d = pos_d[pos_d > 0.0]
                        if pos_d.size > 0:
                            pk_step_c = float(np.median(pos_d))
            xctx_grid_stats[id(xc)] = (x_lo_c, x_hi_c, pk_step_c)
        else:
            xctx_grid_stats[id(xc)] = (10.0, 90.0, 0.01)

    xctx_by_xnode_id: dict[int, XddContext] = {
        id(xc.xdd_node): xc for xc in xdd_contexts if xc.xdd_node is not None
    }
    xctx_fallback = xdd_contexts[0] if xdd_contexts else None
    sub_scope_ctx_cache: dict[int, Any] = {}

    for pdef in doc.params.all_params:
        if pdef.keyword in ("default_I_attributes", "omit_hkls"):
            continue
        if pdef.id in exclude_param_ids:
            continue

        scope = pdef.owner_node or pdef.scope_node or doc.root
        min_attr = pdef.attrs.get("min")
        max_attr = pdef.attrs.get("max")
        del_attr = pdef.attrs.get("del")
        upd_attr = pdef.attrs.get("update")
        stop_attr = pdef.attrs.get("stop_when")
        voc_attr = pdef.attrs.get("val_on_continue")
        rand_attr: Any = pdef.attrs.get("rand_xyz")
        if (
            rand_attr is None
            and pdef.keyword in ("x", "y", "z")
            and isinstance(pdef.owner_node, SiteNode)
        ):
            cand_rand = pdef.owner_node.node_params.get("rand_xyz") or pdef.owner_node.attrs.get("rand_xyz")
            if isinstance(cand_rand, (ParamDef, ParamAttr)):
                rand_attr = cand_rand

        # Apply Table 2-1 default bounds ONLY for refined independent parameters
        dmin, dmax = (None, None)
        if pdef.is_refined and pdef.expr is None:
            dmin, dmax = pdef.default_min, pdef.default_max
            if dmin is None and dmax is None:
                dmin, dmax = get_default_bounds(pdef.keyword)

        min_is_default = bool(min_attr is None and dmin is not None)
        max_is_default = bool(max_attr is None and dmax is not None)
        min_expr = min_attr.expr if min_attr is not None else dmin
        max_expr = max_attr.expr if max_attr is not None else dmax
        del_expr = del_attr.expr if del_attr is not None else None

        if (
            not pdef.is_refined
            and min_expr is None
            and max_expr is None
            and del_expr is None
            and upd_attr is None
            and stop_attr is None
            and voc_attr is None
            and rand_attr is None
        ):
            v0 = float(pdef.initial_value)
            unrefined_specs.append(
                ActiveParamSpec(
                    name=pdef.name,
                    value=v0,
                    min_val=-math.inf,
                    max_val=math.inf,
                    del_step=1e-6 * max(1.0, abs(v0)),
                    update_expr=None,
                    stop_when_expr=None,
                    val_on_continue_expr=None,
                    is_refined=False,
                    eval_ctx=None,
                    param_id=pdef.id,
                    keyword=pdef.keyword,
                    initial_value=v0,
                    min_expr=None,
                    max_expr=None,
                    del_expr=None,
                    rand_xyz_expr=None,
                    param_def=pdef,
                    scope_node=scope,
                )
            )
            continue

        xctx: XddContext | None = None
        cur_sc = scope
        while cur_sc is not None:
            if isinstance(cur_sc, XddNode):
                xctx = xctx_by_xnode_id.get(id(cur_sc))
                break
            cur_sc = cur_sc.parent
        if xctx is None:
            xctx = xctx_fallback
        if xctx is not None:
            x_lo, x_hi, pk_step = xctx_grid_stats[id(xctx)]
            p_yobs_dx_cb = yobs_dx_cb_by_xctx.get(id(xctx)) or make_yobs_dx_callback(
                [xctx] + [c for c in xdd_contexts if c is not xctx]
            )
        else:
            x_lo, x_hi, pk_step = 10.0, 90.0, 0.01
            p_yobs_dx_cb = yobs_dx_cb
        p_reserved: dict[str, float] = {
            "Val": float(pdef.initial_value),
            "Peak_Calculation_Step": pk_step,
            "X1": x_lo,
            "X2": x_hi,
        }
        if xctx is not None and getattr(xctx, "lam_a", None) is not None:
            p_reserved["Lam"] = float(xctx.lam_a)

        ctx = build_scoped_eval_context(
            doc,
            id_values,
            scope_node=scope,
            reserved=p_reserved,
            callbacks={"Yobs_dx_at": p_yobs_dx_cb},
            _scope_ctx_cache=sub_scope_ctx_cache,
        )

        min_val = -math.inf
        if min_expr is not None:
            try:
                min_val = float(min_expr.eval_float(ctx))
            except ExprEvalError as exc:
                if min_attr is not None and pdef.is_refined:
                    raise SolverConfigError(
                        f"Failed to evaluate min bound for {pdef.name!r}: {exc}"
                    ) from exc
                min_val = -math.inf
                min_expr = None

        max_val = math.inf
        if max_expr is not None:
            try:
                max_val = float(max_expr.eval_float(ctx))
            except ExprEvalError as exc:
                if max_attr is not None and pdef.is_refined:
                    raise SolverConfigError(
                        f"Failed to evaluate max bound for {pdef.name!r}: {exc}"
                    ) from exc
                max_val = math.inf
                max_expr = None

        if min_val > max_val:
            if pdef.is_refined:
                raise SolverConfigError(
                    f"Conflicting box bounds for parameter {pdef.name!r}: min ({min_val}) > max ({max_val})"
                )
            min_val, max_val = -math.inf, math.inf
            min_is_default = False
            max_is_default = False

        del_step = 1e-6 * max(1.0, abs(float(pdef.initial_value)))
        if del_expr is not None:
            try:
                dv = abs(float(del_expr.eval_float(ctx)))
                if math.isfinite(dv) and dv > 0.0:
                    del_step = dv
            except ExprEvalError:
                pass
        elif pdef.keyword == "lpsd_equitorial_sample_length_mm":
            del_step = max(del_step, 0.05)

        min_expr_resolved = _resolve_static_xgrid_expr(min_expr, ctx)
        max_expr_resolved = _resolve_static_xgrid_expr(max_expr, ctx)
        del_expr_resolved = _resolve_static_xgrid_expr(del_expr, ctx)

        spec = ActiveParamSpec(
            name=pdef.name,
            value=float(pdef.initial_value),
            min_val=min_val,
            max_val=max_val,
            del_step=del_step,
            update_expr=upd_attr.expr if upd_attr is not None else None,
            stop_when_expr=stop_attr.expr if stop_attr is not None else None,
            val_on_continue_expr=voc_attr.expr if voc_attr is not None else None,
            is_refined=bool(pdef.is_refined),
            eval_ctx=ctx,
            param_id=pdef.id,
            keyword=pdef.keyword,
            initial_value=float(pdef.initial_value),
            min_expr=min_expr_resolved,
            max_expr=max_expr_resolved,
            del_expr=del_expr_resolved,
            rand_xyz_expr=(
                rand_attr.expr
                if (rand_attr is not None and rand_attr.expr is not None)
                else (
                    LiteralNode(float(rand_attr.initial_value))
                    if isinstance(rand_attr, ParamDef)
                    else None
                )
            ),
            param_def=pdef,
            scope_node=scope,
            min_is_default=min_is_default if min_expr is not None else False,
            max_is_default=max_is_default if max_expr is not None else False,
        )
        if pdef.is_refined:
            active_specs.append(spec)
        else:
            unrefined_specs.append(spec)

    if extra_params:
        active_specs.extend(extra_params)
    annotate_aliased_param_specs(doc, active_specs)
    return active_specs, unrefined_specs


# ---------------------------------------------------------------------------
# Reflection Naming & Basis Evaluation
# ---------------------------------------------------------------------------


def hkl_param_name(prefix: str, h: int, k: int, l: int) -> str:
    """Format `I_parameter_names_have_hkl` parameter name: `<prefix>_<p|m>|h|_<p|m>|k|_<p|m>|l|`."""
    hs = f"{'p' if h >= 0 else 'm'}{abs(int(h))}"
    ks = f"{'p' if k >= 0 else 'm'}{abs(int(k))}"
    ls = f"{'p' if l >= 0 else 'm'}{abs(int(l))}"
    return f"{prefix}_{hs}_{ks}_{ls}"


@dataclass(frozen=True)
class ReflectionProfileSlice:
    """Sparse unit-intensity profile contribution for a single reflection on `x_eval`."""

    refl_idx: int
    i_lo: int
    i_hi: int
    profile: np.ndarray


@dataclass(init=False)
class ReflectionBasis:
    """Sparse per-reflection unit profiles on `x_eval` enabling exact analytical Jacobians & Le Bail."""

    x_eval: np.ndarray
    _slices: tuple[ReflectionProfileSlice, ...] | None
    th2_unshifted: np.ndarray
    th2_shifted: np.ndarray
    d_spacings: np.ndarray
    scale_pks: np.ndarray
    scale_x: np.ndarray | None
    n_reflections: int
    del_approx_transfers: tuple[tuple[int, int, int, float], ...] = ()
    all_pb_exact: bool = False
    used_peak_buffer: bool = False
    _packed_basis_raw: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    _packed_i32_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    _packed_conv_ops_snap: Any = None
    _ufd_base_snap: Any = None

    def __init__(
        self,
        x_eval: np.ndarray,
        slices: tuple[ReflectionProfileSlice, ...] | None = None,
        th2_unshifted: np.ndarray | None = None,
        th2_shifted: np.ndarray | None = None,
        d_spacings: np.ndarray | None = None,
        scale_pks: np.ndarray | None = None,
        scale_x: np.ndarray | None = None,
        n_reflections: int = 0,
        del_approx_transfers: tuple[tuple[int, int, int, float], ...] = (),
        all_pb_exact: bool = False,
        used_peak_buffer: bool = False,
        *,
        packed_basis_raw: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self.x_eval = x_eval
        self._slices = slices
        self.th2_unshifted = th2_unshifted if th2_unshifted is not None else np.zeros(0, dtype=np.float64)
        self.th2_shifted = th2_shifted if th2_shifted is not None else np.zeros(0, dtype=np.float64)
        self.d_spacings = d_spacings if d_spacings is not None else np.zeros(0, dtype=np.float64)
        self.scale_pks = scale_pks if scale_pks is not None else np.zeros(0, dtype=np.float64)
        self.scale_x = scale_x
        self.n_reflections = int(n_reflections)
        self.del_approx_transfers = del_approx_transfers
        self.all_pb_exact = bool(all_pb_exact)
        self.used_peak_buffer = bool(used_peak_buffer)
        self._packed_basis_raw = packed_basis_raw
        self._packed_i32_cache = None

    @property
    def slices(self) -> tuple[ReflectionProfileSlice, ...]:
        if self._slices is None:
            raw = self._packed_basis_raw
            if raw is None:
                self._slices = ()
            else:
                r_idx, i_lo, i_hi, offs, flat = raw
                slices_list: list[ReflectionProfileSlice] = []
                for k in range(int(r_idx.shape[0])):
                    lo_k = int(i_lo[k])
                    prof_k = flat[int(offs[k]) : int(offs[k + 1])]
                    nz = np.flatnonzero(prof_k)
                    if nz.size == 0:
                        continue
                    z0 = int(nz[0])
                    z1 = int(nz[-1]) + 1
                    slices_list.append(
                        ReflectionProfileSlice(
                            int(r_idx[k]),
                            lo_k + z0,
                            lo_k + z1,
                            prof_k[z0:z1],
                        )
                    )
                self._slices = tuple(slices_list)
        return self._slices

    @slices.setter
    def slices(self, value: tuple[ReflectionProfileSlice, ...]) -> None:
        self._slices = value

    def _synthesize_from_packed_raw(self, base_intensities: np.ndarray, phase_scale: float) -> np.ndarray:
        raw = self._packed_basis_raw
        assert raw is not None
        eff_i = np.asarray(base_intensities, dtype=np.float64)
        if self.del_approx_transfers:
            eff_i = np.array(eff_i, dtype=np.float64, copy=True)
            from crystra.physics._native_bridge import get_native_physics as _get_nat_phys_sb
            _phys_sb = _get_nat_phys_sb()
            if _phys_sb is not None and hasattr(_phys_sb, "apply_del_approx_transfers_1d_native"):
                _tr_arrs = getattr(self, "_del_approx_arrays", None)
                if _tr_arrs is None:
                    _tr_arrs = (
                        np.ascontiguousarray([t[0] for t in self.del_approx_transfers], dtype=np.int64),
                        np.ascontiguousarray([t[1] for t in self.del_approx_transfers], dtype=np.int64),
                        np.ascontiguousarray([t[2] for t in self.del_approx_transfers], dtype=np.int64),
                        np.ascontiguousarray([t[3] for t in self.del_approx_transfers], dtype=np.float64),
                    )
                    self._del_approx_arrays = _tr_arrs
                _phys_sb.apply_del_approx_transfers_1d_native(_tr_arrs[0], _tr_arrs[1], _tr_arrs[2], _tr_arrs[3], eff_i)
            else:
                for src, d1, d2, w1 in self.del_approx_transfers:
                    val = float(eff_i[src])
                    if val != 0.0:
                        eff_i[d1] += w1 * val
                        eff_i[d2] += (1.0 - w1) * val
                        eff_i[src] = 0.0
        cached = self._packed_i32_cache
        if cached is None:
            r_idx, i_lo, i_hi, offs, flat = raw
            cached = (
                np.ascontiguousarray(r_idx, dtype=np.int32),
                np.ascontiguousarray(i_lo, dtype=np.int32),
                np.ascontiguousarray(i_hi, dtype=np.int32),
                np.ascontiguousarray(offs, dtype=np.int64),
                np.ascontiguousarray(flat, dtype=np.float64),
                np.ascontiguousarray(self.scale_x, dtype=np.float64) if self.scale_x is not None else None,
            )
            self._packed_i32_cache = cached
        r_i32, lo_i32, hi_i32, offs_i64, flat_f64, sx = cached
        from crystra.physics._native_bridge import get_native_physics

        phys = get_native_physics()
        synth_fn = getattr(phys, "synthesize_reflection_basis", None) if phys is not None else None
        if synth_fn is not None and r_i32.size >= 1:
            return synth_fn(
                int(self.x_eval.size),
                r_i32,
                lo_i32,
                hi_i32,
                offs_i64,
                flat_f64,
                np.ascontiguousarray(eff_i, dtype=np.float64),
                float(phase_scale),
                sx,
            )
        y = np.zeros_like(self.x_eval, dtype=np.float64)
        n_sl = int(r_i32.shape[0])
        for k in range(n_sl):
            amp = float(phase_scale) * float(eff_i[int(r_i32[k])])
            if amp != 0.0:
                y[int(lo_i32[k]) : int(hi_i32[k])] += amp * flat_f64[int(offs_i64[k]) : int(offs_i64[k + 1])]
        if self.scale_x is not None:
            y *= self.scale_x
        return y

    def synthesize(self, base_intensities: np.ndarray, *, phase_scale: float = 1.0) -> np.ndarray:
        """Compute `y_calc = phase_scale * sum_k base_intensities[k] * phi_k` (with `scale_x`)."""
        if self._packed_basis_raw is not None:
            return self._synthesize_from_packed_raw(base_intensities, phase_scale)
        eff_i = base_intensities
        if self.del_approx_transfers:
            eff_i = np.array(base_intensities, dtype=np.float64, copy=True)
            for src, d1, d2, w1 in self.del_approx_transfers:
                val = float(eff_i[src])
                eff_i[d1] += w1 * val
                eff_i[d2] += (1.0 - w1) * val
                eff_i[src] = 0.0
        if len(self.slices) >= 16:
            from crystra.physics._native_bridge import get_native_physics

            phys = get_native_physics()
            synth_fn = getattr(phys, "synthesize_reflection_basis", None) if phys is not None else None
            if synth_fn is not None:
                packed = getattr(self, "_packed_synth", None)
                if packed is None:
                    r_idx = np.fromiter((sl.refl_idx for sl in self.slices), dtype=np.int32, count=len(self.slices))
                    ilo_a = np.fromiter((sl.i_lo for sl in self.slices), dtype=np.int32, count=len(self.slices))
                    ihi_a = np.fromiter((sl.i_hi for sl in self.slices), dtype=np.int32, count=len(self.slices))
                    lens = ihi_a.astype(np.int64) - ilo_a.astype(np.int64)
                    offs = np.empty(len(self.slices) + 1, dtype=np.int64)
                    offs[0] = 0
                    np.cumsum(lens, out=offs[1:])
                    flat = np.ascontiguousarray(np.concatenate([sl.profile for sl in self.slices]), dtype=np.float64)
                    packed = (r_idx, ilo_a, ihi_a, offs, flat)
                    object.__setattr__(self, "_packed_synth", packed)
                r_idx, ilo_a, ihi_a, offs, flat = packed
                ik_arr = np.ascontiguousarray(eff_i, dtype=np.float64)
                sx_arr = (
                    np.ascontiguousarray(self.scale_x, dtype=np.float64)
                    if self.scale_x is not None
                    else None
                )
                return synth_fn(
                    int(self.x_eval.size),
                    r_idx,
                    ilo_a,
                    ihi_a,
                    offs,
                    flat,
                    ik_arr,
                    float(phase_scale),
                    sx_arr,
                )
        y = np.zeros_like(self.x_eval, dtype=np.float64)
        for sl in self.slices:
            amp = float(phase_scale) * float(eff_i[sl.refl_idx])
            if amp != 0.0:
                y[sl.i_lo : sl.i_hi] += amp * sl.profile
        if self.scale_x is not None:
            y *= self.scale_x
        return y

    def build_dense_basis_cols(self, *, phase_scale: float = 1.0) -> np.ndarray:
        """Assemble `(M_eval, K)` dense unit-intensity basis matrix (scaled by `phase_scale` and `scale_x`)."""
        m = self.x_eval.size
        k = self.n_reflections
        phi = np.zeros((m, k), dtype=np.float64)
        for sl in self.slices:
            phi[sl.i_lo : sl.i_hi, sl.refl_idx] += float(phase_scale) * sl.profile
        if self.scale_x is not None:
            phi *= self.scale_x[:, None]
        return phi

    def sum_basis_weights(self) -> np.ndarray:
        """Return `sum_m phi_k(x_m)` for each reflection `k` (already including `scale_x`)."""
        sums = np.zeros(self.n_reflections, dtype=np.float64)
        for sl in self.slices:
            prof = sl.profile
            if self.scale_x is not None:
                prof = prof * self.scale_x[sl.i_lo : sl.i_hi]
            sums[sl.refl_idx] += float(np.sum(prof))
        return sums


_BASIS_GRID_CACHE: dict[int, tuple[np.ndarray, float, float, float]] = {}


def _match_scaled_yobs_dx_expr_pl(
    expr: Any,
    doc: Any,
    state: Mapping[str, Any],
    scope_node: Any,
) -> float | None:
    """Return constant multiplier `k` if `expr` is `k * Yobs_dx_at(Xo/2Th)`, else `None`."""
    if expr is None:
        return None
    from crystra.inp.expr import BinaryOpNode, CallNode, UnaryOpNode, VarNode

    _bad = frozenset({"Xo", "2Th", "Th", "X", "D_spacing", "H", "K", "L", "M"})

    def _ev_c(node: Any) -> float | None:
        if _bad.intersection(node.referenced_vars(doc.functions)):
            return None
        try:
            ctx = build_scoped_eval_context(doc, {}, name_overrides=dict(state), scope_node=scope_node)
            v = float(node.eval_float(ctx))
            return v if math.isfinite(v) else None
        except Exception:
            return None

    def _w(node: Any) -> float | None:
        if isinstance(node, CallNode):
            if (
                node.func == "Yobs_dx_at"
                and len(node.args) == 1
                and isinstance(node.args[0], VarNode)
                and node.args[0].name in ("Xo", "2Th")
            ):
                return 1.0
            return None
        if isinstance(node, UnaryOpNode):
            inner = _w(node.operand)
            if inner is None:
                return None
            return inner if node.op == "+" else (-inner if node.op == "-" else None)
        if isinstance(node, BinaryOpNode):
            if node.op == "*":
                ls = _w(node.left)
                if ls is not None:
                    rv = _ev_c(node.right)
                    return (ls * rv) if rv is not None else None
                rs = _w(node.right)
                if rs is not None:
                    lv = _ev_c(node.left)
                    return (lv * rs) if lv is not None else None
            elif node.op == "/":
                ls = _w(node.left)
                if ls is not None:
                    rv = _ev_c(node.right)
                    return (ls / rv) if (rv is not None and abs(rv) > 1e-30) else None
        return None

    val = _w(expr)
    return float(val) if (val is not None and math.isfinite(val) and val > 0.0) else None


def _detect_hkl_discrete_branches(
    doc: Any,
    phase_node: Any,
    xdd_node: Any,
    base_state: Mapping[str, Any],
    h_arr: np.ndarray | None,
    k_arr: np.ndarray | None,
    l_arr: np.ndarray | None,
    mult_arr: np.ndarray | None,
    in_bounds_idx: Sequence[int],
    max_branches: int = 16,
) -> tuple[dict[int, tuple[Any, ...]], dict[tuple[Any, ...], tuple[float, float, float, float]]] | None:
    """Detect discrete `If(<hkl-cond>, ...)` branches when H/K/L only enter profile ops via conditions."""
    if doc is None or phase_node is None or h_arr is None or k_arr is None or l_arr is None or len(in_bounds_idx) == 0:
        return None
    from crystra.inp.ast_nodes import ConvNode, PeakTypeNode
    from crystra.inp.expr import BinaryOpNode, CallNode, ExprNode, IfBlockStmt, UnaryOpNode, VarNode

    _hkl_vars = frozenset({"H", "K", "L", "M"})
    _dyn_vars = frozenset({"Xo", "2Th", "Th", "X", "D_spacing"})
    cond_nodes: list[ExprNode] = []
    seen_cond_ids: set[int] = set()

    def _walk_expr(node: Any, in_cond: bool = False) -> bool:
        if node is None or not isinstance(node, ExprNode):
            return True
        if isinstance(node, VarNode):
            return in_cond or (node.name not in _hkl_vars)
        if isinstance(node, UnaryOpNode):
            return _walk_expr(node.operand, in_cond)
        if isinstance(node, BinaryOpNode):
            return _walk_expr(node.left, in_cond) and _walk_expr(node.right, in_cond)
        if isinstance(node, CallNode):
            if node.func == "If" and len(node.args) == 3:
                c0 = node.args[0]
                if isinstance(c0, ExprNode):
                    rv0 = c0.referenced_vars(doc.functions)
                    if rv0 & _hkl_vars:
                        if rv0 & _dyn_vars:
                            return False
                        if id(c0) not in seen_cond_ids:
                            seen_cond_ids.add(id(c0))
                            cond_nodes.append(c0)
                return _walk_expr(node.args[1], False) and _walk_expr(node.args[2], False)
            return all(_walk_expr(a, in_cond) for a in node.args)
        if isinstance(node, IfBlockStmt):
            for c_br, stmts_br in node.branches:
                if isinstance(c_br, ExprNode):
                    rv_b = c_br.referenced_vars(doc.functions)
                    if rv_b & _hkl_vars:
                        if rv_b & _dyn_vars:
                            return False
                        if id(c_br) not in seen_cond_ids:
                            seen_cond_ids.add(id(c_br))
                            cond_nodes.append(c_br)
                if not all(_walk_expr(s, False) for s in stmts_br):
                    return False
            return all(_walk_expr(s, False) for s in node.else_stmts)
        if not in_cond and (node.referenced_vars(doc.functions) & _hkl_vars):
            return False
        return True

    scopes: list[Any] = [phase_node]
    if xdd_node is not None and xdd_node is not phase_node:
        scopes.append(xdd_node)
    for sc in scopes:
        for ch in getattr(sc, "children", ()):
            if isinstance(ch, (ConvNode, PeakTypeNode)):
                for p in ch.node_params.values():
                    if isinstance(p, ParamDef) and p.expr is not None:
                        if not _walk_expr(p.expr, False):
                            return None
        for p in getattr(sc, "node_params", {}).values():
            if isinstance(p, ParamDef) and p.expr is not None:
                if (p.expr.referenced_vars(doc.functions) & _hkl_vars) and not _walk_expr(p.expr, False):
                    return None
    for p in doc.params.params_by_owner(phase_node):
        if p.keyword not in ("scale_pks", "th2_offset", "scale_phase_X") and p.expr is not None:
            if (p.expr.referenced_vars(doc.functions) & _hkl_vars) and not _walk_expr(p.expr, False):
                return None

    if not cond_nodes:
        return None
    ctx = build_scoped_eval_context(doc, {}, name_overrides=dict(base_state), scope_node=phase_node)
    refl_bkeys: dict[int, tuple[Any, ...]] = {}
    branch_reps: dict[tuple[Any, ...], tuple[float, float, float, float]] = {}
    for idx in in_bounds_idx:
        hv = float(int(h_arr[idx]))
        kv = float(int(k_arr[idx]))
        lv = float(int(l_arr[idx]))
        mv = float(mult_arr[idx]) if mult_arr is not None else 1.0
        ctx.reserved["H"] = hv
        ctx.reserved["K"] = kv
        ctx.reserved["L"] = lv
        ctx.reserved["M"] = mv
        try:
            bk = tuple(bool(abs(float(cn.eval_float(ctx))) > 0.5) for cn in cond_nodes)
        except Exception:
            return None
        refl_bkeys[idx] = bk
        if bk not in branch_reps:
            if len(branch_reps) >= max_branches:
                return None
            branch_reps[bk] = (hv, kv, lv, mv)
    return refl_bkeys, branch_reps


def evaluate_reflection_basis(
    phase_ctx: PhaseContext,
    x_grid: np.ndarray,
    hkls: HklTable | None,
    *,
    f2: np.ndarray | None = None,
    explicit_d: np.ndarray | None = None,
    explicit_th2: np.ndarray | None = None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    hkl_th2_bounds: tuple[float, float] | None = None,
    use_peak_buffer: bool | None = True,
    line_buffer_cache: OrderedDict[Any, Any] | dict[Any, Any] | None = None,
    line_buffer_key: Any = None,
    line_buffer_max_slots: int = 64,
    clip_to_hkl_bounds: bool | None = None,
    grid_dx: float | None = None,
    loc_dx_override: float | None = None,
) -> ReflectionBasis:
    """Compute per-reflection unit-intensity profiles (`scale=1, intensity=1*mult_or_1*scale_pks`) on `x_grid`."""
    x_eval = np.asarray(x_grid, dtype=np.float64)
    if not x_eval.flags.writeable and grid_dx is None:
        _b_hit = _BASIS_GRID_CACHE.get(id(x_eval))
        if _b_hit is not None and _b_hit[0] is x_eval:
            x_min, x_max, grid_dx = _b_hit[1], _b_hit[2], _b_hit[3]
        else:
            x_min = float(x_eval[0])
            x_max = float(x_eval[-1])
            if x_eval.size >= 2:
                diffs_b = np.diff(x_eval)
                d0_b = float(diffs_b[0]) if diffs_b.size > 0 else 0.0
                if d0_b > 0.0 and float(np.min(diffs_b)) >= d0_b * (1.0 - 1e-7) and float(np.max(diffs_b)) <= d0_b * (1.0 + 1e-7):
                    grid_dx = d0_b
                else:
                    pos_diffs = diffs_b[diffs_b > 0.0]
                    grid_dx = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.01
            else:
                grid_dx = 0.01
            if len(_BASIS_GRID_CACHE) > 64:
                _BASIS_GRID_CACHE.clear()
            _BASIS_GRID_CACHE[id(x_eval)] = (x_eval, x_min, x_max, grid_dx)
    else:
        x_min = float(x_eval[0])
        x_max = float(x_eval[-1])
        if grid_dx is None:
            if x_eval.size >= 2:
                diffs_b = np.diff(x_eval)
                d0_b = float(diffs_b[0]) if diffs_b.size > 0 else 0.0
                if d0_b > 0.0 and float(np.min(diffs_b)) >= d0_b * (1.0 - 1e-7) and float(np.max(diffs_b)) <= d0_b * (1.0 + 1e-7):
                    grid_dx = d0_b
                else:
                    pos_diffs = diffs_b[diffs_b > 0.0]
                    grid_dx = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.01
            else:
                grid_dx = 0.01

    doc = phase_ctx.doc
    phase_node = phase_ctx.phase_node
    xdd_node = phase_ctx.xdd_node
    base_state = dict(phase_ctx.state)

    em = phase_ctx.emission
    if em is None:
        lam_seed = float(phase_ctx.wavelength) if phase_ctx.wavelength is not None else 1.540596
        em = EmissionProfile.from_lines([(1.0, lam_seed, 0.001)])
    lam_ref = float(phase_ctx.wavelength) if phase_ctx.wavelength is not None else em.effective_wavelength()

    idl_names: list[str] = []
    for sc_n in (phase_node, xdd_node, doc.root if doc is not None else None):
        if sc_n is not None:
            for nm in sc_n.attrs.get("hkl_I_d2Th_dL", ()) or ():
                if str(nm) not in idl_names:
                    idl_names.append(str(nm))
    idl_arr_basis: np.ndarray | None = None
    off_arr_basis: np.ndarray | None = None
    if idl_names and hkls is not None and phase_ctx.cell is not None and len(hkls) > 0:
        from crystra.modules.stacking_faults import StackingFaultEngine

        if f2 is not None and len(f2) == len(hkls):
            i_no_scale_full = np.asarray(hkls.mult, dtype=np.float64) * np.asarray(f2, dtype=np.float64)
        else:
            i_no_scale_full = np.asarray(hkls.mult, dtype=np.float64)
        idl_arr_basis, off_arr_basis = StackingFaultEngine.compute_hkl_I_d2Th_dL(
            hkls, phase_ctx.cell, lam_ref, i_no_scale_full
        )

    if hkl_th2_bounds is not None:
        bound_lo, bound_hi = float(hkl_th2_bounds[0]), float(hkl_th2_bounds[1])
    else:
        bound_lo = x_min - float(phase_ctx.extra_x_left)
        bound_hi = x_max + float(phase_ctx.extra_x_right)
    clip_to_bounds = (
        bool(clip_to_hkl_bounds)
        if clip_to_hkl_bounds is not None
        else not (
            explicit_th2 is not None
            or explicit_d is not None
            or phase_ctx.phase_kind in ("d_Is", "xo_Is")
            or (phase_ctx.phase_kind == "hkl_Is" and bool(phase_ctx.explicit_peaks))
        )
    )
    if not clip_to_bounds:
        eff_lo = -math.inf
        eff_hi = math.inf
    elif phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is":
        eff_lo = bound_lo
        eff_hi = bound_hi
    else:
        eff_lo = max(0.0, bound_lo - 1.0)
        eff_hi = min(179.999, bound_hi)

    # Assemble reflection descriptors
    if hkls is not None:
        n_refl = len(hkls)
        d_arr = np.asarray(hkls.d_spacing, dtype=np.float64)
        if phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is":
            th2_arr = _eval_pk_xo_for_hkls(phase_ctx, hkls, d_arr, base_state, lam_ref, callbacks)
        else:
            th2_arr = hkls.two_theta(lam_ref)
        h_arr = hkls.h
        k_arr = hkls.k
        l_arr = hkls.l
    elif explicit_th2 is not None:
        th2_arr = np.asarray(explicit_th2, dtype=np.float64)
        n_refl = th2_arr.size
        d_arr = (
            np.asarray(explicit_d, dtype=np.float64)
            if explicit_d is not None
            else np.full(n_refl, np.nan, dtype=np.float64)
        )
        h_arr = k_arr = l_arr = None
    elif explicit_d is not None:
        d_arr = np.asarray(explicit_d, dtype=np.float64)
        n_refl = d_arr.size
        if phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is":
            th2_arr = _eval_pk_xo_for_hkls(phase_ctx, None, d_arr, base_state, lam_ref, callbacks)
        else:
            th2_arr = np.full(n_refl, np.nan, dtype=np.float64)
            for idx in range(n_refl):
                dv = float(d_arr[idx])
                if dv > 0.0:
                    ratio = lam_ref / (2.0 * dv)
                    if abs(ratio) <= 1.0:
                        th2_arr[idx] = 2.0 * math.degrees(math.asin(ratio))
        h_arr = k_arr = l_arr = None
    else:
        return ReflectionBasis(
            x_eval=x_eval,
            slices=(),
            th2_unshifted=np.zeros(0, dtype=np.float64),
            th2_shifted=np.zeros(0, dtype=np.float64),
            d_spacings=np.zeros(0, dtype=np.float64),
            scale_pks=np.ones(0, dtype=np.float64),
            scale_x=None,
            n_reflections=0,
        )

    # Texture factors
    tex_per_refl: list[dict[str, float]] = [{} for _ in range(n_refl)]
    tex_batch_map: dict[str, np.ndarray] = {}
    if n_refl > 0 and h_arr is not None and phase_ctx.cell is not None and (
        phase_ctx.march_dollase is not None or phase_ctx.spherical_harmonics is not None
    ):
        _tex_doc_cache: OrderedDict[tuple[Any, ...], tuple[list[dict[str, float]], dict[str, np.ndarray]]] | None = None
        _tex_ckey: tuple[Any, ...] | None = None
        _tex_hit: tuple[list[dict[str, float]], dict[str, np.ndarray]] | None = None
        if doc is not None and phase_ctx.spherical_harmonics is None and phase_ctx.march_dollase is not None:
            _tex_doc_cache = getattr(doc, "_pb_tex_eval_cache", None)
            if _tex_doc_cache is None:
                _tex_doc_cache = OrderedDict()
                try:
                    setattr(doc, "_pb_tex_eval_cache", _tex_doc_cache)
                except Exception:
                    _tex_doc_cache = None
            if _tex_doc_cache is not None:
                _c_t = phase_ctx.cell
                _md_sig = tuple(
                    (tuple(d_s.pref_dir), float(d_s.r), float(d_s.weight), d_s.name, bool(d_s.allow_zero))
                    for d_s in phase_ctx.march_dollase.directions
                )
                _tex_ckey = (
                    id(hkls),
                    n_refl,
                    id(phase_ctx.sg),
                    (float(_c_t.a), float(_c_t.b), float(_c_t.c), float(_c_t.al), float(_c_t.be), float(_c_t.ga)),
                    _md_sig,
                )
                _tex_hit = _tex_doc_cache.get(_tex_ckey)
        if _tex_hit is not None:
            assert _tex_doc_cache is not None and _tex_ckey is not None
            _tex_doc_cache.move_to_end(_tex_ckey)
            tex_per_refl, tex_batch_map = _tex_hit
        else:
            hkl_mat = np.column_stack([h_arr, k_arr, l_arr]).astype(np.float64)
            if phase_ctx.march_dollase is not None:
                md_dict = evaluate_march_dollase_values(
                    phase_ctx.march_dollase, hkl_mat, phase_ctx.cell, sg=phase_ctx.sg
                )
                for name, arr in md_dict.items():
                    arr_f = np.asarray(arr, dtype=np.float64)
                    tex_batch_map[name] = arr_f
                    for idx, val in enumerate(arr_f):
                        tex_per_refl[idx][name] = float(val)
            if phase_ctx.spherical_harmonics is not None:
                sh_dict = evaluate_spherical_harmonics_values(
                    phase_ctx.spherical_harmonics, hkl_mat, phase_ctx.cell, sg=phase_ctx.sg
                )
                for name, arr in sh_dict.items():
                    arr_f = np.asarray(arr, dtype=np.float64)
                    tex_batch_map[name] = arr_f
                    for idx, val in enumerate(arr_f):
                        tex_per_refl[idx][name] = float(val)
            if _tex_doc_cache is not None and _tex_ckey is not None:
                _tex_doc_cache[_tex_ckey] = (tex_per_refl, tex_batch_map)
                if len(_tex_doc_cache) > 128:
                    _tex_doc_cache.popitem(last=False)

    base_pt = phase_ctx.peak_type
    fpa_spec = phase_ctx.fpa_spec
    corr_spec = phase_ctx.corr_spec
    bound_pt = phase_ctx._bound_peak_type
    bound_conv = phase_ctx._bound_conv
    phase_cache = phase_ctx._eval_cache if phase_ctx._eval_cache is not None else {}

    eff_pk_step: float | None = phase_ctx.peak_calc_step
    if eff_pk_step is None and base_pt is not None and base_pt.x_calculation_step is not None:
        eff_pk_step = base_pt.effective_peak_calculation_step(grid_dx)
    if eff_pk_step is None and doc is None and fpa_spec is not None:
        eff_pk_step = fpa_spec.peak_calc_step
    if eff_pk_step is None or eff_pk_step <= 0.0:
        conv_s = phase_ctx.convolution_step if phase_ctx.convolution_step > 0.0 else 1.0
        eff_pk_step = grid_dx / conv_s

    del_kept_mask: np.ndarray | None = None
    del_transfers: list[tuple[int, int, int, float]] = []
    if phase_node is not None and n_refl >= 3:
        del_raw = phase_node.node_params.get("del_approx", phase_node.attrs.get("del_approx"))
        del_val = 0.0
        if del_raw is True:
            del_val = 1.0
        elif isinstance(del_raw, (int, float)) and not isinstance(del_raw, bool):
            del_val = float(del_raw)
        elif isinstance(del_raw, ParamDef) and doc is not None:
            del_val = _eval_param(
                del_raw, doc, scope_node=phase_node, state=base_state, rs_mm=phase_ctx.rs_mm, rp_mm=phase_ctx.rp_mm, lam_a=lam_ref
            )
        if del_val > 0.0:
            from crystra.modules.stacking_faults import StackingFaultEngine

            del_kept_mask, del_transfers = StackingFaultEngine.compute_del_approx_map(
                h_arr, k_arr, th2_arr, del_val, float(eff_pk_step)
            )

    use_buf = phase_ctx.use_peak_buffer if use_peak_buffer is None else bool(use_peak_buffer)
    has_non_buf_ops = False
    if fpa_spec is not None:
        has_non_buf_ops = any(
            isinstance(op, ModifyPeakOp) or type(op).__name__ in ("StackOp", "UserDefinedConvOp", "FtConvOp")
            for op in fpa_spec.ops
        )
    has_dyn_pk_step = _has_dynamic_peak_calc_step(phase_ctx)
    _dyn_pk_unif_yobs_dx = False
    if has_dyn_pk_step:
        _is_u_pk, _, _, _ = _grid_uniform_params(x_eval)
        if _is_u_pk and doc is not None:
            _cs_pk_b = phase_ctx.conv_step_param
            if _cs_pk_b is None and phase_ctx._peak_type_template is not None and isinstance(phase_ctx._peak_type_template.conv_raw, ParamDef):
                _cs_pk_b = phase_ctx._peak_type_template.conv_raw
            _xc_pk_b = phase_ctx.x_calc_step_param
            if _xc_pk_b is None and phase_ctx._peak_type_template is not None and isinstance(phase_ctx._peak_type_template.x_calc_raw, ParamDef):
                _xc_pk_b = phase_ctx._peak_type_template.x_calc_raw
            if (_cs_pk_b is None or _cs_pk_b.expr is None) and _xc_pk_b is not None:
                _yobs_dx_unif = _match_scaled_yobs_dx_expr_pl(_xc_pk_b.expr, doc, base_state, phase_node)
                if _yobs_dx_unif is not None and _yobs_dx_unif > 0.0:
                    _conv_s_unif = phase_ctx.convolution_step if phase_ctx.convolution_step > 0.0 else 1.0
                    eff_pk_step = float(grid_dx) * float(_yobs_dx_unif) / _conv_s_unif
                    _dyn_pk_unif_yobs_dx = True
    can_use_peak_buffer = (
        use_buf
        and not phase_ctx.has_hkl_dependent_profile
        and not phase_ctx.wppm_ops
        and not phase_ctx.has_hkl_dependent_wppm
        and not getattr(phase_ctx, "_has_angle_dependent_wppm", False)
        and em.absorption_edge is None
        and not has_non_buf_ops
        and phase_ctx.pk_xo_param is None
        and (not has_dyn_pk_step or _dyn_pk_unif_yobs_dx)
    )
    if can_use_peak_buffer and (
        fpa_spec is None
        or not fpa_spec.ops
        or all(isinstance(op, (LorConvOp, GaussConvOp)) for op in fpa_spec.ops)
    ):
        if base_pt is not None and not base_pt.numerical_area:
            _no_ops_pb = fpa_spec is None or not fpa_spec.ops
            if _no_ops_pb and base_pt.kind in ("spv", "pvii", "spvii"):
                can_use_peak_buffer = False
            elif (_no_ops_pb and base_pt.kind == "pv") or (not _no_ops_pb and base_pt.kind in ("fp", "pv")):
                _probe_dx = float(grid_dx)
                if _probe_dx > 0.0:
                    _probe_x_min = float(x_min)
                    _probe_x_max = float(x_max)
                    _probe_ths = [
                        0.5 * math.radians(max(1.0, min(175.0, _probe_x_min))),
                        0.5 * math.radians(max(1.0, min(175.0, 0.5 * (_probe_x_min + _probe_x_max)))),
                        0.5 * math.radians(max(1.0, min(175.0, _probe_x_max))),
                    ]
                    _probe_ref_lh = em.reference_line().lh if em.lines else 0.0
                    _probe_lh_0 = (float(em.lines[0].lh) / _probe_ref_lh) if (_probe_ref_lh > 0.0 and em.lines) else 1.0
                    for _pth in _probe_ths:
                        _pt_probe = bound_pt.eval_at(_pth, peak_calc_step=eff_pk_step) if bound_pt is not None else base_pt
                        if fpa_spec is not None and fpa_spec.ops:
                            _ops_probe = fpa_spec.ops_at(_pth, eff_pk_step)
                            _pt_probe = _absorb_lg_conv_ops(_pt_probe, _ops_probe)
                        _cl_p, _cg_p = (
                            em.component_widths_2th(_pth)
                            if lam_ref != 0.0
                            else (np.zeros(max(1, len(em.lines))), np.zeros(max(1, len(em.lines))))
                        )
                        _fw_p = _approx_peak_fwhm(
                            _pt_probe,
                            float(_cl_p[0]) if len(_cl_p) else 0.0,
                            float(_cg_p[0]) if len(_cg_p) else 0.0,
                            _probe_lh_0,
                        )
                        if _fw_p < 2.0 * _probe_dx:
                            can_use_peak_buffer = False
                            break
    can_use_idl_bucket_buffer = False
    if (
        not can_use_peak_buffer
        and use_buf
        and phase_ctx.has_hkl_dependent_profile
        and idl_arr_basis is not None
        and fpa_spec is not None
        and fpa_spec.peak_buffer_based_on is not None
        and not phase_ctx.spherical_harmonics
        and not phase_ctx.wppm_ops
        and not phase_ctx.has_hkl_dependent_wppm
        and not getattr(phase_ctx, "_has_angle_dependent_wppm", False)
        and em.absorption_edge is None
        and not has_non_buf_ops
        and phase_ctx.pk_xo_param is None
        and not has_dyn_pk_step
        and doc is not None
    ):
        _sc_idl: list[AstNode] = []
        _cur_sc: AstNode | None = phase_node
        while _cur_sc is not None:
            _sc_idl.append(_cur_sc)
            _cur_sc = _cur_sc.parent
        if xdd_node is not None and xdd_node not in _sc_idl:
            _sc_idl.append(xdd_node)
        if doc.root not in _sc_idl:
            _sc_idl.append(doc.root)
        if not _scope_has_hkl_dependence(
            _sc_idl,
            doc,
            set(tex_batch_map.keys()) if tex_batch_map else set(),
            include_wppm=False,
            include_idl=False,
        ):
            can_use_idl_bucket_buffer = True

    idl_line_buffers: dict[int, list[PeakBuffer]] = {}
    idl_bucket_step = 0.005
    if can_use_idl_bucket_buffer and idl_arr_basis is not None and idl_names:
        _idl_max = float(np.max(idl_arr_basis)) if idl_arr_basis.size > 0 else 0.0
        _use_tol_for_idl = _peak_buffer_based_on_uses_idl(doc, phase_node, xdd_node, idl_names)
        _tol_raw = (
            float(fpa_spec.peak_buffer_based_on_tol)
            if (
                _use_tol_for_idl
                and fpa_spec is not None
                and fpa_spec.peak_buffer_based_on_tol is not None
                and fpa_spec.peak_buffer_based_on_tol > 0.0
            )
            else 0.005
        )
        _raw_idl_step = max(_tol_raw, _idl_max / 64.0)
        if _raw_idl_step <= _tol_raw * (1.0 + 1e-12):
            idl_bucket_step = _tol_raw
        else:
            idl_bucket_step = _tol_raw * (2.0 ** math.ceil(math.log2(_raw_idl_step / _tol_raw)))
    elif can_use_idl_bucket_buffer:
        can_use_idl_bucket_buffer = False

    can_use_hkl_branch_buffer = False
    hkl_refl_branches: dict[int, tuple[Any, ...]] = {}
    hkl_branch_reps: dict[tuple[Any, ...], tuple[float, float, float, float]] = {}
    hkl_branch_buffers: dict[tuple[Any, ...], list[PeakBuffer]] = {}
    _hb_cache_hit_ids: set[int] = set()
    if (
        not can_use_peak_buffer
        and not can_use_idl_bucket_buffer
        and use_buf
        and phase_ctx.has_hkl_dependent_profile
        and idl_arr_basis is None
        and not phase_ctx.wppm_ops
        and not phase_ctx.has_hkl_dependent_wppm
        and not getattr(phase_ctx, "_has_angle_dependent_wppm", False)
        and em.absorption_edge is None
        and not has_non_buf_ops
        and phase_ctx.pk_xo_param is None
        and not has_dyn_pk_step
        and doc is not None
        and (base_pt is None or base_pt.kind == "fp")
    ):
        _probe_idx_hb = [
            i for i in range(n_refl)
            if (del_kept_mask is None or del_kept_mask[i])
            and math.isfinite(float(th2_arr[i]))
            and eff_lo <= float(th2_arr[i]) <= eff_hi
        ]
        _det_hb = _detect_hkl_discrete_branches(
            doc,
            phase_node,
            xdd_node,
            base_state,
            h_arr,
            k_arr,
            l_arr,
            hkls.mult if hkls is not None else None,
            _probe_idx_hb,
            max_branches=16,
        )
        if _det_hb is not None:
            hkl_refl_branches, hkl_branch_reps = _det_hb
            _geom_hb: list[Any] = []
            _xg_min = float(np.min(x_eval)) if x_eval.size > 0 else None
            _xg_max = float(np.max(x_eval)) if x_eval.size > 0 else None
            for _bk_hb, (_hr, _kr, _lr, _mr) in hkl_branch_reps.items():
                _hb_full_key = (line_buffer_key, ("hkl_br", _bk_hb)) if line_buffer_key is not None else None
                _hb_list: list[PeakBuffer] | None = None
                if line_buffer_cache is not None and _hb_full_key is not None:
                    if isinstance(line_buffer_cache, OrderedDict):
                        _hb_hit = line_buffer_cache.get(_hb_full_key)
                        if _hb_hit is not None:
                            line_buffer_cache.move_to_end(_hb_full_key)
                            _hb_list = _hb_hit
                            for _pb_hb in _hb_hit:
                                _hb_cache_hit_ids.add(id(_pb_hb))
                    elif line_buffer_cache.get("key") == _hb_full_key:
                        _hb_list = line_buffer_cache.get("buffers")
                        if _hb_list is not None:
                            for _pb_hb in _hb_list:
                                _hb_cache_hit_ids.add(id(_pb_hb))
                if _hb_list is None:
                    _hb_list = _build_line_peak_buffers(
                        em=em,
                        phase_ctx=phase_ctx,
                        fpa_spec=fpa_spec,
                        base_pt=base_pt,
                        eff_pk_step=eff_pk_step,
                        grid_dx=grid_dx,
                        lam_ref=lam_ref,
                        base_state=base_state,
                        extra_state={"H": _hr, "K": _kr, "L": _lr, "M": _mr},
                        x_min_grid=_xg_min,
                        x_max_grid=_xg_max,
                        geom_cache=_geom_hb,
                    )
                    if line_buffer_cache is not None and _hb_full_key is not None:
                        if isinstance(line_buffer_cache, OrderedDict):
                            line_buffer_cache[_hb_full_key] = _hb_list
                            max_slots = max(256, int(line_buffer_max_slots))
                            while len(line_buffer_cache) > max_slots:
                                line_buffer_cache.popitem(last=False)
                        else:
                            line_buffer_cache["key"] = _hb_full_key
                            line_buffer_cache["buffers"] = _hb_list
                hkl_branch_buffers[_bk_hb] = _hb_list
            if hkl_branch_buffers:
                can_use_hkl_branch_buffer = True

    line_buffers: list[PeakBuffer] | None = None
    _lbc_cache_hit = False
    if can_use_peak_buffer:
        if line_buffer_cache is not None and line_buffer_key is not None:
            if isinstance(line_buffer_cache, OrderedDict):
                hit = line_buffer_cache.get(line_buffer_key)
                if hit is not None:
                    line_buffer_cache.move_to_end(line_buffer_key)
                    line_buffers = hit
                    _lbc_cache_hit = True
            elif line_buffer_cache.get("key") == line_buffer_key:
                line_buffers = line_buffer_cache.get("buffers")
                if line_buffers is not None:
                    _lbc_cache_hit = True
        if line_buffers is None:
            line_buffers = _build_line_peak_buffers(
                em=em,
                phase_ctx=phase_ctx,
                fpa_spec=fpa_spec,
                base_pt=base_pt,
                eff_pk_step=eff_pk_step,
                grid_dx=grid_dx,
                lam_ref=lam_ref,
                base_state=base_state,
                x_min_grid=(float(np.min(x_eval)) if x_eval.size > 0 else None),
                x_max_grid=(float(np.max(x_eval)) if x_eval.size > 0 else None),
            )
            if line_buffer_cache is not None and line_buffer_key is not None:
                if isinstance(line_buffer_cache, OrderedDict):
                    line_buffer_cache[line_buffer_key] = line_buffers
                    max_slots = max(1, int(line_buffer_max_slots))
                    while len(line_buffer_cache) > max_slots:
                        line_buffer_cache.popitem(last=False)
                else:
                    line_buffer_cache["key"] = line_buffer_key
                    line_buffer_cache["buffers"] = line_buffers

    ref_lh_orig = em.reference_line().lh
    slices: list[ReflectionProfileSlice] = []
    th2_shifted_arr = np.copy(th2_arr)
    spks_arr = np.ones(n_refl, dtype=np.float64)
    _hoisted_rl_b = phase_ctx.cell.reciprocal_lengths if phase_ctx.cell is not None else None

    def _make_refl_state(
        th_r_v: float,
        th2_0_v: float,
        d_val_v: float | None,
        hkl_v: tuple[float, float, float] | None,
        tex_v: Mapping[str, float],
        orig_idx: int,
        pk_step_v: float | None,
    ) -> dict[str, Any]:
        rs_dict = dict(base_state)
        rs_dict["Lam"] = lam_ref
        rs_dict["Th"] = th_r_v
        rs_dict["Xo"] = th2_0_v
        rs_dict["2Th"] = th2_0_v
        rs_dict["Rs"] = phase_ctx.rs_mm
        rs_dict["Rp"] = phase_ctx.rp_mm
        if pk_step_v is not None:
            rs_dict["Peak_Calculation_Step"] = pk_step_v
        else:
            rs_dict.pop("Peak_Calculation_Step", None)
        if d_val_v is not None:
            rs_dict["D_spacing"] = d_val_v
        if hkl_v is not None:
            rs_dict["H"] = hkl_v[0]
            rs_dict["K"] = hkl_v[1]
            rs_dict["L"] = hkl_v[2]
        if phase_ctx.cell is not None:
            rs_dict.setdefault("a", phase_ctx.cell.a)
            rs_dict.setdefault("b", phase_ctx.cell.b)
            rs_dict.setdefault("c", phase_ctx.cell.c)
            rs_dict.setdefault("al", phase_ctx.cell.al)
            rs_dict.setdefault("be", phase_ctx.cell.be)
            rs_dict.setdefault("ga", phase_ctx.cell.ga)
            rs_dict.setdefault("Lpa", phase_ctx.cell.a)
            rs_dict.setdefault("Lpb", phase_ctx.cell.b)
            rs_dict.setdefault("Lpc", phase_ctx.cell.c)
            rl_b = _hoisted_rl_b if _hoisted_rl_b is not None else phase_ctx.cell.reciprocal_lengths
            rs_dict.setdefault("A_star", rl_b[0])
            rs_dict.setdefault("B_star", rl_b[1])
            rs_dict.setdefault("C_star", rl_b[2])
            rs_dict.setdefault("cell_volume", phase_ctx.cell.volume)
        for tk, tv in tex_v.items():
            rs_dict[tk] = tv
        if idl_arr_basis is not None and off_arr_basis is not None and orig_idx < idl_arr_basis.size:
            idl_v = float(idl_arr_basis[orig_idx])
            off_v = float(off_arr_basis[orig_idx])
            for idl_nm in idl_names:
                rs_dict[idl_nm] = idl_v
            rs_dict["__hkl_I_d2Th_dL_offset__"] = off_v
        return rs_dict

    # Batch precompute th2_offset, scale_pks, and emission projections for active reflections
    _in_b_mask = np.isfinite(th2_arr) & (th2_arr >= eff_lo) & (th2_arr <= eff_hi)
    if del_kept_mask is not None:
        _in_b_mask &= del_kept_mask
    idx_arr = np.flatnonzero(_in_b_mask)
    in_bounds_idx = idx_arr  # int64 ndarray
    batch_pos_map: dict[int, int] | None = None
    th2_off_batch: np.ndarray | None = None
    spks_batch: np.ndarray | None = None
    em_batch_th2: np.ndarray | None = None
    em_batch_w: np.ndarray | None = None
    em_batch_l: np.ndarray | None = None
    em_batch_g: np.ndarray | None = None
    pre_pk_steps: np.ndarray | None = None
    pre_loc_dxs: np.ndarray | None = None
    pre_refl_states: list[dict[str, Any] | None] | None = None

    if idx_arr.size > 0:
        th2_in = th2_arr[idx_arr]
        th_in = np.radians(0.5 * th2_in)
        d_in_slice = d_arr[idx_arr]
        d_in_all = bool(np.all(np.isfinite(d_in_slice)))
        d_in = d_in_slice if d_in_all else None

        need_pre_pk_step = bool(
            has_dyn_pk_step
            or (
                (phase_ctx.pk_xo_param is not None or float(np.max(th2_in)) > 180.0)
                and (phase_ctx.x_calculation_step is None or phase_ctx.x_calculation_step <= 0.0)
            )
        )
        if need_pre_pk_step:
            n_in = len(in_bounds_idx)
            if loc_dx_override is not None:
                pre_loc_dxs = np.full(n_in, float(loc_dx_override), dtype=np.float64)
            else:
                is_unif_pre, _x0_pre, _invdx_pre, nx_pre = _grid_uniform_params(x_eval)
                if is_unif_pre or x_eval.size < 2:
                    pre_loc_dxs = np.full(n_in, float(grid_dx), dtype=np.float64)
                else:
                    pos_pre = np.searchsorted(x_eval, th2_in)
                    dx_pre = np.empty(n_in, dtype=np.float64)
                    m_lo_p = pos_pre <= 0
                    m_hi_p = pos_pre >= nx_pre
                    m_mid_p = ~(m_lo_p | m_hi_p)
                    if np.any(m_lo_p):
                        dx_pre[m_lo_p] = float(x_eval[1] - x_eval[0])
                    if np.any(m_hi_p):
                        dx_pre[m_hi_p] = float(x_eval[-1] - x_eval[-2])
                    if np.any(m_mid_p):
                        pm_p = pos_pre[m_mid_p]
                        dx_pre[m_mid_p] = x_eval[pm_p] - x_eval[pm_p - 1]
                    pre_loc_dxs = np.where(dx_pre > 0.0, dx_pre, float(grid_dx))

            conv_s_static = phase_ctx.convolution_step if phase_ctx.convolution_step > 0.0 else 1.0
            if has_dyn_pk_step:
                cs_p_b = phase_ctx.conv_step_param
                if cs_p_b is None and phase_ctx._peak_type_template is not None and isinstance(phase_ctx._peak_type_template.conv_raw, ParamDef):
                    cs_p_b = phase_ctx._peak_type_template.conv_raw
                xc_p_b = phase_ctx.x_calc_step_param
                if xc_p_b is None and phase_ctx._peak_type_template is not None and isinstance(phase_ctx._peak_type_template.x_calc_raw, ParamDef):
                    xc_p_b = phase_ctx._peak_type_template.x_calc_raw

                _yobs_dx_sc = (
                    _match_scaled_yobs_dx_expr_pl(xc_p_b.expr, doc, base_state, phase_node)
                    if (doc is not None and (cs_p_b is None or cs_p_b.expr is None) and xc_p_b is not None)
                    else None
                )
                if _yobs_dx_sc is not None:
                    pre_pk_steps = (np.where(pre_loc_dxs > 0.0, pre_loc_dxs, eff_pk_step * conv_s_static) * float(_yobs_dx_sc)) / conv_s_static
                    pre_refl_states = None
                else:
                    pre_pk_steps = np.empty(n_in, dtype=np.float64)
                    pre_refl_states = [None] * n_in
                    for b_i, orig_i in enumerate(in_bounds_idx):
                        th2_v_i = float(th2_in[b_i])
                        th_r_i = float(th_in[b_i])
                        d_v_i = float(d_arr[orig_i]) if math.isfinite(d_arr[orig_i]) else None
                        hkl_i: tuple[float, float, float] | None = None
                        if h_arr is not None and k_arr is not None and l_arr is not None:
                            hkl_i = (float(int(h_arr[orig_i])), float(int(k_arr[orig_i])), float(int(l_arr[orig_i])))
                        st_i = _make_refl_state(
                            th_r_i, th2_v_i, d_v_i, hkl_i, tex_per_refl[orig_i], orig_i, None
                        )
                        pk_s_i, loc_dx_i = _eval_reflection_pk_step(
                            phase_ctx,
                            x_eval,
                            th2_v_i,
                            th_r_i,
                            d_v_i,
                            st_i,
                            lam_ref,
                            eff_pk_step,
                            grid_dx,
                            callbacks,
                            hkl=hkl_i,
                        )
                        st_i["Peak_Calculation_Step"] = pk_s_i
                        pre_refl_states[b_i] = st_i
                        pre_pk_steps[b_i] = pk_s_i
                        pre_loc_dxs[b_i] = loc_dx_i
            else:
                if phase_ctx.x_calculation_step is None or phase_ctx.x_calculation_step <= 0.0:
                    if phase_ctx.pk_xo_param is not None:
                        pre_pk_steps = pre_loc_dxs / conv_s_static
                    else:
                        pre_pk_steps = np.where(th2_in > 180.0, pre_loc_dxs / conv_s_static, eff_pk_step)
                else:
                    pre_pk_steps = np.full(n_in, eff_pk_step, dtype=np.float64)

        _prof_extra: dict[str, np.ndarray] = {}
        batch_pk_step: float | np.ndarray = pre_pk_steps if pre_pk_steps is not None else eff_pk_step
        if doc is not None:
            hkl_in = (
                np.column_stack([h_arr[idx_arr], k_arr[idx_arr], l_arr[idx_arr]]).astype(np.float64)
                if (h_arr is not None and k_arr is not None and l_arr is not None)
                else None
            )
            tex_in = (
                {k: arr[idx_arr] for k, arr in tex_batch_map.items()}
                if tex_batch_map
                else None
            )
            idl_extra: dict[str, np.ndarray] | None = None
            if idl_arr_basis is not None and off_arr_basis is not None and idl_names:
                idl_arr_in = idl_arr_basis[idx_arr]
                off_arr_in = off_arr_basis[idx_arr]
                idl_extra = {nm: idl_arr_in for nm in idl_names}
                idl_extra["__hkl_I_d2Th_dL_offset__"] = off_arr_in
            if tex_in:
                _prof_extra.update(tex_in)
            if idl_extra:
                _prof_extra.update(idl_extra)
            if hkl_in is not None:
                _prof_extra["H"] = hkl_in[:, 0]
                _prof_extra["K"] = hkl_in[:, 1]
                _prof_extra["L"] = hkl_in[:, 2]

            if corr_spec is not None:
                th2_off_batch = evaluate_phase_th2_offset_batch(
                    corr_spec,
                    doc,
                    phase_node=phase_node,
                    xdd_node=xdd_node,
                    th_rad_arr=th_in,
                    hkl_arr=hkl_in,
                    d_spacing_arr=d_in,
                    cell=phase_ctx.cell,
                    lam_a=lam_ref,
                    state=base_state,
                    callbacks=callbacks,
                    eval_cache=phase_cache,
                    peak_calc_step=batch_pk_step,
                    extra_array_vars=idl_extra,
                )
                spks_batch = evaluate_phase_scale_pks_batch(
                    corr_spec,
                    doc,
                    phase_node=phase_node,
                    xdd_node=xdd_node,
                    th_rad_arr=th_in,
                    hkl_arr=hkl_in,
                    d_spacing_arr=d_in,
                    cell=phase_ctx.cell,
                    lam_a=lam_ref,
                    state=base_state,
                    texture_values_batch=tex_in,
                    callbacks=callbacks,
                    eval_cache=phase_cache,
                    peak_calc_step=batch_pk_step,
                    extra_array_vars=idl_extra,
                )

        if (
            phase_ctx.phase_kind != "xo_Is"
            and phase_ctx.pk_xo_param is None
            and lam_ref > 0.0
            and d_in is not None
            and np.all(d_in > 0.0)
        ):
            em_batch_th2, em_batch_w, em_batch_l, em_batch_g = em.project_d_spacings_batch(d_in)
        elif not (not em.no_th_dependence and em.effective_wavelength() == 0.0):
            em_batch_th2, em_batch_w, em_batch_l, em_batch_g = em.project_two_thetas_batch(th2_in)
        else:
            _lo_em = np.asarray(em._lo_arr, dtype=np.float64)
            em_batch_th2 = th2_in[:, None] + _lo_em[None, :]
            em_batch_w = np.asarray(em._la_arr, dtype=np.float64)
            em_batch_l = np.zeros_like(em_batch_th2)
            em_batch_g = np.zeros_like(em_batch_th2)

    n_em_lines = len(em.lines)
    lh_ratios = [
        (float(em.lines[k_l].lh) / ref_lh_orig) if ref_lh_orig > 0.0 else 1.0
        for k_l in range(n_em_lines)
    ]
    can_fast_pt_ops = (
        bound_pt is not None
        and bound_conv is not None
    )
    _pb_fast_global = bool(
        (
            (can_use_idl_bucket_buffer and (base_pt is None or base_pt.kind == "fp"))
            or (can_use_hkl_branch_buffer and (base_pt is None or base_pt.kind == "fp"))
            or (line_buffers is not None and (base_pt is None or base_pt.kind == "fp"))
        )
        and em.absorption_edge is None
        and not has_non_buf_ops
    )
    _batch_pt_pack = None
    _batch_ops_list = None
    _batch_ops_deferred = False

    def _ensure_batch_ops() -> list[tuple[ConvOp, ...]] | None:
        nonlocal _batch_ops_list, _batch_ops_deferred, _batch_pt_pack
        if _batch_ops_list is None and _batch_ops_deferred:
            _batch_ops_deferred = False
            assert th_in is not None
            _batch_ops_list = bound_conv.ops_batch(  # type: ignore[union-attr]
                th_in,
                peak_calc_step=batch_pk_step,
                d_spacing_arr=d_in,
                extra_array_vars=_prof_extra or None,
            )
            if _batch_ops_list is None:
                _batch_pt_pack = None
        return _batch_ops_list

    if (
        can_fast_pt_ops
        and not _pb_fast_global
        and idl_arr_basis is None
        and len(in_bounds_idx) > 0
        and hasattr(bound_pt, "eval_batch")
        and hasattr(bound_conv, "ops_batch")
    ):
        assert th_in is not None
        _batch_pt_pack = bound_pt.eval_batch(
            th_in,
            peak_calc_step=batch_pk_step,
            d_spacing_arr=d_in,
            extra_array_vars=_prof_extra or None,
        )
        if _batch_pt_pack is not None:
            if (
                line_buffers is None
                and not can_use_idl_bucket_buffer
                and not can_use_hkl_branch_buffer
                and not phase_ctx.has_hkl_dependent_profile
                and getattr(bound_conv, "_ops_at_cache", None) is not None
                and getattr(phase_ctx, "pk_xo_param", None) is None
                and not (has_dyn_pk_step and pre_refl_states is not None)
                and getattr(bound_conv, "_packed_unbuf_cache", None) is not None
            ):
                _batch_ops_deferred = True
            else:
                _batch_ops_list = bound_conv.ops_batch(
                    th_in,
                    peak_calc_step=batch_pk_step,
                    d_spacing_arr=d_in,
                    extra_array_vars=_prof_extra or None,
                )
                if _batch_ops_list is None:
                    _batch_pt_pack = None
    if _batch_pt_pack is not None:
        _b_pt_params, _b_pt_lor, _b_pt_gauss, _b_pt_kind, _b_pt_flags = _batch_pt_pack
        _b_fpf, _b_mav, _b_nlgc, _b_na = _b_pt_flags
        _b_conv_s = bound_pt.static_conv_step
        _b_xcalc_s = bound_pt.static_x_calc_step
        _b_buf_s = bound_pt.static_buf_step
    need_refl_state = bool(
        doc is not None
        and line_buffers is None
        and (
            not can_fast_pt_ops
            or ((phase_ctx.has_hkl_dependent_profile or has_dyn_pk_step) and _batch_pt_pack is None)
            or phase_ctx.has_hkl_dependent_wppm
            or getattr(phase_ctx, "_has_angle_dependent_wppm", False)
            or em.absorption_edge is not None
            or idl_arr_basis is not None
            or (has_dyn_pk_step and pre_refl_states is not None)
        )
    )

    is_unif, x0_g, inv_dx, n_x = _grid_uniform_params(x_eval)
    unif_dx = float(loc_dx_override) if loc_dx_override is not None else (
        float(x_eval[1] - x_eval[0]) if (is_unif and x_eval.size >= 2 and float(x_eval[1] - x_eval[0]) > 0.0) else grid_dx
    )
    if pre_loc_dxs is None and loc_dx_override is not None and len(in_bounds_idx) > 0:
        pre_loc_dxs = np.full(len(in_bounds_idx), float(loc_dx_override), dtype=np.float64)
    elif pre_loc_dxs is None and not is_unif and len(in_bounds_idx) > 0 and x_eval.size >= 2:
        pos_a = np.searchsorted(x_eval, th2_in)
        dx_a = np.empty(len(in_bounds_idx), dtype=np.float64)
        m_lo = pos_a <= 0
        m_hi = pos_a >= x_eval.size
        m_mid = ~(m_lo | m_hi)
        if np.any(m_lo):
            dx_a[m_lo] = float(x_eval[1] - x_eval[0])
        if np.any(m_hi):
            dx_a[m_hi] = float(x_eval[-1] - x_eval[-2])
        if np.any(m_mid):
            pm = pos_a[m_mid]
            dx_a[m_mid] = x_eval[pm] - x_eval[pm - 1]
        pre_loc_dxs = np.where(dx_a > 0.0, dx_a, grid_dx)

    from crystra.physics._native_bridge import (
        PEAK_KIND_MAP as _PEAK_KIND_MAP,
        evaluate_reflection_basis_batch_native as _eval_basis_native,
        get_native_physics as _get_native_physics,
        pack_abs_edge_native as _pack_abs_edge_native,
        pack_conv_ops_batch as _pack_conv_ops_pl,
        populate_peak_buffer_anchors_native as _populate_pb_anchors_native,
        populate_peak_buffer_exact_angles_native as _populate_pb_exact_native,
    )

    _phys_pl = _get_native_physics()
    _ae_packed_pl = (
        _pack_abs_edge_native(em, doc, phase_node)
        if _phys_pl is not None
        else None
    )
    _native_basis_items: list[tuple[Any, ...]] = []
    _native_pb_meta: dict[int, tuple[PeakBuffer, int, dict[str, Any] | None]] = {}
    _deferred_slices: dict[int, tuple[float, list[tuple[PeakBuffer, int, int, float, float]], list[tuple[int, int, np.ndarray]]]] = {}
    _immediate_slices: dict[int, ReflectionProfileSlice] = {}
    _had_pre_deferred_immediate = False

    _unbuf_ops_ok_cache: dict[int, bool] = {}

    def _can_native_unbuf_pl(
        pt_cand: PeakTypeSpec,
        ops_cand: Sequence[ConvOp],
        wppm_cand: Sequence[WppmConvOp],
    ) -> bool:
        if _phys_pl is None or _ae_packed_pl is None:
            return False
        if pt_cand.kind not in _PEAK_KIND_MAP:
            return False
        if getattr(ops_cand, "_no_modify_peak", False):
            _ops_ok = True
        else:
            _oid = id(ops_cand)
            _ops_ok = _unbuf_ops_ok_cache.get(_oid)
            if _ops_ok is None:
                _ops_ok = True
                for _op_c in ops_cand:
                    if isinstance(_op_c, ModifyPeakOp):
                        _ops_ok = False
                        break
                _unbuf_ops_ok_cache[_oid] = _ops_ok
        if not _ops_ok:
            return False
        if wppm_cand and any(getattr(wop, "_native_wppm_shape", None) is None for wop in wppm_cand):
            return False
        return True

    _has_modify_peak_fb = (
        fpa_spec is not None and any(isinstance(_op, ModifyPeakOp) for _op in fpa_spec.ops)
    )
    _fast_basis_done = False
    _unbuf_fast_basis_done = False
    _fast_basis_res_fb = None
    _packed_conv_ops_snap_pl: Any = None
    _ufd_base_snap_pl: Any = None

    def _try_fast_native_unbuf_basis() -> tuple[bool, Any]:
        if not (
            not _has_modify_peak_fb
            and len(in_bounds_idx) > 0
            and _phys_pl is not None
            and _ae_packed_pl is not None
            and _batch_pt_pack is not None
            and (_batch_ops_list is not None or _batch_ops_deferred)
            and not (
                phase_ctx.wppm_ops
                or phase_ctx.has_hkl_dependent_wppm
                or getattr(phase_ctx, "_has_angle_dependent_wppm", False)
            )
            and th2_off_batch is not None
            and spks_batch is not None
            and em_batch_th2 is not None
            and em_batch_w is not None
            and em_batch_l is not None
            and em_batch_g is not None
            and not (has_dyn_pk_step and pre_refl_states is not None)
        ):
            return False, None
        _pk_ki_fb = _PEAK_KIND_MAP.get(_b_pt_kind)
        if _pk_ki_fb is None:
            return False, None
        if _batch_ops_list is not None:
            _ops_ok_fb = bool(
                getattr(_batch_ops_list, "_no_modify_peak", False)
                or (
                    not phase_ctx.has_hkl_dependent_profile
                    and (len(_batch_ops_list) == 0 or not any(isinstance(_op, ModifyPeakOp) for _op in _batch_ops_list[0]))
                )
                or (
                    not _has_modify_peak_fb
                    and bound_conv is not None
                    and not any(isinstance(op_t, ModifyPeakOp) for op_t in getattr(bound_conv, "_template_ops", ()))
                    and getattr(bound_conv, "_has_dynamic_modify_peak", None) is False
                )
                or all(not any(isinstance(_op, ModifyPeakOp) for _op in _row) for _row in _batch_ops_list)
            )
        else:
            _ops_ok_fb = bool(
                not _has_modify_peak_fb
                and bound_conv is not None
                and not any(isinstance(op_t, ModifyPeakOp) for op_t in getattr(bound_conv, "_template_ops", ()))
                and getattr(bound_conv, "_has_dynamic_modify_peak", None) is False
            )
            if not _ops_ok_fb:
                _b_ops_chk = _ensure_batch_ops()
                if _b_ops_chk is None:
                    return False, None
                _ops_ok_fb = all(not any(isinstance(_op, ModifyPeakOp) for _op in _row) for _row in _b_ops_chk)
        if not _ops_ok_fb:
            return False, None
        _n_fb = len(in_bounds_idx)
        _ridx_fb = np.asarray(in_bounds_idx, dtype=np.int64)
        _th2_0_fb = np.ascontiguousarray(th2_in, dtype=np.float64)
        _pk_steps_fb = (
            np.ascontiguousarray(pre_pk_steps, dtype=np.float64)
            if pre_pk_steps is not None
            else np.full(_n_fb, float(eff_pk_step), dtype=np.float64)
        )
        _u_bc_fb = getattr(phase_ctx, "_bound_conv", None)
        _packed_ops_fb = None
        _u_ckey_fb = None
        if (
            _u_bc_fb is not None
            and not phase_ctx.has_hkl_dependent_profile
        ):
            if getattr(_u_bc_fb, "_ops_at_cache", None) is not None and getattr(phase_ctx, "pk_xo_param", None) is None:
                _uc_fb = getattr(_u_bc_fb, "_packed_unbuf_cache", None)
                if _uc_fb is None:
                    _uc_fb = {}
                    object.__setattr__(_u_bc_fb, "_packed_unbuf_cache", _uc_fb)
                _u_ckey_fb = (
                    "multi",
                    _th2_0_fb.tobytes(),
                    _pk_steps_fb.tobytes(),
                    float(phase_ctx.rs_mm),
                    float(phase_ctx.rp_mm),
                )
                _packed_ops_fb = _uc_fb.get(_u_ckey_fb)
            elif doc is not None and phase_node is not None and line_buffer_key is not None:
                _uc_fb = getattr(phase_ctx, "_global_unbuf_pack_cache", None)
                if _uc_fb is None:
                    _uc_fb = globals().setdefault("_PACKED_UNBUF_GLOBAL_CACHE", {})
                _u_ckey_fb = (
                    id(doc),
                    id(phase_node),
                    line_buffer_key,
                    _th2_0_fb.tobytes(),
                    _pk_steps_fb.tobytes(),
                    float(phase_ctx.rs_mm),
                    float(phase_ctx.rp_mm),
                )
                _packed_ops_fb = _uc_fb.get(_u_ckey_fb)
        if _packed_ops_fb is None:
            _b_ops_use = _ensure_batch_ops()
            if _b_ops_use is None:
                return False, None
            _packed_ops_fb = _pack_conv_ops_pl(
                _b_ops_use,
                dx_per_item=_pk_steps_fb,
                rs_mm=float(phase_ctx.rs_mm),
                rp_mm=float(phase_ctx.rp_mm),
                phys_mod=_phys_pl,
                allow_precomputed_ft_ud=True,
            )
            if _packed_ops_fb is not None and _u_ckey_fb is not None:
                _uc_fb = (
                    getattr(_u_bc_fb, "_packed_unbuf_cache", None)
                    if (getattr(_u_bc_fb, "_ops_at_cache", None) is not None and getattr(phase_ctx, "pk_xo_param", None) is None)
                    else globals().setdefault("_PACKED_UNBUF_GLOBAL_CACHE", {})
                )
                if _uc_fb is not None:
                    if len(_uc_fb) > 64:
                        _uc_fb.clear()
                    _uc_fb[_u_ckey_fb] = _packed_ops_fb
        if _packed_ops_fb is None:
            return False, None
        _loc_dxs_fb = (
            np.ascontiguousarray(pre_loc_dxs, dtype=np.float64)
            if pre_loc_dxs is not None
            else np.full(_n_fb, float(unif_dx), dtype=np.float64)
        )
        _unb_fb_a = np.full(
            _n_fb,
            1 if (phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is") else 0,
            dtype=np.int8,
        )
        _ymin_fb_v = (
            float(em.ymin_on_ymax)
            if (em.ymin_on_ymax is not None and phase_ctx.pk_xo_param is None)
            else -1.0
        )
        _has_ae_fb, _ae_p_fb = _ae_packed_pl
        _res_fb = _phys_pl.evaluate_reflection_basis_native(
            np.ascontiguousarray(x_eval, dtype=np.float64),
            _ridx_fb,
            _th2_0_fb,
            np.ascontiguousarray(th2_off_batch, dtype=np.float64),
            np.ascontiguousarray(spks_batch, dtype=np.float64),
            _pk_steps_fb,
            _loc_dxs_fb,
            _unb_fb_a,
            float(phase_ctx.rs_mm),
            float(phase_ctx.rp_mm),
            float(lam_ref),
            _ymin_fb_v,
            np.ascontiguousarray(em_batch_th2, dtype=np.float64),
            np.ascontiguousarray(em_batch_w, dtype=np.float64),
            np.ascontiguousarray(em_batch_l, dtype=np.float64),
            np.ascontiguousarray(em_batch_g, dtype=np.float64),
            np.asarray(lh_ratios, dtype=np.float64),
            np.ascontiguousarray(em._lo_arr, dtype=np.float64),
            int(_pk_ki_fb),
            bool(_b_fpf),
            bool(_b_mav),
            bool(_b_nlgc),
            bool(_b_na),
            np.ascontiguousarray(_b_pt_params, dtype=np.float64),
            np.ascontiguousarray(_b_pt_lor, dtype=np.float64),
            np.ascontiguousarray(_b_pt_gauss, dtype=np.float64),
            _packed_ops_fb[0],
            _packed_ops_fb[1],
            _packed_ops_fb[2],
            _packed_ops_fb[3],
            _packed_ops_fb[4],
            bool(_has_ae_fb),
            _ae_p_fb,
            np.zeros(_n_fb + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty((0, 12), dtype=np.float64),
            np.empty(0, dtype=np.int8),
            _packed_ops_fb[5],
            _packed_ops_fb[6],
            _packed_ops_fb[7],
        )
        if _res_fb is not None:
            spks_arr[_ridx_fb] = spks_batch
            th2_shifted_arr[_ridx_fb] = _th2_0_fb + th2_off_batch
            nonlocal _packed_conv_ops_snap_pl, _ufd_base_snap_pl
            _packed_conv_ops_snap_pl = (
                id(phase_ctx),
                float(phase_ctx.rs_mm),
                float(phase_ctx.rp_mm),
                _th2_0_fb.tobytes(),
                _pk_steps_fb.tobytes(),
                d_in.tobytes() if (phase_ctx.has_hkl_dependent_profile and d_in is not None) else b"",
                _packed_ops_fb,
            )
            if (
                not phase_ctx.wppm_ops
                and not phase_ctx.has_hkl_dependent_wppm
                and not getattr(phase_ctx, "_has_angle_dependent_wppm", False)
            ):
                _pre_k_fb = (
                    (_packed_ops_fb[5], _packed_ops_fb[6], _packed_ops_fb[7])
                    if (_packed_ops_fb[5] is not None and _packed_ops_fb[6] is not None and _packed_ops_fb[7] is not None)
                    else None
                )
                _ufd_base_snap_pl = (
                    id(phase_ctx),
                    _th2_0_fb,
                    np.ascontiguousarray(th2_off_batch, dtype=np.float64),
                    np.ascontiguousarray(spks_batch, dtype=np.float64),
                    _pk_steps_fb,
                    _loc_dxs_fb,
                    _unb_fb_a,
                    np.ascontiguousarray(em_batch_th2, dtype=np.float64),
                    np.ascontiguousarray(em_batch_l, dtype=np.float64),
                    np.ascontiguousarray(em_batch_g, dtype=np.float64),
                    np.ascontiguousarray(_b_pt_params, dtype=np.float64),
                    np.ascontiguousarray(_b_pt_lor, dtype=np.float64),
                    np.ascontiguousarray(_b_pt_gauss, dtype=np.float64),
                    int(_pk_ki_fb),
                    (bool(_b_fpf), bool(_b_mav), bool(_b_nlgc), bool(_b_na)),
                    _packed_ops_fb[2],
                    _pre_k_fb,
                )
            return True, _res_fb
        return False, None

    if line_buffers is None and not can_use_idl_bucket_buffer and not can_use_hkl_branch_buffer:
        _fast_basis_done, _fast_basis_res_fb = _try_fast_native_unbuf_basis()
        _unbuf_fast_basis_done = _fast_basis_done
        if not _fast_basis_done and _batch_ops_deferred:
            _ensure_batch_ops()

    _pb_batch_mode = ""
    _pb_static_ops_batch: tuple[ConvOp, ...] | None = None
    if (
        not _fast_basis_done
        and not _has_modify_peak_fb
        and not has_non_buf_ops
        and base_pt is not None
        and em.absorption_edge is None
        and _phys_pl is not None
        and em_batch_th2 is not None
        and th2_off_batch is not None
        and spks_batch is not None
        and len(in_bounds_idx) > 0
    ):
        if (
            line_buffers is not None
            and not can_use_idl_bucket_buffer
            and not can_use_hkl_branch_buffer
            and base_pt.kind == "fp"
            and len(line_buffers) == n_em_lines
            and any(not getattr(pb, "is_noop", True) for pb in line_buffers)
        ):
            _pb_batch_mode = "line"
        elif (
            line_buffers is not None
            and not can_use_idl_bucket_buffer
            and not can_use_hkl_branch_buffer
            and base_pt.kind in ("pv", "spv")
            and len(line_buffers) == n_em_lines
            and _batch_pt_pack is not None
            and _batch_ops_list is not None
            and em_batch_l is not None
            and em_batch_g is not None
            and (not has_dyn_pk_step or pre_refl_states is None)
            and not phase_ctx.has_hkl_dependent_profile
            and not (phase_ctx.wppm_ops or phase_ctx.has_hkl_dependent_wppm or getattr(phase_ctx, "_has_angle_dependent_wppm", False))
            and any(not getattr(pb, "is_noop", True) for pb in line_buffers)
        ):
            if fpa_spec is None or not fpa_spec.ops:
                _pb_static_ops_batch = ()
                _pb_batch_mode = "line"
            elif bound_conv is not None:
                _sc_p = getattr(bound_conv, "_static_patched", None)
                if _sc_p is not None:
                    _pb_static_ops_batch = _sc_p
                    _pb_batch_mode = "line"
                else:
                    _inn_bc = getattr(bound_conv, "_inner", None)
                    _sc_i = getattr(_inn_bc, "static_ops", None) if _inn_bc is not None else None
                    if _sc_i is not None:
                        _pb_static_ops_batch = _sc_i
                        _pb_batch_mode = "line"
                    elif len(_batch_ops_list) == len(in_bounds_idx):
                        _pb_batch_mode = "line"
        elif (
            can_use_idl_bucket_buffer
            and idl_arr_basis is not None
            and (
                base_pt.kind == "fp"
                or (
                    phase_ctx.pk_xo_param is None
                    and x_max <= 180.0
                    and (fpa_spec is None or fpa_spec.aberration_range_change_allowed is None)
                    and not (
                        not base_pt.numerical_area
                        and base_pt.kind in ("pv", "spv", "pvii", "spvii")
                        and (fpa_spec is None or not fpa_spec.ops)
                        and bound_conv is None
                    )
                )
            )
        ):
            _pb_batch_mode = "idl"
        elif (
            can_use_hkl_branch_buffer
            and hkl_branch_buffers
            and base_pt.kind == "fp"
            and all(
                (not getattr(_pb_x, "_cluster_members", None) or len(_pb_x._cluster_members) <= 1)
                for _bl in hkl_branch_buffers.values()
                for _pb_x in _bl
            )
        ):
            _pb_batch_mode = "hkl_br"

    if _pb_batch_mode:
        _ridx_pb = np.asarray(in_bounds_idx, dtype=np.int64)
        _th2_0_pb = np.ascontiguousarray(th2_in, dtype=np.float64)
        _th2_off_pb = np.ascontiguousarray(th2_off_batch, dtype=np.float64)
        _spks_pb = np.ascontiguousarray(spks_batch, dtype=np.float64)
        _n_pb = int(_ridx_pb.size)
        _r_ilo_min = np.full(_n_pb, n_x, dtype=np.int64)
        _r_ihi_max = np.zeros(_n_pb, dtype=np.int64)
        _pb_line_jobs: list[tuple[int, PeakBuffer, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None]] = []
        _pb_groups: list[tuple[list[PeakBuffer], np.ndarray | None, dict[str, Any] | None]] = []
        _pb_mode_ok = True
        if _pb_batch_mode == "line":
            assert line_buffers is not None
            _pb_groups.append((line_buffers, None, None))
        elif _pb_batch_mode == "idl":
            assert idl_arr_basis is not None
            _idl_vals_in = idl_arr_basis[_ridx_pb] if _ridx_pb.size > 0 else np.empty(0, dtype=np.float64)
            _q_arr_idl = np.rint(_idl_vals_in / idl_bucket_step).astype(np.int64)
            _q_ord = np.argsort(_q_arr_idl, kind="mergesort")
            _q_sorted = _q_arr_idl[_q_ord]
            _q_uniq, _q_starts = np.unique(_q_sorted, return_index=True)
            _q_groups_list = np.split(_q_ord, _q_starts[1:]) if _q_uniq.size > 0 else ()
            _q_groups: dict[int, Any] = {int(qv): pos_a for qv, pos_a in zip(_q_uniq.tolist(), _q_groups_list)}
            _xg_min_idl = float(np.min(x_eval)) if x_eval.size > 0 else None
            _idl_dict_hit: dict[int, list[PeakBuffer]] | None = None
            if line_buffer_cache is not None and line_buffer_key is not None:
                _idl_dict_ckey = ("idl", line_buffer_key, round(idl_bucket_step, 12), tuple(idl_names))
                _hit_d = line_buffer_cache.get(_idl_dict_ckey)
                if isinstance(_hit_d, dict):
                    _idl_dict_hit = _hit_d
                    if hasattr(line_buffer_cache, "move_to_end"):
                        line_buffer_cache.move_to_end(_idl_dict_ckey)
                else:
                    _idl_dict_hit = {}
                    line_buffer_cache[_idl_dict_ckey] = _idl_dict_hit
                    if hasattr(line_buffer_cache, "popitem"):
                        while len(line_buffer_cache) > max(32, int(line_buffer_max_slots)):
                            line_buffer_cache.popitem(last=False)
            _idl_geom_cache_pb: list[Any] = []
            for _q_v, _pos_list_q in _q_groups.items():
                _b_list = idl_line_buffers.get(_q_v)
                _idl_val_q = _q_v * idl_bucket_step
                _extra_q = {_nm: _idl_val_q for _nm in idl_names}
                if _b_list is None and _idl_dict_hit is not None:
                    _b_list = _idl_dict_hit.get(_q_v)
                    if _b_list is not None:
                        idl_line_buffers[_q_v] = _b_list
                _idl_ckey = (line_buffer_key, ("idl_br", _q_v, idl_bucket_step)) if line_buffer_key is not None else None
                if _b_list is None and line_buffer_cache is not None and _idl_ckey is not None and isinstance(line_buffer_cache, OrderedDict):
                    _b_hit = line_buffer_cache.get(_idl_ckey)
                    if _b_hit is not None:
                        line_buffer_cache.move_to_end(_idl_ckey)
                        _b_list = _b_hit
                        idl_line_buffers[_q_v] = _b_list
                if _b_list is None:
                    _b_list = _build_line_peak_buffers(
                        em=em,
                        phase_ctx=phase_ctx,
                        fpa_spec=fpa_spec,
                        base_pt=base_pt,
                        eff_pk_step=eff_pk_step,
                        grid_dx=grid_dx,
                        lam_ref=lam_ref,
                        base_state=base_state,
                        extra_state=_extra_q,
                        ignore_based_on=True,
                        x_min_grid=_xg_min_idl,
                        geom_cache=_idl_geom_cache_pb,
                    )
                    idl_line_buffers[_q_v] = _b_list
                    if _idl_dict_hit is not None:
                        _idl_dict_hit[_q_v] = _b_list
                    elif line_buffer_cache is not None and _idl_ckey is not None and isinstance(line_buffer_cache, OrderedDict):
                        line_buffer_cache[_idl_ckey] = _b_list
                        max_slots = max(256, int(line_buffer_max_slots))
                        while len(line_buffer_cache) > max_slots:
                            line_buffer_cache.popitem(last=False)
                if len(_b_list) != n_em_lines or any(getattr(_pb_x, "_cluster_members", None) and len(_pb_x._cluster_members) > 1 for _pb_x in _b_list):
                    _pb_mode_ok = False
                    break
                _pb_groups.append((_b_list, np.asarray(_pos_list_q, dtype=np.int64), _extra_q))
        else:
            assert hkl_refl_branches and hkl_branch_buffers
            _br_groups: dict[tuple[Any, ...], list[int]] = {}
            for _bp_i, _orig_i in enumerate(_ridx_pb.tolist()):
                _bk_r = hkl_refl_branches.get(int(_orig_i))
                if _bk_r is None or _bk_r not in hkl_branch_buffers:
                    _pb_mode_ok = False
                    break
                _br_groups.setdefault(_bk_r, []).append(_bp_i)
            if _pb_mode_ok:
                for _bk_r, _pos_list_b in _br_groups.items():
                    _hr_b, _kr_b, _lr_b, _mr_b = hkl_branch_reps[_bk_r]
                    _b_list = hkl_branch_buffers[_bk_r]
                    if len(_b_list) != n_em_lines:
                        _pb_mode_ok = False
                        break
                    _pb_groups.append((_b_list, np.asarray(_pos_list_b, dtype=np.int64), {"H": _hr_b, "K": _kr_b, "L": _lr_b, "M": _mr_b}))

        _pb_nonfp_hw_by_line: dict[int, np.ndarray] | None = None
        if _pb_mode_ok and _pb_batch_mode == "line" and base_pt.kind != "fp":
            assert em_batch_l is not None and em_batch_g is not None and _batch_pt_pack is not None
            _pb_nonfp_hw_by_line = {}
            _static_ops_b = _pb_static_ops_batch if _pb_static_ops_batch is not None else ()
            _min_step_b = pre_loc_dxs if pre_loc_dxs is not None else float(unif_dx)
            _dx_vec_b = _min_step_b if isinstance(_min_step_b, np.ndarray) else np.full(_n_pb, float(_min_step_b), dtype=np.float64)
            _unb_base_b = bool(phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is")
            _ymin_lfac_b = 0.5 * math.sqrt(max(1.0 / max(float(em.ymin_on_ymax), 1e-6) - 1.0, 1.0))
            _rs_mm_b = float(phase_ctx.rs_mm)
            _dyn_fpa_pad_const: np.ndarray | None = None
            _dyn_has_ops_b = False
            if _pb_static_ops_batch is None:
                assert _batch_ops_list is not None
                _dyn_has_ops_b = any(bool(_ops_r) for _ops_r in _batch_ops_list)
                if not _dyn_has_ops_b:
                    _dyn_fpa_pad_const = np.zeros(_n_pb, dtype=np.float64)
                elif all(
                    len(_ops_r) == 1 and type(_ops_r[0]) is CirclesConvOp
                    for _ops_r in _batch_ops_list
                ):
                    _dyn_fpa_pad_const = np.fromiter(
                        (abs(float(_ops_r[0].value)) for _ops_r in _batch_ops_list),
                        dtype=np.float64,
                        count=_n_pb,
                    )
                elif not any(
                    isinstance(_op_r, (AxialConvOp, CapillaryConvOp, LpsdConvOp))
                    for _ops_r in _batch_ops_list
                    for _op_r in _ops_r
                ):
                    from crystra.physics.simulator import _estimate_op_hw_with_dx as _est_op_hw_dx_b

                    _dyn_fpa_pad_const = np.array(
                        [
                            sum(_est_op_hw_dx_b(_op_r, 30.0, _rs_mm_b, float(_dx_vec_b[_ri])) for _op_r in _batch_ops_list[_ri])
                            for _ri in range(_n_pb)
                        ],
                        dtype=np.float64,
                    )
            _has_ops_or_na_b = bool(_static_ops_b) or _dyn_has_ops_b or bool(_b_na)
            assert line_buffers is not None
            for _k_line in range(n_em_lines):
                _w_k = float(em._la_arr[_k_line])
                if _w_k == 0.0:
                    continue
                _pb_k = line_buffers[_k_line]
                if _pb_k.is_noop:
                    continue
                _hw_pb = float(_pb_k.half_window_deg)
                _th2_l0_k = np.asarray(em_batch_th2[:, _k_line], dtype=np.float64)
                _tth_all = _th2_l0_k + _th2_off_pb
                _fin_all = np.isfinite(_th2_l0_k)
                _lor_w = np.abs(em_batch_l[:, _k_line]) + np.abs(_b_pt_lor)
                _lh_k = abs(float(lh_ratios[_k_line]))
                if _b_pt_kind == "pv":
                    _lor_w = _lor_w + np.abs(_b_pt_params[:, 0]) * _lh_k
                else:  # "spv"
                    _lor_w = _lor_w + np.maximum(np.abs(_b_pt_params[:, 0]), np.abs(_b_pt_params[:, 1])) * _lh_k
                _gauss_w = np.hypot(em_batch_g[:, _k_line], _b_pt_gauss)
                _lor_wing = np.where(_lor_w > 0.0, _lor_w * _ymin_lfac_b, 0.0)
                _gauss_wing = 5.0 * _gauss_w
                if _dyn_fpa_pad_const is not None:
                    _fpa_pad = _dyn_fpa_pad_const
                elif _pb_static_ops_batch is None:
                    from crystra.physics.simulator import _estimate_op_hw_with_dx as _est_op_hw_dx_b

                    assert _batch_ops_list is not None
                    _tth_safe_b = np.where(_fin_all, _tth_all, 30.0)
                    _fpa_pad = np.array(
                        [
                            sum(_est_op_hw_dx_b(_op_r, float(_tth_safe_b[_ri]), _rs_mm_b, float(_dx_vec_b[_ri])) for _op_r in _batch_ops_list[_ri])
                            for _ri in range(_n_pb)
                        ],
                        dtype=np.float64,
                    )
                else:
                    _fpa_pad = np.zeros(_n_pb, dtype=np.float64)
                if _static_ops_b:
                    for _op_b in _static_ops_b:
                        if isinstance(_op_b, ExpConvConstOp):
                            if _op_b.limit is not None:
                                _fpa_pad += abs(float(_op_b.limit))
                            else:
                                _c_e = abs(float(_op_b.const))
                                _fpa_pad += np.where((_dx_vec_b > 0.0) & (_c_e <= 0.5 * _dx_vec_b), 0.0, _c_e)
                        elif isinstance(_op_b, AxialConvOp):
                            _th2_r = np.radians(np.where(_fin_all, _tth_all, 30.0))
                            _sin_2th = np.maximum(np.abs(np.sin(_th2_r)), 1e-3)
                            _tan_2th = np.abs(np.tan(_th2_r))
                            _abs_tan = np.where(_tan_2th > 1e-4, _tan_2th, 1e4)
                            _eff_rs = _op_b.rs if _op_b.rs is not None else _rs_mm_b
                            _eff_rp = _op_b.rp if _op_b.rp is not None else _eff_rs
                            _g1 = 0.0 if _op_b.primary_soller_angle == 0.0 else 0.5 * (_op_b.filament_length + _op_b.sample_length) / _eff_rp
                            if _op_b.primary_soller_angle is not None and _op_b.primary_soller_angle > 0.0:
                                _g1 = min(_g1, 0.5 * math.radians(_op_b.primary_soller_angle))
                            _g2 = 0.0 if _op_b.secondary_soller_angle == 0.0 else 0.5 * (_op_b.sample_length + _op_b.receiving_slit_length) / _eff_rs
                            if _op_b.secondary_soller_angle is not None and _op_b.secondary_soller_angle > 0.0:
                                _g2 = min(_g2, 0.5 * math.radians(_op_b.secondary_soller_angle))
                            _fpa_pad += np.degrees(0.5 * (_g1 * _g1 + _g2 * _g2) / _abs_tan + _g1 * _g2 / _sin_2th) + 0.1
                        elif isinstance(_op_b, CapillaryConvOp):
                            _eff_rs = _op_b.rs if _op_b.rs is not None else _rs_mm_b
                            _hd = 0.5 * math.degrees(_op_b.diameter_mm / _eff_rs)
                            if _op_b.beam_mode == "divergent":
                                _fpa_pad += _hd * (2.0 * np.abs(np.cos(np.radians(0.5 * np.where(_fin_all, _tth_all, 30.0))))) + 0.05
                            elif _op_b.beam_mode == "convergent":
                                _fpa_pad += _hd * (2.0 * np.abs(np.sin(np.radians(0.5 * np.where(_fin_all, _tth_all, 30.0))))) + 0.05
                            else:
                                _fpa_pad += _hd + 0.05
                        elif isinstance(_op_b, LpsdConvOp):
                            if _op_b.th2_range_deg > 0.0 and _op_b.eq_div_deg > 0.0 and _op_b.eq_sample_len_mm > 0.0:
                                _eff_rs = _op_b.rs if _op_b.rs is not None else _rs_mm_b
                                _th0 = 0.5 * np.radians(np.where(_fin_all, _tth_all, 30.0))
                                _sin_th0 = np.maximum(np.abs(np.sin(_th0)), 1e-4)
                                _alpha_r = math.radians(_op_b.th2_range_deg)
                                _gamma_r = math.radians(_op_b.eq_div_deg)
                                _s_est = np.minimum(0.5 * _op_b.eq_sample_len_mm, 0.5 * _gamma_r * _eff_rs / _sin_th0)
                                _tan_th0 = np.maximum(np.abs(np.tan(_th0)), 0.05)
                                _est_r = 2.0 * (_s_est / _eff_rs) * math.sin(0.25 * _alpha_r) + 0.6 * (_s_est / _eff_rs) ** 2 / _tan_th0
                                _fpa_pad += np.degrees(_est_r) + 0.05
                        else:
                            _fpa_pad += _estimate_op_half_width(_op_b, 30.0, _rs_mm_b)
                _raw_span = np.maximum(_lor_wing, _gauss_wing) + _fpa_pad + 0.5
                _unb_v = _unb_base_b | (_tth_all > 180.0) | (_fpa_pad > 18.0)
                _non_fp_cap = np.where((_lor_w > 1.0) | (not _has_ops_or_na_b), 60.0, 18.0)
                _hw_vec = np.where(
                    _unb_v,
                    np.maximum(np.maximum(1.5, 2.0 * _min_step_b), _raw_span),
                    np.maximum(1.5, np.minimum(_raw_span, _non_fp_cap)),
                )
                _in_rng = _fin_all & (_tth_all + _hw_vec >= x_min) & (_tth_all - _hw_vec <= x_max)
                if np.any(_in_rng):
                    _chk_pos = np.flatnonzero(_in_rng)
                    _hw_chk = _hw_vec[_chk_pos]
                    _tth_chk = _tth_all[_chk_pos]
                    _over_m = _hw_chk > _hw_pb + 1e-6
                    if np.any(_over_m):
                        _tlo_q = _tth_chk - _hw_chk
                        _thi_q = _tth_chk + _hw_chk
                        _cm_b = getattr(_pb_k, "_cluster_members", None)
                        if _cm_b is not None and len(_cm_b) > 1:
                            for _jm_b in _cm_b:
                                _tj_b = np.asarray(em_batch_th2[_chk_pos, _jm_b], dtype=np.float64) + _th2_off_pb[_chk_pos]
                                _fjm = np.isfinite(_tj_b)
                                _tlo_q = np.where(_fjm, np.minimum(_tlo_q, _tj_b - _hw_chk), _tlo_q)
                                _thi_q = np.where(_fjm, np.maximum(_thi_q, _tj_b + _hw_chk), _thi_q)
                        _ilo_q = np.searchsorted(x_eval, _tlo_q, side="left")
                        _ihi_q = np.searchsorted(x_eval, _thi_q, side="right")
                        _byp_m = (
                            _over_m
                            & (_ihi_q > _ilo_q)
                            & (
                                (x_eval[np.minimum(_ilo_q, max(0, n_x - 1))] < _tth_chk - _hw_pb)
                                | (x_eval[np.maximum(_ihi_q - 1, 0)] > _tth_chk + _hw_pb)
                            )
                        )
                        if np.any(_byp_m):
                            _pb_mode_ok = False
                            break
                _pb_nonfp_hw_by_line[_k_line] = _hw_vec

        if not _pb_mode_ok and _pb_batch_mode in ("line", "idl"):
            _fast_basis_done, _fast_basis_res_fb = _try_fast_native_unbuf_basis()
            _unbuf_fast_basis_done = _fast_basis_done
        if _pb_mode_ok:
            for _grp_pbs, _grp_pos, _grp_extra in _pb_groups:
                for _k_line in range(n_em_lines):
                    _w_k = float(em._la_arr[_k_line])
                    if _w_k == 0.0:
                        continue
                    _pb_k = _grp_pbs[_k_line]
                    if _pb_k.is_noop:
                        continue
                    _hw_arr_k = _pb_nonfp_hw_by_line.get(_k_line) if _pb_nonfp_hw_by_line is not None else None
                    _hw_k = _hw_arr_k if _hw_arr_k is not None else float(_pb_k.half_window_deg)
                    if _grp_pos is None:
                        _th2_l0_k = np.asarray(em_batch_th2[:, _k_line], dtype=np.float64)
                        _tth_k = _th2_l0_k + _th2_off_pb
                        _valid_k = np.isfinite(_th2_l0_k) & (_tth_k + _hw_k >= x_min) & (_tth_k - _hw_k <= x_max)
                        if not np.any(_valid_k):
                            continue
                        _vpos = np.flatnonzero(_valid_k)
                        _tth_v = _tth_k[_vpos]
                        _hw_v = _hw_k[_vpos] if isinstance(_hw_k, np.ndarray) else _hw_k
                    else:
                        _th2_l0_g = np.asarray(em_batch_th2[_grp_pos, _k_line], dtype=np.float64)
                        _tth_g = _th2_l0_g + _th2_off_pb[_grp_pos]
                        _hw_g = _hw_k[_grp_pos] if isinstance(_hw_k, np.ndarray) else _hw_k
                        _valid_k = np.isfinite(_th2_l0_g) & (_tth_g + _hw_g >= x_min) & (_tth_g - _hw_g <= x_max)
                        if not np.any(_valid_k):
                            continue
                        _vpos = _grp_pos[_valid_k]
                        _th2_l0_k = _th2_l0_g
                        _tth_v = _tth_g[_valid_k]
                        _hw_v = _hw_g[_valid_k] if isinstance(_hw_g, np.ndarray) else _hw_g
                    if is_unif:
                        _ilo_v = np.clip(np.ceil((_tth_v - _hw_v - x0_g) * inv_dx).astype(np.int64), 0, n_x)
                        _ihi_v = np.clip(np.floor((_tth_v + _hw_v - x0_g) * inv_dx).astype(np.int64) + 1, 0, n_x)
                        _ml1 = (_ilo_v > 0) & (x_eval[np.maximum(_ilo_v - 1, 0)] >= (_tth_v - _hw_v))
                        while np.any(_ml1):
                            _ilo_v[_ml1] -= 1
                            _ml1 = (_ilo_v > 0) & (x_eval[np.maximum(_ilo_v - 1, 0)] >= (_tth_v - _hw_v))
                        _ml2 = (_ilo_v < n_x) & (x_eval[np.minimum(_ilo_v, n_x - 1)] < (_tth_v - _hw_v))
                        while np.any(_ml2):
                            _ilo_v[_ml2] += 1
                            _ml2 = (_ilo_v < n_x) & (x_eval[np.minimum(_ilo_v, n_x - 1)] < (_tth_v - _hw_v))
                        _mh1 = (_ihi_v > 0) & (x_eval[np.maximum(_ihi_v - 1, 0)] > (_tth_v + _hw_v))
                        while np.any(_mh1):
                            _ihi_v[_mh1] -= 1
                            _mh1 = (_ihi_v > 0) & (x_eval[np.maximum(_ihi_v - 1, 0)] > (_tth_v + _hw_v))
                        _mh2 = (_ihi_v < n_x) & (x_eval[np.minimum(_ihi_v, n_x - 1)] <= (_tth_v + _hw_v))
                        while np.any(_mh2):
                            _ihi_v[_mh2] += 1
                            _mh2 = (_ihi_v < n_x) & (x_eval[np.minimum(_ihi_v, n_x - 1)] <= (_tth_v + _hw_v))
                    else:
                        _ilo_v = np.searchsorted(x_eval, _tth_v - _hw_v, side="left")
                        _ihi_v = np.searchsorted(x_eval, _tth_v + _hw_v, side="right")
                    _keep_v = _ihi_v > _ilo_v
                    if not np.any(_keep_v):
                        continue
                    _sel_pos = _vpos[_keep_v]
                    _ilo_keep = _ilo_v[_keep_v]
                    _ihi_keep = _ihi_v[_keep_v]
                    _r_ilo_min[_sel_pos] = np.minimum(_r_ilo_min[_sel_pos], _ilo_keep)
                    _r_ihi_max[_sel_pos] = np.maximum(_r_ihi_max[_sel_pos], _ihi_keep)
                    _pb_line_jobs.append((
                        _k_line,
                        _pb_k,
                        _sel_pos,
                        em_batch_th2[_sel_pos, _k_line] if _grp_pos is not None else _th2_l0_k[_sel_pos],
                        _th2_off_pb[_sel_pos],
                        _spks_pb[_sel_pos] * _w_k,
                        _ilo_keep,
                        _ihi_keep,
                        _grp_extra,
                    ))
            _act_pos = np.flatnonzero(_r_ihi_max > _r_ilo_min)
            if _act_pos.size > 0 and _pb_line_jobs:
                _x_eval_pb_c = np.ascontiguousarray(x_eval, dtype=np.float64)
                _out_ridx = np.ascontiguousarray(_ridx_pb[_act_pos], dtype=np.int64)
                _out_ilo = np.ascontiguousarray(_r_ilo_min[_act_pos], dtype=np.int64)
                _out_ihi = np.ascontiguousarray(_r_ihi_max[_act_pos], dtype=np.int64)
                _out_offs = np.empty(_out_ridx.size + 1, dtype=np.int64)
                _out_offs[0] = 0
                np.cumsum(_out_ihi - _out_ilo, out=_out_offs[1:])
                _out_flat = np.zeros(int(_out_offs[-1]), dtype=np.float64)
                _pos_to_out = np.full(_n_pb, -1, dtype=np.int64)
                _pos_to_out[_act_pos] = np.arange(_act_pos.size, dtype=np.int64)
                _use_multi_slices = hasattr(_phys_pl, "batch_pb_synthesize_slices_multi")
                _ms_th2: list[np.ndarray] = []
                _ms_off: list[np.ndarray] = []
                _ms_wt: list[np.ndarray] = []
                _ms_ilo: list[np.ndarray] = []
                _ms_ihi: list[np.ndarray] = []
                _ms_lor: list[np.ndarray] = []
                _ms_hir: list[np.ndarray] = []
                _ms_t: list[np.ndarray] = []
                _ms_job: list[np.ndarray] = []
                _ms_out: list[np.ndarray] = []
                _ms_dst: list[np.ndarray] = []
                _ms_pms: list[np.ndarray] = []
                _ms_u0: list[float] = []
                _ms_umax: list[float] = []
                _ms_invdx: list[float] = []
                for _k_line, _pb_k, _sel_pos, _th2_k_arr, _off_k_arr, _wt_k_arr, _ilo_k_arr, _ihi_k_arr, _extra_k in _pb_line_jobs:
                    _step_k = float(_pb_k.peak_buffer_step)
                    _th2_k_f64 = np.ascontiguousarray(_th2_k_arr, dtype=np.float64)
                    _need_pop_k = True
                    _pop_ok_k = False
                    _fast_ks_k = getattr(_pb_k, "_fast_ks", None)
                    _fast_pm_k = getattr(_pb_k, "_prof_mat", None)
                    _use_fast_arr_pb = (
                        _fast_ks_k is not None
                        and _fast_pm_k is not None
                        and _step_k > 0.0
                        and _pb_k.peak_buffer_based_on is None
                        and _pb_k._span_estimator is None
                    )
                    _lut_lo_k: np.ndarray | None = None
                    _lut_hi_k: np.ndarray | None = None
                    if _use_fast_arr_pb and _th2_k_f64.size > 0 and _fast_ks_k.size > 0:
                        _kfl_pb = np.floor(_th2_k_f64 / _step_k).astype(np.int64)
                        _dense_pb = getattr(_pb_k, "_fast_ks_dense", None)
                        if _dense_pb is None:
                            if int(_fast_ks_k[-1] - _fast_ks_k[0] + 1) == int(_fast_ks_k.size):
                                _dense_pb = (int(_fast_ks_k[0]), int(_fast_ks_k[-1]))
                            else:
                                _dense_pb = False
                            _pb_k._fast_ks_dense = _dense_pb
                        _kmin_pb = int(_kfl_pb.min())
                        _kmax_pb = int(_kfl_pb.max()) + 1
                        if _dense_pb is not False and _kmin_pb >= _dense_pb[0] and _kmax_pb <= _dense_pb[1]:
                            _need_pop_k = False
                        else:
                            _klut_pb = getattr(_pb_k, "_fast_k_lut_v2", None)
                            if _klut_pb is None or _klut_pb[2] != int(_fast_ks_k.size):
                                _k0_l = int(_fast_ks_k[0])
                                _k1_l = int(_fast_ks_k[-1])
                                if _k1_l - _k0_l <= 16384:
                                    _arr_l = np.full(_k1_l - _k0_l + 1, -1, dtype=np.int64)
                                    _arr_l[_fast_ks_k - _k0_l] = np.arange(_fast_ks_k.size, dtype=np.int64)
                                    _klut_pb = (_k0_l, _arr_l, int(_fast_ks_k.size))
                                else:
                                    _klut_pb = (0, None, int(_fast_ks_k.size))
                                _pb_k._fast_k_lut_v2 = _klut_pb
                            if _klut_pb[1] is not None and _kmin_pb >= _klut_pb[0] and _kmax_pb < _klut_pb[0] + _klut_pb[1].size:
                                _lr_t = _klut_pb[1][_kfl_pb - _klut_pb[0]]
                                _hr_t = _klut_pb[1][_kfl_pb + 1 - _klut_pb[0]]
                                if bool(np.all(_lr_t >= 0) and np.all(_hr_t >= 0)):
                                    _lut_lo_k = _lr_t
                                    _lut_hi_k = _hr_t
                                    _need_pop_k = False
                            elif _klut_pb[1] is None:
                                _req_pb = np.unique(np.concatenate((_kfl_pb, _kfl_pb + 1)))
                                _pos_pb = np.searchsorted(_fast_ks_k, _req_pb)
                                _pos_pb_c = np.minimum(_pos_pb, _fast_ks_k.size - 1)
                                if bool(np.all((_pos_pb < _fast_ks_k.size) & (_fast_ks_k[_pos_pb_c] == _req_pb))):
                                    _need_pop_k = False
                    elif _pb_k._prof_mat is not None and _step_k > 0.0 and _th2_k_f64.size > 0:
                        _ge_k = _pb_k._grid_entries
                        _kf_arr = np.floor(_th2_k_f64 / _step_k).astype(np.int64)
                        _kf_min = int(_kf_arr.min())
                        _kf_max = int(_kf_arr.max()) + 1
                        _cov_rng = getattr(_pb_k, "_fast_covered_range", None)
                        if _cov_rng is not None and _cov_rng[0] <= _kf_min and _kf_max <= _cov_rng[1]:
                            _need_pop_k = False
                        elif _ge_k:
                            _uniq_kf = np.unique(_kf_arr)
                            if _uniq_kf.size == 0 or (
                                _uniq_kf.min() in _ge_k
                                and _uniq_kf.max() + 1 in _ge_k
                                and _ge_k.keys() >= set(_uniq_kf.tolist())
                                and _ge_k.keys() >= set((_uniq_kf + 1).tolist())
                            ):
                                _need_pop_k = False
                    if _need_pop_k:
                        _pop_ok_k = _populate_pb_anchors_native(
                            phys=_phys_pl,
                            pb=_pb_k,
                            th2_list=_th2_k_f64,
                            em=em,
                            k_line=_k_line,
                            phase_ctx=phase_ctx,
                            fpa_spec=fpa_spec,
                            base_pt=base_pt,
                            eff_pk_step=eff_pk_step,
                            lam_ref=lam_ref,
                            base_state=base_state,
                            extra_state=_extra_k,
                        )
                        if _pop_ok_k and _step_k > 0.0 and _th2_k_f64.size > 0:
                            _kf_arr = np.floor(_th2_k_f64 / _step_k).astype(np.int64)
                            _ge_k = _pb_k._grid_entries
                            _cmin = int(_kf_arr.min())
                            _cmax = int(_kf_arr.max()) + 1
                            if all(kv in _ge_k for kv in range(_cmin, _cmax + 1)):
                                _pb_k._fast_covered_range = (_cmin, _cmax)
                    _nj_k = int(_th2_k_f64.size)
                    _fast_br_done = False
                    _fast_ks_k2 = getattr(_pb_k, "_fast_ks", None)
                    _fast_pm_k2 = getattr(_pb_k, "_prof_mat", None)
                    if (
                        (not _need_pop_k or _pop_ok_k)
                        and _use_fast_arr_pb
                        and _fast_ks_k2 is not None
                        and _fast_pm_k2 is not None
                        and not _pb_k._grid_entries
                    ):
                        _prof_mat_k = _fast_pm_k2
                        _kf_arr = np.floor(_th2_k_f64 / _step_k).astype(np.int64)
                        if _lut_lo_k is not None and _lut_hi_k is not None:
                            _lo_r_k = _lut_lo_k
                            _hi_r_k = _lut_hi_k
                        else:
                            _dense_pb2 = getattr(_pb_k, "_fast_ks_dense", None)
                            if _dense_pb2 is not None and _dense_pb2 is not False:
                                _k0_d2 = _dense_pb2[0]
                                _lo_r_k = (_kf_arr - _k0_d2).astype(np.int64, copy=False)
                                _hi_r_k = ((_kf_arr + 1) - _k0_d2).astype(np.int64, copy=False)
                            else:
                                _lo_r_k = np.searchsorted(_fast_ks_k2, _kf_arr).astype(np.int64, copy=False)
                                _hi_r_k = np.searchsorted(_fast_ks_k2, _kf_arr + 1).astype(np.int64, copy=False)
                        _t_a_k = np.clip((_th2_k_f64 - _kf_arr.astype(np.float64) * _step_k) / _step_k, 0.0, 1.0)
                        _fast_br_done = True
                    else:
                        _prof_mat_k, _id_to_row_k = _pb_k.get_profile_matrix()
                    if (
                        not _fast_br_done
                        and _pb_k.peak_buffer_based_on is None
                        and _pb_k._span_estimator is None
                        and _step_k > 0.0
                        and _pb_k._grid_entries
                    ):
                        _k_lut_info = getattr(_pb_k, "_fast_k_lut", None)
                        if _k_lut_info is None or _k_lut_info[0] != len(_id_to_row_k):
                            _gk_map = getattr(_pb_k, "_fast_k_to_row", None)
                            if _gk_map is None or getattr(_pb_k, "_fast_k_to_row_gen", None) != len(_id_to_row_k):
                                _gk_map = {k_i: _id_to_row_k[id(ent)] for k_i, ent in _pb_k._grid_entries.items() if id(ent) in _id_to_row_k}
                                _pb_k._fast_k_to_row = _gk_map
                                _pb_k._fast_k_to_row_gen = len(_id_to_row_k)
                            if _gk_map:
                                _k_min_l = min(_gk_map)
                                _k_max_l = max(_gk_map)
                                _k_lut_arr = np.full(_k_max_l - _k_min_l + 1, -1, dtype=np.int64)
                                for _ki_v, _ri_v in _gk_map.items():
                                    _k_lut_arr[_ki_v - _k_min_l] = _ri_v
                            else:
                                _k_min_l = 0
                                _k_lut_arr = np.empty(0, dtype=np.int64)
                            _k_lut_info = (len(_id_to_row_k), _k_min_l, _k_lut_arr)
                            _pb_k._fast_k_lut = _k_lut_info
                        _, _k_min_l, _k_lut_arr = _k_lut_info
                        _kf_arr = np.floor(_th2_k_f64 / _step_k).astype(np.int64)
                        _rel_k = _kf_arr - _k_min_l
                        _lut_n = int(_k_lut_arr.size)
                        _in_lo = (_rel_k >= 0) & (_rel_k < _lut_n)
                        _in_hi = (_rel_k + 1 >= 0) & (_rel_k + 1 < _lut_n)
                        _lo_r_k = np.full(_nj_k, -1, dtype=np.int64)
                        _hi_r_k = np.full(_nj_k, -1, dtype=np.int64)
                        if np.any(_in_lo):
                            _lo_r_k[_in_lo] = _k_lut_arr[_rel_k[_in_lo]]
                        if np.any(_in_hi):
                            _hi_r_k[_in_hi] = _k_lut_arr[_rel_k[_in_hi] + 1]
                        _t_a_k = np.clip((_th2_k_f64 - _kf_arr.astype(np.float64) * _step_k) / _step_k, 0.0, 1.0)
                        _miss_arr = np.flatnonzero((_lo_r_k < 0) | (_hi_r_k < 0))
                        if _miss_arr.size > 0:
                            _res_br = _pb_k.resolve_bracket
                            _miss_br = [_res_br(float(_th2_k_f64[_mi])) for _mi in _miss_arr.tolist()]
                            _prof_mat_k, _id_to_row_k = _pb_k.get_profile_matrix()
                            for _mi, (_elo_k, _ehi_k, _tv_k) in zip(_miss_arr.tolist(), _miss_br):
                                _lo_r_k[_mi] = _id_to_row_k[id(_elo_k)]
                                _hi_r_k[_mi] = _id_to_row_k[id(_ehi_k)]
                                _t_a_k[_mi] = _tv_k
                        _fast_br_done = True
                    if not _fast_br_done:
                        if _need_pop_k and _step_k > 0.0 and (_pb_k._span_estimator is not None or _pb_k.peak_buffer_based_on is not None):
                            _pop_ok_grid = _populate_pb_anchors_native(
                                phys=_phys_pl,
                                pb=_pb_k,
                                th2_list=_th2_k_f64,
                                em=em,
                                k_line=_k_line,
                                phase_ctx=phase_ctx,
                                fpa_spec=fpa_spec,
                                base_pt=base_pt,
                                eff_pk_step=eff_pk_step,
                                lam_ref=lam_ref,
                                base_state=base_state,
                                extra_state=_extra_k,
                            )
                            if _pop_ok_grid:
                                _miss_exact: list[float] = []
                                _ge_ex = _pb_k._grid_entries
                                for _tv_ex in set(_th2_k_f64.tolist()):
                                    _kf_ex = math.floor(_tv_ex / _step_k)
                                    _ql_ex = _kf_ex * _step_k
                                    if abs(_tv_ex - _ql_ex) <= 1e-12:
                                        continue
                                    _kc_ex = _kf_ex + 1
                                    _qh_ex = _kc_ex * _step_k
                                    if abs(_qh_ex - _tv_ex) <= 1e-12:
                                        continue
                                    _el_ex = _ge_ex.get(_kf_ex)
                                    _eh_ex = _ge_ex.get(_kc_ex)
                                    if _el_ex is None or _eh_ex is None or not _pb_k._anchors_valid(_el_ex, _eh_ex, _tv_ex):
                                        _miss_exact.append(float(_tv_ex))
                                if _miss_exact:
                                    _populate_pb_exact_native(
                                        phys=_phys_pl,
                                        pb=_pb_k,
                                        th2_angles=_miss_exact,
                                        em=em,
                                        k_line=_k_line,
                                        phase_ctx=phase_ctx,
                                        fpa_spec=fpa_spec,
                                        base_pt=base_pt,
                                        eff_pk_step=eff_pk_step,
                                        lam_ref=lam_ref,
                                        base_state=base_state,
                                        extra_state=_extra_k,
                                    )
                        _th2_list_k = _th2_k_f64.tolist()
                        _br_cache: dict[float, tuple[Any, Any, float]] = {}
                        _res_br = _pb_k.resolve_bracket
                        _brackets_k = [
                            _br_cache.setdefault(_tv, _res_br(_tv)) if _tv not in _br_cache else _br_cache[_tv]
                            for _tv in _th2_list_k
                        ]
                        _prof_mat_k, _id_to_row_k = _pb_k.get_profile_matrix()
                        _lo_r_k = np.empty(_nj_k, dtype=np.int64)
                        _hi_r_k = np.empty(_nj_k, dtype=np.int64)
                        _t_a_k = np.empty(_nj_k, dtype=np.float64)
                        for _ji_k, (_elo_k, _ehi_k, _tv_k) in enumerate(_brackets_k):
                            _lo_r_k[_ji_k] = _id_to_row_k[id(_elo_k)]
                            _hi_r_k[_ji_k] = _id_to_row_k[id(_ehi_k)]
                            _t_a_k[_ji_k] = _tv_k
                    _o_idx_k = _pos_to_out[_sel_pos]
                    _dst_a_k = np.ascontiguousarray(_out_offs[_o_idx_k] + (_ilo_k_arr - _out_ilo[_o_idx_k]), dtype=np.int64)
                    if _use_multi_slices:
                        _jb_id = len(_ms_pms)
                        _ms_pms.append(np.ascontiguousarray(_prof_mat_k, dtype=np.float64))
                        _ms_u0.append(float(_pb_k._u0))
                        _ms_umax.append(float(_pb_k._u_max))
                        _ms_invdx.append(float(_pb_k._inv_dx))
                        _ms_th2.append(np.ascontiguousarray(_th2_k_arr, dtype=np.float64))
                        _ms_off.append(np.ascontiguousarray(_off_k_arr, dtype=np.float64))
                        _ms_wt.append(np.ascontiguousarray(_wt_k_arr, dtype=np.float64))
                        _ms_ilo.append(np.ascontiguousarray(_ilo_k_arr, dtype=np.int64))
                        _ms_ihi.append(np.ascontiguousarray(_ihi_k_arr, dtype=np.int64))
                        _ms_lor.append(np.ascontiguousarray(_lo_r_k, dtype=np.int64))
                        _ms_hir.append(np.ascontiguousarray(_hi_r_k, dtype=np.int64))
                        _ms_t.append(np.ascontiguousarray(_t_a_k, dtype=np.float64))
                        _ms_job.append(np.full(_nj_k, _jb_id, dtype=np.int64))
                        _ms_out.append(np.ascontiguousarray(_o_idx_k, dtype=np.int64))
                        _ms_dst.append(_dst_a_k)
                    else:
                        _phys_pl.batch_pb_synthesize_slices(
                            _x_eval_pb_c,
                            np.ascontiguousarray(_th2_k_arr, dtype=np.float64),
                            np.ascontiguousarray(_off_k_arr, dtype=np.float64),
                            np.ascontiguousarray(_wt_k_arr, dtype=np.float64),
                            np.ascontiguousarray(_ilo_k_arr, dtype=np.int64),
                            np.ascontiguousarray(_ihi_k_arr, dtype=np.int64),
                            _lo_r_k,
                            _hi_r_k,
                            _t_a_k,
                            np.ascontiguousarray(_prof_mat_k, dtype=np.float64),
                            float(_pb_k._u0),
                            float(_pb_k._u_max),
                            float(_pb_k._inv_dx),
                            _dst_a_k,
                            _out_flat,
                        )
                if _use_multi_slices and _ms_pms:
                    _phys_pl.batch_pb_synthesize_slices_multi(
                        _x_eval_pb_c,
                        np.ascontiguousarray(np.concatenate(_ms_th2), dtype=np.float64),
                        np.ascontiguousarray(np.concatenate(_ms_off), dtype=np.float64),
                        np.ascontiguousarray(np.concatenate(_ms_wt), dtype=np.float64),
                        np.ascontiguousarray(np.concatenate(_ms_ilo), dtype=np.int64),
                        np.ascontiguousarray(np.concatenate(_ms_ihi), dtype=np.int64),
                        np.ascontiguousarray(np.concatenate(_ms_lor), dtype=np.int64),
                        np.ascontiguousarray(np.concatenate(_ms_hir), dtype=np.int64),
                        np.ascontiguousarray(np.concatenate(_ms_t), dtype=np.float64),
                        np.ascontiguousarray(np.concatenate(_ms_job), dtype=np.int64),
                        np.ascontiguousarray(np.concatenate(_ms_out), dtype=np.int64),
                        np.ascontiguousarray(np.concatenate(_ms_dst), dtype=np.int64),
                        _ms_pms,
                        np.asarray(_ms_u0, dtype=np.float64),
                        np.asarray(_ms_umax, dtype=np.float64),
                        np.asarray(_ms_invdx, dtype=np.float64),
                        int(_out_ridx.size),
                        _out_flat,
                    )
                spks_arr[_ridx_pb] = _spks_pb
                th2_shifted_arr[_ridx_pb] = _th2_0_pb + _th2_off_pb
                _fast_basis_res_fb = (_out_ridx, _out_ilo, _out_ihi, _out_flat, _out_offs)
                _fast_basis_done = True
            else:
                spks_arr[_ridx_pb] = _spks_pb
                th2_shifted_arr[_ridx_pb] = _th2_0_pb + _th2_off_pb
                _fast_basis_res_fb = None
                _fast_basis_done = True

    if not _fast_basis_done and idx_arr.size > 0:
        batch_pos_map = {int(orig_i): b_i for b_i, orig_i in enumerate(idx_arr.tolist())}
    for idx in (() if _fast_basis_done else in_bounds_idx.tolist()):
        assert batch_pos_map is not None
        b_idx = batch_pos_map[idx]
        th2_0 = float(th2_arr[idx])
        d_val_f = float(d_arr[idx]) if math.isfinite(d_arr[idx]) else None
        th_r = math.radians(0.5 * th2_0)
        tex_vals = tex_per_refl[idx]
        hkl_tup: tuple[float, float, float] | None = None
        if h_arr is not None and k_arr is not None and l_arr is not None:
            hv, kv, lv = int(h_arr[idx]), int(k_arr[idx]), int(l_arr[idx])
            hkl_tup = (float(hv), float(kv), float(lv))
        refl_pk_step = float(pre_pk_steps[b_idx]) if pre_pk_steps is not None else eff_pk_step
        refl_loc_dx = (
            float(pre_loc_dxs[b_idx])
            if pre_loc_dxs is not None
            else unif_dx
        )

        if th2_off_batch is not None and spks_batch is not None:
            th2_off = float(th2_off_batch[b_idx])
            spks = float(spks_batch[b_idx])
            refl_state: dict[str, Any] | None = (
                pre_refl_states[b_idx] if pre_refl_states is not None else None
            )
        else:
            refl_state = (
                pre_refl_states[b_idx]
                if (pre_refl_states is not None and pre_refl_states[b_idx] is not None)
                else _make_refl_state(th_r, th2_0, d_val_f, hkl_tup, tex_vals, idx, refl_pk_step)
            )

            if corr_spec is not None and doc is not None:
                th2_off = evaluate_phase_th2_offset(
                    corr_spec,
                    doc,
                    phase_node=phase_node,
                    xdd_node=xdd_node,
                    th_rad=th_r,
                    hkl=hkl_tup,
                    d_spacing=d_val_f,
                    cell=phase_ctx.cell,
                    lam_a=lam_ref,
                    state=refl_state,
                    callbacks=callbacks,
                    peak_calc_step=refl_pk_step,
                )
                spks = evaluate_phase_scale_pks(
                    corr_spec,
                    doc,
                    phase_node=phase_node,
                    xdd_node=xdd_node,
                    th_rad=th_r,
                    hkl=hkl_tup,
                    d_spacing=d_val_f,
                    cell=phase_ctx.cell,
                    lam_a=lam_ref,
                    state=refl_state,
                    texture_values=tex_vals or None,
                    callbacks=callbacks,
                    peak_calc_step=refl_pk_step,
                )
            else:
                th2_off = 0.0
                spks = 1.0
                for tv in tex_vals.values():
                    spks *= tv

        spks_arr[idx] = spks
        th2_shifted_arr[idx] = th2_0 + th2_off

        if spks == 0.0:
            continue

        if need_refl_state and refl_state is None:
            refl_state = _make_refl_state(th_r, th2_0, d_val_f, hkl_tup, tex_vals, idx, refl_pk_step)

        if em_batch_th2 is not None:
            comp_th2_row = em_batch_th2[b_idx]
            comp_w_row = em_batch_w
            comp_l_row = em_batch_l[b_idx]
            comp_g_row = em_batch_g[b_idx]
            comp_obj = None
        else:
            comp_obj = _project_emission_for_reflection(em, th2_0, d_val_f, phase_ctx, lam_ref)
            comp_th2_row = comp_obj.two_theta_deg
            comp_w_row = comp_obj.weights
            comp_l_row = comp_obj.fwhm_lor_deg
            comp_g_row = comp_obj.fwhm_gauss_deg

        if refl_state is not None and refl_pk_step is not None:
            refl_state["Peak_Calculation_Step"] = refl_pk_step

        _using_pb_fast_pl = bool(
            (
                (can_use_idl_bucket_buffer and (base_pt is None or base_pt.kind == "fp"))
                or (can_use_hkl_branch_buffer and (base_pt is None or base_pt.kind == "fp"))
                or (line_buffers is not None and (base_pt is None or base_pt.kind == "fp"))
            )
            and em.absorption_edge is None
            and not has_non_buf_ops
        )
        if _using_pb_fast_pl:
            pt_r = base_pt if base_pt is not None else PeakTypeSpec(kind="fp")
            ops_r = fpa_spec.ops if fpa_spec is not None else ()
        elif _batch_pt_pack is not None and _batch_ops_list is not None:
            _pr_row = _b_pt_params[b_idx]
            if _b_pt_kind == "fp":
                _p_dict = {}
            elif _b_pt_kind == "pv":
                _p_dict = {"pv_fwhm": float(_pr_row[0]), "pv_lor": float(_pr_row[1])}
            elif _b_pt_kind == "spv":
                _p_dict = {"spv_h1": float(_pr_row[0]), "spv_h2": float(_pr_row[1]), "spv_l1": float(_pr_row[2]), "spv_l2": float(_pr_row[3])}
            elif _b_pt_kind in ("pvii", "spvii"):
                _p_dict = {"h1": float(_pr_row[0]), "h2": float(_pr_row[1]), "m1": float(_pr_row[2]), "m2": float(_pr_row[3])}
            else:
                _p_dict = {}
            pt_r = PeakTypeSpec(
                kind=_b_pt_kind,
                params=_p_dict,
                lor_fwhm=float(_b_pt_lor[b_idx]),
                gauss_fwhm=float(_b_pt_gauss[b_idx]),
                more_accurate_voigt=_b_mav,
                numerical_lor_gauss_conv=_b_nlgc,
                force_positive_fwhm=_b_fpf,
                numerical_area=_b_na,
                peak_buffer_step=_b_buf_s,
                x_calculation_step=_b_xcalc_s,
                convolution_step=_b_conv_s,
            )
            ops_r = (
                _batch_ops_list.row_ref(b_idx)
                if hasattr(_batch_ops_list, "row_ref")
                else _batch_ops_list[b_idx]
            )
        elif can_fast_pt_ops and (not phase_ctx.has_hkl_dependent_profile or refl_state is None):
            assert bound_pt is not None and bound_conv is not None
            fast_st = (
                {"D_spacing": float(d_val_f)}
                if (abs(float(lam_ref)) <= 1e-12 and d_val_f is not None)
                else None
            )
            pt_r = bound_pt.eval_at(th_r, peak_calc_step=refl_pk_step, d_spacing=d_val_f, state=fast_st)
            ops_r = bound_conv.ops_at(th_r, peak_calc_step=refl_pk_step, d_spacing=d_val_f, state=fast_st)
        elif line_buffers is not None or can_use_idl_bucket_buffer or can_use_hkl_branch_buffer:
            pt_r = base_pt if base_pt is not None else PeakTypeSpec(kind="fp")
            ops_r = fpa_spec.ops if fpa_spec is not None else ()
        elif doc is not None:
            assert refl_state is not None
            if bound_pt is not None:
                pt_r = bound_pt.eval_at(th_r, peak_calc_step=refl_pk_step, d_spacing=d_val_f, state=refl_state)
            else:
                pt_r = PeakTypeSpec.from_ast(
                    None, doc, phase_node=phase_node, xdd_node=xdd_node, th_rad=th_r, state=refl_state
                )
            if phase_ctx.has_hkl_dependent_profile:
                if bound_conv is not None:
                    ops_r = bound_conv.ops_at(th_r, peak_calc_step=refl_pk_step, d_spacing=d_val_f, state=refl_state)
                else:
                    ops_r = _extract_conv_ops_with_defaults(
                        doc,
                        phase_node=phase_node,
                        xdd_node=xdd_node,
                        th_rad=th_r,
                        state=refl_state,
                        peak_calc_step=refl_pk_step,
                        lam_a=lam_ref,
                        rs_mm=phase_ctx.rs_mm,
                        rp_mm=phase_ctx.rp_mm,
                        cap_beam_mode=phase_ctx.capillary_beam_mode,
                        lpsd_spill=phase_ctx.lpsd_spill_correct,
                    )
            elif bound_conv is not None:
                ops_r = bound_conv.ops_at(th_r, peak_calc_step=refl_pk_step, d_spacing=d_val_f)
            elif fpa_spec is not None:
                ops_r = fpa_spec.ops_at(th_r, refl_pk_step)
            else:
                ops_r = ()
        else:
            pt_r = base_pt if base_pt is not None else PeakTypeSpec(kind="fp")
            ops_r = fpa_spec.ops_at(th_r, refl_pk_step) if fpa_spec is not None else ()

        wppm_r: Sequence[WppmConvOp] = ()
        if phase_ctx.wppm_ops or phase_ctx.has_hkl_dependent_wppm or getattr(phase_ctx, "_has_angle_dependent_wppm", False):
            if doc is not None and (phase_ctx.has_hkl_dependent_wppm or getattr(phase_ctx, "_has_angle_dependent_wppm", False)):
                wppm_r = extract_wppm_ops_from_ast(
                    doc,
                    phase_node=phase_node,
                    xdd_node=xdd_node,
                    state=refl_state or base_state,
                    hkl=hkl_tup,
                    d_spacing=d_val_f,
                    th_rad=th_r,
                    lam_a=lam_ref,
                    cell=phase_ctx.cell,
                )
            else:
                wppm_r = phase_ctx.wppm_ops

        if em.absorption_edge is not None:
            if _can_native_unbuf_pl(pt_r, ops_r, wppm_r):
                _native_basis_items.append(
                    (
                        idx,
                        th2_0,
                        th2_off,
                        spks,
                        refl_pk_step,
                        refl_loc_dx,
                        bool(phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is"),
                        comp_th2_row,
                        comp_l_row,
                        comp_g_row,
                        pt_r,
                        ops_r,
                        wppm_r,
                    )
                )
                continue
            if comp_obj is None:
                from crystra.physics.emission import EmissionComponent2Th

                comp_obj = EmissionComponent2Th(
                    two_theta_deg=comp_th2_row,
                    weights=comp_w_row,
                    fwhm_lor_deg=comp_l_row,
                    fwhm_gauss_deg=comp_g_row,
                    wavelengths_a=em._lo_arr,
                )
            y_ref = np.zeros_like(x_eval, dtype=np.float64)
            _accumulate_reflection_with_absorption_edge(
                y_calc=y_ref,
                x_eval=x_eval,
                comp=comp_obj,
                em=em,
                pt_r=pt_r,
                ops_r=ops_r,
                wppm_r=wppm_r,
                th_r=th_r,
                th2_0=th2_0,
                th2_off=th2_off,
                intensity=spks,
                eff_pk_step=refl_pk_step,
                rs_mm=phase_ctx.rs_mm,
                rp_mm=phase_ctx.rp_mm,
                lam_ref=lam_ref,
                ref_lh_orig=ref_lh_orig,
                doc=doc,
                phase_node=phase_node,
                refl_state=refl_state or base_state,
            )
            nz = np.flatnonzero(y_ref != 0.0)
            if nz.size > 0:
                slices.append(ReflectionProfileSlice(idx, int(nz[0]), int(nz[-1]) + 1, y_ref[nz[0] : nz[-1] + 1]))
            continue

        _has_mod_r = False
        if not getattr(ops_r, "_no_modify_peak", False):
            for _op_r in ops_r:
                if type(_op_r) is ModifyPeakOp or isinstance(_op_r, ModifyPeakOp):
                    _has_mod_r = True
                    break
        if _has_mod_r:
            if comp_obj is None:
                from crystra.physics.emission import EmissionComponent2Th

                comp_obj = EmissionComponent2Th(
                    two_theta_deg=comp_th2_row,
                    weights=comp_w_row,
                    fwhm_lor_deg=comp_l_row,
                    fwhm_gauss_deg=comp_g_row,
                    wavelengths_a=em._lo_arr,
                )
            y_ref = np.zeros_like(x_eval, dtype=np.float64)
            _accumulate_reflection_with_modify_peak(
                y_calc=y_ref,
                x_eval=x_eval,
                comp=comp_obj,
                em=em,
                pt_r=pt_r,
                ops_r=ops_r,
                wppm_r=wppm_r,
                th_r=th_r,
                th2_0=th2_0,
                th2_off=th2_off,
                intensity=spks,
                eff_pk_step=refl_pk_step,
                rs_mm=phase_ctx.rs_mm,
                rp_mm=phase_ctx.rp_mm,
                lam_ref=lam_ref,
                ref_lh_orig=ref_lh_orig,
            )
            nz = np.flatnonzero(y_ref != 0.0)
            if nz.size > 0:
                slices.append(ReflectionProfileSlice(idx, int(nz[0]), int(nz[-1]) + 1, y_ref[nz[0] : nz[-1] + 1]))
            continue

        if (
            line_buffers is None
            and not can_use_idl_bucket_buffer
            and not can_use_hkl_branch_buffer
            and _can_native_unbuf_pl(pt_r, ops_r, wppm_r)
        ):
            _native_basis_items.append(
                (
                    idx,
                    th2_0,
                    th2_off,
                    spks,
                    refl_pk_step,
                    refl_loc_dx,
                    bool(phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is"),
                    comp_th2_row,
                    comp_l_row,
                    comp_g_row,
                    pt_r,
                    ops_r,
                    wppm_r,
                )
            )
            continue

        # Accumulate emission lines for this reflection into a tight bounding slice
        r_i_lo = x_eval.size
        r_i_hi = 0
        line_chunks: list[tuple[int, int, np.ndarray]] = []
        pb_chunks: list[tuple[PeakBuffer, int, int, float, float]] = []

        for k_line in range(n_em_lines):
            th2_line_0 = float(comp_th2_row[k_line])
            if not math.isfinite(th2_line_0):
                continue
            tth_k = th2_line_0 + th2_off
            w_k = float(comp_w_row[k_line])
            if w_k == 0.0:
                continue

            comp_lor = float(comp_l_row[k_line])
            comp_gauss = float(comp_g_row[k_line])
            lh_ratio = lh_ratios[k_line]

            unbounded_x = bool(
                (phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is")
                or tth_k > 180.0
            )
            if can_use_idl_bucket_buffer and idl_arr_basis is not None:
                _idl_v_cur = float(idl_arr_basis[idx]) if idx < idl_arr_basis.size else 0.0
                _q_idl_cur = int(round(_idl_v_cur / idl_bucket_step))
                _b_list = idl_line_buffers.get(_q_idl_cur)
                if _b_list is None:
                    _idl_val_q = _q_idl_cur * idl_bucket_step
                    _b_list = _build_line_peak_buffers(
                        em=em,
                        phase_ctx=phase_ctx,
                        fpa_spec=fpa_spec,
                        base_pt=base_pt,
                        eff_pk_step=eff_pk_step,
                        grid_dx=grid_dx,
                        lam_ref=lam_ref,
                        base_state=base_state,
                        extra_state={_nm: _idl_val_q for _nm in idl_names},
                        ignore_based_on=True,
                        x_min_grid=(float(np.min(x_eval)) if x_eval.size > 0 else None),
                    )
                    idl_line_buffers[_q_idl_cur] = _b_list
                pb_k = _b_list[k_line]
                if pb_k.is_noop:
                    continue
                half_win = pb_k.half_window_deg
            elif can_use_hkl_branch_buffer and idx in hkl_refl_branches and hkl_refl_branches[idx] in hkl_branch_buffers:
                pb_k = hkl_branch_buffers[hkl_refl_branches[idx]][k_line]
                if pb_k.is_noop:
                    continue
                half_win = pb_k.half_window_deg
            elif line_buffers is not None and pt_r.kind == "fp" and em.absorption_edge is None:
                pb_k = line_buffers[k_line]
                if pb_k.is_noop:
                    continue
                half_win = pb_k.half_window_deg
            else:
                half_win = _estimate_local_half_window(
                    pt_r=pt_r,
                    ops_r=ops_r,
                    wppm_r=wppm_r,
                    comp_lor=comp_lor,
                    comp_gauss=comp_gauss,
                    lh_ratio=lh_ratio,
                    tth_k=tth_k,
                    rs_mm=phase_ctx.rs_mm,
                    ymin_on_ymax=em.ymin_on_ymax,
                    unbounded_x=unbounded_x,
                    min_step=refl_loc_dx,
                )
            if tth_k + half_win < x_min or tth_k - half_win > x_max:
                continue

            i_lo, i_hi = _fast_bounds(x_eval, tth_k - half_win, tth_k + half_win, is_unif, x0_g, inv_dx, n_x)
            if i_hi <= i_lo:
                continue

            if line_buffers is not None or can_use_idl_bucket_buffer or (can_use_hkl_branch_buffer and idx in hkl_refl_branches and hkl_refl_branches[idx] in hkl_branch_buffers):
                if line_buffers is not None:
                    pb_k = line_buffers[k_line]
                elif can_use_hkl_branch_buffer and idx in hkl_refl_branches and hkl_refl_branches[idx] in hkl_branch_buffers:
                    pb_k = hkl_branch_buffers[hkl_refl_branches[idx]][k_line]
                if pb_k.is_noop:
                    continue
                tth_lo_q = tth_k - half_win
                tth_hi_q = tth_k + half_win
                c_members = getattr(pb_k, "_cluster_members", None)
                if c_members is not None and len(c_members) > 1:
                    for j_m in c_members:
                        tj = float(comp_th2_row[j_m]) + th2_off
                        if math.isfinite(tj):
                            tth_lo_q = min(tth_lo_q, tj - half_win)
                            tth_hi_q = max(tth_hi_q, tj + half_win)
                    i_lo_q, i_hi_q = _fast_bounds(x_eval, tth_lo_q, tth_hi_q, is_unif, x0_g, inv_dx, n_x)
                else:
                    i_lo_q = i_lo
                    i_hi_q = i_hi
                bypass_pb = (
                    pt_r.kind != "fp"
                    and half_win > pb_k.half_window_deg + 1e-6
                    and i_hi_q > i_lo_q
                    and (
                        float(x_eval[i_lo_q]) < tth_k - pb_k.half_window_deg
                        or float(x_eval[i_hi_q - 1]) > tth_k + pb_k.half_window_deg
                    )
                )
                if not bypass_pb:
                    r_i_lo = min(r_i_lo, i_lo)
                    r_i_hi = max(r_i_hi, i_hi)
                    pb_chunks.append((pb_k, i_lo, i_hi, th2_line_0, spks * w_k))
                    _hb_meta_cur: dict[str, Any] | None = None
                    if can_use_idl_bucket_buffer:
                        _hb_meta_cur = {_nm: _q_idl_cur * idl_bucket_step for _nm in idl_names}
                    elif can_use_hkl_branch_buffer and idx in hkl_refl_branches:
                        _hr_m, _kr_m, _lr_m, _mr_m = hkl_branch_reps[hkl_refl_branches[idx]]
                        _hb_meta_cur = {"H": _hr_m, "K": _kr_m, "L": _lr_m, "M": _mr_m}
                    _native_pb_meta[id(pb_k)] = (
                        pb_k,
                        k_line,
                        _hb_meta_cur,
                    )
                    continue
                bypass_lines = c_members if (c_members is not None and len(c_members) > 1) else (k_line,)
                if _can_native_unbuf_pl(pt_r, ops_r, wppm_r):
                    _masked_th2 = np.full(len(comp_th2_row), math.nan, dtype=np.float64)
                    _any_valid_bypass = False
                    for _jm in bypass_lines:
                        _th2_jm = float(comp_th2_row[_jm])
                        if math.isfinite(_th2_jm) and float(comp_w_row[_jm]) != 0.0:
                            _masked_th2[_jm] = _th2_jm
                            _any_valid_bypass = True
                    if _any_valid_bypass:
                        _native_basis_items.append(
                            (
                                idx,
                                th2_0,
                                th2_off,
                                spks,
                                refl_pk_step,
                                refl_loc_dx,
                                bool(phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is"),
                                _masked_th2,
                                comp_l_row,
                                comp_g_row,
                                pt_r,
                                ops_r,
                                wppm_r,
                            )
                        )
                    continue
                ymin_eff = em.ymin_on_ymax if phase_ctx.pk_xo_param is None else None
                for j_m in bypass_lines:
                    th2_j0 = float(comp_th2_row[j_m])
                    if not math.isfinite(th2_j0):
                        continue
                    tth_j = th2_j0 + th2_off
                    w_j = float(comp_w_row[j_m])
                    if w_j == 0.0:
                        continue
                    c_lor_j = float(comp_l_row[j_m])
                    c_gauss_j = float(comp_g_row[j_m])
                    lh_j = lh_ratios[j_m]
                    hw_j = _estimate_local_half_window(
                        pt_r=pt_r,
                        ops_r=ops_r,
                        wppm_r=wppm_r,
                        comp_lor=c_lor_j,
                        comp_gauss=c_gauss_j,
                        lh_ratio=lh_j,
                        tth_k=tth_j,
                        rs_mm=phase_ctx.rs_mm,
                        ymin_on_ymax=em.ymin_on_ymax,
                        unbounded_x=bool(
                            (phase_ctx.pk_xo_param is not None and phase_ctx.phase_kind != "xo_Is")
                            or tth_j > 180.0
                        ),
                        min_step=refl_loc_dx,
                    )
                    if tth_j + hw_j < x_min or tth_j - hw_j > x_max:
                        continue
                    j_lo, j_hi = _fast_bounds(x_eval, tth_j - hw_j, tth_j + hw_j, is_unif, x0_g, inv_dx, n_x)
                    if j_hi <= j_lo:
                        continue
                    ymin_ref_j = (
                        (
                            _compute_single_line_ymin_ref_peak_max(
                                em=em,
                                x_local=x_eval[j_lo:j_hi] - th2_off,
                                x0=th2_j0,
                                th_r=th_r,
                                ops_r=ops_r,
                                eff_pk_step=refl_pk_step,
                                rs_mm=phase_ctx.rs_mm,
                                rp_mm=phase_ctx.rp_mm,
                                pt_r=pt_r,
                                comp_lor=c_lor_j,
                                comp_gauss=c_gauss_j,
                                lh_ratio=lh_j,
                                lam_ref=lam_ref,
                            )
                            if len(em.lines) == 1
                            else _compute_cluster_ymin_ref_peak_max(
                                em=em,
                                k_line=j_m,
                                pt_r=pt_r,
                                th2_deg=th2_j0,
                                comp_lors=comp_l_row,
                                comp_gausss=comp_g_row,
                                comp_weights=comp_w_row,
                                lh_ratios=lh_ratios,
                                lam_ref=lam_ref,
                            )
                        )
                        if ymin_eff is not None
                        else None
                    )
                    if _should_eval_unconvolved(pt_r, ops_r, wppm_r, c_lor_j, c_gauss_j, lh_j, x_eval[j_lo:j_hi], refl_loc_dx, refl_pk_step):
                        prof_loc = _eval_unconvolved_peak_profile(
                            x_eval[j_lo:j_hi] - th2_off,
                            x0=th2_j0,
                            pt_r=pt_r,
                            comp_lor=c_lor_j,
                            comp_gauss=c_gauss_j,
                            lh_ratio=lh_j,
                            loc_dx=refl_loc_dx,
                            pk_step=refl_pk_step,
                            ymin_on_ymax=ymin_eff,
                            ymin_ref_peak_max=ymin_ref_j,
                            ops_r=ops_r,
                        )
                    else:
                        prof_loc = _convolve_peak_pipeline_fast(
                            x_eval[j_lo:j_hi] - th2_off,
                            None,
                            ops_r,
                            x0=th2_j0,
                            th_rad=th_r,
                            peak_calc_step=refl_pk_step,
                            rs=phase_ctx.rs_mm,
                            rp=phase_ctx.rp_mm,
                            peak_type=pt_r,
                            comp_lor_fwhm=c_lor_j,
                            comp_gauss_fwhm=c_gauss_j,
                            lh_ratio=lh_j,
                            normalize_output=_should_normalize_peak_output(pt_r, ops_r, c_lor_j),
                            target_area=1.0,
                            reference_lam_a=lam_ref,
                            ymin_on_ymax=ymin_eff,
                            ymin_ref_peak_max=ymin_ref_j,
                        )
                    r_i_lo = min(r_i_lo, j_lo)
                    r_i_hi = max(r_i_hi, j_hi)
                    line_chunks.append((j_lo, j_hi, (spks * w_j) * prof_loc))
                continue

            x_loc = x_eval[i_lo:i_hi]
            ymin_eff = em.ymin_on_ymax if phase_ctx.pk_xo_param is None else None
            ymin_ref_k = (
                (
                    _compute_single_line_ymin_ref_peak_max(
                        em=em,
                        x_local=x_loc - th2_off,
                        x0=th2_line_0,
                        th_r=th_r,
                        ops_r=ops_r,
                        eff_pk_step=refl_pk_step,
                        rs_mm=phase_ctx.rs_mm,
                        rp_mm=phase_ctx.rp_mm,
                        pt_r=pt_r,
                        comp_lor=comp_lor,
                        comp_gauss=comp_gauss,
                        lh_ratio=lh_ratio,
                        lam_ref=lam_ref,
                    )
                    if len(em.lines) == 1
                    else _compute_cluster_ymin_ref_peak_max(
                        em=em,
                        k_line=k_line,
                        pt_r=pt_r,
                        th2_deg=th2_line_0,
                        comp_lors=comp_l_row,
                        comp_gausss=comp_g_row,
                        comp_weights=comp_w_row,
                        lh_ratios=lh_ratios,
                        lam_ref=lam_ref,
                    )
                )
                if ymin_eff is not None
                else None
            )
            if wppm_r:
                prof_loc = _evaluate_line_with_wppm(
                    x_loc=x_loc - th2_off,
                    tth_k=th2_line_0,
                    th_r=th_r,
                    pt_r=pt_r,
                    ops_r=ops_r,
                    wppm_r=wppm_r,
                    comp_lor=comp_lor,
                    comp_gauss=comp_gauss,
                    lh_ratio=lh_ratio,
                    eff_pk_step=refl_pk_step,
                    rs_mm=phase_ctx.rs_mm,
                    rp_mm=phase_ctx.rp_mm,
                    lam_ref=lam_ref,
                    half_win=half_win,
                    ymin_on_ymax=ymin_eff,
                    ymin_ref_peak_max=ymin_ref_k,
                )
            elif _should_eval_unconvolved(pt_r, ops_r, wppm_r, comp_lor, comp_gauss, lh_ratio, x_loc, refl_loc_dx, refl_pk_step):
                prof_loc = _eval_unconvolved_peak_profile(
                    x_loc - th2_off,
                    x0=th2_line_0,
                    pt_r=pt_r,
                    comp_lor=comp_lor,
                    comp_gauss=comp_gauss,
                    lh_ratio=lh_ratio,
                    loc_dx=refl_loc_dx,
                    pk_step=refl_pk_step,
                    ymin_on_ymax=ymin_eff,
                    ymin_ref_peak_max=ymin_ref_k,
                    ops_r=ops_r,
                )
            else:
                prof_loc = _convolve_peak_pipeline_fast(
                    x_loc - th2_off,
                    None,
                    ops_r,
                    x0=th2_line_0,
                    th_rad=th_r,
                    peak_calc_step=refl_pk_step,
                    rs=phase_ctx.rs_mm,
                    rp=phase_ctx.rp_mm,
                    peak_type=pt_r,
                    comp_lor_fwhm=comp_lor,
                    comp_gauss_fwhm=comp_gauss,
                    lh_ratio=lh_ratio,
                    normalize_output=_should_normalize_peak_output(pt_r, ops_r, comp_lor),
                    target_area=1.0,
                    reference_lam_a=lam_ref,
                    ymin_on_ymax=ymin_eff,
                    ymin_ref_peak_max=ymin_ref_k,
                )

            r_i_lo = min(r_i_lo, i_lo)
            r_i_hi = max(r_i_hi, i_hi)
            line_chunks.append((i_lo, i_hi, (spks * w_k) * prof_loc))

        if pb_chunks or line_chunks:
            if _phys_pl is not None and pb_chunks:
                _deferred_slices[idx] = (th2_off, pb_chunks, line_chunks)
            elif r_i_hi > r_i_lo:
                buf = np.zeros(r_i_hi - r_i_lo, dtype=np.float64)
                if pb_chunks:
                    for pb_k, i_lo, i_hi, th2_l0, wt_v in pb_chunks:
                        pb_k.evaluate_into(
                            th2_l0,
                            x_eval[i_lo:i_hi] - th2_off,
                            buf[i_lo - r_i_lo : i_hi - r_i_lo],
                            weight=wt_v,
                        )
                if line_chunks:
                    for i_lo, i_hi, chunk in line_chunks:
                        buf[i_lo - r_i_lo : i_hi - r_i_lo] += chunk
                _immediate_slices[idx] = ReflectionProfileSlice(idx, r_i_lo, r_i_hi, buf)

    _packed_basis_raw_pl: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    if _fast_basis_res_fb is not None:
        _out_ridx, _out_ilo, _out_ihi, _out_flat, _out_offs = _fast_basis_res_fb
        if (
            not _deferred_slices
            and not _immediate_slices
            and not slices
            and (_out_ridx.size <= 1 or bool(np.all(_out_ridx[1:] > _out_ridx[:-1])))
        ):
            _packed_basis_raw_pl = (
                np.ascontiguousarray(_out_ridx, dtype=np.int64),
                np.ascontiguousarray(_out_ilo, dtype=np.int64),
                np.ascontiguousarray(_out_ihi, dtype=np.int64),
                np.ascontiguousarray(_out_offs, dtype=np.int64),
                np.ascontiguousarray(_out_flat, dtype=np.float64),
            )
        else:
            for _bi in range(len(_out_ridx)):
                _ri = int(_out_ridx[_bi])
                _b_ilo = int(_out_ilo[_bi])
                _b_ihi = int(_out_ihi[_bi])
                _b_prof = _out_flat[int(_out_offs[_bi]) : int(_out_offs[_bi + 1])]
                _immediate_slices[_ri] = ReflectionProfileSlice(_ri, _b_ilo, _b_ihi, _b_prof)
    if _native_basis_items:
        assert _phys_pl is not None and _ae_packed_pl is not None
        _has_ae_pl, _ae_params_pl = _ae_packed_pl
        _res_basis = _eval_basis_native(
            phys=_phys_pl,
            x_eval=x_eval,
            items=_native_basis_items,
            em=em,
            phase_ctx=phase_ctx,
            lam_ref=lam_ref,
            lh_ratios=lh_ratios,
            has_abs_edge=_has_ae_pl,
            abs_edge_params=_ae_params_pl,
        )
        if _res_basis is not None:
            _out_ridx, _out_ilo, _out_ihi, _out_flat, _out_offs = _res_basis
            if (
                not _deferred_slices
                and not _immediate_slices
                and not slices
                and (_out_ridx.size <= 1 or bool(np.all(_out_ridx[1:] > _out_ridx[:-1])))
            ):
                _packed_basis_raw_pl = (
                    np.ascontiguousarray(_out_ridx, dtype=np.int64),
                    np.ascontiguousarray(_out_ilo, dtype=np.int64),
                    np.ascontiguousarray(_out_ihi, dtype=np.int64),
                    np.ascontiguousarray(_out_offs, dtype=np.int64),
                    np.ascontiguousarray(_out_flat, dtype=np.float64),
                )
            else:
                for _bi in range(len(_out_ridx)):
                    _ri = int(_out_ridx[_bi])
                    _b_ilo = int(_out_ilo[_bi])
                    _b_ihi = int(_out_ihi[_bi])
                    _b_prof = _out_flat[int(_out_offs[_bi]) : int(_out_offs[_bi + 1])]
                    if _ri in _deferred_slices:
                        _deferred_slices[_ri][2].append((_b_ilo, _b_ihi, _b_prof))
                    elif _ri in _immediate_slices:
                        _old_sl = _immediate_slices[_ri]
                        _new_lo = min(_old_sl.i_lo, _b_ilo)
                        _new_hi = max(_old_sl.i_hi, _b_ihi)
                        _merged = np.zeros(_new_hi - _new_lo, dtype=np.float64)
                        _merged[_old_sl.i_lo - _new_lo : _old_sl.i_hi - _new_lo] += _old_sl.profile
                        _merged[_b_ilo - _new_lo : _b_ihi - _new_lo] += _b_prof
                        _immediate_slices[_ri] = ReflectionProfileSlice(_ri, _new_lo, _new_hi, _merged)
                    else:
                        _immediate_slices[_ri] = ReflectionProfileSlice(_ri, _b_ilo, _b_ihi, _b_prof)
        else:
            # Fallback to Python if mixed PeakType or unsupported op
            _ymin_eff_fb = em.ymin_on_ymax if phase_ctx.pk_xo_param is None else None
            for (
                _ri_fb,
                _th2_0_fb,
                _th2_off_fb,
                _spks_fb,
                _pk_step_fb,
                _loc_dx_fb,
                _unb_fb,
                _c_th2_fb,
                _c_l_fb,
                _c_g_fb,
                _pt_fb,
                _ops_fb,
                _wppm_fb,
            ) in _native_basis_items:
                _th_r_fb = math.radians(0.5 * float(_th2_0_fb))
                if _has_ae_pl:
                    from crystra.physics.emission import EmissionComponent2Th

                    _comp_fb = EmissionComponent2Th(
                        two_theta_deg=_c_th2_fb,
                        weights=em._la_arr,
                        fwhm_lor_deg=_c_l_fb,
                        fwhm_gauss_deg=_c_g_fb,
                        wavelengths_a=em._lo_arr,
                    )
                    _y_ref_fb = np.zeros_like(x_eval, dtype=np.float64)
                    _accumulate_reflection_with_absorption_edge(
                        y_calc=_y_ref_fb,
                        x_eval=x_eval,
                        comp=_comp_fb,
                        em=em,
                        pt_r=_pt_fb,
                        ops_r=_ops_fb,
                        wppm_r=_wppm_fb,
                        th_r=_th_r_fb,
                        th2_0=_th2_0_fb,
                        th2_off=_th2_off_fb,
                        intensity=_spks_fb,
                        eff_pk_step=_pk_step_fb,
                        rs_mm=phase_ctx.rs_mm,
                        rp_mm=phase_ctx.rp_mm,
                        lam_ref=lam_ref,
                        ref_lh_orig=ref_lh_orig,
                        doc=doc,
                        phase_node=phase_node,
                        refl_state=base_state,
                    )
                    _nz_fb = np.flatnonzero(_y_ref_fb != 0.0)
                    if _nz_fb.size > 0:
                        _immediate_slices[_ri_fb] = ReflectionProfileSlice(
                            _ri_fb, int(_nz_fb[0]), int(_nz_fb[-1]) + 1, _y_ref_fb[_nz_fb[0] : _nz_fb[-1] + 1]
                        )
                    continue
                _lc_fb: list[tuple[int, int, np.ndarray]] = []
                for _km in range(n_em_lines):
                    _th2_km = float(_c_th2_fb[_km])
                    if not math.isfinite(_th2_km):
                        continue
                    _w_km = float(em._la_arr[_km])
                    if _w_km == 0.0:
                        continue
                    _tth_km = _th2_km + _th2_off_fb
                    _cl_km = float(_c_l_fb[_km])
                    _cg_km = float(_c_g_fb[_km])
                    _lh_km = lh_ratios[_km]
                    _hw_km = _estimate_local_half_window(
                        pt_r=_pt_fb,
                        ops_r=_ops_fb,
                        wppm_r=_wppm_fb,
                        comp_lor=_cl_km,
                        comp_gauss=_cg_km,
                        lh_ratio=_lh_km,
                        tth_k=_tth_km,
                        rs_mm=phase_ctx.rs_mm,
                        ymin_on_ymax=em.ymin_on_ymax,
                        unbounded_x=bool(_unb_fb or _tth_km > 180.0),
                        min_step=_loc_dx_fb,
                    )
                    if _tth_km + _hw_km < x_min or _tth_km - _hw_km > x_max:
                        continue
                    _ilo_km, _ihi_km = _fast_bounds(x_eval, _tth_km - _hw_km, _tth_km + _hw_km, is_unif, x0_g, inv_dx, n_x)
                    if _ihi_km <= _ilo_km:
                        continue
                    _xloc_km = x_eval[_ilo_km:_ihi_km] - _th2_off_fb
                    _yref_km = (
                        (
                            _compute_single_line_ymin_ref_peak_max(
                                em=em,
                                x_local=_xloc_km,
                                x0=_th2_km,
                                th_r=_th_r_fb,
                                ops_r=_ops_fb,
                                eff_pk_step=_pk_step_fb,
                                rs_mm=phase_ctx.rs_mm,
                                rp_mm=phase_ctx.rp_mm,
                                pt_r=_pt_fb,
                                comp_lor=_cl_km,
                                comp_gauss=_cg_km,
                                lh_ratio=_lh_km,
                                lam_ref=lam_ref,
                            )
                            if len(em.lines) == 1
                            else _compute_cluster_ymin_ref_peak_max(
                                em=em,
                                k_line=_km,
                                pt_r=_pt_fb,
                                th2_deg=_th2_km,
                                comp_lors=_c_l_fb,
                                comp_gausss=_c_g_fb,
                                comp_weights=em._la_arr,
                                lh_ratios=lh_ratios,
                                lam_ref=lam_ref,
                            )
                        )
                        if _ymin_eff_fb is not None
                        else None
                    )
                    if _should_eval_unconvolved(_pt_fb, _ops_fb, _wppm_fb, _cl_km, _cg_km, _lh_km, _xloc_km, _loc_dx_fb, _pk_step_fb):
                        _prof_km = _eval_unconvolved_peak_profile(
                            _xloc_km,
                            x0=_th2_km,
                            pt_r=_pt_fb,
                            comp_lor=_cl_km,
                            comp_gauss=_cg_km,
                            lh_ratio=_lh_km,
                            loc_dx=_loc_dx_fb,
                            pk_step=_pk_step_fb,
                            ymin_on_ymax=_ymin_eff_fb,
                            ymin_ref_peak_max=_yref_km,
                            ops_r=_ops_fb,
                        )
                    else:
                        _prof_km = _convolve_peak_pipeline_fast(
                            _xloc_km,
                            None,
                            _ops_fb,
                            x0=_th2_km,
                            th_rad=_th_r_fb,
                            peak_calc_step=_pk_step_fb,
                            rs=phase_ctx.rs_mm,
                            rp=phase_ctx.rp_mm,
                            peak_type=_pt_fb,
                            comp_lor_fwhm=_cl_km,
                            comp_gauss_fwhm=_cg_km,
                            lh_ratio=_lh_km,
                            normalize_output=_should_normalize_peak_output(_pt_fb, _ops_fb, _cl_km),
                            target_area=1.0,
                            reference_lam_a=lam_ref,
                            ymin_on_ymax=_ymin_eff_fb,
                            ymin_ref_peak_max=_yref_km,
                        )
                    _lc_fb.append((_ilo_km, _ihi_km, (_spks_fb * _w_km) * _prof_km))
                for _ilo_fb, _ihi_fb, _prof_fb in _lc_fb:
                    if _ri_fb in _deferred_slices:
                        _deferred_slices[_ri_fb][2].append((_ilo_fb, _ihi_fb, _prof_fb))
                    elif _ri_fb in _immediate_slices:
                        _old_sl = _immediate_slices[_ri_fb]
                        _new_lo = min(_old_sl.i_lo, _ilo_fb)
                        _new_hi = max(_old_sl.i_hi, _ihi_fb)
                        _merged = np.zeros(_new_hi - _new_lo, dtype=np.float64)
                        _merged[_old_sl.i_lo - _new_lo : _old_sl.i_hi - _new_lo] += _old_sl.profile
                        _merged[_ilo_fb - _new_lo : _ihi_fb - _new_lo] += _prof_fb
                        _immediate_slices[_ri_fb] = ReflectionProfileSlice(_ri_fb, _new_lo, _new_hi, _merged)
                    else:
                        _immediate_slices[_ri_fb] = ReflectionProfileSlice(_ri_fb, _ilo_fb, _ihi_fb, _prof_fb)

    if _deferred_slices:
        assert _phys_pl is not None
        x_eval_c = np.ascontiguousarray(x_eval, dtype=np.float64)
        _slice_bounds: dict[int, tuple[int, int, int]] = {}
        _total_buf_len = 0
        _pb_jobs_by_id: dict[int, list[tuple[PeakBuffer, float, int, int, float, float, int]]] = {}
        for _ri, (_th2_off_d, _pbc, _lc) in _deferred_slices.items():
            _s_lo = x_eval.size
            _s_hi = 0
            for _pb_k, _ilo, _ihi, _th2_l0, _wt_v in _pbc:
                _s_lo = min(_s_lo, _ilo)
                _s_hi = max(_s_hi, _ihi)
            for _ilo, _ihi, _chunk in _lc:
                _s_lo = min(_s_lo, _ilo)
                _s_hi = max(_s_hi, _ihi)
            if _s_hi <= _s_lo:
                continue
            _dst_base = _total_buf_len
            _total_buf_len += (_s_hi - _s_lo)
            _slice_bounds[_ri] = (_s_lo, _s_hi, _dst_base)
            for _pb_k, _ilo, _ihi, _th2_l0, _wt_v in _pbc:
                _pb_jobs_by_id.setdefault(id(_pb_k), []).append(
                    (_pb_k, _th2_l0, _ilo, _ihi, _th2_off_d, _wt_v, _dst_base + (_ilo - _s_lo))
                )

        _flat_bufs = np.zeros(_total_buf_len, dtype=np.float64)
        _had_pre_deferred_immediate = bool(_immediate_slices)
        for _pb_id, _jobs in _pb_jobs_by_id.items():
            _pb_obj = _jobs[0][0]
            _meta = _native_pb_meta.get(_pb_id)
            if _meta is not None:
                _th2_jobs = [j[1] for j in _jobs]
                _allow_sig = (_lbc_cache_hit and _meta[2] is None) or (_pb_id in _hb_cache_hit_ids)
                _th2_sig = tuple(_th2_jobs) if _allow_sig else None
                if (
                    _th2_sig is None
                    or _pb_obj._prof_mat is None
                    or getattr(_pb_obj, "_last_covered_th2_sig", None) != _th2_sig
                ):
                    _pop_ok = _populate_pb_anchors_native(
                        phys=_phys_pl,
                        pb=_pb_obj,
                        th2_list=_th2_jobs,
                        em=em,
                        k_line=_meta[1],
                        phase_ctx=phase_ctx,
                        fpa_spec=fpa_spec,
                        base_pt=base_pt,
                        eff_pk_step=eff_pk_step,
                        lam_ref=lam_ref,
                        base_state=base_state,
                        extra_state=_meta[2],
                    )
                    if _pop_ok and (_meta[2] is None or _pb_id in _hb_cache_hit_ids):
                        _pb_obj._last_covered_th2_sig = tuple(_th2_jobs)
            _brackets = [_pb_obj.resolve_bracket(j[1]) for j in _jobs]
            _prof_mat, _id_to_row = _pb_obj.get_profile_matrix()
            _nj = len(_jobs)
            _th2_a = np.empty(_nj, dtype=np.float64)
            _off_a = np.empty(_nj, dtype=np.float64)
            _wt_a = np.empty(_nj, dtype=np.float64)
            _ilo_a = np.empty(_nj, dtype=np.int64)
            _ihi_a = np.empty(_nj, dtype=np.int64)
            _lo_r = np.empty(_nj, dtype=np.int64)
            _hi_r = np.empty(_nj, dtype=np.int64)
            _t_a = np.empty(_nj, dtype=np.float64)
            _dst_a = np.empty(_nj, dtype=np.int64)
            for _ji, ((_, _th2_l0, _ilo, _ihi, _off_v, _wt_v, _dst_o), (_elo, _ehi, _tv)) in enumerate(
                zip(_jobs, _brackets)
            ):
                _th2_a[_ji] = _th2_l0
                _off_a[_ji] = _off_v
                _wt_a[_ji] = _wt_v
                _ilo_a[_ji] = _ilo
                _ihi_a[_ji] = _ihi
                _lo_r[_ji] = _id_to_row[id(_elo)]
                _hi_r[_ji] = _id_to_row[id(_ehi)]
                _t_a[_ji] = _tv
                _dst_a[_ji] = _dst_o
            _phys_pl.batch_pb_synthesize_slices(
                x_eval_c,
                _th2_a,
                _off_a,
                _wt_a,
                _ilo_a,
                _ihi_a,
                _lo_r,
                _hi_r,
                _t_a,
                np.ascontiguousarray(_prof_mat, dtype=np.float64),
                float(_pb_obj._u0),
                float(_pb_obj._u_max),
                float(_pb_obj._inv_dx),
                _dst_a,
                _flat_bufs,
            )

        for _ri, (_s_lo, _s_hi, _dst_base) in _slice_bounds.items():
            for _ilo, _ihi, _chunk in _deferred_slices[_ri][2]:
                _flat_bufs[_dst_base + (_ilo - _s_lo) : _dst_base + (_ihi - _s_lo)] += _chunk
            _immediate_slices[_ri] = ReflectionProfileSlice(
                _ri, _s_lo, _s_hi, _flat_bufs[_dst_base : _dst_base + (_s_hi - _s_lo)]
            )

    if _immediate_slices:
        for _ri in sorted(_immediate_slices):
            slices.append(_immediate_slices[_ri])
        slices.sort(key=lambda s: s.refl_idx)

    if slices:
        trimmed_slices: list[ReflectionProfileSlice] = []
        for _sl_t in slices:
            _pr_t = _sl_t.profile
            _sz_t = int(_pr_t.size)
            if _sz_t == 0:
                continue
            if _pr_t[0] == 0.0 or _pr_t[-1] == 0.0:
                _nz_t = np.flatnonzero(_pr_t)
                if _nz_t.size == 0:
                    continue
                _l0 = int(_nz_t[0])
                _l1 = int(_nz_t[-1]) + 1
                trimmed_slices.append(
                    ReflectionProfileSlice(_sl_t.refl_idx, _sl_t.i_lo + _l0, _sl_t.i_lo + _l1, _pr_t[_l0:_l1])
                )
            else:
                trimmed_slices.append(_sl_t)
        slices = trimmed_slices

    scale_x_arr: np.ndarray | None = None
    if corr_spec is not None and doc is not None and corr_spec.scale_phase_x_params:
        scale_x_arr = evaluate_phase_scale_x(
            corr_spec,
            x_eval,
            doc,
            phase_node=phase_node,
            xdd_node=xdd_node,
            state=base_state,
            callbacks=callbacks,
            eval_cache=phase_cache,
        )

    _all_pb_exact = bool(
        not _unbuf_fast_basis_done
        and line_buffers is not None
        and (_deferred_slices or _packed_basis_raw_pl is not None)
        and not _native_basis_items
        and not _had_pre_deferred_immediate
        and not any(lc for _, _, lc in _deferred_slices.values())
    )
    _rb_out = ReflectionBasis(
        x_eval=x_eval,
        slices=None if _packed_basis_raw_pl is not None else tuple(slices),
        th2_unshifted=th2_arr,
        th2_shifted=th2_shifted_arr,
        d_spacings=d_arr,
        scale_pks=spks_arr,
        scale_x=scale_x_arr,
        n_reflections=n_refl,
        del_approx_transfers=tuple(del_transfers),
        all_pb_exact=_all_pb_exact,
        used_peak_buffer=bool(
            (not _unbuf_fast_basis_done)
            and (line_buffers is not None or bool(idl_line_buffers) or bool(hkl_branch_buffers))
        ),
        packed_basis_raw=_packed_basis_raw_pl,
    )
    if _packed_conv_ops_snap_pl is not None:
        _rb_out._packed_conv_ops_snap = _packed_conv_ops_snap_pl
    if _ufd_base_snap_pl is not None:
        _rb_out._ufd_base_snap = _ufd_base_snap_pl
    return _rb_out


def compute_r_bragg_and_observed_intensities(
    basis: ReflectionBasis,
    base_intensities: np.ndarray,
    y_obs_eval: np.ndarray,
    y_bkg_eval: np.ndarray,
    y_total_peaks_eval: np.ndarray,
    fit_mask_eval: np.ndarray,
    *,
    phase_scale: float = 1.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute TOPAS-style Rietveld-partitioned `R_Bragg`, `I_obs`, and `I_calc` per reflection."""
    n = basis.n_reflections
    i_calc = np.zeros(n, dtype=np.float64)
    i_obs = np.zeros(n, dtype=np.float64)
    if n == 0 or not np.any(fit_mask_eval):
        return 0.0, i_obs, i_calc

    y_net = np.asarray(y_obs_eval, dtype=np.float64) - np.asarray(y_bkg_eval, dtype=np.float64)
    y_pk_tot = np.asarray(y_total_peaks_eval, dtype=np.float64)
    pos_mask = fit_mask_eval & (y_pk_tot > 1e-30)

    pos_f = pos_mask.astype(np.float64)
    ratio_vec = np.zeros_like(y_net, dtype=np.float64)
    ratio_vec[pos_mask] = y_net[pos_mask] / y_pk_tot[pos_mask]

    has_scale_x = basis.scale_x is not None
    scale_x_arr = basis.scale_x
    sc_f = float(phase_scale)
    raw_pack = getattr(basis, "_packed_basis_raw", None)
    if raw_pack is not None:
        r_idx_p, i_lo_p, i_hi_p, offs_p, flat_p = raw_pack
        if has_scale_x:
            assert scale_x_arr is not None
            pos_eff = np.ascontiguousarray(pos_f * scale_x_arr, dtype=np.float64)
            rat_eff = np.ascontiguousarray(ratio_vec * scale_x_arr, dtype=np.float64)
        else:
            pos_eff = np.ascontiguousarray(pos_f, dtype=np.float64)
            rat_eff = np.ascontiguousarray(ratio_vec, dtype=np.float64)
        from crystra.physics._native_bridge import get_native_physics

        phys_rb = get_native_physics()
        rb_fn = getattr(phys_rb, "compute_r_bragg_packed_native", None) if phys_rb is not None else None
        if rb_fn is not None:
            i_calc, i_obs = rb_fn(
                int(n),
                np.ascontiguousarray(r_idx_p, dtype=np.int32),
                np.ascontiguousarray(i_lo_p, dtype=np.int32),
                np.ascontiguousarray(i_hi_p, dtype=np.int32),
                np.ascontiguousarray(offs_p, dtype=np.int64),
                np.ascontiguousarray(flat_p, dtype=np.float64),
                np.ascontiguousarray(base_intensities, dtype=np.float64),
                pos_eff,
                rat_eff,
                sc_f,
            )
        else:
            for k_s in range(len(r_idx_p)):
                ri = int(r_idx_p[k_s])
                amp = sc_f * float(base_intensities[ri])
                if amp == 0.0:
                    continue
                lo = int(i_lo_p[k_s])
                hi = int(i_hi_p[k_s])
                p_sl = flat_p[int(offs_p[k_s]) : int(offs_p[k_s + 1])]
                i_calc[ri] += amp * float(np.dot(p_sl, pos_eff[lo:hi]))
                i_obs[ri] += amp * float(np.dot(p_sl, rat_eff[lo:hi]))
    else:
        for sl in basis.slices:
            amp = sc_f * float(base_intensities[sl.refl_idx])
            if amp == 0.0:
                continue
            m_sl = pos_f[sl.i_lo : sl.i_hi]
            prof = amp * sl.profile
            if has_scale_x:
                assert scale_x_arr is not None
                prof = prof * scale_x_arr[sl.i_lo : sl.i_hi]
            i_calc[sl.refl_idx] += float(np.dot(prof, m_sl))
            i_obs[sl.refl_idx] += float(np.dot(prof, ratio_vec[sl.i_lo : sl.i_hi]))

    denom = float(np.sum(i_obs))
    if denom <= 0.0:
        return 0.0, i_obs, i_calc
    r_bragg = 100.0 * float(np.sum(np.abs(i_obs - i_calc))) / denom
    return r_bragg, i_obs, i_calc


def lebail_update_intensities(
    basis: ReflectionBasis,
    intensities: np.ndarray,
    y_obs_eval: np.ndarray,
    y_bkg_eval: np.ndarray,
    y_other_peaks_eval: np.ndarray,
    fit_mask_eval: np.ndarray,
    *,
    phase_scale: float = 1.0,
    min_intensity: float = 1e-15,
    max_ratio: float = 10.0,
    subtract_bkg: bool = False,
) -> np.ndarray:
    """Perform one Le Bail proportional intensity redistribution update."""
    n = basis.n_reflections
    cur = np.asarray(intensities, dtype=np.float64).copy()
    if n == 0 or not np.any(fit_mask_eval):
        return cur

    y_this = basis.synthesize(cur, phase_scale=phase_scale)
    y_other_pos = np.maximum(np.asarray(y_other_peaks_eval, dtype=np.float64), 0.0)
    y_tot_peaks = y_this + y_other_pos
    y_obs_arr = np.asarray(y_obs_eval, dtype=np.float64)
    y_bkg_arr = np.asarray(y_bkg_eval, dtype=np.float64)
    if subtract_bkg:
        y_num = np.maximum(y_obs_arr - y_bkg_arr, 0.0)
        y_max_scale = float(np.max(y_num)) if y_num.size > 0 else 1.0
        denom_floor = max(1e-12, 1e-6 * y_max_scale)
        y_calc_safe = np.maximum(y_tot_peaks, denom_floor)
    else:
        y_num = np.maximum(y_obs_arr, 0.0)
        y_max_scale = float(np.max(y_num)) if y_num.size > 0 else 1.0
        denom_floor = max(1e-12, 1e-6 * y_max_scale)
        y_bkg_pos = np.maximum(y_bkg_arr, 0.0)
        y_calc_safe = np.maximum(y_bkg_pos + y_tot_peaks, denom_floor)

    weight_ratio = np.zeros_like(y_num, dtype=np.float64)
    raw_ratio = y_num[fit_mask_eval] / y_calc_safe[fit_mask_eval]
    if max_ratio > 0.0:
        raw_ratio = np.minimum(raw_ratio, float(max_ratio))
    weight_ratio[fit_mask_eval] = raw_ratio

    numer = np.zeros(n, dtype=np.float64)
    denom = np.zeros(n, dtype=np.float64)
    for sl in basis.slices:
        k = sl.refl_idx
        prof = float(phase_scale) * sl.profile
        if basis.scale_x is not None:
            prof = prof * basis.scale_x[sl.i_lo : sl.i_hi]
        f_sl = fit_mask_eval[sl.i_lo : sl.i_hi]
        if np.any(f_sl):
            prof_m = prof[f_sl]
            numer[k] += float(np.sum(prof_m * weight_ratio[sl.i_lo : sl.i_hi][f_sl]))
            denom[k] += float(np.sum(prof_m))

    updated = cur.copy()
    mask_upd = denom > 1e-30
    updated[mask_upd] = np.maximum(cur[mask_upd] * (numer[mask_upd] / denom[mask_upd]), min_intensity)
    return updated


# ---------------------------------------------------------------------------
# Pawley / Le Bail Phase Models
# ---------------------------------------------------------------------------


@dataclass
class HklIsPhaseModel:
    """State and parameter bindings for an `hkl_Is` phase (Pawley or `lebail 1`)."""

    phase_node: HklIsNode
    phase_idx: int
    xdd_idx: int
    is_lebail: bool
    hkl_table: HklTable
    has_explicit_rows: bool
    auto_generated_hkls: bool
    param_names: tuple[str, ...]
    param_defs: tuple[ParamDef | None, ...]
    active_specs: list[ActiveParamSpec]
    intensities: np.ndarray
    intensity_esds: np.ndarray | None = None
    last_basis: ReflectionBasis | None = None
    last_i_obs: np.ndarray | None = None
    last_i_calc: np.ndarray | None = None


def _extract_default_i_attrs(
    hkl_node: HklIsNode,
    doc: InpDocument,
    *,
    is_lebail: bool = False,
) -> tuple[float, float, float, bool]:
    """Return `(init_val, min_val, max_val, is_refined)` from `default_I_attributes` if present."""
    dflt = hkl_node.node_params.get("default_I_attributes") or hkl_node.attrs.get("default_I_attributes")
    init_v = 1.0
    min_v = 1e-15
    max_v = math.inf
    refined = True
    if isinstance(dflt, ParamDef):
        init_v = float(dflt.initial_value)
        refined = True if not is_lebail else bool(dflt.is_refined)
        ctx = doc.make_eval_context(scope_node=hkl_node)
        ctx.reserved["Val"] = init_v
        if "min" in dflt.attrs:
            try:
                min_v = float(dflt.attrs["min"].expr.eval_float(ctx))
            except ExprEvalError:
                pass
        if "max" in dflt.attrs:
            try:
                max_v = float(dflt.attrs["max"].expr.eval_float(ctx))
            except ExprEvalError:
                pass
    return init_v, min_v, max_v, refined


def build_hkl_is_model(
    doc: InpDocument,
    hkl_node: HklIsNode,
    phase_ctx: PhaseContext,
    xdd_ctx: XddContext,
    *,
    phase_idx: int,
    xdd_idx: int,
) -> HklIsPhaseModel:
    """Build `HklIsPhaseModel` with auto-generated or explicit HKLs and Pawley/Le Bail parameters."""
    lb_p = hkl_node.node_params.get("lebail")
    lb_val = 0.0
    if isinstance(lb_p, ParamDef):
        if lb_p.expr is not None:
            lb_val = float(lb_p.expr.eval_float(doc.make_eval_context(scope_node=hkl_node)))
        else:
            lb_val = float(lb_p.initial_value)
    elif "lebail" in hkl_node.attrs:
        raw_lb = hkl_node.attrs["lebail"]
        lb_val = float(raw_lb.initial_value if isinstance(raw_lb, ParamDef) else raw_lb)
    is_lebail = abs(lb_val - 1.0) < 1e-6

    prefix_raw = hkl_node.attrs.get("I_parameter_names_have_hkl")
    prefix = str(prefix_raw).strip() if prefix_raw is not None else None
    if prefix == "":
        prefix = None

    init_dflt, min_dflt, max_dflt, dflt_refined = _extract_default_i_attrs(
        hkl_node, doc, is_lebail=is_lebail
    )

    em = phase_ctx.emission
    lam_ref = (
        float(phase_ctx.wavelength)
        if phase_ctx.wavelength is not None
        else (em.effective_wavelength() if em is not None else float(xdd_ctx.lam_a))
    )
    min_lo_a = min(ln.lo for ln in em.lines) if (em is not None and em.lines) else lam_ref

    explicit_rows = list(phase_ctx.explicit_peaks)
    if (
        not explicit_rows
        and hkl_node.space_group is None
        and "hkl_m_d_th2" in doc.root.attrs
        and isinstance(doc.root.attrs["hkl_m_d_th2"], list)
    ):
        explicit_rows = list(doc.root.attrs["hkl_m_d_th2"])

    if explicit_rows:
        h_l: list[int] = []
        k_l: list[int] = []
        l_l: list[int] = []
        m_l: list[int] = []
        d_l: list[float] = []
        p_defs: list[ParamDef | None] = []
        p_names: list[str] = []
        init_vals: list[float] = []
        specs: list[ActiveParamSpec] = []

        for idx, row in enumerate(explicit_rows):
            hv = int(row["h"])
            kv = int(row["k"])
            lv = int(row["l"])
            mv = int(row.get("m", 1))
            if phase_ctx.cell is not None:
                dv = float(phase_ctx.cell.d_spacing(hv, kv, lv))
            elif "d" in row and row["d"] is not None:
                dv = float(row["d"])
            else:
                th2_r = float(row.get("th2", 30.0))
                dv = lam_ref / (2.0 * max(math.sin(math.radians(0.5 * th2_r)), 1e-8))
            h_l.append(hv)
            k_l.append(kv)
            l_l.append(lv)
            m_l.append(mv)
            d_l.append(dv)
            i_raw = row.get("I")
            pname = hkl_param_name(prefix, hv, kv, lv) if prefix else f"hkl_{phase_idx}_I_{idx}"
            if isinstance(i_raw, ParamDef):
                p_defs.append(i_raw)
                p_names.append(i_raw.name if (not i_raw.is_anonymous and not i_raw.is_auto) else pname)
                init_vals.append(float(i_raw.initial_value))
            else:
                iv = float(i_raw) if i_raw is not None else init_dflt
                p_defs.append(None)
                p_names.append(pname)
                init_vals.append(iv)
                if not is_lebail and dflt_refined:
                    specs.append(
                        ActiveParamSpec(
                            name=pname,
                            value=max(iv, min_dflt) if math.isfinite(min_dflt) else iv,
                            min_val=min_dflt,
                            max_val=max_dflt,
                            del_step=1e-4 * max(1.0, abs(iv)),
                            is_refined=True,
                            keyword="I",
                            scope_node=hkl_node,
                        )
                    )

        hkl_tab = HklTable(
            h=np.array(h_l, dtype=np.int64),
            k=np.array(k_l, dtype=np.int64),
            l=np.array(l_l, dtype=np.int64),
            mult=np.array(m_l, dtype=np.int64),
            d_spacing=np.array(d_l, dtype=np.float64),
            is_centric=np.zeros(len(h_l), dtype=bool),
            phase_angles=(None,) * len(h_l),
            eq_hkls=tuple(np.array([[hv, kv, lv]], dtype=np.int64) for hv, kv, lv in zip(h_l, k_l, l_l)),
            merge_friedel=phase_ctx.merge_friedel,
        )
        return HklIsPhaseModel(
            phase_node=hkl_node,
            phase_idx=phase_idx,
            xdd_idx=xdd_idx,
            is_lebail=is_lebail,
            hkl_table=hkl_tab,
            has_explicit_rows=True,
            auto_generated_hkls=False,
            param_names=tuple(p_names),
            param_defs=tuple(p_defs),
            active_specs=specs,
            intensities=np.asarray(init_vals, dtype=np.float64),
        )

    # Auto-generate HKLs from SpaceGroup + UnitCell within XddContext bounds
    sg_use = phase_ctx.sg
    if sg_use is None and isinstance(doc.root.attrs.get("space_group"), str):
        sg_use = SpaceGroup.from_symbol(doc.root.attrs["space_group"])
    if sg_use is None or phase_ctx.cell is None:
        raise SolverConfigError("hkl_Is phase requires space_group and unit cell parameters.")

    if xdd_ctx.window is not None and xdd_ctx.window.hkl_th2_bounds is not None:
        bound_lo, bound_hi = xdd_ctx.window.hkl_th2_bounds
    else:
        x_g = xdd_ctx.x_grid
        bound_lo = float(np.min(x_g)) - float(phase_ctx.extra_x_left)
        bound_hi = float(np.max(x_g)) + float(phase_ctx.extra_x_right)

    if phase_ctx.pk_xo_param is not None:
        d_min_req, d_max_req = _resolve_pk_xo_d_bounds(
            phase_ctx, float(bound_lo) - 3.0, float(bound_hi) + 3.0, phase_ctx.state, lam_ref, None
        )
    else:
        if (
            not math.isfinite(min_lo_a)
            or min_lo_a <= 0.0
            or not math.isfinite(lam_ref)
            or lam_ref <= 0.0
        ):
            raise SolverConfigError(
                f"Bragg diffraction hkl_Is phase {phase_ctx.phase_name or 'hkl_Is'!r} requires positive emission wavelength > 0 (got lo={min_lo_a}, lam={lam_ref})."
            )
        eff_hi = min(179.999, float(bound_hi))
        sin_hi = math.sin(math.radians(0.5 * eff_hi))
        d_min_req = max(1e-4, 0.5 * min_lo_a / max(sin_hi, 1e-6))
        d_max_req = None

    if phase_ctx.mag_sg is not None:
        from crystra.modules.magnetic import generate_magnetic_hkls

        raw_tab = generate_magnetic_hkls(
            phase_ctx.mag_sg,
            phase_ctx.cell,
            d_min=d_min_req,
            d_max=d_max_req,
            merge_friedel=phase_ctx.merge_friedel,
            omit_hkls=phase_ctx.omit_hkls or None,
        )
    else:
        raw_tab = generate_hkls(
            sg_use,
            phase_ctx.cell,
            d_min=d_min_req,
            d_max=d_max_req,
            merge_friedel=phase_ctx.merge_friedel,
            omit_hkls=phase_ctx.omit_hkls or None,
        )
    if phase_ctx.pk_xo_param is not None:
        th2_all = _eval_pk_xo_for_hkls(
            phase_ctx, raw_tab, np.asarray(raw_tab.d_spacing, dtype=np.float64), phase_ctx.state, lam_ref, None
        )
    else:
        th2_all = raw_tab.two_theta(lam_ref)
    low_cut = (
        (float(bound_lo) - 1.0 - 1e-6)
        if phase_ctx.pk_xo_param is None
        else (float(bound_lo) - 1e-6)
    )
    keep = np.isfinite(th2_all) & (th2_all >= low_cut) & (th2_all <= float(bound_hi) + 1e-6)
    keep_idx = np.flatnonzero(keep)

    hkl_tab = HklTable(
        h=raw_tab.h[keep_idx],
        k=raw_tab.k[keep_idx],
        l=raw_tab.l[keep_idx],
        mult=raw_tab.mult[keep_idx],
        d_spacing=raw_tab.d_spacing[keep_idx],
        is_centric=raw_tab.is_centric[keep_idx],
        phase_angles=tuple(raw_tab.phase_angles[i] for i in keep_idx),
        eq_hkls=tuple(raw_tab.eq_hkls[i] for i in keep_idx),
        merge_friedel=raw_tab.merge_friedel,
    )

    n_hkl = len(hkl_tab)
    p_names_gen: list[str] = []
    specs_gen: list[ActiveParamSpec] = []
    for i in range(n_hkl):
        hv = int(hkl_tab.h[i])
        kv = int(hkl_tab.k[i])
        lv = int(hkl_tab.l[i])
        pname = hkl_param_name(prefix, hv, kv, lv) if prefix else f"hkl_{phase_idx}_I_{i}"
        p_names_gen.append(pname)
        if not is_lebail and dflt_refined:
            specs_gen.append(
                ActiveParamSpec(
                    name=pname,
                    value=init_dflt,
                    min_val=min_dflt,
                    max_val=max_dflt,
                    del_step=1e-4 * max(1.0, abs(init_dflt)),
                    is_refined=True,
                    keyword="I",
                    scope_node=hkl_node,
                )
            )

    return HklIsPhaseModel(
        phase_node=hkl_node,
        phase_idx=phase_idx,
        xdd_idx=xdd_idx,
        is_lebail=is_lebail,
        hkl_table=hkl_tab,
        has_explicit_rows=False,
        auto_generated_hkls=True,
        param_names=tuple(p_names_gen),
        param_defs=(None,) * n_hkl,
        active_specs=specs_gen,
        intensities=np.full(n_hkl, init_dflt, dtype=np.float64),
    )


def format_hkl_m_d_th2_block(
    reflections: Sequence[Mapping[str, Any]],
    *,
    prefix: str | None = None,
    refined: bool = True,
    indent: str = "\t\t",
) -> str:
    """Format a `load hkl_m_d_th2 I { ... }` block for `.out` insertion."""
    lines = [f"{indent}load hkl_m_d_th2 I", f"{indent}{{"]
    for r in reflections:
        h = int(r["H"])
        k = int(r["K"])
        l = int(r["L"])
        m = int(r["M"])
        d_val = float(r["D_spacing"])
        th2_deg = float(r["Xo"]) if "Xo" in r else 2.0 * math.degrees(float(r["Th"]))
        i_val = float(r.get("I_no_scale_pks", 0.0))
        i_esd = r.get("I_esd")
        lim = r.get("I_limit_tag")
        name_tok = f"{hkl_param_name(prefix, h, k, l)} " if prefix else ""
        if refined:
            val_tok = f"{i_val:.5f}`"
            if i_esd is not None and math.isfinite(float(i_esd)):
                val_tok += f"_{float(i_esd):.5f}"
            if lim:
                val_tok += str(lim)
        else:
            val_tok = f"{i_val:.5f}"
        lines.append(
            f"{indent}\t{h:4d} {k:3d} {l:3d} {m:3d} {d_val:10.5f} {th2_deg:13.5f} {name_tok}{val_tok}"
        )
    lines.append(f"{indent}}}")
    return "\n".join(lines)


def solve_pawley_lebail(
    doc: InpDocument,
    *,
    base_dir: Path | None = None,
    config: SolverConfig | None = None,
    zoomed_range: tuple[float, float] | None = None,
    on_iteration: Callable[[Any], bool | None] | None = None,
    data_reg: DataRegistry | None = None,
    control_token: Any = None,
) -> tuple[SolveResult, dict[str, Any]]:
    """Solve a Pawley (`hkl_Is`), Le Bail (`lebail 1`), or `d_Is` refinement problem."""
    from crystra.solver.rietveld import solve_rietveld

    return solve_rietveld(
        doc,
        base_dir=base_dir,
        config=config,
        zoomed_range=zoomed_range,
        on_iteration=on_iteration,
        data_reg=data_reg,
        control_token=control_token,
    )


def _register_pawley_lebail_modes() -> None:
    try:
        from crystra.solver import runner as _runner

        def _handle(session_ctx: Any) -> Any:
            from crystra.solver.rietveld import _run_rietveld_session

            return _run_rietveld_session(session_ctx)

        for mode_name in ("pawley", "lebail", "d_is"):
            if _runner.get_mode_handler(mode_name) is None:
                _runner.register_mode(mode_name, _handle)
    except Exception:
        pass


_register_pawley_lebail_modes()


__all__ = [
    "HklIsPhaseModel",
    "ReflectionBasis",
    "ReflectionProfileSlice",
    "build_hkl_is_model",
    "compute_r_bragg_and_observed_intensities",
    "evaluate_reflection_basis",
    "format_hkl_m_d_th2_block",
    "hkl_param_name",
    "lebail_update_intensities",
    "make_yobs_dx_callback",
    "safe_build_param_specs",
    "safe_build_xdd_context",
    "safe_eval_ast_params",
    "solve_pawley_lebail",
]
