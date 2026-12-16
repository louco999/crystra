"""Peak fitting (`xo_Is`), arbitrary curve fitting (`fit_obj`), and synthetic `yobs_eqn` engines."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

from crystra.data.registry import DataRegistry, get_default_registry
from crystra.inp.ast_nodes import (
    AstNode,
    BkgNode,
    DIsNode,
    FitObjNode,
    HklIsNode,
    InpDocument,
    ParamDef,
    RigidNode,
    StrNode,
    XddNode,
    XoIsNode,
    get_default_bounds,
)
from crystra.inp.expr import EvalContext, ExprEvalError, ExprNode, eval_expr_vectorized
from crystra.physics.background import (
    BkgContext,
    FitObjSpec,
    UserYContext,
    _apply_bound_op,
    _collect_bkg_nodes,
    _eval_expr_safe,
    _is_sinc_like_expr,
    evaluate_background,
    evaluate_chebyshev_bkg,
    evaluate_user_y,
    extract_background_from_ast,
    make_bkg_at_callback,
)
from crystra.physics.corrections import (
    apply_x_window_and_excludes,
    evaluate_phase_scale_pks,
    evaluate_phase_scale_x,
    evaluate_phase_th2_offset,
    extract_corrections_from_ast,
)
from crystra.physics.emission import EmissionProfile
from crystra.physics.fpa_conv import convolve_peak_pipeline
from crystra.physics.peak_types import PeakTypeSpec
from crystra.physics.simulator import (
    PatternSimulator,
    PhaseContext,
    XddContext,
    _compute_fit_statistics,
    _compute_fit_weights,
    _eval_unconvolved_peak_profile,
    _extract_conv_ops_with_defaults,
    _find_direct_lam_node,
    _find_param_in_chain,
    _build_lookup_chain,
)
from crystra.solver.lsq_lm import IterationCallback, _populate_params_and_equations, run_lm
from crystra.solver.pawley_lebail import (
    ReflectionBasis,
    ReflectionProfileSlice,
    compute_r_bragg_and_observed_intensities,
    evaluate_reflection_basis,
    make_yobs_dx_callback,
    safe_build_param_specs,
    safe_build_xdd_context,
    safe_eval_ast_params,
)
from crystra.solver.problem import (
    ActiveParamSpec,
    OptimizationProblem,
    ParamResult,
    SolveResult,
    SolverConfig,
    SolverConfigError,
    build_scoped_eval_context,
    compute_fit_stats,
)
if TYPE_CHECKING:
    from crystra.solver.restraints import RestraintSystem
from crystra.solver.rietveld import (
    RietveldModel,
    _finalize_refinement_result,
    _run_lebail_interleaved,
)
from crystra.solver.runner import (
    IterationControlToken,
    PatternResult,
    RefinementResult,
    SessionContext,
    StructureResult,
    emit_feature_warning,
    register_mode,
)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


_MAX_SYNTH_POINTS = 5_000_000


def _eval_param_in_scope(
    param: ParamDef,
    doc: InpDocument,
    *,
    scope_node: AstNode,
    id_values: Mapping[int, float] | None = None,
    reserved: Mapping[str, float] | None = None,
) -> float:
    if param.expr is None:
        if id_values is not None and param.id in id_values:
            return float(id_values[param.id])
        return float(param.initial_value)
    vals = dict(id_values) if id_values is not None else {
        p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None
    }
    ctx = build_scoped_eval_context(
        doc,
        vals,
        scope_node=param.owner_node or param.scope_node or scope_node,
        reserved=dict(reserved) if reserved is not None else None,
    )
    return float(param.expr.eval_float(ctx))


def _synthesize_validated_yobs_eqn(
    doc: InpDocument,
    target_node: AstNode,
    *,
    x_calc_step: float | None = None,
    lam_a: float = 1.540596,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and synthesize `(x_grid, y_obs)` for a `yobs_eqn` node."""
    yobs_p = target_node.attrs.get("yobs_eqn")
    if not isinstance(yobs_p, ParamDef):
        raise SolverConfigError("yobs_eqn directive is missing.")

    min_attr = yobs_p.attrs.get("min")
    max_attr = yobs_p.attrs.get("max")
    if min_attr is None or max_attr is None:
        raise SolverConfigError(
            "yobs_eqn requires 'min' and 'max' range bounds (too few points in range < 4)."
        )

    id_values = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
    ctx = build_scoped_eval_context(
        doc,
        id_values,
        scope_node=target_node,
        reserved={"Lam": float(lam_a)},
    )

    try:
        x_min = float(min_attr.expr.eval_float(ctx))
        x_max = float(max_attr.expr.eval_float(ctx))
    except ExprEvalError as exc:
        raise SolverConfigError(f"Invalid yobs_eqn min/max bound: {exc}") from exc

    if not (math.isfinite(x_min) and math.isfinite(x_max)) or x_max <= x_min:
        raise SolverConfigError(
            f"yobs_eqn range is invalid or too narrow (min={x_min}, max={x_max}, < 4 points)."
        )

    del_attr = yobs_p.attrs.get("del")
    if del_attr is not None:
        try:
            x_del = float(del_attr.expr.eval_float(ctx))
        except ExprEvalError as exc:
            raise SolverConfigError(f"Invalid yobs_eqn del step: {exc}") from exc
    elif x_calc_step is not None and x_calc_step > 0.0:
        x_del = float(x_calc_step)
    else:
        x_del = 1e-5

    if not math.isfinite(x_del) or x_del <= 0.0:
        raise SolverConfigError(f"yobs_eqn del step must be > 0, got {x_del!r}.")

    raw_count = (x_max - x_min) / x_del
    n_pts = int(math.floor(raw_count + 1e-9)) + 1
    if n_pts < 4:
        raise SolverConfigError(
            f"yobs_eqn too few points in range ({n_pts} < 4) for [{x_min}, {x_max}] step {x_del}."
        )
    if n_pts > _MAX_SYNTH_POINTS:
        raise SolverConfigError(
            f"yobs_eqn grid size ({n_pts} points) exceeds safety limit ({_MAX_SYNTH_POINTS})."
        )

    x_grid = x_min + np.arange(n_pts, dtype=np.float64) * x_del
    if x_grid[-1] > x_max + 0.5 * x_del:
        x_grid = x_grid[x_grid <= x_max + 0.5 * x_del]
    if x_grid.size < 4:
        raise SolverConfigError("yobs_eqn: too few points in range (< 4).")

    y_obs = np.zeros_like(x_grid, dtype=np.float64)
    if yobs_p.expr is not None:
        ctx.reserved["X1"] = float(x_grid[0])
        ctx.reserved["X2"] = float(x_grid[-1])
        for idx, xv in enumerate(x_grid):
            xf = float(xv)
            ctx.reserved["X"] = xf
            ctx.reserved["Xo"] = xf
            ctx.reserved["2Th"] = xf
            ctx.reserved["Th"] = math.radians(0.5 * xf)
            try:
                y_obs[idx] = float(yobs_p.expr.eval_float(ctx))
            except ExprEvalError as exc:
                raise SolverConfigError(f"Error evaluating yobs_eqn at X={xf}: {exc}") from exc

    return x_grid, y_obs


def _safe_xdd_weights(
    xctx: XddContext,
    mask: np.ndarray,
    *,
    y_calc: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(w_full, sigma_out)` honoring `weighting` or `1 / Max(Yobs, 1)`."""
    x_arr = np.asarray(xctx.x_grid, dtype=np.float64)
    y_obs = np.asarray(xctx.y_obs, dtype=np.float64) if xctx.y_obs is not None else np.zeros_like(x_arr)
    yc_arr = np.asarray(y_calc, dtype=np.float64) if y_calc is not None else y_obs.copy()

    if xctx.weighting_param is not None:
        w_full = np.zeros_like(x_arr, dtype=np.float64)
        mask_b = np.asarray(mask, dtype=bool)
        if np.any(mask_b):
            x_m = x_arr[mask_b]
            yo_m = y_obs[mask_b]
            yc_m = yc_arr[mask_b]
            sig_m = np.asarray(xctx.sigma, dtype=np.float64)[mask_b] if xctx.sigma is not None else None
            x1 = (
                float(xctx.bkg_ctx.x_min)
                if (xctx.bkg_ctx is not None and xctx.bkg_ctx.x_min is not None)
                else float(x_m[0])
            )
            x2 = (
                float(xctx.bkg_ctx.x_max)
                if (xctx.bkg_ctx is not None and xctx.bkg_ctx.x_max is not None)
                else float(x_m[-1])
            )
            w_m = _compute_fit_weights(
                yo_m,
                yc_m,
                sig_m,
                x_m,
                x1,
                x2,
                is_xye=xctx.is_xye_weighting,
                weighting_param=xctx.weighting_param,
                doc=xctx.doc,
                scope_node=xctx.xdd_node,
                state=xctx.state,
                lam_a=xctx.lam_a,
            )
            w_full[mask_b] = w_m
        w_safe = np.where(w_full > 0.0, w_full, 1.0)
        sigma_out = (
            np.asarray(xctx.sigma, dtype=np.float64)
            if xctx.sigma is not None
            else np.where(w_full > 0.0, 1.0 / np.sqrt(w_safe), 0.0)
        )
        return w_full, sigma_out

    if xctx.sigma is not None and xctx.is_xye_weighting:
        sig = np.asarray(xctx.sigma, dtype=np.float64)
        sig_safe = np.where(sig > 0.0, sig, 1.0)
        w_full = 1.0 / (sig_safe * sig_safe)
        return w_full, sig

    denom = np.maximum(y_obs, 1.0)
    w_full = 1.0 / denom
    sigma_out = np.sqrt(denom)
    return w_full, sigma_out


def _build_global_noncolliding_state(doc: InpDocument, extra_state: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Build parameter state dict excluding colliding `local` parameter names."""
    counts: dict[str, int] = {}
    for p in doc.params.all_params:
        if not p.is_anonymous and p.name:
            counts[p.name] = counts.get(p.name, 0) + 1
    state: dict[str, Any] = {}
    for p in doc.params.all_params:
        if not p.is_anonymous and p.name and counts.get(p.name, 0) <= 1 and p.expr is None:
            state[p.name] = float(p.initial_value)
    if extra_state:
        for k, v in extra_state.items():
            state[k] = float(v)
    return state


def _fit_obj_phase_key(fspec: FitObjSpec, idx: int) -> str:
    if fspec.name and str(fspec.name).strip():
        return str(fspec.name).strip()
    return f"fit_obj_{idx}"


def _prepare_dynamic_fit_obj_specs(bkg_ctx: BkgContext | None) -> BkgContext | None:
    """Clear static cached `min_x_val`/`max_x_val` on FitObjSpecs with dynamic expressions."""
    if bkg_ctx is None or not bkg_ctx.fit_objs:
        return bkg_ctx
    new_specs: list[FitObjSpec] = []
    for fspec in bkg_ctx.fit_objs:
        min_v = None if fspec.min_x_expr is not None else fspec.min_x_val
        max_v = None if fspec.max_x_expr is not None else fspec.max_x_val
        new_specs.append(replace(fspec, min_x_val=min_v, max_x_val=max_v))
    return replace(bkg_ctx, fit_objs=tuple(new_specs))


def _eval_transformed_fit_obj_spec(
    x_grid: np.ndarray,
    fspec: FitObjSpec,
    bkg_ctx: BkgContext,
    user_y_ctx: UserYContext | None,
    state: Mapping[str, Any],
    *,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
) -> np.ndarray:
    """Evaluate a `FitObjSpec` (with optional `fo_transform_X`) using callbacks in both `user_y` and `eqn`."""
    x_1d = np.atleast_1d(np.asarray(x_grid, dtype=np.float64))
    out = np.zeros_like(x_1d, dtype=np.float64)
    doc = bkg_ctx.doc
    if doc is None or fspec.eqn is None or x_1d.size == 0:
        return out

    eff_x1 = (
        float(bkg_ctx.state["X1"])
        if "X1" in bkg_ctx.state
        else (float(bkg_ctx.x_min) if bkg_ctx.x_min is not None else float(np.min(x_1d)))
    )
    eff_x2 = (
        float(bkg_ctx.state["X2"])
        if "X2" in bkg_ctx.state
        else (float(bkg_ctx.x_max) if bkg_ctx.x_max is not None else float(np.max(x_1d)))
    )
    bounds_reserved = {"Lam": bkg_ctx.lam_a, "X1": eff_x1, "X2": eff_x2}
    scope_n = fspec.owner_node or bkg_ctx.xdd_node

    min_bound = fspec.min_x_val
    if min_bound is None and fspec.min_x_expr is not None:
        min_bound = _eval_expr_safe(
            fspec.min_x_expr,
            doc,
            scope_node=scope_n,
            state=state,
            extra_reserved=bounds_reserved,
            callbacks=callbacks,
        )
    max_bound = fspec.max_x_val
    if max_bound is None and fspec.max_x_expr is not None:
        max_bound = _eval_expr_safe(
            fspec.max_x_expr,
            doc,
            scope_node=scope_n,
            state=state,
            extra_reserved=bounds_reserved,
            callbacks=callbacks,
        )

    mask = _apply_bound_op(x_1d, fspec.min_x_op, min_bound, True) & _apply_bound_op(
        x_1d, fspec.max_x_op, max_bound, False
    )
    active_idx = np.flatnonzero(mask)
    if active_idx.size == 0:
        return out

    x_act = x_1d[active_idx]
    if fspec.fo_transform_x is None:
        x_query = x_act
    elif fspec.fo_transform_x.expr is not None:
        vec_q = eval_expr_vectorized(
            fspec.fo_transform_x.expr,
            doc,
            scope_node=scope_n,
            state=state,
            array_vars={
                "X": x_act,
                "Xo": x_act,
                "Th": np.radians(0.5 * x_act),
                "2Th": x_act,
            },
            scalar_reserved=bounds_reserved,
            callbacks=callbacks,
        )
        if vec_q is not None:
            x_query = vec_q
        else:
            x_query = np.array(
                [
                    _eval_expr_safe(
                        fspec.fo_transform_x.expr,
                        doc,
                        scope_node=scope_n,
                        state=state,
                        extra_reserved={
                            "X": float(xv),
                            "Xo": float(xv),
                            "Th": math.radians(0.5 * float(xv)),
                            "2Th": float(xv),
                            "Lam": bkg_ctx.lam_a,
                            "X1": eff_x1,
                            "X2": eff_x2,
                        },
                        callbacks=callbacks,
                    )
                    for xv in x_act
                ],
                dtype=np.float64,
            )
    else:
        x_query = np.full(x_act.shape, float(fspec.fo_transform_x.initial_value), dtype=np.float64)

    curves = user_y_ctx.curves if user_y_ctx is not None else {}
    uy_evals: dict[str, np.ndarray] = {
        cname: evaluate_user_y(x_query, curve, outside_value=0.0)
        for cname, curve in curves.items()
    }

    eqn_arr_vars: dict[str, np.ndarray] = {
        "X": x_query,
        "Xo": x_query,
        "Th": np.radians(0.5 * x_query),
        "2Th": x_query,
    }
    if uy_evals:
        eqn_arr_vars.update(uy_evals)
    vec_eqn = eval_expr_vectorized(
        fspec.eqn,
        doc,
        scope_node=scope_n,
        state=state,
        array_vars=eqn_arr_vars,
        scalar_reserved=bounds_reserved,
        callbacks=callbacks,
    )
    if vec_eqn is not None:
        out[active_idx] += vec_eqn
        return out

    for loc_i, grid_i in enumerate(active_idx):
        xf = float(x_query[loc_i])
        extra: dict[str, float] = {
            "X": xf,
            "Xo": xf,
            "Th": math.radians(0.5 * xf),
            "2Th": xf,
            "Lam": bkg_ctx.lam_a,
            "X1": eff_x1,
            "X2": eff_x2,
        }
        for cname, arr_vals in uy_evals.items():
            extra[cname] = float(arr_vals[loc_i])
        try:
            out[grid_i] += _eval_expr_safe(
                fspec.eqn,
                doc,
                scope_node=scope_n,
                state=state,
                extra_reserved=extra,
                callbacks=callbacks,
            )
        except ExprEvalError as exc:
            if (
                abs(xf) < 1e-12
                and "division by zero" in str(exc).lower()
                and _is_sinc_like_expr(fspec.eqn)
            ):
                eps = 1e-6
                extra_pos = dict(extra)
                extra_pos.update({"X": eps, "Xo": eps, "Th": math.radians(0.5 * eps), "2Th": eps})
                extra_neg = dict(extra)
                extra_neg.update({"X": -eps, "Xo": -eps, "Th": math.radians(-0.5 * eps), "2Th": -eps})
                v_pos = _eval_expr_safe(
                    fspec.eqn, doc, scope_node=scope_n, state=state, extra_reserved=extra_pos, callbacks=callbacks
                )
                v_neg = _eval_expr_safe(
                    fspec.eqn, doc, scope_node=scope_n, state=state, extra_reserved=extra_neg, callbacks=callbacks
                )
                out[grid_i] += 0.5 * (v_pos + v_neg)
            else:
                raise
    return out


def _eval_bkg_with_fit_obj_transform(
    x_grid: np.ndarray,
    bkg_ctx: BkgContext,
    user_y_ctx: UserYContext | None,
    state: Mapping[str, Any] | None = None,
    *,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
) -> np.ndarray:
    """Evaluate `BkgContext` ensuring `fo_transform_X` and callbacks (e.g. `Yobs_dx_at`) are honored."""
    eff_state = state if state is not None else bkg_ctx.state
    if callbacks and bkg_ctx.doc is not None and (bkg_ctx.fit_objs or bkg_ctx.bkg_expr_nodes):
        cheb_ctx = replace(bkg_ctx, fit_objs=(), bkg_expr_nodes=(), state=dict(eff_state))
        y_out = evaluate_background(x_grid, cheb_ctx, user_y_ctx)
        x_1d = np.atleast_1d(np.asarray(x_grid, dtype=np.float64))
        eff_x1 = (
            float(cheb_ctx.state["X1"])
            if "X1" in cheb_ctx.state
            else (float(cheb_ctx.x_min) if cheb_ctx.x_min is not None else float(np.min(x_1d)))
        )
        eff_x2 = (
            float(cheb_ctx.state["X2"])
            if "X2" in cheb_ctx.state
            else (float(cheb_ctx.x_max) if cheb_ctx.x_max is not None else float(np.max(x_1d)))
        )
        for pdef in bkg_ctx.bkg_expr_nodes:
            if pdef.expr is None:
                continue
            p_scope = pdef.owner_node or bkg_ctx.xdd_node
            vec_b = eval_expr_vectorized(
                pdef.expr,
                bkg_ctx.doc,
                scope_node=p_scope,
                state=eff_state,
                array_vars={
                    "X": x_1d,
                    "Xo": x_1d,
                    "Th": np.radians(0.5 * x_1d),
                    "2Th": x_1d,
                },
                scalar_reserved={"Lam": bkg_ctx.lam_a, "X1": eff_x1, "X2": eff_x2},
                callbacks=callbacks,
            )
            if vec_b is not None:
                y_out += vec_b
                continue
            for idx, xv in enumerate(x_1d):
                xf = float(xv)
                y_out[idx] += _eval_expr_safe(
                    pdef.expr,
                    bkg_ctx.doc,
                    scope_node=p_scope,
                    state=eff_state,
                    extra_reserved={
                        "X": xf,
                        "Xo": xf,
                        "Th": math.radians(0.5 * xf),
                        "2Th": xf,
                        "Lam": bkg_ctx.lam_a,
                        "X1": eff_x1,
                        "X2": eff_x2,
                    },
                    callbacks=callbacks,
                )
        for fspec in bkg_ctx.fit_objs:
            y_out = y_out + _eval_transformed_fit_obj_spec(
                x_grid, fspec, cheb_ctx, user_y_ctx, eff_state, callbacks=callbacks
            )
        return y_out

    plain_specs = tuple(fs for fs in bkg_ctx.fit_objs if fs.fo_transform_x is None)
    trans_specs = [fs for fs in bkg_ctx.fit_objs if fs.fo_transform_x is not None]
    plain_ctx = replace(bkg_ctx, fit_objs=plain_specs, state=dict(eff_state))
    y_out = evaluate_background(x_grid, plain_ctx, user_y_ctx)
    for fspec in trans_specs:
        y_out = y_out + _eval_transformed_fit_obj_spec(x_grid, fspec, plain_ctx, user_y_ctx, eff_state)
    return y_out


# ---------------------------------------------------------------------------
# `yobs_eqn` Standalone Mode
# ---------------------------------------------------------------------------


def solve_yobs_eqn(
    doc: InpDocument,
    *,
    base_dir: Path | None = None,
    config: SolverConfig | None = None,
    zoomed_range: tuple[float, float] | None = None,
    data_reg: DataRegistry | None = None,
) -> tuple[SolveResult, RefinementResult]:
    """Synthesize and evaluate a standalone `yobs_eqn` dataset (e.g. `iters 0` + `Out_X_Ycalc`)."""
    reg = data_reg if data_reg is not None else get_default_registry()
    cfg = config if config is not None else SolverConfig.from_inp(doc)
    safe_eval_ast_params(doc)

    target_node: AstNode = doc.xdds[0] if doc.xdds else doc.root
    xdd_chain = _build_lookup_chain(doc, phase_node=None, xdd_node=target_node)
    step_p = _find_param_in_chain(xdd_chain, "x_calculation_step")
    x_calc_step = (
        _eval_param_in_scope(step_p, doc, scope_node=target_node)
        if isinstance(step_p, ParamDef)
        else None
    )

    x_grid, y_obs = _synthesize_validated_yobs_eqn(
        doc,
        target_node,
        x_calc_step=x_calc_step,
    )

    start_p = _find_param_in_chain(xdd_chain, "start_X")
    finish_p = _find_param_in_chain(xdd_chain, "finish_X")
    start_x = _eval_param_in_scope(start_p, doc, scope_node=target_node) if start_p is not None else None
    finish_x = _eval_param_in_scope(finish_p, doc, scope_node=target_node) if finish_p is not None else None
    if start_x is not None and finish_x is not None and start_x >= finish_x:
        raise SolverConfigError("Not enough data points, minimum of 7 required.")

    xctx = safe_build_xdd_context(doc, target_node, base_dir=base_dir, data_reg=reg)
    xdd_corr = extract_corrections_from_ast(doc, phase_node=None, xdd_node=target_node, state=xctx.state)
    # Replace synthesized grid with validated `del=1e-5` default grid
    window = apply_x_window_and_excludes(
        x_grid,
        start_x=start_x,
        finish_x=finish_x,
        extra_x_left=xdd_corr.extra_x_left,
        extra_x_right=xdd_corr.extra_x_right,
        excludes=xdd_corr.excludes,
        exclude_pad_step=True,
        snap_to_grid=True,
    )

    fit_mask = window.fit_mask.copy()
    if zoomed_range is not None:
        z_lo, z_hi = float(zoomed_range[0]), float(zoomed_range[1])
        fit_mask &= (x_grid >= z_lo) & (x_grid <= z_hi)
    if int(np.sum(fit_mask)) < 4:
        raise SolverConfigError("yobs_eqn: too few points in active fit range (< 4).")

    xctx = replace(xctx, x_grid=x_grid, y_obs=y_obs, window=window)
    active_specs, unrefined_specs = safe_build_param_specs(doc, [xctx])

    yobs_dx_cb = make_yobs_dx_callback([xctx]) if x_grid.size >= 2 else None
    x_min_val = (
        float(xctx.bkg_ctx.x_min)
        if (xctx.bkg_ctx is not None and xctx.bkg_ctx.x_min is not None)
        else float(x_grid[0])
    )
    x_max_val = (
        float(xctx.bkg_ctx.x_max)
        if (xctx.bkg_ctx is not None and xctx.bkg_ctx.x_max is not None)
        else float(x_grid[-1])
    )
    x_res: dict[str, float] = {
        "X1": x_min_val,
        "X2": x_max_val,
        "Lam": float(xctx.lam_a),
        "Peak_Calculation_Step": 0.01,
    }
    cbs_yobs: dict[str, Callable[..., Any]] | None = (
        {"Yobs_dx_at": yobs_dx_cb} if yobs_dx_cb is not None else None
    )

    y_bkg = np.zeros_like(x_grid, dtype=np.float64)
    if xctx.bkg_ctx is not None:
        bkg_ctx = _prepare_dynamic_fit_obj_specs(xctx.bkg_ctx)
        assert bkg_ctx is not None
        state_bkg: dict[str, Any] = {
            k: v
            for k, v in xctx.state.items()
            if k in ("D_spacing", "Th", "Xo", "2Th", "Peak_Calculation_Step", "Lam")
        }
        state_bkg.update(_build_global_noncolliding_state(doc))
        cheb_coeffs: list[float] = []
        for bnode in _collect_bkg_nodes(target_node):
            for pdef in bnode.coeffs:
                if pdef in bkg_ctx.bkg_expr_nodes:
                    continue
                if pdef.expr is not None:
                    ctx = doc.make_eval_context(scope_node=bnode, state=state_bkg)
                    ctx.reserved.update(x_res)
                    if cbs_yobs:
                        ctx.callbacks.update(cbs_yobs)
                    cheb_coeffs.append(float(pdef.expr.eval_float(ctx)))
                else:
                    cheb_coeffs.append(float(pdef.initial_value))
        if not cheb_coeffs and bkg_ctx.chebyshev_coeffs:
            cheb_coeffs = list(bkg_ctx.chebyshev_coeffs)
        bkg_ctx = replace(bkg_ctx, chebyshev_coeffs=tuple(cheb_coeffs), state=state_bkg)
        y_bkg = _eval_bkg_with_fit_obj_transform(
            x_grid,
            bkg_ctx,
            xctx.user_y_ctx,
            state_bkg,
            callbacks=cbs_yobs,
        )

    y_calc = y_bkg.copy()
    y_diff = y_obs - y_calc
    w_full, sigma_out = _safe_xdd_weights(xctx, fit_mask, y_calc=y_calc)

    r_wp, r_p, r_exp, gof = _compute_fit_statistics(
        y_obs[fit_mask],
        y_calc[fit_mask],
        w_full[fit_mask],
        len(active_specs),
    )
    stats = compute_fit_stats(
        y_obs[fit_mask],
        y_diff[fit_mask],
        w_full[fit_mask],
        len(active_specs),
        bkg=y_bkg[fit_mask],
    )

    theta = np.array([float(sp.value) for sp in active_specs], dtype=np.float64)
    id_values: dict[int, float] = {}
    name_overrides: dict[str, Any] = {}
    for sp in (*active_specs, *unrefined_specs):
        if sp.param_def is not None and sp.param_def.expr is not None:
            continue
        val_sp = float(sp.value)
        if sp.param_id is not None:
            id_values[int(sp.param_id)] = val_sp
        elif sp.name and not sp.name.startswith("__anon_"):
            name_overrides[sp.name] = val_sp

    params_out: dict[int | str, ParamResult] = {}
    for sp in (*active_specs, *unrefined_specs):
        val_out = float(sp.value)
        pdef = sp.param_def
        if pdef is not None and pdef.expr is not None and not sp.is_refined:
            scope = pdef.owner_node or pdef.scope_node or sp.scope_node or doc.root
            ctx = build_scoped_eval_context(
                doc,
                id_values,
                name_overrides=name_overrides or None,
                scope_node=scope,
                reserved=x_res,
                callbacks=cbs_yobs,
            )
            try:
                raw = pdef.expr.eval(ctx)
                if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                    fval = float(raw)
                    if math.isfinite(fval):
                        val_out = fval
            except ExprEvalError:
                pass
        pr = ParamResult(
            name=sp.name,
            value=val_out,
            esd=None,
            refined=bool(sp.is_refined),
            param_id=sp.param_id,
        )
        if sp.param_id is not None:
            params_out[sp.param_id] = pr
        if sp.name:
            params_out[sp.name] = pr

    solve_res = SolveResult(
        theta=theta,
        esds={},
        params=params_out,
        limits={},
        chi2=float(stats.chi2_total),
        chi2_data=float(stats.chi2_data),
        r_wp=float(r_wp if r_wp is not None else stats.r_wp),
        r_p=float(r_p if r_p is not None else stats.r_p),
        r_exp=float(r_exp if r_exp is not None else stats.r_exp),
        gof=float(gof if gof is not None else stats.gof),
        r_wp_dash=stats.r_wp_dash,
        r_p_dash=stats.r_p_dash,
        r_exp_dash=stats.r_exp_dash,
        weighted_dw=float(stats.weighted_dw),
        converged=True,
        stop_reason="iters_zero" if cfg.iters == 0 else "gradient_zero",
        iters_run=0,
        cycles_run=1,
    )

    fname = ""
    if isinstance(target_node, XddNode) and target_node.file_path:
        fname = str(target_node.file_path)
    elif isinstance(target_node.attrs.get("yobs_eqn"), ParamDef):
        fname = str(target_node.attrs["yobs_eqn"].name or "")

    pat = PatternResult(
        xdd_idx=0,
        filename=fname,
        x=x_grid,
        y_obs=y_obs,
        y_calc=y_calc,
        y_diff=y_diff,
        bkg=y_bkg,
        sigma=sigma_out,
        weights=w_full,
        fit_mask=fit_mask,
        phase_curves={},
        hkl_ticks={},
        cum_chi2=np.cumsum(w_full * (y_diff * y_diff)),
        r_wp=solve_res.r_wp,
        r_p=solve_res.r_p,
        r_exp=solve_res.r_exp,
        gof=solve_res.gof,
    )
    ref_res = RefinementResult.from_solve_result(solve_res, mode="yobs_eqn", patterns=[pat])
    return solve_res, ref_res


def _run_yobs_eqn_session(session_ctx: SessionContext) -> RefinementResult:
    # Delegate to fit_obj session whenever fit_obj is present or optimization is needed (e.g. bkg @ ...)
    has_fit_obj = any(isinstance(n, FitObjNode) for n in session_ctx.doc.root.iter_subtree())
    has_refined = any(
        p.is_refined
        for p in session_ctx.doc.params.all_params
        if p.keyword not in ("default_I_attributes", "omit_hkls")
    )
    has_restraints = any(
        n.node_type in ("restraint", "penalty", "sites_distance", "sites_angle", "sites_flatten", "sites_geometry")
        for n in session_ctx.doc.root.iter_subtree()
    )
    if has_fit_obj or (session_ctx.config.iters > 0 and (has_refined or has_restraints)):
        return _run_fit_obj_session(session_ctx)
    _sres, rres = solve_yobs_eqn(
        session_ctx.doc,
        base_dir=session_ctx.base_dir,
        config=session_ctx.config,
        zoomed_range=session_ctx.zoomed_range,
        data_reg=session_ctx.data_reg,
    )
    rres.mode = session_ctx.mode
    return rres


# ---------------------------------------------------------------------------
# `fit_obj` Mode (`FitObjModel` + `solve_fit_obj`)
# ---------------------------------------------------------------------------


class FitObjModel:
    """Self-contained multi-XDD evaluator for `fit_obj` + `bkg` + `user_y` + restraints."""

    def __init__(
        self,
        doc: InpDocument,
        *,
        xdd_entries: list[dict[str, Any]],
        active_specs: list[ActiveParamSpec],
        unrefined_specs: list[ActiveParamSpec],
        config: SolverConfig,
        restraint_system: RestraintSystem | None = None,
    ) -> None:
        self.doc = doc
        self.xdd_entries = xdd_entries
        self.active_specs = active_specs
        self.unrefined_specs = unrefined_specs
        self.config = config
        self.restraint_system = restraint_system
        _counts: dict[str, int] = {}
        for _p in doc.params.all_params:
            if not _p.is_anonymous and _p.name:
                _counts[_p.name] = _counts.get(_p.name, 0) + 1
        self._noncolliding_pdefs: list[ParamDef] = [
            _p
            for _p in doc.params.all_params
            if not _p.is_anonymous and _p.name and _counts.get(_p.name, 0) <= 1 and _p.expr is None
        ]
        _has_any_dx = any(e["x_grid"].size >= 2 for e in xdd_entries)
        self._entry_cbs_list: list[dict[str, Callable[..., Any]] | None] = []
        for _e in xdd_entries:
            if _e["x_grid"].size >= 2 or _has_any_dx:
                self._entry_cbs_list.append(
                    {
                        "Yobs_dx_at": make_yobs_dx_callback(
                            [_e["xdd_ctx"]] + [o["xdd_ctx"] for o in xdd_entries if o is not _e]
                        )
                    }
                )
            else:
                self._entry_cbs_list.append(None)
        self._jac_plan: dict[str, Any] | None = None
        self._vm_fspec_cache: dict[tuple[int, int], Any] = {}
        self._vm_fspec_uy_cache: dict[tuple[int, int, int], Any] = {}
        self._user_y_tables_cache: dict[int, tuple[tuple[str, ...], dict[str, int], list[np.ndarray], list[np.ndarray]]] = {}
        self._act_id_to_idx: dict[int, int] = {
            int(sp.param_def.id): j
            for j, sp in enumerate(self.active_specs)
            if sp.param_def is not None
        }
        self._act_name_to_idx: dict[str, int] = {}
        _nc_act: dict[str, int] = {}
        for sp in self.active_specs:
            if sp.name:
                _nc_act[sp.name] = _nc_act.get(sp.name, 0) + 1
        for j, sp in enumerate(self.active_specs):
            if sp.name and _nc_act.get(sp.name, 0) == 1:
                self._act_name_to_idx[sp.name] = j

    def _get_user_y_tables(
        self, user_y_ctx: UserYContext | None
    ) -> tuple[tuple[str, ...], dict[str, int], list[np.ndarray], list[np.ndarray]]:
        if user_y_ctx is None or not user_y_ctx.curves:
            return (), {}, [], []
        cid = id(user_y_ctx)
        cached = self._user_y_tables_cache.get(cid)
        if cached is not None:
            return cached
        names: list[str] = []
        name_to_idx: dict[str, int] = {}
        cxs: list[np.ndarray] = []
        cys: list[np.ndarray] = []
        for cname, curve in user_y_ctx.curves.items():
            if hasattr(curve, "x") and hasattr(curve, "y"):
                cx = np.ascontiguousarray(curve.x, dtype=np.float64)
                cy = np.ascontiguousarray(curve.y, dtype=np.float64)
            else:
                cx = np.ascontiguousarray(curve[0], dtype=np.float64)
                cy = np.ascontiguousarray(curve[1], dtype=np.float64)
            if cx.size >= 2 and np.any(np.diff(cx) < 0.0):
                order = np.argsort(cx)
                cx = np.ascontiguousarray(cx[order], dtype=np.float64)
                cy = np.ascontiguousarray(cy[order], dtype=np.float64)
            name_to_idx[cname] = len(names)
            names.append(cname)
            cxs.append(cx)
            cys.append(cy)
        res = (tuple(names), name_to_idx, cxs, cys)
        self._user_y_tables_cache[cid] = res
        return res

    def _get_native_uy_bundle(
        self,
        e_idx: int,
        f_i: int,
        fspec: FitObjSpec,
        entry: dict[str, Any],
        user_y_ctx: UserYContext | None,
        native_vm: Any,
    ) -> dict[str, Any] | None:
        if fspec.eqn is None:
            return None
        ckey = (e_idx, f_i, id(fspec))
        cached = self._vm_fspec_uy_cache.get(ckey)
        if cached is not None:
            return cached if cached is not False else None

        try:
            from crystra.inp._vm_bridge import compile_expr_to_vm as compile_expr_fn
        except Exception:
            self._vm_fspec_uy_cache[ckey] = False
            return None

        c_names, c_name_to_idx, cxs, cys = self._get_user_y_tables(user_y_ctx)
        sc_f = fspec.owner_node or entry["xdd_node"]
        scalar_keys = frozenset(("Lam", "X1", "X2", "Cycle_Iter", "Cycle", "Iter", "T"))
        x_arr_keys = frozenset(("X", "Xo", "Th", "2Th"))
        eq_arr_keys = x_arr_keys | frozenset(c_names)

        def _encode_op(op_s: str | None, is_min: bool) -> int:
            if op_s is None:
                return 0
            if op_s == "=":
                return 1 if is_min else 3
            if op_s == ">=":
                return 1
            if op_s == ">":
                return 2
            if op_s == "<=":
                return 3
            if op_s == "<":
                return 4
            return 0

        min_op_code = _encode_op(fspec.min_x_op, True)
        max_op_code = _encode_op(fspec.max_x_op, False)
        min_prog = None
        if min_op_code != 0 and fspec.min_x_val is None and fspec.min_x_expr is not None:
            comp_min = compile_expr_fn(
                fspec.min_x_expr,
                self.doc,
                scope_node=sc_f,
                mode="scalar",
                array_keys=frozenset(),
                scalar_res_keys=scalar_keys,
                active_id_to_idx=self._act_id_to_idx,
                active_name_to_idx=self._act_name_to_idx,
                allow_callbacks=False,
            )
            if comp_min is None:
                self._vm_fspec_uy_cache[ckey] = False
                return None
            min_prog = comp_min
        elif min_op_code != 0 and fspec.min_x_val is None:
            min_op_code = 0

        max_prog = None
        if max_op_code != 0 and fspec.max_x_val is None and fspec.max_x_expr is not None:
            comp_max = compile_expr_fn(
                fspec.max_x_expr,
                self.doc,
                scope_node=sc_f,
                mode="scalar",
                array_keys=frozenset(),
                scalar_res_keys=scalar_keys,
                active_id_to_idx=self._act_id_to_idx,
                active_name_to_idx=self._act_name_to_idx,
                allow_callbacks=False,
            )
            if comp_max is None:
                self._vm_fspec_uy_cache[ckey] = False
                return None
            max_prog = comp_max
        elif max_op_code != 0 and fspec.max_x_val is None:
            max_op_code = 0

        has_xform = False
        xform_prog = None
        xf_ra_kinds = np.empty(0, dtype=np.int32)
        if fspec.fo_transform_x is not None:
            if fspec.fo_transform_x.expr is not None:
                comp_xf = compile_expr_fn(
                    fspec.fo_transform_x.expr,
                    self.doc,
                    scope_node=sc_f,
                    mode="vec",
                    array_keys=x_arr_keys,
                    scalar_res_keys=scalar_keys,
                    active_id_to_idx=self._act_id_to_idx,
                    active_name_to_idx=self._act_name_to_idx,
                    allow_callbacks=False,
                )
                if comp_xf is None:
                    self._vm_fspec_uy_cache[ckey] = False
                    return None
                rk_l: list[int] = []
                for _kd, kn in comp_xf.res_array_specs:
                    if kn in ("X", "Xo", "2Th"):
                        rk_l.append(0)
                    elif kn == "Th":
                        rk_l.append(1)
                    else:
                        self._vm_fspec_uy_cache[ckey] = False
                        return None
                has_xform = True
                xform_prog = comp_xf
                xf_ra_kinds = np.asarray(rk_l, dtype=np.int32)
            else:
                # Constant fo_transform_x -> cannot preserve scalar constant via has_xform unless trivial
                self._vm_fspec_uy_cache[ckey] = False
                return None

        comp_eq = compile_expr_fn(
            fspec.eqn,
            self.doc,
            scope_node=sc_f,
            mode="vec",
            array_keys=eq_arr_keys,
            scalar_res_keys=scalar_keys,
            active_id_to_idx=self._act_id_to_idx,
            active_name_to_idx=self._act_name_to_idx,
            allow_callbacks=False,
        )
        if comp_eq is None:
            self._vm_fspec_uy_cache[ckey] = False
            return None
        eq_rk_l: list[int] = []
        for _kd, kn in comp_eq.res_array_specs:
            if kn in ("X", "Xo", "2Th"):
                eq_rk_l.append(0)
            elif kn == "Th":
                eq_rk_l.append(1)
            elif kn in c_name_to_idx:
                eq_rk_l.append(10 + c_name_to_idx[kn])
            else:
                self._vm_fspec_uy_cache[ckey] = False
                return None

        def _act_slot_map(comp: Any) -> dict[int, int]:
            return {
                act_i: slot
                for slot, (_pid, _pn, _an, _iv, act_i) in enumerate(comp.base_prm_specs)
                if act_i >= 0
            }

        def _prep_comp_plan(comp: Any | None) -> tuple[Any, ...]:
            if comp is None:
                return (None, None, np.empty(0, dtype=np.float64), (), np.empty(0, dtype=np.float64))
            specs = comp.base_prm_specs
            all_act = all(s[4] >= 0 for s in specs)
            act_arr = np.asarray([s[4] for s in specs], dtype=np.intp) if all_act else None
            res_keys = tuple(k for _kd, k in comp.res_scalar_specs)
            empty_rs = np.empty(0, dtype=np.float64) if not res_keys else None
            return (comp, act_arr, np.empty(len(specs), dtype=np.float64), res_keys, empty_rs)

        _xf_map = _act_slot_map(xform_prog) if xform_prog is not None else {}
        _eq_map = _act_slot_map(comp_eq)
        bundle = {
            "min_op": min_op_code,
            "min_val": float(fspec.min_x_val) if fspec.min_x_val is not None else 0.0,
            "min_comp": min_prog,
            "min_plan": _prep_comp_plan(min_prog),
            "max_op": max_op_code,
            "max_val": float(fspec.max_x_val) if fspec.max_x_val is not None else 0.0,
            "max_comp": max_prog,
            "max_plan": _prep_comp_plan(max_prog),
            "has_xform": has_xform,
            "xf_comp": xform_prog,
            "xf_plan": _prep_comp_plan(xform_prog),
            "xf_ra_kinds": xf_ra_kinds,
            "xf_act_map": _xf_map,
            "cxs": cxs,
            "cys": cys,
            "eq_comp": comp_eq,
            "eq_plan": _prep_comp_plan(comp_eq),
            "eq_ra_kinds": np.asarray(eq_rk_l, dtype=np.int32),
            "eq_act_map": _eq_map,
            "c2s_cache": {},
            "empty_i32": np.empty(0, dtype=np.int32),
            "x_c_cache": {},
        }
        self._vm_fspec_uy_cache[ckey] = bundle
        return bundle

    def _get_entry_fast_plan(self, e_idx: int, entry: dict[str, Any]) -> dict[str, Any] | None:
        cache_d = getattr(self, "_entry_fast_plan_cache", None)
        if cache_d is None:
            cache_d = {}
            self._entry_fast_plan_cache = cache_d
        if e_idx in cache_d:
            hit = cache_d[e_idx]
            return None if hit is False else hit

        bkg_ctx0: BkgContext | None = entry.get("bkg_ctx")
        if bkg_ctx0 is None or bkg_ctx0.bkg_expr_nodes:
            cache_d[e_idx] = False
            return None

        native_vm = getattr(self, "_cached_native_vm", None)
        if native_vm is False:
            cache_d[e_idx] = False
            return None
        if native_vm is None:
            try:
                from crystra.inp._vm_bridge import get_native_vm
                native_vm = get_native_vm()
            except Exception:
                native_vm = None
            if native_vm is None or not hasattr(native_vm, "FitObjGroupPlan"):
                if native_vm is None:
                    self._cached_native_vm = False
                cache_d[e_idx] = False
                return None
            self._cached_native_vm = native_vm
        if not hasattr(native_vm, "FitObjGroupPlan"):
            cache_d[e_idx] = False
            return None

        x_grid: np.ndarray = entry["x_grid"]
        xnode: AstNode = entry["xdd_node"]
        cheb_nodes_and_pdefs: list[tuple[AstNode, ParamDef]] = []
        for bnode in _collect_bkg_nodes(xnode):
            for pdef in bnode.coeffs:
                if pdef in bkg_ctx0.bkg_expr_nodes:
                    continue
                cheb_nodes_and_pdefs.append((bnode, pdef))

        cheb_T_full: np.ndarray | None = None
        cheb_col_idx: list[int] = []
        cheb_const_vals: list[float] = []
        cheb_active_slots: list[tuple[int, int]] = []
        if cheb_nodes_and_pdefs:
            lo_c = float(bkg_ctx0.x_min) if bkg_ctx0.x_min is not None else float(np.min(x_grid))
            hi_c = float(bkg_ctx0.x_max) if bkg_ctx0.x_max is not None else float(np.max(x_grid))
            u_c = np.zeros_like(x_grid) if hi_c == lo_c else (2.0 * x_grid - (hi_c + lo_c)) / (hi_c - lo_c)
            cheb_T_full = np.ascontiguousarray(
                np.polynomial.chebyshev.chebvander(u_c, len(cheb_nodes_and_pdefs) - 1),
                dtype=np.float64,
            )
            for k_c, (_bnode_c, pdef_c) in enumerate(cheb_nodes_and_pdefs):
                if pdef_c.expr is not None:
                    cache_d[e_idx] = False
                    return None
                act_i = self._act_id_to_idx.get(int(pdef_c.id), -1)
                if act_i >= 0:
                    cheb_active_slots.append((k_c, act_i))
                    cheb_col_idx.append(act_i)
                    cheb_const_vals.append(0.0)
                else:
                    cheb_col_idx.append(-1)
                    cheb_const_vals.append(float(pdef_c.initial_value))
        elif bkg_ctx0.chebyshev_coeffs:
            lo_c = float(bkg_ctx0.x_min) if bkg_ctx0.x_min is not None else float(np.min(x_grid))
            hi_c = float(bkg_ctx0.x_max) if bkg_ctx0.x_max is not None else float(np.max(x_grid))
            u_c = np.zeros_like(x_grid) if hi_c == lo_c else (2.0 * x_grid - (hi_c + lo_c)) / (hi_c - lo_c)
            cheb_T_full = np.ascontiguousarray(
                np.polynomial.chebyshev.chebvander(u_c, len(bkg_ctx0.chebyshev_coeffs) - 1),
                dtype=np.float64,
            )
            cheb_const_vals = [float(cv) for cv in bkg_ctx0.chebyshev_coeffs]

        if not bkg_ctx0.fit_objs:
            cache_d[e_idx] = False
            return None

        eff_x1 = float(bkg_ctx0.x_min) if bkg_ctx0.x_min is not None else float(x_grid[0])
        eff_x2 = float(bkg_ctx0.x_max) if bkg_ctx0.x_max is not None else float(x_grid[-1])
        base_res_f = {
            "Lam": float(entry["xdd_ctx"].lam_a),
            "X1": eff_x1,
            "X2": eff_x2,
            "Cycle_Iter": 0.0,
            "Cycle": 0.0,
            "Iter": 0.0,
            "T": 0.0,
        }
        state0_e = {p.name: float(p.initial_value) for p in self._noncolliding_pdefs}
        id_vals0_e = {
            int(sp.param_def.id): float(sp.value)
            for sp in self.unrefined_specs
            if sp.param_def is not None and sp.param_def.expr is None
        }
        plan_obj = native_vm.FitObjGroupPlan()
        jplan = self._get_jac_plan()
        em_e = jplan["entries_meta"][e_idx]
        fspec_dep_cols = em_e["fspec_dep_cols"]
        col_cheb = jplan["col_cheb"]
        col_bkg_expr = jplan["col_bkg_expr"]
        col_fspecs = jplan["col_fspecs"]

        def _prep_prog_inputs(comp: Any):
            if comp is None:
                return None, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
            bp0 = np.empty(len(comp.base_prm_specs), dtype=np.float64)
            act0 = np.full(len(comp.base_prm_specs), -1, dtype=np.int32)
            for slot, (pid, pname, allow_nm, init_v, act_i) in enumerate(comp.base_prm_specs):
                if act_i >= 0:
                    act0[slot] = int(act_i)
                    bp0[slot] = 0.0
                else:
                    pd = comp.base_pdefs[slot] if slot < len(comp.base_pdefs) else None
                    if pd is not None and pd.expr is not None:
                        return False, None, None, None
                    if pid in id_vals0_e:
                        bp0[slot] = float(id_vals0_e[pid])
                    elif allow_nm and pname in state0_e:
                        bp0[slot] = float(state0_e[pname])
                    else:
                        bp0[slot] = float(pd.initial_value) if pd is not None else float(init_v)
            for _kd_r, kr in comp.res_scalar_specs:
                if kr in ("Cycle_Iter", "Cycle", "Iter", "T"):
                    return False, None, None, None
            rs0 = np.array([float(base_res_f.get(kr, 0.0)) for _kd_r, kr in comp.res_scalar_specs], dtype=np.float64)
            return comp.program, bp0, act0, rs0

        all_cols_covered: list[int] = []
        for f_i, fspec in enumerate(bkg_ctx0.fit_objs):
            if fspec.eqn is None:
                cache_d[e_idx] = False
                return None
            bundle = self._get_native_uy_bundle(e_idx, f_i, fspec, entry, entry.get("user_y_ctx"), native_vm)
            if bundle is None:
                cache_d[e_idx] = False
                return None
            p_min = _prep_prog_inputs(bundle["min_comp"])
            p_max = _prep_prog_inputs(bundle["max_comp"])
            p_xf = _prep_prog_inputs(bundle["xf_comp"])
            p_eq = _prep_prog_inputs(bundle["eq_comp"])
            if p_min[0] is False or p_max[0] is False or p_xf[0] is False or p_eq[0] is False:
                cache_d[e_idx] = False
                return None
            q_cols = sorted(
                j for j in fspec_dep_cols[f_i]
                if (not col_cheb[j]) and (not col_bkg_expr[j]) and bool(col_fspecs[j])
            )
            xf_m = bundle["xf_act_map"]
            eq_m = bundle["eq_act_map"]
            xf_c2s = np.asarray([xf_m.get(j, -1) for j in q_cols], dtype=np.int32)
            eq_c2s = np.asarray([eq_m.get(j, -1) for j in q_cols], dtype=np.int32)
            q_gcols = np.asarray(q_cols, dtype=np.int32)
            all_cols_covered.extend(q_cols)
            plan_obj.add_item(
                int(bundle["min_op"]), float(bundle["min_val"]), p_min[0], p_min[1], p_min[2], p_min[3],
                int(bundle["max_op"]), float(bundle["max_val"]), p_max[0], p_max[1], p_max[2], p_max[3],
                bool(bundle["has_xform"]), p_xf[0], p_xf[1], p_xf[2], p_xf[3],
                bundle["xf_ra_kinds"], xf_c2s,
                bundle["cxs"], bundle["cys"], 0.0,
                p_eq[0], p_eq[1], p_eq[2], p_eq[3],
                bundle["eq_ra_kinds"], eq_c2s,
                q_gcols, bool(fspec.fit_obj_phase != 0),
            )

        out_plan = {
            "plan": plan_obj,
            "x_grid_c": np.ascontiguousarray(x_grid, dtype=np.float64),
            "x_fit_c": np.ascontiguousarray(em_e["x_fit"], dtype=np.float64),
            "cheb_T_full": cheb_T_full,
            "cheb_const_vec": np.asarray(cheb_const_vals, dtype=np.float64),
            "cheb_active_slots": tuple(cheb_active_slots),
            "covered_vm_cols": frozenset(all_cols_covered),
        }
        cache_d[e_idx] = out_plan
        return out_plan

    def _eval_native_fspec_uy(
        self,
        e_idx: int,
        f_i: int,
        fspec: FitObjSpec,
        entry: dict[str, Any],
        x_1d: np.ndarray,
        state: Mapping[str, Any],
        id_vals: Mapping[int, float] | None,
        *,
        th_arr: np.ndarray | None = None,
        cols_f: Sequence[int] = (),
        need_jac: bool = False,
        base_res_f: Mapping[str, float] | None = None,
    ) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray] | None:
        native_vm = getattr(self, "_cached_native_vm", None)
        if native_vm is False:
            return None
        if native_vm is None:
            try:
                from crystra.inp._vm_bridge import get_native_vm
                native_vm = get_native_vm()
            except Exception:
                native_vm = None
            if native_vm is None or not hasattr(native_vm, "eval_fit_obj_user_y_native"):
                self._cached_native_vm = False
                return None
            self._cached_native_vm = native_vm
        bundle = self._get_native_uy_bundle(e_idx, f_i, fspec, entry, entry.get("user_y_ctx"), native_vm)
        if bundle is None:
            return None

        if base_res_f is None:
            base_res_f = entry.get("_uy_base_res_default")
            if base_res_f is None:
                bkg_ctx0 = entry["bkg_ctx"]
                eff_x1 = float(bkg_ctx0.x_min) if (bkg_ctx0 is not None and bkg_ctx0.x_min is not None) else float(entry["x_grid"][0])
                eff_x2 = float(bkg_ctx0.x_max) if (bkg_ctx0 is not None and bkg_ctx0.x_max is not None) else float(entry["x_grid"][-1])
                base_res_f = {
                    "Lam": float(entry["xdd_ctx"].lam_a),
                    "X1": eff_x1,
                    "X2": eff_x2,
                    "Cycle_Iter": 0.0,
                    "Cycle": 0.0,
                    "Iter": 0.0,
                    "T": 0.0,
                }
                entry["_uy_base_res_default"] = base_res_f

        _plans_res: list[tuple[Any, np.ndarray, np.ndarray]] = []
        for _pk_nm in ("min_plan", "max_plan", "xf_plan", "eq_plan"):
            comp, act_arr, bp, res_keys, empty_rs = bundle[_pk_nm]
            if comp is None:
                _plans_res.append((None, bp, empty_rs))
                continue
            if act_arr is not None and th_arr is not None:
                bp_out = th_arr[act_arr]
            else:
                bp_out = bp
                for slot, (pid, pname, allow_nm, init_v, act_i) in enumerate(comp.base_prm_specs):
                    if act_i >= 0:
                        if th_arr is not None:
                            bp_out[slot] = float(th_arr[act_i])
                        elif id_vals is not None and pid in id_vals:
                            bp_out[slot] = float(id_vals[pid])
                        else:
                            pd = comp.base_pdefs[slot] if slot < len(comp.base_pdefs) else None
                            bp_out[slot] = float(pd.initial_value) if pd is not None else init_v
                    elif id_vals is not None and pid in id_vals:
                        bp_out[slot] = float(id_vals[pid])
                    elif allow_nm and pname in state:
                        bp_out[slot] = float(state[pname])
                    else:
                        pd = comp.base_pdefs[slot] if slot < len(comp.base_pdefs) else None
                        bp_out[slot] = float(pd.initial_value) if pd is not None else init_v
            rs = empty_rs if empty_rs is not None else np.array([float(base_res_f.get(k, 0.0)) for k in res_keys], dtype=np.float64)
            _plans_res.append((comp.program, bp_out, rs))
        (min_prog, min_bp, min_rs), (max_prog, max_bp, max_rs), (xf_prog, xf_bp, xf_rs), (eq_prog, eq_bp, eq_rs) = _plans_res

        n_q = len(cols_f) if need_jac else 0
        if need_jac and n_q > 0:
            ck_cols = tuple(cols_f) if not isinstance(cols_f, tuple) else cols_f
            c2s_pair = bundle["c2s_cache"].get(ck_cols)
            if c2s_pair is None:
                xf_m = bundle["xf_act_map"]
                eq_m = bundle["eq_act_map"]
                c2s_pair = (
                    np.asarray([xf_m.get(j, -1) for j in ck_cols], dtype=np.int32),
                    np.asarray([eq_m.get(j, -1) for j in ck_cols], dtype=np.int32),
                )
                if len(bundle["c2s_cache"]) > 64:
                    bundle["c2s_cache"].clear()
                bundle["c2s_cache"][ck_cols] = c2s_pair
            xf_c2s, eq_c2s = c2s_pair
        else:
            xf_c2s = bundle["empty_i32"]
            eq_c2s = bundle["empty_i32"]

        _xc_cache = bundle["x_c_cache"]
        x_c = _xc_cache.get(id(x_1d))
        if x_c is None:
            x_c = x_1d if (isinstance(x_1d, np.ndarray) and x_1d.dtype == np.float64 and x_1d.flags.c_contiguous) else np.ascontiguousarray(x_1d, dtype=np.float64)
            if len(_xc_cache) > 16:
                _xc_cache.clear()
            _xc_cache[id(x_1d)] = x_c

        ok, act_idx, vals, jac_m = native_vm.eval_fit_obj_user_y_native(
            x_c,
            bundle["min_op"],
            bundle["min_val"],
            min_prog,
            min_bp,
            min_rs,
            bundle["max_op"],
            bundle["max_val"],
            max_prog,
            max_bp,
            max_rs,
            bundle["has_xform"],
            xf_prog,
            xf_bp,
            xf_rs,
            bundle["xf_ra_kinds"],
            xf_c2s,
            bundle["cxs"],
            bundle["cys"],
            0.0,
            eq_prog,
            eq_bp,
            eq_rs,
            bundle["eq_ra_kinds"],
            eq_c2s,
            bool(need_jac),
            int(n_q),
        )
        if not ok:
            return None
        return True, np.asarray(act_idx, dtype=np.int64), np.asarray(vals, dtype=np.float64), np.asarray(jac_m, dtype=np.float64)

    def count_active_params_for_xdd(self, xdd_idx: int) -> int:
        """Return number of active parameters affecting `xdd_idx` (local + shared/global)."""
        if len(self.xdd_entries) <= 1:
            return len(self.active_specs)
        node_to_xdd: dict[int, int] = {}
        xdd_ref_names: dict[int, set[str]] = {}
        for entry in self.xdd_entries:
            xi = int(entry["xdd_idx"])
            xnode = entry["xdd_node"]
            names_xi: set[str] = set()
            for n in xnode.iter_subtree():
                node_to_xdd[id(n)] = xi
                for attr_map in (n.node_params, n.attrs):
                    for v in attr_map.values():
                        if isinstance(v, ParamDef) and v.expr is not None:
                            names_xi.update(v.expr.referenced_params(self.doc.functions))
                if getattr(n, "eqn", None) is not None:
                    names_xi.update(n.eqn.referenced_params(self.doc.functions))
            xdd_ref_names[xi] = names_xi

        count = 0
        target_names = xdd_ref_names.get(xdd_idx, set())
        for sp in self.active_specs:
            pdef = sp.param_def
            owner_n = (pdef.owner_node if pdef is not None else None) or sp.scope_node
            owner_xi = node_to_xdd.get(id(owner_n)) if owner_n is not None else None
            if owner_xi is None or owner_xi == xdd_idx:
                count += 1
            elif (
                pdef is not None
                and not pdef.is_local
                and not pdef.is_auto
                and not pdef.is_anonymous
                and pdef.name in target_names
            ):
                count += 1
        return count

    @classmethod
    def from_inp(
        cls,
        doc: InpDocument,
        *,
        base_dir: Path | None = None,
        config: SolverConfig | None = None,
        zoomed_range: tuple[float, float] | None = None,
        data_reg: DataRegistry | None = None,
    ) -> FitObjModel:
        reg = data_reg if data_reg is not None else get_default_registry()
        cfg = config if config is not None else SolverConfig.from_inp(doc)
        safe_eval_ast_params(doc)

        target_xdds: list[AstNode] = list(doc.xdds) if doc.xdds else [doc.root]
        xdd_contexts: list[XddContext] = []
        xdd_entries: list[dict[str, Any]] = []

        for x_idx, xnode in enumerate(target_xdds):
            xctx = safe_build_xdd_context(doc, xnode, base_dir=base_dir, data_reg=reg)
            # If yobs_eqn is used without file, honor validated yobs_eqn synthesis (including del=1e-5 default)
            if "yobs_eqn" in xnode.attrs and not (
                isinstance(xnode, XddNode) and (xnode.file_path is not None or xnode.inline_data is not None)
            ):
                x_grid, y_obs = _synthesize_validated_yobs_eqn(
                    doc,
                    xnode,
                    x_calc_step=xctx.x_calculation_step,
                    lam_a=xctx.lam_a,
                )
                xdd_chain = _build_lookup_chain(doc, phase_node=None, xdd_node=xnode)
                start_p = _find_param_in_chain(xdd_chain, "start_X")
                finish_p = _find_param_in_chain(xdd_chain, "finish_X")
                start_x = _eval_param_in_scope(start_p, doc, scope_node=xnode) if start_p is not None else None
                finish_x = _eval_param_in_scope(finish_p, doc, scope_node=xnode) if finish_p is not None else None
                xdd_corr = extract_corrections_from_ast(doc, phase_node=None, xdd_node=xnode, state=xctx.state)
                win = apply_x_window_and_excludes(
                    x_grid,
                    start_x=start_x,
                    finish_x=finish_x,
                    extra_x_left=xdd_corr.extra_x_left,
                    extra_x_right=xdd_corr.extra_x_right,
                    excludes=xdd_corr.excludes,
                    exclude_pad_step=True,
                    snap_to_grid=True,
                )
                xctx = replace(xctx, x_grid=x_grid, y_obs=y_obs, window=win)
                # Re-extract bkg_ctx with the validated x_grid
                bkg_ctx_new, user_y_new = extract_background_from_ast(
                    doc,
                    xdd_node=xnode,
                    x_obs=x_grid,
                    state=xctx.state,
                    base_dir=base_dir,
                    include_phase_fit_objs=False,
                )
                if bkg_ctx_new is not None:
                    xctx = replace(xctx, bkg_ctx=bkg_ctx_new, user_y_ctx=user_y_new)

            x_arr = np.asarray(xctx.x_grid, dtype=np.float64)
            y_obs = np.asarray(xctx.y_obs, dtype=np.float64) if xctx.y_obs is not None else np.zeros_like(x_arr)
            fit_mask = (
                xctx.window.fit_mask.copy()
                if xctx.window is not None
                else np.ones(x_arr.shape, dtype=bool)
            )
            if zoomed_range is not None:
                z_lo, z_hi = float(zoomed_range[0]), float(zoomed_range[1])
                fit_mask &= (x_arr >= z_lo) & (x_arr <= z_hi)
            n_active = int(np.sum(fit_mask))
            if n_active < 4:
                raise SolverConfigError(
                    f"Too few points in active fit range ({n_active} < 4)."
                )

            bkg_ctx = _prepare_dynamic_fit_obj_specs(xctx.bkg_ctx)
            xdd_contexts.append(xctx)
            xdd_entries.append(
                {
                    "xdd_idx": x_idx,
                    "xdd_node": xnode,
                    "xdd_ctx": xctx,
                    "x_grid": x_arr,
                    "y_obs": y_obs,
                    "fit_mask": fit_mask,
                    "bkg_ctx": bkg_ctx,
                    "user_y_ctx": xctx.user_y_ctx,
                    "last_y_calc": None,
                }
            )

        active_specs, unrefined_specs = safe_build_param_specs(doc, xdd_contexts)
        for sp_fo in active_specs:
            if (
                math.isfinite(sp_fo.min_val)
                and 0.0 <= sp_fo.min_val <= 1e-3
                and math.isfinite(sp_fo.max_val)
                and sp_fo.initial_value > 0.0
            ):
                sp_fo.is_width_driver = True
        has_restraints = any(
            n.node_type in ("restraint", "penalty", "sites_distance", "sites_angle", "sites_flatten", "sites_geometry")
            for n in doc.root.iter_subtree()
        )
        if has_restraints:
            from crystra.solver.restraints import RestraintSystem

            restraint_sys = RestraintSystem.from_ast(doc, [])
        else:
            restraint_sys = None
        return cls(
            doc,
            xdd_entries=xdd_entries,
            active_specs=active_specs,
            unrefined_specs=unrefined_specs,
            config=cfg,
            restraint_system=restraint_sys,
        )

    def _sync_theta(self, theta: np.ndarray) -> tuple[dict[int, float], dict[str, Any]]:
        id_values: dict[int, float] = {}
        for sp in self.unrefined_specs:
            if sp.param_def is not None and sp.param_def.expr is None:
                id_values[sp.param_def.id] = float(sp.value)
        for j, sp in enumerate(self.active_specs):
            val = float(theta[j])
            if sp.param_def is not None:
                sp.param_def.initial_value = val
                id_values[sp.param_def.id] = val
        state: dict[str, Any] = {p.name: float(p.initial_value) for p in self._noncolliding_pdefs}
        return id_values, state

    def _eval_entry(
        self,
        entry: dict[str, Any],
        state: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        x_grid: np.ndarray = entry["x_grid"]
        bkg_ctx0: BkgContext | None = entry["bkg_ctx"]
        user_y_ctx: UserYContext | None = entry["user_y_ctx"]
        xnode: AstNode = entry["xdd_node"]

        if bkg_ctx0 is None:
            zeros = np.zeros_like(x_grid, dtype=np.float64)
            return zeros, zeros, {}

        cheb_coeffs: list[float] = []
        state_bkg: dict[str, Any] = {
            k: v
            for k, v in entry["xdd_ctx"].state.items()
            if k in ("D_spacing", "Th", "Xo", "2Th", "Peak_Calculation_Step", "Lam")
        }
        state_bkg.update(state)
        x_res = {
            "X1": float(bkg_ctx0.x_min) if bkg_ctx0.x_min is not None else float(x_grid[0]),
            "X2": float(bkg_ctx0.x_max) if bkg_ctx0.x_max is not None else float(x_grid[-1]),
            "Lam": float(entry["xdd_ctx"].lam_a),
        }
        state_bkg.setdefault("X1", x_res["X1"])
        state_bkg.setdefault("X2", x_res["X2"])
        e_idx = int(entry.get("xdd_idx", 0))
        entry_cbs = self._entry_cbs_list[e_idx] if 0 <= e_idx < len(self._entry_cbs_list) else None

        for bnode in _collect_bkg_nodes(xnode):
            for pdef in bnode.coeffs:
                if pdef in bkg_ctx0.bkg_expr_nodes:
                    continue
                if pdef.expr is not None:
                    ctx = self.doc.make_eval_context(scope_node=bnode, state=state_bkg)
                    ctx.reserved.update(x_res)
                    if entry_cbs:
                        ctx.callbacks.update(entry_cbs)
                    cheb_coeffs.append(float(pdef.expr.eval_float(ctx)))
                else:
                    cheb_coeffs.append(float(pdef.initial_value))
        if not cheb_coeffs and bkg_ctx0.chebyshev_coeffs:
            cheb_coeffs = list(bkg_ctx0.chebyshev_coeffs)

        bkg_specs_indexed = [(idx, fs) for idx, fs in enumerate(bkg_ctx0.fit_objs) if fs.fit_obj_phase == 0]
        phase_specs = [(idx, fs) for idx, fs in enumerate(bkg_ctx0.fit_objs) if fs.fit_obj_phase != 0]
        _entry_base_res_f = {
            "Lam": float(entry["xdd_ctx"].lam_a),
            "X1": x_res["X1"],
            "X2": x_res["X2"],
            "Cycle_Iter": 0.0,
            "Cycle": 0.0,
            "Iter": 0.0,
            "T": 0.0,
        }
        fallback_bkg_specs: list[FitObjSpec] = []
        y_bkg_native = np.zeros_like(x_grid, dtype=np.float64)
        for idx, fs_b in bkg_specs_indexed:
            native_b = self._eval_native_fspec_uy(
                e_idx,
                idx,
                fs_b,
                entry,
                x_grid,
                state_bkg,
                None,
                need_jac=False,
                base_res_f=_entry_base_res_f,
            )
            if native_b is not None:
                _ok_bn, act_idx_bn, vals_bn, _jac_bn = native_b
                if act_idx_bn.size > 0:
                    y_bkg_native[act_idx_bn] += vals_bn
            else:
                fallback_bkg_specs.append(fs_b)

        pure_bkg_ctx = replace(
            bkg_ctx0,
            chebyshev_coeffs=tuple(cheb_coeffs),
            fit_objs=tuple(fallback_bkg_specs),
            state=state_bkg,
        )
        if (
            pure_bkg_ctx.chebyshev_coeffs
            or pure_bkg_ctx.bkg_expr_nodes
            or pure_bkg_ctx.fit_objs
            or pure_bkg_ctx.gui_add_bkg is not None
        ):
            y_bkg = _eval_bkg_with_fit_obj_transform(
                x_grid, pure_bkg_ctx, user_y_ctx, state_bkg, callbacks=entry_cbs
            )
        else:
            y_bkg = np.zeros_like(x_grid, dtype=np.float64)
        y_bkg = y_bkg + y_bkg_native
        y_tot = y_bkg.copy()
        phase_curves: dict[str, np.ndarray] = {}

        for idx, fspec in phase_specs:
            native_res = self._eval_native_fspec_uy(
                e_idx,
                idx,
                fspec,
                entry,
                x_grid,
                state_bkg,
                None,
                need_jac=False,
                base_res_f=_entry_base_res_f,
            )
            if native_res is not None:
                _ok_n, act_idx_n, vals_n, _jac_n = native_res
                if act_idx_n.size == x_grid.size:
                    yc_f = vals_n
                else:
                    yc_f = np.zeros_like(x_grid, dtype=np.float64)
                    if act_idx_n.size > 0:
                        yc_f[act_idx_n] = vals_n
            else:
                p_ctx = replace(
                    bkg_ctx0,
                    chebyshev_coeffs=(),
                    bkg_expr_nodes=(),
                    fit_objs=(fspec,),
                    state=state_bkg,
                )
                yc_f = _eval_bkg_with_fit_obj_transform(
                    x_grid, p_ctx, user_y_ctx, state_bkg, callbacks=entry_cbs
                )
            phase_curves[_fit_obj_phase_key(fspec, idx)] = yc_f
            y_tot += yc_f

        return y_tot, y_bkg, phase_curves

    def eval_residuals(self, theta: np.ndarray) -> np.ndarray:
        th_arr = np.ascontiguousarray(theta, dtype=np.float64)
        fast_plans = [self._get_entry_fast_plan(e_idx, entry) for e_idx, entry in enumerate(self.xdd_entries)]
        if fast_plans and all(fp is not None for fp in fast_plans):
            parts_f: list[np.ndarray] = []
            ok_all_f = True
            for e_idx, entry in enumerate(self.xdd_entries):
                fp = fast_plans[e_idx]
                assert fp is not None
                x_grid_c = fp["x_grid_c"]
                cheb_T_full = fp["cheb_T_full"]
                if cheb_T_full is not None:
                    c_vec = fp["cheb_const_vec"]
                    if fp["cheb_active_slots"]:
                        c_vec = c_vec.copy()
                        for k_c, act_i in fp["cheb_active_slots"]:
                            c_vec[k_c] = float(th_arr[act_i])
                    y_bkg = cheb_T_full @ c_vec
                else:
                    y_bkg = np.zeros_like(x_grid_c, dtype=np.float64)
                y_tot = y_bkg.copy()
                if not fp["plan"].eval_y_accum(th_arr, x_grid_c, y_bkg, y_tot):
                    ok_all_f = False
                    break
                entry["last_y_calc"] = y_tot
                mask = entry["fit_mask"]
                parts_f.append(entry["y_obs"][mask] - y_tot[mask])
            if ok_all_f:
                return parts_f[0] if len(parts_f) == 1 else np.concatenate(parts_f)

        _id_values, state = self._sync_theta(th_arr)
        parts: list[np.ndarray] = []
        for entry in self.xdd_entries:
            y_tot, _y_bkg, _pc = self._eval_entry(entry, state)
            entry["last_y_calc"] = y_tot
            mask = entry["fit_mask"]
            parts.append(entry["y_obs"][mask] - y_tot[mask])
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)

    def eval_weights(self, theta: np.ndarray | None = None) -> np.ndarray:
        if theta is not None:
            _id_values, state = self._sync_theta(theta)
        else:
            state = _build_global_noncolliding_state(self.doc)
        parts: list[np.ndarray] = []
        for entry in self.xdd_entries:
            mask = entry["fit_mask"]
            y_tot = entry.get("last_y_calc") if theta is None else None
            if y_tot is None:
                y_tot, _y_bkg, _pc = self._eval_entry(entry, state)
                entry["last_y_calc"] = y_tot
            w_full, _sig = _safe_xdd_weights(entry["xdd_ctx"], mask, y_calc=y_tot)
            parts.append(w_full[mask])
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)

    def eval_yobs(self) -> np.ndarray:
        parts = [entry["y_obs"][entry["fit_mask"]] for entry in self.xdd_entries]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)

    def eval_bkg(self, theta: np.ndarray | None = None) -> np.ndarray:
        state = _build_global_noncolliding_state(self.doc)
        if theta is not None:
            _id_values, state = self._sync_theta(theta)
        parts: list[np.ndarray] = []
        for entry in self.xdd_entries:
            _y_tot, y_bkg, _pc = self._eval_entry(entry, state)
            parts.append(y_bkg[entry["fit_mask"]])
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)

    def build_optimization_problem(self) -> OptimizationProblem:
        x_range: tuple[float, float] | None = None
        if self.xdd_entries:
            e0 = self.xdd_entries[0]
            xg0 = e0["x_grid"]
            bctx0 = e0.get("bkg_ctx")
            if bctx0 is not None and bctx0.x_min is not None and bctx0.x_max is not None:
                x_range = (float(bctx0.x_min), float(bctx0.x_max))
            elif xg0.size > 0:
                x_range = (float(np.min(xg0)), float(np.max(xg0)))
        has_any_dx = any(e["x_grid"].size >= 2 for e in self.xdd_entries)
        yobs_dx_cb = (
            make_yobs_dx_callback([e["xdd_ctx"] for e in self.xdd_entries])
            if has_any_dx
            else None
        )
        xdd_eval_envs: dict[
            int,
            tuple[tuple[float, float] | None, Callable[[float], float] | None, float | None],
        ] = {}
        for e in self.xdd_entries:
            xg = e["x_grid"]
            bctx = e.get("bkg_ctx")
            if bctx is not None and bctx.x_min is not None and bctx.x_max is not None:
                xr_e: tuple[float, float] | None = (float(bctx.x_min), float(bctx.x_max))
            elif xg.size > 0:
                xr_e = (float(np.min(xg)), float(np.max(xg)))
            else:
                xr_e = None
            dx_e = (
                make_yobs_dx_callback(
                    [e["xdd_ctx"]] + [o["xdd_ctx"] for o in self.xdd_entries if o is not e]
                )
                if (xg.size >= 2 or has_any_dx)
                else None
            )
            lam_e = (
                float(e["xdd_ctx"].lam_a)
                if getattr(e["xdd_ctx"], "lam_a", None) is not None
                else None
            )
            xdd_eval_envs[id(e["xdd_node"])] = (xr_e, dx_e, lam_e)
        pattern_meta: list[tuple[int, int, int, np.ndarray]] = []
        off = 0
        for e in self.xdd_entries:
            mask = e["fit_mask"]
            n_fit = int(np.sum(mask))
            if n_fit > 0:
                xg = e["x_grid"]
                x_fit = xg if bool(np.all(mask)) else xg[mask]
                pattern_meta.append((int(e["xdd_idx"]), off, off + n_fit, x_fit))
                off += n_fit
        prob = OptimizationProblem(
            params=list(self.active_specs),
            eval_residuals=self.eval_residuals,
            eval_weights=lambda: self.eval_weights(None),
            eval_yobs=self.eval_yobs,
            eval_bkg=lambda: self.eval_bkg(),
            eval_weights_for_theta=self.eval_weights,
            eval_jacobian=self.eval_jacobian,
            doc=self.doc,
            config=self.config,
            unrefined_params=list(self.unrefined_specs),
            x_range=x_range,
            yobs_dx_callback=yobs_dx_cb,
            xdd_eval_envs=xdd_eval_envs,
            pattern_plot_meta=pattern_meta,
        )
        if self.restraint_system is not None and self.restraint_system.has_any_terms:
            self.restraint_system.bind_to_problem(prob)
        return prob

    def _get_jac_plan(self) -> dict[str, Any]:
        if self._jac_plan is not None:
            return self._jac_plan

        from crystra.inp.expr import (
            BinaryOpNode,
            BlockExprNode,
            CallNode,
            ConstantNode,
            DefStmt,
            IfBlockStmt,
            LiteralNode,
            LocalFnStmt,
            ScopedExprNode,
            UnaryOpNode,
            VarNode,
        )

        p_cnt = len(self.active_specs)
        pid_to_col: dict[int, int] = {}
        name_to_cols: dict[str, set[int]] = {}
        for j, sp in enumerate(self.active_specs):
            if sp.param_def is not None:
                pid_to_col[int(sp.param_def.id)] = j
            if sp.name:
                name_to_cols.setdefault(sp.name, set()).add(j)

        doc_fns = getattr(self.doc, "functions", {}) or {}
        impure_funcs = frozenset({"Find_Child", "Get_From_String", "To_Prm", "Error", "Get_Prm_Error", "Bkg_at"})

        def _closure_cols(
            seed_params: Sequence[ParamDef],
            seed_exprs: Sequence[tuple[ExprNode, AstNode | None]],
            default_scope: AstNode | None,
        ) -> tuple[set[int], bool]:
            cols: set[int] = set()
            seen_pids: set[int] = set()
            impure = False
            stack_p: list[tuple[ParamDef, AstNode | None]] = []

            def _push_p(pd: ParamDef, sc: AstNode | None) -> None:
                if pd.id in seen_pids:
                    return
                seen_pids.add(pd.id)
                cj = pid_to_col.get(int(pd.id))
                if cj is not None:
                    cols.add(cj)
                stack_p.append((pd, pd.owner_node or pd.scope_node or sc))

            def _push_nm(nm: str, sc: AstNode | None) -> None:
                found = self.doc._lookup_param_in_scope(nm, sc or default_scope)
                if found is not None:
                    _push_p(found, sc)
                elif nm in name_to_cols:
                    cols.update(name_to_cols[nm])

            def _scan_expr(ex: Any, sc: AstNode | None, seen_f: set[str]) -> None:
                nonlocal impure
                if ex is None:
                    return
                if isinstance(ex, VarNode):
                    _push_nm(ex.name, sc)
                    return
                if isinstance(ex, CallNode):
                    if ex.func in impure_funcs:
                        impure = True
                    if ex.func == "Get":
                        if len(ex.args) == 1:
                            a0 = ex.args[0]
                            if isinstance(a0, VarNode):
                                _push_nm(a0.name, sc)
                            elif isinstance(a0, LiteralNode) and isinstance(a0.value, str):
                                _push_nm(a0.value, sc)
                            else:
                                impure = True
                        else:
                            impure = True
                    if ex.func in doc_fns and ex.func not in seen_f:
                        seen_f.add(ex.func)
                        _scan_expr(doc_fns[ex.func].body, sc, seen_f)
                    for a in ex.args:
                        _scan_expr(a, sc, seen_f)
                    return
                if isinstance(ex, (UnaryOpNode, ConstantNode, ScopedExprNode)):
                    _scan_expr(ex.operand if isinstance(ex, UnaryOpNode) else ex.inner, sc, seen_f)
                    return
                if isinstance(ex, BinaryOpNode):
                    _scan_expr(ex.left, sc, seen_f)
                    _scan_expr(ex.right, sc, seen_f)
                    return
                for attr in ("value",):
                    sub = getattr(ex, attr, None)
                    if isinstance(sub, ExprNode):
                        _scan_expr(sub, sc, seen_f)
                for lattr in ("stmts", "else_stmts", "statements"):
                    sub_l = getattr(ex, lattr, None)
                    if sub_l:
                        for st in sub_l:
                            _scan_expr(st, sc, seen_f)
                if isinstance(ex, DefStmt):
                    for _n, e_i in ex.declarations:
                        _scan_expr(e_i, sc, seen_f)
                elif isinstance(ex, LocalFnStmt):
                    _scan_expr(ex.fn_def.body, sc, seen_f)
                elif isinstance(ex, IfBlockStmt):
                    for c_b, s_b in ex.branches:
                        _scan_expr(c_b, sc, seen_f)
                        for st in s_b:
                            _scan_expr(st, sc, seen_f)
                    for st in ex.else_stmts:
                        _scan_expr(st, sc, seen_f)

            for sp_d in seed_params:
                _push_p(sp_d, default_scope)
            for ex_s, sc_s in seed_exprs:
                _scan_expr(ex_s, sc_s, set())
            while stack_p:
                cur_p, cur_sc = stack_p.pop()
                if cur_p.expr is not None:
                    _scan_expr(cur_p.expr, cur_sc, set())
            return cols, impure

        all_cols_set = set(range(p_cnt))
        entries_meta: list[dict[str, Any]] = []
        col_cheb: dict[int, list[tuple[int, int]]] = {j: [] for j in range(p_cnt)}
        col_bkg_expr: dict[int, set[int]] = {j: set() for j in range(p_cnt)}
        col_fspecs: dict[int, list[tuple[int, int]]] = {j: [] for j in range(p_cnt)}

        off = 0
        for e_idx, entry in enumerate(self.xdd_entries):
            x_grid: np.ndarray = entry["x_grid"]
            mask: np.ndarray = entry["fit_mask"]
            n_fit = int(np.sum(mask))
            lo_o, hi_o = off, off + n_fit
            off = hi_o
            x_fit = x_grid[mask]
            bkg_ctx0: BkgContext | None = entry["bkg_ctx"]
            xnode: AstNode = entry["xdd_node"]

            cheb_nodes_and_pdefs: list[tuple[AstNode, ParamDef]] = []
            if bkg_ctx0 is not None:
                for bnode in _collect_bkg_nodes(xnode):
                    for pdef in bnode.coeffs:
                        if pdef in bkg_ctx0.bkg_expr_nodes:
                            continue
                        cheb_nodes_and_pdefs.append((bnode, pdef))
            cheb_T: np.ndarray | None = None
            if cheb_nodes_and_pdefs and n_fit > 0:
                lo_c = float(bkg_ctx0.x_min) if (bkg_ctx0 and bkg_ctx0.x_min is not None) else float(np.min(x_grid))
                hi_c = float(bkg_ctx0.x_max) if (bkg_ctx0 and bkg_ctx0.x_max is not None) else float(np.max(x_grid))
                u_c = np.zeros_like(x_fit) if hi_c == lo_c else (2.0 * x_fit - (hi_c + lo_c)) / (hi_c - lo_c)
                cheb_T = np.polynomial.chebyshev.chebvander(u_c, len(cheb_nodes_and_pdefs) - 1)
                for k_c, (bnode_c, pdef_c) in enumerate(cheb_nodes_and_pdefs):
                    c_cols, imp_c = _closure_cols([pdef_c], (), bnode_c)
                    if imp_c:
                        c_cols = all_cols_set
                    for j in c_cols:
                        col_cheb[j].append((e_idx, k_c))

            if bkg_ctx0 is not None and bkg_ctx0.bkg_expr_nodes:
                be_exprs = [(bn.expr, bn.owner_node or bn.scope_node or xnode) for bn in bkg_ctx0.bkg_expr_nodes if bn.expr is not None]
                be_cols, imp_be = _closure_cols(bkg_ctx0.bkg_expr_nodes, be_exprs, xnode)
                if imp_be:
                    be_cols = all_cols_set
                for j in be_cols:
                    col_bkg_expr[j].add(e_idx)

            fspecs = tuple(bkg_ctx0.fit_objs) if bkg_ctx0 is not None else ()
            fspec_dep_cols: list[set[int]] = []
            for f_i, fspec in enumerate(fspecs):
                sc_f = fspec.owner_node or xnode
                f_seeds_p: list[ParamDef] = []
                f_seeds_e: list[tuple[ExprNode, AstNode | None]] = []
                for ex_a in (fspec.eqn, fspec.min_x_expr, fspec.max_x_expr):
                    if ex_a is not None:
                        f_seeds_e.append((ex_a, sc_f))
                if fspec.fo_transform_x is not None:
                    f_seeds_p.append(fspec.fo_transform_x)
                f_cols, imp_f = _closure_cols(f_seeds_p, f_seeds_e, sc_f)
                if imp_f:
                    f_cols = set(all_cols_set)
                fspec_dep_cols.append(f_cols)
                for j in f_cols:
                    col_fspecs[j].append((e_idx, f_i))

            entries_meta.append(
                {
                    "e_idx": e_idx,
                    "lo": lo_o,
                    "hi": hi_o,
                    "x_fit": x_fit,
                    "x_grid": x_grid,
                    "mask": mask,
                    "cheb_pdefs": cheb_nodes_and_pdefs,
                    "cheb_T": cheb_T,
                    "fspecs": fspecs,
                    "fspec_dep_cols": fspec_dep_cols,
                }
            )

        self._jac_plan = {
            "total_m": off,
            "entries_meta": entries_meta,
            "col_cheb": col_cheb,
            "col_bkg_expr": col_bkg_expr,
            "col_fspecs": col_fspecs,
        }
        return self._jac_plan

    def eval_jacobian(self, th: np.ndarray) -> np.ndarray:
        th_arr = np.asarray(th, dtype=np.float64)
        p_cnt = len(self.active_specs)
        plan = self._get_jac_plan()
        m_tot = int(plan["total_m"])
        if m_tot == 0 or p_cnt == 0:
            return np.zeros((m_tot, p_cnt), dtype=np.float64)

        jac = np.zeros((m_tot, p_cnt), dtype=np.float64)
        done = [False] * p_cnt

        id_vals0, state0 = self._sync_theta(th_arr)
        entries_meta = plan["entries_meta"]
        col_cheb = plan["col_cheb"]
        col_bkg_expr = plan["col_bkg_expr"]
        col_fspecs = plan["col_fspecs"]

        # 1. Exact/fast Chebyshev-only columns
        for j in range(p_cnt):
            if col_bkg_expr[j] or col_fspecs[j] or not col_cheb[j]:
                continue
            sp = self.active_specs[j]
            th_j = float(th_arr[j])
            eps = max(1e-7 * max(1.0, abs(th_j)), 1e-9)
            by_entry: dict[int, list[int]] = {}
            for e_i, k_c in col_cheb[j]:
                by_entry.setdefault(e_i, []).append(k_c)

            all_cheb_ok = True
            for e_i, k_list in by_entry.items():
                em = entries_meta[e_i]
                cheb_T = em["cheb_T"]
                if cheb_T is None:
                    continue
                lo_o, hi_o = em["lo"], em["hi"]
                entry = self.xdd_entries[e_i]
                bkg_ctx0: BkgContext = entry["bkg_ctx"]
                x_res = {
                    "X1": float(bkg_ctx0.x_min) if bkg_ctx0.x_min is not None else float(em["x_grid"][0]),
                    "X2": float(bkg_ctx0.x_max) if bkg_ctx0.x_max is not None else float(em["x_grid"][-1]),
                    "Lam": float(entry["xdd_ctx"].lam_a),
                }
                entry_cbs = self._entry_cbs_list[e_i] if e_i < len(self._entry_cbs_list) else None
                for k_c in k_list:
                    bnode_c, pdef_c = em["cheb_pdefs"][k_c]
                    if pdef_c.expr is None and sp.param_def is pdef_c:
                        jac[lo_o:hi_o, j] -= cheb_T[:, k_c]
                    elif pdef_c.expr is not None:
                        th_p = th_arr.copy()
                        th_m = th_arr.copy()
                        th_p[j] += eps
                        th_m[j] -= eps
                        _idp, st_p = self._sync_theta(th_p)
                        _idm, st_m = self._sync_theta(th_m)
                        for st_x in (st_p, st_m):
                            st_x.setdefault("X1", x_res["X1"])
                            st_x.setdefault("X2", x_res["X2"])
                        ctx_p = self.doc.make_eval_context(scope_node=bnode_c, state=st_p)
                        ctx_p.reserved.update(x_res)
                        if entry_cbs:
                            ctx_p.callbacks.update(entry_cbs)
                        ctx_m = self.doc.make_eval_context(scope_node=bnode_c, state=st_m)
                        ctx_m.reserved.update(x_res)
                        if entry_cbs:
                            ctx_m.callbacks.update(entry_cbs)
                        dc = (float(pdef_c.expr.eval_float(ctx_p)) - float(pdef_c.expr.eval_float(ctx_m))) / (2.0 * eps)
                        jac[lo_o:hi_o, j] -= dc * cheb_T[:, k_c]
                    else:
                        all_cheb_ok = False
            if all_cheb_ok:
                done[j] = True

        # 2. C++ VM Dual AD for pure FitObjSpec columns (not touching cheb / bkg_expr / fo_transform_x / dynamic bounds)
        try:
            from crystra._native import get_core
            from crystra.inp._vm_bridge import compile_expr_to_vm as compile_expr_fn, get_native_vm

            native_vm = get_native_vm()
            _core_f = get_core()
            native_solver = getattr(_core_f, "solver", None) if _core_f is not None else None
            if native_solver is None or not hasattr(native_solver, "eval_vm_dual_array_multi"):
                native_vm = None
        except Exception:
            native_vm = None
            native_solver = None

        if native_vm is not None:
            pure_vm_cols = {
                j
                for j in range(p_cnt)
                if (not done[j]) and (not col_cheb[j]) and (not col_bkg_expr[j]) and bool(col_fspecs[j])
            }
            if pure_vm_cols:
                th_c_j = np.ascontiguousarray(th_arr, dtype=np.float64)
                fast_jac_fps = [self._get_entry_fast_plan(e_idx, self.xdd_entries[e_idx]) for e_idx in range(len(entries_meta))]
                if fast_jac_fps and all(fp is not None for fp in fast_jac_fps):
                    all_fast_jac_ok = True
                    for e_idx, em in enumerate(entries_meta):
                        fp = fast_jac_fps[e_idx]
                        assert fp is not None
                        if em["x_fit"].size == 0:
                            continue
                        if not fp["plan"].eval_jac_accum(th_c_j, fp["x_fit_c"], jac, int(em["lo"]), -1.0):
                            all_fast_jac_ok = False
                            break
                    if all_fast_jac_ok:
                        for j in pure_vm_cols:
                            done[j] = True
                        if all(done):
                            return jac
                    else:
                        jac[:, list(pure_vm_cols)] = 0.0

                act_id_to_idx = {int(sp.param_def.id): j for j, sp in enumerate(self.active_specs) if sp.param_def is not None}
                act_name_to_idx: dict[str, int] = {}
                _nc: dict[str, int] = {}
                for j, sp in enumerate(self.active_specs):
                    if sp.name:
                        _nc[sp.name] = _nc.get(sp.name, 0) + 1
                for j, sp in enumerate(self.active_specs):
                    if sp.name and _nc.get(sp.name, 0) == 1:
                        act_name_to_idx[sp.name] = j

                fspec_vm_ok: dict[tuple[int, int], tuple[np.ndarray, dict[int, np.ndarray]]] = {}
                eligible_fspecs: set[tuple[int, int]] = set()
                for e_idx, em in enumerate(entries_meta):
                    entry = self.xdd_entries[e_idx]
                    bkg_ctx0: BkgContext | None = entry["bkg_ctx"]
                    if bkg_ctx0 is None:
                        continue
                    user_y_ctx: UserYContext | None = entry["user_y_ctx"]
                    x_fit = em["x_fit"]
                    if x_fit.size == 0:
                        continue
                    eff_x1 = float(bkg_ctx0.x_min) if bkg_ctx0.x_min is not None else float(em["x_grid"][0])
                    eff_x2 = float(bkg_ctx0.x_max) if bkg_ctx0.x_max is not None else float(em["x_grid"][-1])
                    base_res_f = {
                        "Lam": float(entry["xdd_ctx"].lam_a),
                        "X1": eff_x1,
                        "X2": eff_x2,
                        "Cycle_Iter": 0.0,
                        "Cycle": 0.0,
                        "Iter": 0.0,
                        "T": 0.0,
                    }
                    curves = user_y_ctx.curves if user_y_ctx is not None else {}
                    for f_i, fspec in enumerate(em["fspecs"]):
                        if fspec.eqn is None:
                            continue
                        cols_f = [j for j in em["fspec_dep_cols"][f_i] if j in pure_vm_cols]
                        if not cols_f:
                            continue
                        if (
                            fspec.fo_transform_x is not None
                            or fspec.min_x_expr is not None
                            or fspec.max_x_expr is not None
                        ):
                            native_uy = self._eval_native_fspec_uy(
                                e_idx,
                                f_i,
                                fspec,
                                entry,
                                x_fit,
                                state0,
                                id_vals0,
                                th_arr=th_arr,
                                cols_f=cols_f,
                                need_jac=True,
                                base_res_f=base_res_f,
                            )
                            if native_uy is not None:
                                _ok_u, act_fit_idx, _vals_u, jac_u = native_uy
                                eligible_fspecs.add((e_idx, f_i))
                                fspec_vm_ok[(e_idx, f_i)] = (
                                    act_fit_idx,
                                    {cols_f[qi]: jac_u[qi] for qi in range(len(cols_f))},
                                )
                            continue
                        mask_f = _apply_bound_op(x_fit, fspec.min_x_op, fspec.min_x_val, True) & _apply_bound_op(
                            x_fit, fspec.max_x_op, fspec.max_x_val, False
                        )
                        act_fit_idx = np.flatnonzero(mask_f)
                        if act_fit_idx.size == 0:
                            eligible_fspecs.add((e_idx, f_i))
                            fspec_vm_ok[(e_idx, f_i)] = (act_fit_idx, {j: np.zeros(0, dtype=np.float64) for j in cols_f})
                            continue
                        x_sub = x_fit[act_fit_idx]
                        arr_map_f: dict[str, np.ndarray] = {
                            "X": x_sub,
                            "Xo": x_sub,
                            "Th": np.radians(0.5 * x_sub),
                            "2Th": x_sub,
                        }
                        for cname, curve in curves.items():
                            arr_map_f[cname] = evaluate_user_y(x_sub, curve, outside_value=0.0)
                        ckey_vm = (e_idx, f_i)
                        comp = self._vm_fspec_cache.get(ckey_vm)
                        if comp is None:
                            sc_f = fspec.owner_node or entry["xdd_node"]
                            comp = compile_expr_fn(
                                fspec.eqn,
                                self.doc,
                                scope_node=sc_f,
                                mode="vec",
                                array_keys=frozenset(arr_map_f.keys()),
                                scalar_res_keys=frozenset(base_res_f.keys()),
                                active_id_to_idx=act_id_to_idx,
                                active_name_to_idx=act_name_to_idx,
                                allow_callbacks=False,
                            )
                            self._vm_fspec_cache[ckey_vm] = comp if comp is not None else False
                        if not comp:
                            continue
                        base_prms = np.empty(len(comp.base_prm_specs), dtype=np.float64)
                        act_to_slot: dict[int, int] = {}
                        for slot, (pid, pname, allow_nm, init_v, act_i) in enumerate(comp.base_prm_specs):
                            if act_i >= 0:
                                base_prms[slot] = float(th_arr[act_i])
                                act_to_slot[act_i] = slot
                            elif pid in id_vals0:
                                base_prms[slot] = float(id_vals0[pid])
                            elif allow_nm and pname in state0:
                                base_prms[slot] = float(state0[pname])
                            else:
                                pd = comp.base_pdefs[slot] if slot < len(comp.base_pdefs) else None
                                base_prms[slot] = float(pd.initial_value) if pd is not None else init_v
                        q_slots: list[int] = []
                        q_cols: list[int] = []
                        for j in cols_f:
                            if j in act_to_slot:
                                q_slots.append(act_to_slot[j])
                                q_cols.append(j)
                        if not q_slots:
                            continue
                        rs_f = np.array([float(base_res_f.get(k, 0.0)) for _kd, k in comp.res_scalar_specs], dtype=np.float64)
                        ra_f = [np.ascontiguousarray(arr_map_f[k], dtype=np.float64) for _kd, k in comp.res_array_specs]
                        _vals_f, dxs_f, ok_f = native_solver.eval_vm_dual_array_multi(
                            comp.program,
                            base_prms,
                            rs_f,
                            ra_f,
                            np.asarray(q_slots, dtype=np.int32),
                            int(x_sub.size),
                        )
                        if all(ok_f[qi] != 0 for qi in range(len(q_cols))) and len(q_cols) == len(cols_f):
                            eligible_fspecs.add((e_idx, f_i))
                            fspec_vm_ok[(e_idx, f_i)] = (
                                act_fit_idx,
                                {q_cols[qi]: dxs_f[qi] for qi in range(len(q_cols))},
                            )

                for j in pure_vm_cols:
                    if all(pair in eligible_fspecs for pair in col_fspecs[j]):
                        for e_i, f_i in col_fspecs[j]:
                            lo_o = entries_meta[e_i]["lo"]
                            act_fit_idx, dmap = fspec_vm_ok[(e_i, f_i)]
                            if act_fit_idx.size > 0:
                                jac[lo_o + act_fit_idx, j] -= dmap[j]
                        done[j] = True

        # 3. Sparse component-scoped FD for remaining columns
        need_restore = False
        for j in range(p_cnt):
            if done[j]:
                continue
            sp = self.active_specs[j]
            th_j = float(th_arr[j])
            h = sp.del_step
            if self.config.del_approx is not None and self.config.del_approx > 0.0:
                h = float(self.config.del_approx) * max(1.0, abs(th_j))
            else:
                h = max(h, 1e-8 * max(1.0, abs(th_j)))
            can_plus = (not math.isfinite(sp.max_val)) or (th_j + h <= sp.max_val)
            can_minus = (not math.isfinite(sp.min_val)) or (th_j - h >= sp.min_val)
            if can_plus and can_minus:
                pts = (th_j + h, th_j - h)
                denom = 2.0 * h
            elif can_plus:
                pts = (th_j + h, th_j)
                denom = h
            elif can_minus:
                pts = (th_j, th_j - h)
                denom = h
            else:
                avail_hi = sp.max_val - th_j
                avail_lo = th_j - sp.min_val
                if avail_hi >= avail_lo and avail_hi >= 1e-14:
                    pts = (th_j + avail_hi, th_j)
                    denom = avail_hi
                elif avail_lo >= 1e-14:
                    pts = (th_j, th_j - avail_lo)
                    denom = avail_lo
                else:
                    continue

            need_restore = True
            affected_e: set[int] = set(col_bkg_expr[j])
            by_e_cheb: dict[int, set[int]] = {}
            for e_i, k_c in col_cheb[j]:
                affected_e.add(e_i)
                by_e_cheb.setdefault(e_i, set()).add(k_c)
            by_e_fspecs: dict[int, set[int]] = {}
            for e_i, f_i in col_fspecs[j]:
                affected_e.add(e_i)
                by_e_fspecs.setdefault(e_i, set()).add(f_i)

            def _eval_sparse_for_val(v_j: float) -> dict[int, np.ndarray]:
                th_tmp = th_arr.copy()
                th_tmp[j] = v_j
                _idp, st_tmp = self._sync_theta(th_tmp)
                out_by_e: dict[int, np.ndarray] = {}
                for e_i in affected_e:
                    em = entries_meta[e_i]
                    entry = self.xdd_entries[e_i]
                    bkg_ctx0: BkgContext | None = entry["bkg_ctx"]
                    if bkg_ctx0 is None:
                        continue
                    x_fit = em["x_fit"]
                    acc_e = np.zeros(x_fit.size, dtype=np.float64)
                    user_y_ctx: UserYContext | None = entry["user_y_ctx"]
                    entry_cbs = self._entry_cbs_list[e_i] if e_i < len(self._entry_cbs_list) else None
                    x_res = {
                        "X1": float(bkg_ctx0.x_min) if bkg_ctx0.x_min is not None else float(em["x_grid"][0]),
                        "X2": float(bkg_ctx0.x_max) if bkg_ctx0.x_max is not None else float(em["x_grid"][-1]),
                        "Lam": float(entry["xdd_ctx"].lam_a),
                    }
                    st_e = {
                        k: v
                        for k, v in entry["xdd_ctx"].state.items()
                        if k in ("D_spacing", "Th", "Xo", "2Th", "Peak_Calculation_Step", "Lam")
                    }
                    st_e.update(st_tmp)
                    st_e.setdefault("X1", x_res["X1"])
                    st_e.setdefault("X2", x_res["X2"])
                    if e_i in by_e_cheb and em["cheb_T"] is not None:
                        cheb_T = em["cheb_T"]
                        for k_c in by_e_cheb[e_i]:
                            bnode_c, pdef_c = em["cheb_pdefs"][k_c]
                            if pdef_c.expr is not None:
                                ctx_c = self.doc.make_eval_context(scope_node=bnode_c, state=st_e)
                                ctx_c.reserved.update(x_res)
                                if entry_cbs:
                                    ctx_c.callbacks.update(entry_cbs)
                                cv = float(pdef_c.expr.eval_float(ctx_c))
                            else:
                                cv = float(pdef_c.initial_value)
                            acc_e += cv * cheb_T[:, k_c]
                    if e_i in col_bkg_expr[j] and bkg_ctx0.bkg_expr_nodes:
                        be_ctx = replace(
                            bkg_ctx0,
                            chebyshev_coeffs=(),
                            fit_objs=(),
                            state=st_e,
                        )
                        acc_e += evaluate_background(
                            x_fit,
                            be_ctx,
                            user_y_ctx=user_y_ctx,
                            callbacks=entry_cbs,
                        )
                    for f_i in by_e_fspecs.get(e_i, ()):
                        fspec = em["fspecs"][f_i]
                        f_ctx = replace(
                            bkg_ctx0,
                            chebyshev_coeffs=(),
                            bkg_expr_nodes=(),
                            fit_objs=(fspec,),
                            state=st_e,
                        )
                        acc_e += _eval_bkg_with_fit_obj_transform(
                            x_fit,
                            f_ctx,
                            user_y_ctx,
                            st_e,
                            callbacks=entry_cbs,
                        )
                    out_by_e[e_i] = acc_e
                return out_by_e

            y_hi = _eval_sparse_for_val(pts[0])
            y_lo = _eval_sparse_for_val(pts[1])
            for e_i in affected_e:
                if e_i in y_hi and e_i in y_lo:
                    lo_o, hi_o = entries_meta[e_i]["lo"], entries_meta[e_i]["hi"]
                    jac[lo_o:hi_o, j] = -(y_hi[e_i] - y_lo[e_i]) / denom

        if need_restore:
            self._sync_theta(th_arr)
        return jac


def solve_fit_obj(
    doc: InpDocument,
    *,
    base_dir: Path | None = None,
    config: SolverConfig | None = None,
    zoomed_range: tuple[float, float] | None = None,
    on_iteration: IterationCallback | None = None,
    data_reg: DataRegistry | None = None,
    control_token: IterationControlToken | None = None,
) -> tuple[SolveResult, RefinementResult]:
    """Solve a `fit_obj` curve/peak fitting `InpDocument`."""
    orig_vals = {p.id: p.initial_value for p in doc.params.all_params}
    try:
        model = FitObjModel.from_inp(
            doc,
            base_dir=base_dir,
            config=config,
            zoomed_range=zoomed_range,
            data_reg=data_reg,
        )
        prob = model.build_optimization_problem()
        cfg = model.config
        cfg_solve = replace(
            cfg,
            out_a_matrix_path=None,
            use_lu=(
                True
                if (not cfg.use_lu and not cfg.no_normal_equations and not cfg.only_penalties)
                else cfg.use_lu
            ),
        )

        fit_obj_warnings: list[str] = []
        has_rigid_node = any(isinstance(n, RigidNode) for n in doc.root.iter_subtree())
        has_str_node = any(isinstance(n, StrNode) and not n.is_dummy for n in doc.root.iter_subtree())
        if has_rigid_node and not has_str_node:
            emit_feature_warning(
                fit_obj_warnings,
                "Rigid body (rigid) directive found in fit_obj/yobs_eqn without a str phase and was ignored.",
            )

        if control_token is not None:
            prob.should_stop = lambda tok=control_token: bool(tok.is_stopped)
            orig_apply = prob.apply_updates_and_check_stop

            def _wrapped_apply(th: np.ndarray, prev_th: np.ndarray, reserved: Any = None, rng: Any = None):
                new_th, stop_req, reason = orig_apply(th, prev_th, reserved=reserved, rng=rng)
                if control_token.consume_break_cycle():
                    prob.last_break_cycle_requested = True
                    reason = reason or "break_cycle"
                return new_th, stop_req, reason

            prob.apply_updates_and_check_stop = _wrapped_apply  # type: ignore[method-assign]

        if cfg.temperature_schedule or cfg.temperature is not None or cfg.auto_t:
            from crystra.solver.sa import run_simulated_annealing

            solve_res = run_simulated_annealing(prob, cfg_solve, on_iteration=on_iteration)
        else:
            solve_res = run_lm(prob, cfg_solve, on_iteration=on_iteration)

        _id_values, state = model._sync_theta(solve_res.theta)
        patterns: list[PatternResult] = []
        for entry in model.xdd_entries:
            x_grid = entry["x_grid"]
            y_obs = entry["y_obs"]
            mask = entry["fit_mask"]
            y_tot, y_bkg, phase_curves = model._eval_entry(entry, state)
            y_diff = y_obs - y_tot
            w_full, sigma_out = _safe_xdd_weights(entry["xdd_ctx"], mask, y_calc=y_tot)
            pr_rwp, pr_rp, pr_rexp, pr_gof = _compute_fit_statistics(
                y_obs[mask],
                y_tot[mask],
                w_full[mask],
                model.count_active_params_for_xdd(int(entry["xdd_idx"])),
            )
            xnode = entry["xdd_node"]
            fname = str(getattr(xnode, "file_path", "") or "")
            if not fname and isinstance(xnode.attrs.get("yobs_eqn"), ParamDef):
                fname = str(xnode.attrs["yobs_eqn"].name or "")
            patterns.append(
                PatternResult(
                    xdd_idx=entry["xdd_idx"],
                    filename=fname,
                    x=x_grid,
                    y_obs=y_obs,
                    y_calc=y_tot,
                    y_diff=y_diff,
                    bkg=y_bkg,
                    sigma=sigma_out,
                    weights=w_full,
                    fit_mask=mask,
                    phase_curves=phase_curves,
                    hkl_ticks={},
                    cum_chi2=np.cumsum(w_full * (y_diff * y_diff)),
                    r_wp=float(pr_rwp or 0.0),
                    r_p=float(pr_rp or 0.0),
                    r_exp=float(pr_rexp or 0.0),
                    gof=float(pr_gof or 0.0),
                )
            )

        ref_res = RefinementResult.from_solve_result(
            solve_res,
            mode="fit_obj",
            patterns=patterns,
            messages=fit_obj_warnings,
        )
        return solve_res, ref_res
    finally:
        for p in doc.params.all_params:
            if p.id in orig_vals:
                p.initial_value = orig_vals[p.id]


def _run_fit_obj_session(session_ctx: SessionContext) -> RefinementResult:
    _sres, rres = solve_fit_obj(
        session_ctx.doc,
        base_dir=session_ctx.base_dir,
        config=session_ctx.config,
        zoomed_range=session_ctx.zoomed_range,
        on_iteration=session_ctx.on_iteration_snapshot,
        data_reg=session_ctx.data_reg,
        control_token=session_ctx.control_token,
    )
    rres.mode = session_ctx.mode
    return rres


# ---------------------------------------------------------------------------
# `xo_Is` Mode + `Decompose` / `yobs_to_xo_posn_yobs`
# ---------------------------------------------------------------------------


def _apply_decompose_if_present(model: RietveldModel) -> None:
    """Apply `yobs_to_xo_posn_yobs` (`Decompose`) peak-position data reduction per XDD."""
    for x_st in model.xdd_states:
        xdd_chain = _build_lookup_chain(model.doc, phase_node=None, xdd_node=x_st.xdd_node)
        decomp_p = _find_param_in_chain(xdd_chain, "yobs_to_xo_posn_yobs")
        if not isinstance(decomp_p, ParamDef):
            continue
        tol = _eval_param_in_scope(decomp_p, model.doc, scope_node=x_st.xdd_node)
        if not math.isfinite(tol) or tol <= 0.0:
            continue

        x_fit_vals = x_st.x_work[x_st.fit_mask]
        if x_fit_vals.size < 4:
            continue
        x_lo = float(x_fit_vals[0])
        x_hi = float(x_fit_vals[-1])

        # Collect initial calculated peak positions across phases
        raw_xos: list[float] = []
        for p_st in x_st.phases:
            p_ctx = p_st.base_ctx
            if p_ctx.phase_kind == "xo_Is":
                for row in p_ctx.explicit_peaks:
                    xo_raw = row.get("xo")
                    if isinstance(xo_raw, ParamDef):
                        xv = _eval_param_in_scope(xo_raw, model.doc, scope_node=p_st.phase_node)
                    else:
                        xv = float(xo_raw) if xo_raw is not None else math.nan
                    if math.isfinite(xv) and x_lo - 1e-6 <= xv <= x_hi + 1e-6:
                        raw_xos.append(xv)
            elif p_st.last_peaks:
                for pk in p_st.last_peaks:
                    xv = float(getattr(pk, "two_theta_deg", math.nan))
                    if math.isfinite(xv) and x_lo - 1e-6 <= xv <= x_hi + 1e-6:
                        raw_xos.append(xv)
            elif getattr(p_st, "_last_xf_peak_arrays", None) is not None:
                _d_xf, _th2_xf, _th2_off_xf, *_ = p_st._last_xf_peak_arrays
                for xv_f in (_th2_xf + _th2_off_xf):
                    xv = float(xv_f)
                    if math.isfinite(xv) and x_lo - 1e-6 <= xv <= x_hi + 1e-6:
                        raw_xos.append(xv)
            elif p_st.cached_basis is not None and p_st.cached_basis.th2_shifted.size > 0:
                _cb_d = p_st.cached_basis
                if _cb_d.slices and _cb_d.x_eval.size > 0:
                    _sl_by_ri = {int(_sl_d.refl_idx): _sl_d for _sl_d in _cb_d.slices}
                    for _ri_d in range(int(_cb_d.th2_shifted.size)):
                        _sl_d = _sl_by_ri.get(_ri_d)
                        if _sl_d is not None and _sl_d.profile.size > 0:
                            _prof_d = _sl_d.profile
                            _idx_d = int(np.argmax(_prof_d))
                            _g_idx = int(_sl_d.i_lo) + _idx_d
                            if 0 <= _g_idx < _cb_d.x_eval.size:
                                xv = float(_cb_d.x_eval[_g_idx])
                                if 0 < _idx_d < _prof_d.size - 1 and 0 < _g_idx < _cb_d.x_eval.size - 1:
                                    _y0, _y1, _y2 = float(_prof_d[_idx_d - 1]), float(_prof_d[_idx_d]), float(_prof_d[_idx_d + 1])
                                    _den = _y0 - 2.0 * _y1 + _y2
                                    if abs(_den) > 1e-30:
                                        _step_d = 0.5 * float(_cb_d.x_eval[_g_idx + 1] - _cb_d.x_eval[_g_idx - 1])
                                        _dx_d = max(-0.5, min(0.5, 0.5 * (_y0 - _y2) / _den))
                                        xv += _dx_d * _step_d
                            else:
                                xv = float(_cb_d.th2_shifted[_ri_d])
                        else:
                            xv = float(_cb_d.th2_shifted[_ri_d])
                        if math.isfinite(xv) and x_lo - 1e-6 <= xv <= x_hi + 1e-6:
                            raw_xos.append(xv)
                else:
                    for xv_f in _cb_d.th2_shifted:
                        xv = float(xv_f)
                        if math.isfinite(xv) and x_lo - 1e-6 <= xv <= x_hi + 1e-6:
                            raw_xos.append(xv)

        if not raw_xos:
            continue
        raw_xos.sort()
        kept_xos: list[float] = []
        for xv in raw_xos:
            if not kept_xos or (xv - kept_xos[-1]) >= tol:
                kept_xos.append(xv)

        # Count active parameters scoped to this XDD or global
        n_xdd_params = max(1, len(model.active_specs))
        has_extra = any(
            sp.keyword in ("xo", "bkg") or sp.keyword.startswith("bkg_")
            for sp in model.active_specs
        )
        # When sufficient unique peaks exist, collapse strictly to 1 data point per kept peak
        if len(kept_xos) >= n_xdd_params + (4 if has_extra else 0):
            x_new = np.asarray(kept_xos, dtype=np.float64)
            y_full = (
                np.asarray(x_st.xdd_ctx.y_obs, dtype=np.float64)
                if x_st.xdd_ctx.y_obs is not None
                else np.zeros_like(x_st.x_work)
            )
            if x_st.x_sort_idx is not None:
                y_full = y_full[x_st.x_sort_idx]
            y_new = np.interp(x_new, x_st.x_work, y_full)
            sig_new = None
            if x_st.xdd_ctx.sigma is not None:
                s_full = np.asarray(x_st.xdd_ctx.sigma, dtype=np.float64)
                if x_st.x_sort_idx is not None:
                    s_full = s_full[x_st.x_sort_idx]
                sig_new = np.interp(x_new, x_st.x_work, s_full)
            new_mask = np.ones(x_new.shape, dtype=bool)
            if getattr(x_st, "orig_x_calc_step", None) is None:
                xc_cur = np.asarray(x_st.x_calc, dtype=np.float64)
                if xc_cur.size >= 2:
                    d_xc = np.diff(xc_cur)
                    pos_xc = d_xc[d_xc > 0.0]
                    x_st.orig_x_calc_step = float(np.median(pos_xc)) if pos_xc.size > 0 else 0.01
                else:
                    x_st.orig_x_calc_step = 0.01
            x_st.xdd_ctx = replace(x_st.xdd_ctx, x_grid=x_new, y_obs=y_new, sigma=sig_new)
            x_st.x_work = x_new
            x_st.x_calc = x_new
            x_st.x_sort_idx = None
            x_st.needs_interp = False
            x_st._native_grid_xform = None
            x_st.fit_mask = new_mask
            x_st.y_obs_fit = y_new
            x_st.cached_bkg = None
            x_st.cached_non_cheb_bkg = None
            x_st.cached_non_cheb_key = None
            x_st.cached_phase_curves_calc = []
            x_st.cached_phase_curves_work = []
            for p_st in x_st.phases:
                p_st.cached_basis = None
                p_st.cached_basis_key = None
                p_st.line_buffer_cache.clear()
        else:
            # Small-peak-count case (e.g. 2 peaks with refined xo, I, bkg): select peak windows + bkg anchors
            diffs = np.diff(x_fit_vals)
            step = float(np.median(diffs[diffs > 0.0])) if np.any(diffs > 0.0) else 0.02
            half_win = max(5.0 * step, 2.0 * tol)
            keep_mask = np.zeros_like(x_st.fit_mask, dtype=bool)
            for xv in kept_xos:
                keep_mask |= x_st.fit_mask & (np.abs(x_st.x_work - xv) <= half_win)
            # Add background boundary anchors so bkg stays well-conditioned
            fit_indices = np.flatnonzero(x_st.fit_mask)
            if fit_indices.size >= 4:
                keep_mask[fit_indices[0]] = True
                keep_mask[fit_indices[1]] = True
                keep_mask[fit_indices[-2]] = True
                keep_mask[fit_indices[-1]] = True
            if int(np.sum(keep_mask)) >= n_xdd_params + 2:
                y_full = (
                    np.asarray(x_st.xdd_ctx.y_obs, dtype=np.float64)
                    if x_st.xdd_ctx.y_obs is not None
                    else np.zeros_like(x_st.x_work)
                )
                if x_st.x_sort_idx is not None:
                    y_full = y_full[x_st.x_sort_idx]
                x_st.fit_mask = keep_mask
                x_st.y_obs_fit = y_full[keep_mask]
                x_st.cached_bkg = None
                x_st.cached_phase_curves_calc = []
                x_st.cached_phase_curves_work = []
    model._last_residuals_theta = None
    model._last_residuals_vec = None


def _attach_xo_default_i_param_defs(doc: InpDocument) -> dict[str, Any]:
    """Wire `load_xo` and `default_I_attributes` missing intensities as real `ParamDef`s on `XoIsNode`s."""
    xo_nodes = [n for n in doc.root.iter_subtree() if isinstance(n, XoIsNode)]
    saved_nodes: list[tuple[AstNode, bool, Any, bool, Any]] = []
    added_params: list[ParamDef] = []
    orig_next_id = doc.params._next_id
    orig_next_auto = doc.params._next_auto

    for p_idx, pnode in enumerate(xo_nodes):
        target_nodes: list[AstNode] = [pnode] + [
            ch for ch in pnode.children if ch.node_type not in ("str", "hkl_Is", "d_Is", "xo_Is")
        ]
        dflt: ParamDef | None = None
        for tn in target_nodes:
            cand = tn.node_params.get("default_I_attributes") or tn.attrs.get("default_I_attributes")
            if isinstance(cand, ParamDef):
                dflt = cand
                break

        def _clone_default_i(row_idx: int, owner_n: AstNode) -> ParamDef:
            assert dflt is not None
            pid = doc.params.alloc_id()
            pname = f"xo_{p_idx}_I_{row_idx}"
            ipd = ParamDef(
                id=pid,
                name=pname,
                keyword="I",
                owner_node=owner_n,
                scope_node=pnode,
                is_local=False,
                is_auto=True,
                is_fixed=bool(dflt.is_fixed),
                is_bang_fixed=bool(dflt.is_bang_fixed),
                is_refined=bool(dflt.is_refined),
                is_equation=bool(dflt.is_equation),
                is_anonymous=False,
                initial_value=float(dflt.initial_value),
                expr=dflt.expr,
                attrs=dict(dflt.attrs),
                default_min=dflt.default_min,
                default_max=dflt.default_max,
                source_file=owner_n.source_file,
                source_line=owner_n.source_line,
            )
            doc.params.all_params.append(ipd)
            added_params.append(ipd)
            return ipd

        row_counter = 0
        for tn in target_nodes:
            has_xo_peaks = "xo_peaks" in tn.attrs
            orig_xo_peaks = (
                list(tn.attrs["xo_peaks"])
                if has_xo_peaks and tn.attrs["xo_peaks"] is not None
                else tn.attrs.get("xo_peaks")
            )
            has_load_xo_i = "load_xo_I" in tn.attrs
            orig_load_xo_i = (
                list(tn.attrs["load_xo_I"])
                if has_load_xo_i and tn.attrs["load_xo_I"] is not None
                else tn.attrs.get("load_xo_I")
            )
            saved_nodes.append((tn, has_xo_peaks, orig_xo_peaks, has_load_xo_i, orig_load_xo_i))

            # Support `load xo { ... }` (stored by parser as `attrs["load_xo"]`)
            load_xo_rows = tn.attrs.get("load_xo")
            if load_xo_rows:
                if has_xo_peaks and tn.attrs.get("xo_peaks"):
                    new_xp = list(tn.attrs["xo_peaks"])
                    for row in load_xo_rows:
                        if row:
                            new_xp.append((row[0], None))
                    tn.attrs["xo_peaks"] = new_xp
                elif not tn.attrs.get("load_xo_I"):
                    tn.attrs["load_xo_I"] = [[row[0], None] for row in load_xo_rows if row]

            if dflt is None:
                continue

            if tn.attrs.get("xo_peaks"):
                updated_xp: list[tuple[Any, Any]] = []
                for xo_p, i_p in tn.attrs["xo_peaks"]:
                    if i_p is None:
                        i_p = _clone_default_i(row_counter, tn)
                        row_counter += 1
                    updated_xp.append((xo_p, i_p))
                tn.attrs["xo_peaks"] = updated_xp
            elif tn.attrs.get("load_xo_I"):
                updated_lx: list[list[Any]] = []
                for row in tn.attrs["load_xo_I"]:
                    if len(row) >= 2 and row[1] is not None:
                        updated_lx.append(list(row))
                    elif len(row) >= 1:
                        updated_lx.append([row[0], _clone_default_i(row_counter, tn)])
                        row_counter += 1
                tn.attrs["load_xo_I"] = updated_lx

    return {
        "nodes": saved_nodes,
        "added_params": added_params,
        "orig_next_id": orig_next_id,
        "orig_next_auto": orig_next_auto,
    }


def _restore_xo_default_i_param_defs(doc: InpDocument, saved: Mapping[str, Any]) -> None:
    added = saved.get("added_params", ())
    if added:
        added_ids = {id(p) for p in added}
        doc.params.all_params[:] = [p for p in doc.params.all_params if id(p) not in added_ids]
    doc.params._next_id = int(saved.get("orig_next_id", doc.params._next_id))
    doc.params._next_auto = int(saved.get("orig_next_auto", doc.params._next_auto))
    for pnode, has_xp, orig_xp, has_lx, orig_lx in saved.get("nodes", ()):
        if has_xp:
            pnode.attrs["xo_peaks"] = orig_xp
        else:
            pnode.attrs.pop("xo_peaks", None)
        if has_lx:
            pnode.attrs["load_xo_I"] = orig_lx
        else:
            pnode.attrs.pop("load_xo_I", None)


def _extract_xo_default_i_specs(
    doc: InpDocument,
    xdd_states: Sequence[Any],
    seen_ids: set[int],
) -> list[ActiveParamSpec]:
    """Fallback extractor if called directly on `xo` rows still missing `I`."""
    extra: list[ActiveParamSpec] = []
    for x_st in xdd_states:
        for p_st in x_st.phases:
            if p_st.phase_kind != "xo_Is":
                continue
            pnode = p_st.phase_node
            dflt = pnode.node_params.get("default_I_attributes") or pnode.attrs.get("default_I_attributes")
            if not isinstance(dflt, ParamDef):
                continue
            init_v = float(dflt.initial_value)
            refined = bool(dflt.is_refined)
            if not refined:
                continue
            min_v, max_v = 1e-11, math.inf
            ctx = doc.make_eval_context(scope_node=pnode)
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
            for row_idx, row in enumerate(p_st.base_ctx.explicit_peaks):
                if row.get("I") is not None:
                    continue
                pname = f"xo_{p_st.global_phase_idx}_I_{row_idx}"
                row["I"] = init_v
                extra.append(
                    ActiveParamSpec(
                        name=pname,
                        value=init_v,
                        min_val=min_v,
                        max_val=max_v,
                        del_step=1e-4 * max(1.0, abs(init_v)),
                        is_refined=True,
                        keyword="I",
                        scope_node=pnode,
                    )
                )
    return extra


def _suppress_pk_xo_on_xo_is(doc: InpDocument) -> list[tuple[AstNode, Any, Any]]:
    """Temporarily hide `pk_xo` on `XoIsNode`s (per TOPAS spec, `pk_xo` does not apply to `xo_Is`)."""
    saved: list[tuple[AstNode, Any, Any]] = []
    for node in doc.root.iter_subtree():
        if isinstance(node, XoIsNode):
            np_val = node.node_params.pop("pk_xo", None)
            at_val = node.attrs.pop("pk_xo", None)
            if np_val is not None or at_val is not None:
                saved.append((node, np_val, at_val))
    return saved


def _restore_pk_xo(saved: Sequence[tuple[AstNode, Any, Any]]) -> None:
    for node, np_val, at_val in saved:
        if np_val is not None:
            node.node_params["pk_xo"] = np_val
        if at_val is not None:
            node.attrs["pk_xo"] = at_val


def _fix_xo_window_bounds(model: RietveldModel) -> None:
    """Re-evaluate `xo` Table 2-1 `X1`/`X2` bounds using each XDD's active `fit_mask` range."""
    xdd_bounds: dict[int, tuple[float, float, float]] = {}
    for x_st in model.xdd_states:
        xw = x_st.x_work[x_st.fit_mask]
        if xw.size > 0:
            diffs = np.diff(xw)
            pos_d = diffs[diffs > 0.0]
            step = float(np.median(pos_d)) if pos_d.size > 0 else 0.01
            xdd_bounds[x_st.xdd_idx] = (float(xw[0]), float(xw[-1]), step)

    for sp in model.active_specs:
        if sp.keyword != "xo" or sp.eval_ctx is None:
            continue
        scope = sp.scope_node
        target_x_idx = 0
        for x_st in model.xdd_states:
            if any(id(n) == id(scope) for n in x_st.xdd_node.iter_subtree()):
                target_x_idx = x_st.xdd_idx
                break
        if target_x_idx not in xdd_bounds:
            continue
        x1, x2, step = xdd_bounds[target_x_idx]
        sp.eval_ctx.reserved["X1"] = x1
        sp.eval_ctx.reserved["X2"] = x2
        sp.eval_ctx.reserved["Peak_Calculation_Step"] = step
        if sp.param_def is not None and sp.param_def.attrs.get("min") is None and sp.min_expr is not None:
            try:
                sp.min_val = float(sp.min_expr.eval_float(sp.eval_ctx))
            except Exception:
                pass
        if sp.param_def is not None and sp.param_def.attrs.get("max") is None and sp.max_expr is not None:
            try:
                sp.max_val = float(sp.max_expr.eval_float(sp.eval_ctx))
            except Exception:
                pass


def _evaluate_negative_xo_phase_fallback(
    doc: InpDocument,
    p_st: Any,
    x_eval: np.ndarray,
    id_values: Mapping[int, float],
    extra_state: Mapping[str, float],
    lam_a: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate `xo_Is` phase directly when peaks exist at negative `X` (e.g. `No_Th_Dependence`)."""
    pnode = p_st.phase_node
    diffs = np.diff(x_eval)
    pos_d = diffs[diffs > 0.0]
    grid_dx = float(np.median(pos_d)) if pos_d.size > 0 else 0.01
    p_state = dict(p_st.base_ctx.state)
    p_state.update(extra_state)
    p_state.setdefault("Peak_Calculation_Step", p_st.base_ctx.peak_calc_step or grid_dx)
    p_ctx = PhaseContext.from_ast(
        doc,
        pnode,
        xdd_node=p_st.base_ctx.xdd_node,
        state=p_state,
        lam_a=lam_a if _find_direct_lam_node(pnode) is None else None,
        emission=p_st.base_ctx.emission,
        data_reg=get_default_registry(),
    )
    em = p_ctx.emission or EmissionProfile.from_lines([(1.0, lam_a, 0.001)])
    lam_ref = float(p_ctx.wavelength) if p_ctx.wavelength is not None else em.effective_wavelength()
    eff_pk_step = p_ctx.peak_calc_step or (grid_dx / max(p_ctx.convolution_step, 1.0))

    y_tot = np.zeros_like(x_eval, dtype=np.float64)
    xos: list[float] = []
    intensities: list[float] = []
    spks_list: list[float] = []

    for row in p_ctx.explicit_peaks:
        xo_raw = row.get("xo")
        th2_0 = (
            _eval_param_in_scope(xo_raw, doc, scope_node=pnode, id_values=id_values)
            if isinstance(xo_raw, ParamDef)
            else float(xo_raw or 0.0)
        )
        i_raw = row.get("I")
        iv = (
            _eval_param_in_scope(i_raw, doc, scope_node=pnode, id_values=id_values)
            if isinstance(i_raw, ParamDef)
            else float(i_raw if i_raw is not None else 1.0)
        )
        th_r = math.radians(0.5 * th2_0)
        refl_state = dict(extra_state)
        refl_state.update({"Xo": th2_0, "2Th": th2_0, "Th": th_r, "Lam": lam_ref, "Peak_Calculation_Step": eff_pk_step})

        if p_ctx.corr_spec is not None:
            th2_off = evaluate_phase_th2_offset(
                p_ctx.corr_spec, doc, phase_node=pnode, xdd_node=p_ctx.xdd_node,
                th_rad=th_r, lam_a=lam_ref, state=refl_state,
            )
            spks = evaluate_phase_scale_pks(
                p_ctx.corr_spec, doc, phase_node=pnode, xdd_node=p_ctx.xdd_node,
                th_rad=th_r, lam_a=lam_ref, state=refl_state,
            )
        else:
            th2_off = 0.0
            spks = 1.0

        comp = em.project_two_theta(th2_0)
        pt_r = PeakTypeSpec.from_ast(None, doc, phase_node=pnode, xdd_node=p_ctx.xdd_node, th_rad=th_r, state=refl_state)
        ops_r = _extract_conv_ops_with_defaults(
            doc, phase_node=pnode, xdd_node=p_ctx.xdd_node, th_rad=th_r,
            state=refl_state, peak_calc_step=eff_pk_step, lam_a=lam_ref,
            rs_mm=p_ctx.rs_mm, rp_mm=p_ctx.rp_mm,
            cap_beam_mode=p_ctx.capillary_beam_mode,
            lpsd_spill=p_ctx.lpsd_spill_correct,
        )
        amp = float(p_ctx.scale) * iv * spks
        ref_lh = em.reference_line().lh if em.lines else 0.0
        for k_line in range(len(em.lines)):
            w_k = float(comp.weights[k_line])
            if w_k == 0.0:
                continue
            tth_k = float(comp.two_theta_deg[k_line]) + th2_off
            if not ops_r and not pt_r.numerical_area:
                lh_ratio_k = (float(em.lines[k_line].lh) / ref_lh) if ref_lh > 0.0 else 1.0
                y_tot += (amp * w_k) * _eval_unconvolved_peak_profile(
                    x_eval,
                    x0=tth_k,
                    pt_r=pt_r,
                    comp_lor=float(comp.fwhm_lor_deg[k_line]),
                    comp_gauss=float(comp.fwhm_gauss_deg[k_line]),
                    lh_ratio=lh_ratio_k,
                    loc_dx=grid_dx,
                    pk_step=eff_pk_step,
                    ymin_on_ymax=None,
                    ymin_ref_peak_max=None,
                    ops_r=ops_r,
                )
            else:
                _handled_ft_fast = False
                if ops_r:
                    from crystra.physics._native_bridge import get_native_physics as _get_nat_phys_neg
                    from crystra.physics.fpa_conv import FtConvOp as _FtConvOp, _eval_ft_spectrum as _eval_ft_spec

                    _phys_neg = _get_nat_phys_neg()
                    if (
                        _phys_neg is not None
                        and hasattr(_phys_neg, "ft_conv_kernel_from_spec")
                        and all(isinstance(_op_i, _FtConvOp) for _op_i in ops_r)
                        and pt_r is not None
                        and pt_r.kind == "pv"
                        and float(pt_r.lor_fwhm) == 0.0
                        and float(pt_r.gauss_fwhm) == 0.0
                        and abs(float(pt_r.params.get("pv_fwhm", 0.0))) <= 1e-6 * eff_pk_step
                        and float(comp.fwhm_lor_deg[k_line]) == 0.0
                        and float(comp.fwhm_gauss_deg[k_line]) == 0.0
                        and eff_pk_step > 0.0
                    ):
                        _max_rng = max(float(_op_i.x_axis_range) for _op_i in ops_r)
                        if _max_rng > 0.0 and math.isfinite(_max_rng):
                            _crop_half = max(1, int(math.ceil(_max_rng / eff_pk_step))) + 4
                            _min_n = max(64, 4 * _crop_half + 1)
                            _n_fft = 1 << (_min_n - 1).bit_length()
                            _freqs = np.fft.rfftfreq(_n_fft, d=0.5 * eff_pk_step)
                            _spec_r = np.ones(_freqs.shape, dtype=np.complex128)
                            _has_im = False
                            for _op_i in ops_r:
                                if _op_i.im_fn is not None:
                                    _has_im = True
                                _spec_r *= _eval_ft_spec(_freqs, _op_i.re_fn, _op_i.im_fn, _op_i.ft_min)
                            _crop_k, _orig_k = _phys_neg.ft_conv_kernel_from_spec(
                                np.ascontiguousarray(_spec_r.real, dtype=np.float64),
                                np.ascontiguousarray(_spec_r.imag, dtype=np.float64) if _has_im else None,
                                int(_n_fft),
                                int(_crop_half),
                                float(eff_pk_step),
                            )
                            if _crop_k.size >= 2:
                                _u_off = (np.arange(_crop_k.size, dtype=np.float64) - float(_orig_k)) * eff_pk_step
                                y_tot += np.interp(
                                    x_eval - tth_k,
                                    _u_off,
                                    _crop_k * ((amp * w_k) / eff_pk_step),
                                    left=0.0,
                                    right=0.0,
                                )
                                _handled_ft_fast = True
                if not _handled_ft_fast:
                    y_tot += convolve_peak_pipeline(
                        x_eval,
                        None,
                        ops_r,
                        x0=tth_k,
                        th_rad=th_r,
                        peak_calc_step=eff_pk_step,
                        rs=p_ctx.rs_mm,
                        rp=p_ctx.rp_mm,
                        peak_type=pt_r,
                        comp_lor_fwhm=float(comp.fwhm_lor_deg[k_line]),
                        comp_gauss_fwhm=float(comp.fwhm_gauss_deg[k_line]),
                        normalize_output=True,
                        target_area=amp * w_k,
                        reference_lam_a=lam_ref,
                    )
        xos.append(th2_0 + th2_off)
        intensities.append(iv)
        spks_list.append(spks)

    if p_ctx.corr_spec is not None and p_ctx.corr_spec.scale_phase_x_params:
        y_tot *= evaluate_phase_scale_x(
            p_ctx.corr_spec, x_eval, doc, phase_node=pnode, xdd_node=p_ctx.xdd_node, state=extra_state
        )
    return (
        y_tot,
        np.asarray(xos, dtype=np.float64),
        np.asarray(intensities, dtype=np.float64),
        np.asarray(spks_list, dtype=np.float64),
    )


def _build_negative_xo_reflection_basis(
    doc: InpDocument,
    p_ctx: PhaseContext,
    x_eval: np.ndarray,
    xo_arr: np.ndarray,
    extra_state: Mapping[str, float],
    lam_ref: float,
) -> ReflectionBasis:
    """Build a unit-intensity `ReflectionBasis` for `xo_Is` phases containing negative `xo` peaks."""
    pnode = p_ctx.phase_node
    em = p_ctx.emission or EmissionProfile.from_lines([(1.0, lam_ref, 0.001)])
    diffs = np.diff(x_eval)
    pos_d = diffs[diffs > 0.0]
    grid_dx = float(np.median(pos_d)) if pos_d.size > 0 else 0.01
    eff_pk_step = p_ctx.peak_calc_step or (grid_dx / max(p_ctx.convolution_step, 1.0))

    n_refl = int(xo_arr.size)
    th2_shifted = np.copy(xo_arr)
    d_arr = np.full(n_refl, np.nan, dtype=np.float64)
    spks_arr = np.ones(n_refl, dtype=np.float64)
    slices: list[ReflectionProfileSlice] = []

    for r_i in range(n_refl):
        th2_0 = float(xo_arr[r_i])
        if not math.isfinite(th2_0):
            continue
        th_r = math.radians(0.5 * th2_0)
        s_th = math.sin(th_r)
        if abs(s_th) > 1e-12:
            d_arr[r_i] = lam_ref / (2.0 * s_th)

        refl_state = dict(extra_state)
        refl_state.update(
            {"Xo": th2_0, "2Th": th2_0, "Th": th_r, "Lam": lam_ref, "Peak_Calculation_Step": eff_pk_step}
        )
        if p_ctx.corr_spec is not None:
            th2_off = evaluate_phase_th2_offset(
                p_ctx.corr_spec, doc, phase_node=pnode, xdd_node=p_ctx.xdd_node,
                th_rad=th_r, lam_a=lam_ref, state=refl_state,
            )
            spks = evaluate_phase_scale_pks(
                p_ctx.corr_spec, doc, phase_node=pnode, xdd_node=p_ctx.xdd_node,
                th_rad=th_r, lam_a=lam_ref, state=refl_state,
            )
        else:
            th2_off = 0.0
            spks = 1.0

        spks_arr[r_i] = spks
        th2_shifted[r_i] = th2_0 + th2_off
        if spks == 0.0:
            continue

        comp = em.project_two_theta(th2_0)
        pt_r = PeakTypeSpec.from_ast(None, doc, phase_node=pnode, xdd_node=p_ctx.xdd_node, th_rad=th_r, state=refl_state)
        ops_r = _extract_conv_ops_with_defaults(
            doc, phase_node=pnode, xdd_node=p_ctx.xdd_node, th_rad=th_r,
            state=refl_state, peak_calc_step=eff_pk_step, lam_a=lam_ref,
            rs_mm=p_ctx.rs_mm, rp_mm=p_ctx.rp_mm,
            cap_beam_mode=p_ctx.capillary_beam_mode,
            lpsd_spill=p_ctx.lpsd_spill_correct,
        )
        y_unit = np.zeros_like(x_eval, dtype=np.float64)
        ref_lh = em.reference_line().lh if em.lines else 0.0
        for k_line in range(len(em.lines)):
            w_k = float(comp.weights[k_line])
            if w_k == 0.0:
                continue
            tth_k = float(comp.two_theta_deg[k_line]) + th2_off
            if not ops_r and not pt_r.numerical_area:
                lh_ratio_k = (float(em.lines[k_line].lh) / ref_lh) if ref_lh > 0.0 else 1.0
                y_unit += (spks * w_k) * _eval_unconvolved_peak_profile(
                    x_eval,
                    x0=tth_k,
                    pt_r=pt_r,
                    comp_lor=float(comp.fwhm_lor_deg[k_line]),
                    comp_gauss=float(comp.fwhm_gauss_deg[k_line]),
                    lh_ratio=lh_ratio_k,
                    loc_dx=grid_dx,
                    pk_step=eff_pk_step,
                    ymin_on_ymax=None,
                    ymin_ref_peak_max=None,
                    ops_r=ops_r,
                )
            else:
                y_unit += convolve_peak_pipeline(
                    x_eval,
                    None,
                    ops_r,
                    x0=tth_k,
                    th_rad=th_r,
                    peak_calc_step=eff_pk_step,
                    rs=p_ctx.rs_mm,
                    rp=p_ctx.rp_mm,
                    peak_type=pt_r,
                    comp_lor_fwhm=float(comp.fwhm_lor_deg[k_line]),
                    comp_gauss_fwhm=float(comp.fwhm_gauss_deg[k_line]),
                    normalize_output=True,
                    target_area=spks * w_k,
                    reference_lam_a=lam_ref,
                )
        nz = np.flatnonzero(np.abs(y_unit) > 1e-30)
        if nz.size > 0:
            i_lo = int(nz[0])
            i_hi = int(nz[-1]) + 1
            slices.append(ReflectionProfileSlice(r_i, i_lo, i_hi, y_unit[i_lo:i_hi]))

    scale_x_arr: np.ndarray | None = None
    if p_ctx.corr_spec is not None and p_ctx.corr_spec.scale_phase_x_params:
        scale_x_arr = evaluate_phase_scale_x(
            p_ctx.corr_spec, x_eval, doc, phase_node=pnode, xdd_node=p_ctx.xdd_node, state=extra_state
        )

    return ReflectionBasis(
        x_eval=x_eval,
        slices=tuple(slices),
        th2_unshifted=xo_arr,
        th2_shifted=th2_shifted,
        d_spacings=d_arr,
        scale_pks=spks_arr,
        scale_x=scale_x_arr,
        n_reflections=n_refl,
    )


def _populate_xo_is_reflections_and_areas(
    doc: InpDocument,
    model: RietveldModel,
    solve_res: SolveResult,
    ref_res: RefinementResult,
) -> None:
    """Populate `xo_Is` `hkl_ticks`, `StructureResult.reflections`, `r_bragg`, and crystallinity areas."""
    id_values, extra_state = model._sync_doc_values(solve_res.theta)
    struct_by_idx = {s.phase_idx: s for s in ref_res.structures}

    cryst_area_total = 0.0
    amorph_area_total = 0.0

    for x_st in model.xdd_states:
        pat = ref_res.patterns[x_st.xdd_idx] if x_st.xdd_idx < len(ref_res.patterns) else None
        if pat is None:
            continue
        y_bkg_c = x_st.cached_bkg if x_st.cached_bkg is not None else np.zeros_like(x_st.x_calc)
        y_peaks_c = np.zeros_like(x_st.x_calc, dtype=np.float64)
        for yc in x_st.cached_phase_curves_calc:
            y_peaks_c += yc

        if x_st.needs_interp and x_st.xdd_ctx.y_obs is not None:
            y_obs_raw = x_st.xdd_ctx.y_obs[x_st.x_sort_idx] if x_st.x_sort_idx is not None else x_st.xdd_ctx.y_obs
            y_obs_c = np.interp(x_st.x_calc, x_st.x_work, y_obs_raw)
            fit_x = x_st.x_work[x_st.fit_mask]
            fit_mask_c = (
                (x_st.x_calc >= fit_x[0] - 1e-9) & (x_st.x_calc <= fit_x[-1] + 1e-9)
                if fit_x.size > 0
                else np.ones(x_st.x_calc.shape, dtype=bool)
            )
        else:
            y_obs_c = pat.y_obs
            fit_mask_c = x_st.fit_mask

        for p_loc_idx, p_st in enumerate(x_st.phases):
            # Numerical / crystalline / amorphous phase area integration
            if p_loc_idx < len(x_st.cached_phase_curves_work):
                yw_p = x_st.cached_phase_curves_work[p_loc_idx]
                if x_st.x_work.size >= 2:
                    p_area = float(np.trapezoid(yw_p[x_st.fit_mask], x_st.x_work[x_st.fit_mask]))
                else:
                    p_area = 0.0
                if p_st.phase_node.attrs.get("amorphous_phase"):
                    amorph_area_total += p_area
                else:
                    cryst_area_total += p_area
                na_p = p_st.phase_node.node_params.get("numerical_area")
                if isinstance(na_p, ParamDef):
                    na_p.initial_value = p_area
                    pr_na = ParamResult(
                        name=na_p.name, value=p_area, esd=None, refined=False, param_id=na_p.id
                    )
                    ref_res.params[na_p.id] = pr_na
                    if na_p.name:
                        ref_res.params[na_p.name] = pr_na

            if p_st.phase_kind != "xo_Is":
                continue

            p_state_cur = dict(x_st.xdd_ctx.state)
            p_state_cur.update(extra_state)
            p_ctx_cur = PhaseContext.from_ast(
                doc,
                p_st.phase_node,
                xdd_node=x_st.xdd_node,
                state=p_state_cur,
                lam_a=x_st.xdd_ctx.lam_a if _find_direct_lam_node(p_st.phase_node) is None else None,
                data_reg=model.data_reg,
            )
            lam_ref = float(p_ctx_cur.wavelength) if p_ctx_cur.wavelength is not None else x_st.xdd_ctx.lam_a

            xo_vals: list[float] = []
            i_vals: list[float] = []
            i_pdefs: list[ParamDef | None] = []
            for row in p_ctx_cur.explicit_peaks:
                xo_raw = row.get("xo")
                xv = (
                    _eval_param_in_scope(xo_raw, doc, scope_node=p_st.phase_node, id_values=id_values)
                    if isinstance(xo_raw, ParamDef)
                    else float(xo_raw or 0.0)
                )
                i_raw = row.get("I")
                iv = (
                    _eval_param_in_scope(i_raw, doc, scope_node=p_st.phase_node, id_values=id_values)
                    if isinstance(i_raw, ParamDef)
                    else float(i_raw if i_raw is not None else 1.0)
                )
                xo_vals.append(xv)
                i_vals.append(iv)
                i_pdefs.append(i_raw if isinstance(i_raw, ParamDef) else None)

            if not xo_vals:
                continue

            xo_arr = np.asarray(xo_vals, dtype=np.float64)
            base_i = np.asarray(i_vals, dtype=np.float64)
            hkl_bounds = x_st.xdd_ctx.window.hkl_th2_bounds if x_st.xdd_ctx.window is not None else None
            if np.any(xo_arr < 0.0):
                basis = _build_negative_xo_reflection_basis(
                    doc,
                    p_ctx_cur,
                    x_st.x_calc,
                    xo_arr,
                    p_state_cur,
                    lam_ref,
                )
            else:
                use_pb = bool(
                    p_ctx_cur.use_peak_buffer
                    and lam_ref > 0.0
                    and not (p_ctx_cur.emission is not None and p_ctx_cur.emission.no_th_dependence)
                )
                basis = evaluate_reflection_basis(
                    p_ctx_cur,
                    x_st.x_calc,
                    None,
                    explicit_th2=xo_arr,
                    hkl_th2_bounds=hkl_bounds,
                    use_peak_buffer=use_pb,
                    line_buffer_cache=p_st.line_buffer_cache,
                    line_buffer_key=model._make_profile_key(solve_res.theta),
                )

            r_b, i_obs_vec, i_calc_vec = compute_r_bragg_and_observed_intensities(
                basis,
                base_i,
                y_obs_c,
                y_bkg_c,
                y_peaks_c,
                fit_mask_c,
                phase_scale=p_st.last_scale,
            )
            ref_res.r_bragg_by_phase[p_st.global_phase_idx] = float(r_b)
            pat.hkl_ticks[p_st.global_phase_idx] = basis.th2_shifted[np.isfinite(basis.th2_shifted)]
            st_out = struct_by_idx.get(p_st.global_phase_idx)
            if st_out is not None:
                st_out.r_bragg = float(r_b)

            refl_rows: list[dict[str, Any]] = []
            for r_i in range(len(xo_arr)):
                th2_u = float(basis.th2_unshifted[r_i])
                if not math.isfinite(th2_u):
                    continue
                th_rad = math.radians(0.5 * th2_u)
                s_th = math.sin(th_rad)
                d_sp = (lam_ref / (2.0 * s_th)) if abs(s_th) > 1e-12 else 0.0
                spks_i = float(basis.scale_pks[r_i])
                i_no_sc = float(p_st.last_scale) * float(base_i[r_i])
                i_after_sc = spks_i * i_no_sc
                io_raw = float(i_obs_vec[r_i])
                ic_raw = float(i_calc_vec[r_i])
                i_obs_no_sc = (
                    i_no_sc * (io_raw / ic_raw)
                    if ic_raw > 1e-30
                    else (io_raw / max(spks_i, 1e-30))
                )
                i_esd = None
                i_lim = None
                ipd = i_pdefs[r_i]
                if ipd is not None and ipd.id in solve_res.params:
                    pr_a = solve_res.params[ipd.id]
                    i_esd = pr_a.esd
                    i_lim = pr_a.limit_tag
                refl_rows.append(
                    {
                        "H": 0, "K": 0, "L": 0, "M": 1, "Mobs": 1,
                        "D_spacing": d_sp, "Th": th_rad, "Xo": th2_u, "Lam": lam_ref,
                        "A01": 0.0, "A11": 0.0, "B01": 0.0, "B11": 0.0,
                        "I_no_scale_pks": i_no_sc,
                        "I_after_scale_pks": i_after_sc,
                        "Iobs_no_scale_pks": i_obs_no_sc,
                        "Iobs_no_scale_pks_err": 0.0,
                        "Fcalc": math.sqrt(max(0.0, i_no_sc)),
                        "Fobs": math.sqrt(max(0.0, i_obs_no_sc)),
                        "Ycalc": ic_raw,
                        "Yobs": io_raw,
                        "SigmaYobs": 0.0,
                        "I_esd": i_esd,
                        "I_limit_tag": i_lim,
                    }
                )

            refl_rows.sort(key=lambda r: r["Xo"])
            st_out = struct_by_idx.get(p_st.global_phase_idx)
            if st_out is not None:
                st_out.reflections = refl_rows
            if p_st.global_phase_idx < len(ref_res.reflections):
                ref_res.reflections[p_st.global_phase_idx] = refl_rows

    # Populate crystalline_area / amorphous_area / degree_of_crystallinity if requested
    tot_area = cryst_area_total + amorph_area_total
    deg_cryst = (100.0 * cryst_area_total / tot_area) if tot_area > 0.0 else 0.0
    metric_vals = {
        "crystalline_area": cryst_area_total,
        "amorphous_area": amorph_area_total,
        "degree_of_crystallinity": deg_cryst,
    }
    for container in [doc.root, *(x_st.xdd_node for x_st in model.xdd_states)]:
        for mkey, mval in metric_vals.items():
            mp = container.node_params.get(mkey)
            if isinstance(mp, ParamDef):
                mp.initial_value = float(mval)
                pr_m = ParamResult(name=mp.name, value=float(mval), esd=None, refined=False, param_id=mp.id)
                ref_res.params[mp.id] = pr_m
                if mp.name:
                    ref_res.params[mp.name] = pr_m
                ref_res.extra_state[mkey] = float(mval)


def solve_xo_is(
    doc: InpDocument,
    *,
    base_dir: Path | None = None,
    config: SolverConfig | None = None,
    zoomed_range: tuple[float, float] | None = None,
    on_iteration: IterationCallback | None = None,
    data_reg: DataRegistry | None = None,
    control_token: IterationControlToken | None = None,
) -> tuple[SolveResult, RefinementResult]:
    """Solve `xo_Is` single/multi-peak fitting (with optional `Decompose` & `fit_obj`)."""
    orig_vals = {p.id: p.initial_value for p in doc.params.all_params}
    saved_pk_xo = _suppress_pk_xo_on_xo_is(doc)
    saved_default_i = _attach_xo_default_i_param_defs(doc)
    try:
        model = RietveldModel.from_inp(
            doc,
            base_dir=base_dir,
            config=config,
            zoomed_range=zoomed_range,
            data_reg=data_reg,
        )
        # Fallback for any missing I if needed
        seen_ids = {sp.param_id for sp in (*model.active_specs, *model.unrefined_specs) if sp.param_id is not None}
        extra_i = _extract_xo_default_i_specs(doc, model.xdd_states, seen_ids)
        if extra_i:
            model.active_specs.extend(extra_i)
            for idx, sp in enumerate(model.active_specs):
                if sp.param_id is None and sp.name:
                    model._spec_by_name[sp.name] = idx

        # Fix xo Table 2-1 X1/X2 bounds to active start_X/finish_X fit window
        _fix_xo_window_bounds(model)

        # Apply Decompose / yobs_to_xo_posn_yobs if present
        _apply_decompose_if_present(model)

        def _phase_has_neg_xo(p_st_arg: Any, id_vals: Mapping[int, float] | None = None) -> bool:
            if p_st_arg.phase_kind != "xo_Is":
                return False
            for row in p_st_arg.base_ctx.explicit_peaks:
                xo_raw = row.get("xo")
                xv = (
                    _eval_param_in_scope(xo_raw, doc, scope_node=p_st_arg.phase_node, id_values=id_vals)
                    if isinstance(xo_raw, ParamDef)
                    else float(xo_raw or 0.0)
                )
                if xv < 0.0:
                    return True
            return False

        # Patch _eval_phase_on_calc when any xo_Is phase has negative xo or x_calc < 0
        has_neg_xo = any(
            _phase_has_neg_xo(p_st)
            for x_st in model.xdd_states
            for p_st in x_st.phases
        )
        any_neg_x_grid = any(
            x_st.x_calc.size > 0 and float(np.min(x_st.x_calc)) < 0.0
            for x_st in model.xdd_states
        )
        if has_neg_xo or any_neg_x_grid:
            orig_eval_phase = model._eval_phase_on_calc

            def _eval_phase_neg_aware(xdd_st, p_st, theta, id_values, extra_state, callbacks):
                if p_st.phase_kind == "xo_Is" and (
                    _phase_has_neg_xo(p_st, id_values)
                    or (xdd_st.x_calc.size > 0 and float(np.min(xdd_st.x_calc)) < 0.0)
                ):
                    y_c, _xos, _ivs, _spks = _evaluate_negative_xo_phase_fallback(
                        doc, p_st, xdd_st.x_calc, id_values, extra_state, xdd_st.xdd_ctx.lam_a
                    )
                    return y_c
                return orig_eval_phase(xdd_st, p_st, theta, id_values, extra_state, callbacks)

            model._eval_phase_on_calc = _eval_phase_neg_aware  # type: ignore[method-assign]

        problem = model.build_optimization_problem()
        cfg = model.config

        # When both xo and I are refined in xo_Is, start LM with slightly higher damping
        # to prevent step-1 peak overshoots when initial I is orders of magnitude small.
        has_refined_xo = any(sp.keyword == "xo" and sp.is_refined for sp in model.active_specs)
        has_refined_i = any(sp.keyword == "I" and sp.is_refined for sp in model.active_specs)
        eff_mq = (
            max(cfg.marquardt_constant, 10.0)
            if (has_refined_xo and has_refined_i and cfg.iters >= 5)
            else cfg.marquardt_constant
        )

        cfg_solve = replace(
            cfg,
            marquardt_constant=eff_mq,
            out_a_matrix_path=None,
            use_lu=(
                True
                if (not cfg.use_lu and not cfg.no_normal_equations and not cfg.only_penalties)
                else cfg.use_lu
            ),
        )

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

        xo_warnings: list[str] = []
        if model.has_lebail_phases() and cfg.iters > 0:
            if cfg.temperature_schedule or cfg.temperature is not None or cfg.auto_t:
                emit_feature_warning(
                    xo_warnings,
                    "Simulated annealing (temperature/Auto_T) is unsupported with interleaved Le Bail refinement and was skipped.",
                )
            if cfg.continue_after_convergence:
                emit_feature_warning(
                    xo_warnings,
                    "continue_after_convergence is unsupported in interleaved Le Bail refinement and was ignored.",
                )
            solve_res = _run_lebail_interleaved(
                model,
                problem,
                cfg_solve,
                on_iteration=on_iteration,
                control_token=control_token,
                messages_out=xo_warnings,
            )
        elif cfg.temperature_schedule or cfg.temperature is not None or cfg.auto_t:
            from crystra.solver.sa import run_simulated_annealing

            solve_res = run_simulated_annealing(problem, cfg_solve, on_iteration=on_iteration)
        else:
            solve_res = run_lm(problem, cfg_solve, on_iteration=on_iteration)

        ref_res = _finalize_refinement_result(model, solve_res, mode="xo_is", base_dir=base_dir)
        for _w_msg in xo_warnings:
            if _w_msg not in ref_res.messages:
                ref_res.messages.append(_w_msg)
        _populate_xo_is_reflections_and_areas(doc, model, solve_res, ref_res)
        return solve_res, ref_res
    finally:
        _restore_xo_default_i_param_defs(doc, saved_default_i)
        _restore_pk_xo(saved_pk_xo)
        for p in doc.params.all_params:
            if p.id in orig_vals:
                p.initial_value = orig_vals[p.id]


def _run_xo_is_session(session_ctx: SessionContext) -> RefinementResult:
    _sres, rres = solve_xo_is(
        session_ctx.doc,
        base_dir=session_ctx.base_dir,
        config=session_ctx.config,
        zoomed_range=session_ctx.zoomed_range,
        on_iteration=session_ctx.on_iteration_snapshot,
        data_reg=session_ctx.data_reg,
        control_token=session_ctx.control_token,
    )
    rres.mode = session_ctx.mode
    return rres


# ---------------------------------------------------------------------------
# Auto-Register M4.4 Modes
# ---------------------------------------------------------------------------


register_mode("xo_is", _run_xo_is_session)
register_mode("fit_obj", _run_fit_obj_session)
register_mode("yobs_eqn", _run_yobs_eqn_session)


__all__ = [
    "FitObjModel",
    "solve_fit_obj",
    "solve_xo_is",
    "solve_yobs_eqn",
]
