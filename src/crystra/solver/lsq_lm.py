"""Damped Levenberg-Marquardt / Gauss-Newton nonlinear least-squares solver."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import gc
import math
from pathlib import Path
import random
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

if TYPE_CHECKING:
    from scipy import sparse as sp_sparse
    from crystra.solver.errors_svd import ErrorAnalysisResult

from crystra.inp.ast_nodes import ParamDef
from crystra.inp.expr import (
    BinaryOpNode,
    CallNode,
    ConstantNode,
    EvalContext,
    ExprEvalError,
    LiteralNode,
    ScopedExprNode,
    UnaryOpNode,
    VarNode,
)
from crystra.solver.problem import (
    FitStats,
    IterationSnapshot,
    LivePatternFrame,
    OptimizationProblem,
    ParamResult,
    SolveResult,
    SolverCancelled,
    SolverConfig,
    _format_limit_tag_str,
    build_scoped_eval_context,
    compute_fit_stats,
)
from crystra.solver.sparse_a import (
    _build_diag_scale,
    _get_native_solver,
    bfgs_update_a,
    build_normal_matrix,
    solve_cg_normal_equations,
    solve_sparse_a,
    write_a_matrix_file,
)

IterationCallback = Callable[[IterationSnapshot], bool | None]


def _build_live_pattern_frames(
    pattern_plot_meta: tuple[tuple[int, int, int, np.ndarray], ...],
    y_obs_all: np.ndarray,
    r_cur: np.ndarray,
) -> list[LivePatternFrame]:
    """Slice pattern 0 arrays directly from cached `y_obs` and accepted residual `r_cur`."""
    if not pattern_plot_meta:
        return []
    xdd_idx, start, end, x_fit = pattern_plot_meta[0]
    if end <= start or end > r_cur.size or end > y_obs_all.size:
        return []
    y_obs_sl = y_obs_all[start:end]
    y_diff_sl = r_cur[start:end].copy()
    y_calc_sl = y_obs_sl - y_diff_sl
    return [
        LivePatternFrame(
            xdd_idx=int(xdd_idx),
            x=x_fit,
            y_obs=y_obs_sl,
            y_calc=y_calc_sl,
            y_diff=y_diff_sl,
        )
    ]


class _NativeCscView:
    """Lightweight pure-NumPy CSC view avoiding scipy.sparse import on native solver paths."""

    __slots__ = ("data", "indices", "indptr", "shape", "_dense_backing")

    def __init__(
        self,
        data: np.ndarray,
        indices: np.ndarray,
        indptr: np.ndarray,
        shape: tuple[int, int],
        dense_backing: np.ndarray | None = None,
    ) -> None:
        self.data = np.ascontiguousarray(data, dtype=np.float64)
        self.indices = np.ascontiguousarray(indices, dtype=np.int64)
        self.indptr = np.ascontiguousarray(indptr, dtype=np.int64)
        self.shape = shape
        self._dense_backing = dense_backing

    def tocsc(self) -> _NativeCscView:
        return self

    def toarray(self) -> np.ndarray:
        if self._dense_backing is not None:
            return np.array(self._dense_backing, dtype=np.float64, copy=True)
        nrows, ncols = self.shape
        out = np.zeros((nrows, ncols), dtype=np.float64)
        if self.data.size > 0 and ncols > 0:
            counts = np.diff(self.indptr)
            cols = np.repeat(np.arange(ncols, dtype=np.int64), counts)
            out[self.indices, cols] = self.data
        return out

    def diagonal(self) -> np.ndarray:
        if self._dense_backing is not None:
            return np.diag(self._dense_backing).copy()
        nrows, ncols = self.shape
        n = min(nrows, ncols)
        diag = np.zeros(n, dtype=np.float64)
        for col in range(n):
            s = int(self.indptr[col])
            e = int(self.indptr[col + 1])
            if e > s:
                rows = self.indices[s:e]
                vals = self.data[s:e]
                pos = int(np.searchsorted(rows, col))
                if pos < rows.size and int(rows[pos]) == col:
                    diag[col] = float(vals[pos])
                else:
                    mask = rows == col
                    if np.any(mask):
                        diag[col] = float(vals[mask][0])
        return diag

    def to_scipy(self) -> sp_sparse.csc_matrix:
        from scipy import sparse as sp_sparse

        return sp_sparse.csc_matrix((self.data, self.indices, self.indptr), shape=self.shape, copy=False)

    def matvec(self, x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float64).ravel()
        counts = np.diff(self.indptr)
        if self.data.size == 0:
            return np.zeros(self.shape[0], dtype=np.float64)
        return np.bincount(
            self.indices,
            weights=self.data * np.repeat(xv, counts),
            minlength=self.shape[0],
        ).astype(np.float64, copy=False)

    def __matmul__(self, x: np.ndarray) -> np.ndarray:
        return self.matvec(x)

    def col_matvec(self, cols: np.ndarray, vals: np.ndarray) -> np.ndarray:
        out = np.zeros(self.shape[0], dtype=np.float64)
        for idx_c, v_c in zip(cols, vals):
            fv = float(v_c)
            if fv == 0.0:
                continue
            c_i = int(idx_c)
            s = int(self.indptr[c_i])
            e = int(self.indptr[c_i + 1])
            if e > s:
                out[self.indices[s:e]] += self.data[s:e] * fv
        return out

    def submatrix_dense(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        r_arr = np.asarray(rows, dtype=np.int64).ravel()
        c_arr = np.asarray(cols, dtype=np.int64).ravel()
        r_map = np.full(self.shape[0], -1, dtype=np.int64)
        r_map[r_arr] = np.arange(r_arr.size, dtype=np.int64)
        out = np.zeros((r_arr.size, c_arr.size), dtype=np.float64)
        for j_out, col in enumerate(c_arr):
            c_i = int(col)
            s = int(self.indptr[c_i])
            e = int(self.indptr[c_i + 1])
            if e > s:
                rr = r_map[self.indices[s:e]]
                m = rr >= 0
                if np.any(m):
                    out[rr[m], j_out] = self.data[s:e][m]
        return out

    def submatrix_csc(self, idx: np.ndarray) -> _NativeCscView:
        f_arr = np.asarray(idx, dtype=np.int64).ravel()
        k = int(f_arr.size)
        r_map = np.full(self.shape[0], -1, dtype=np.int64)
        r_map[f_arr] = np.arange(k, dtype=np.int64)
        data_parts: list[np.ndarray] = []
        idx_parts: list[np.ndarray] = []
        counts = np.zeros(k, dtype=np.int64)
        for j_out, col in enumerate(f_arr):
            c_i = int(col)
            s = int(self.indptr[c_i])
            e = int(self.indptr[c_i + 1])
            if e > s:
                rr = r_map[self.indices[s:e]]
                m = rr >= 0
                if np.any(m):
                    rr_m = rr[m]
                    data_parts.append(self.data[s:e][m])
                    idx_parts.append(rr_m)
                    counts[j_out] = int(rr_m.size)
        indptr_out = np.empty(k + 1, dtype=np.int64)
        indptr_out[0] = 0
        np.cumsum(counts, out=indptr_out[1:])
        data_out = np.concatenate(data_parts) if data_parts else np.empty(0, dtype=np.float64)
        idx_out = np.concatenate(idx_parts) if idx_parts else np.empty(0, dtype=np.int64)
        return _NativeCscView(data_out, idx_out, indptr_out, (k, k))


def _dense_to_native_csc(arr: np.ndarray, *, dense_backing: np.ndarray | None = None) -> _NativeCscView:
    """Convert dense 2D array to `_NativeCscView` without importing scipy."""
    nrows, ncols = arr.shape
    nz_c, nz_r = np.nonzero(arr.T)
    data = np.ascontiguousarray(arr.T[nz_c, nz_r], dtype=np.float64)
    indices = np.ascontiguousarray(nz_r, dtype=np.int64)
    counts = np.bincount(nz_c, minlength=ncols)
    indptr = np.empty(ncols + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    return _NativeCscView(data, indices, indptr, (nrows, ncols), dense_backing=dense_backing)


def _clamp_step_caps(
    problem: OptimizationProblem,
    theta: np.ndarray,
    delta: np.ndarray,
    *,
    allow_lattice_caps: bool = True,
) -> np.ndarray:
    """Apply TOPAS per-iteration step caps (x/y/z, beq, and lattice_step_links)."""
    out = np.asarray(delta, dtype=np.float64).copy()
    p = problem.n_params
    if p == 0:
        return out
    native_solver = _get_native_solver()
    if native_solver is not None:
        _csc_meta = getattr(problem, "_clamp_step_caps_meta", None)
        if _csc_meta is None or _csc_meta[0] is not problem.params or _csc_meta[1] != p:
            kw_kind = np.zeros(p, dtype=np.int32)
            has_min = np.zeros(p, dtype=np.int8)
            has_max = np.zeros(p, dtype=np.int8)
            link_offs = np.zeros(p + 1, dtype=np.int32)
            c0_list: list[float] = []
            c1_list: list[float] = []
            for j_st, spec_st in enumerate(problem.params):
                kw = spec_st.keyword
                if kw in ("x", "y", "z"):
                    kw_kind[j_st] = 1
                elif kw == "beq":
                    kw_kind[j_st] = 2
                elif kw in ("a", "b", "c"):
                    kw_kind[j_st] = 3
                pdef_st = spec_st.param_def
                if pdef_st is not None:
                    if "min" in pdef_st.attrs:
                        has_min[j_st] = 1
                    if "max" in pdef_st.attrs:
                        has_max[j_st] = 1
                if spec_st.lattice_step_links:
                    for c0, c1 in spec_st.lattice_step_links:
                        c0_list.append(float(c0))
                        c1_list.append(float(c1))
                link_offs[j_st + 1] = len(c0_list)
            c0_arr = np.asarray(c0_list, dtype=np.float64)
            c1_arr = np.asarray(c1_list, dtype=np.float64)
            _csc_meta = (problem.params, p, kw_kind, has_min, has_max, link_offs, c0_arr, c1_arr)
            problem._clamp_step_caps_meta = _csc_meta  # type: ignore[attr-defined]
        _, _, kw_kind, has_min, has_max, link_offs, c0_arr, c1_arr = _csc_meta
        _sb_vecs = getattr(problem, "_static_bounds_vecs", None)
        if _sb_vecs is not None and _sb_vecs[0] is problem.params:
            min_vals, max_vals = _sb_vecs[1], _sb_vecs[2]
        else:
            min_vals = np.array([float(s.min_val) for s in problem.params], dtype=np.float64)
            max_vals = np.array([float(s.max_val) for s in problem.params], dtype=np.float64)
            if all(getattr(s, "_static_bounds_done", False) for s in problem.params):
                problem._static_bounds_vecs = (problem.params, min_vals, max_vals)  # type: ignore[attr-defined]
        return native_solver.clamp_step_caps(
            np.ascontiguousarray(theta, dtype=np.float64),
            np.ascontiguousarray(out, dtype=np.float64),
            kw_kind,
            has_min,
            has_max,
            min_vals,
            max_vals,
            link_offs,
            c0_arr,
            c1_arr,
            bool(allow_lattice_caps),
        )
    for j_st, spec_st in enumerate(problem.params):
        pdef_st = spec_st.param_def
        has_min = pdef_st is not None and "min" in pdef_st.attrs
        has_max = pdef_st is not None and "max" in pdef_st.attrs
        if not has_min and not has_max:
            if spec_st.keyword in ("x", "y", "z"):
                if math.isfinite(spec_st.min_val) and math.isfinite(spec_st.max_val):
                    cap = 0.25 * (spec_st.max_val - spec_st.min_val)
                    if cap > 0.0 and abs(float(out[j_st])) > cap:
                        out[j_st] = math.copysign(cap, float(out[j_st]))
                continue
            if spec_st.keyword == "beq":
                if abs(float(out[j_st])) > 5.0:
                    out[j_st] = math.copysign(5.0, float(out[j_st]))
                continue
        if allow_lattice_caps and spec_st.keyword in ("a", "b", "c") and not (has_min and has_max):
            th_j = float(theta[j_st])
            step_l = 0.005 * abs(th_j) + 0.05
            lo_d = -step_l if has_min else ((max(1.5, th_j - step_l) if th_j > 1.5 else (max(1e-3, th_j - step_l) if th_j > 0.0 else th_j - step_l)) - th_j)
            hi_d = step_l
            d_val = float(out[j_st])
            if not has_min and d_val < lo_d:
                out[j_st] = lo_d
            elif not has_max and d_val > hi_d:
                out[j_st] = hi_d
            continue
        if allow_lattice_caps and spec_st.lattice_step_links and not (has_min and has_max):
            th_j = float(theta[j_st])
            lo_d = -math.inf
            hi_d = math.inf
            for c0, c1 in spec_st.lattice_step_links:
                if c1 == 0.0 or not math.isfinite(c0) or not math.isfinite(c1):
                    continue
                l_cur = c0 + c1 * th_j
                step_l = 0.005 * abs(l_cur) + 0.05
                if l_cur > 1.5:
                    l_min = max(1.5, l_cur - step_l)
                elif l_cur > 0.0:
                    l_min = max(1e-3, l_cur - step_l)
                else:
                    l_min = l_cur - step_l
                l_max = l_cur + step_l
                dl_lo = l_min - l_cur
                dl_hi = l_max - l_cur
                if c1 > 0.0:
                    d_lo_link = dl_lo / c1
                    d_hi_link = dl_hi / c1
                else:
                    d_lo_link = dl_hi / c1
                    d_hi_link = dl_lo / c1
                if not has_min:
                    lo_d = max(lo_d, d_lo_link)
                if not has_max:
                    hi_d = min(hi_d, d_hi_link)
            if lo_d <= hi_d:
                d_val = float(out[j_st])
                if d_val < lo_d:
                    out[j_st] = lo_d
                elif d_val > hi_d:
                    out[j_st] = hi_d
    return out


def _eval_penalties_and_restraints(
    problem: OptimizationProblem,
    cfg: SolverConfig,
    theta: np.ndarray,
    fit_stats_hint: FitStats | None = None,
    *,
    need_derivs: bool = False,
    need_pen_hess: bool = True,
    need_grs_hess: bool = True,
    a0_diag: np.ndarray | None = None,
    g0: np.ndarray | None = None,
    kp_override: tuple[np.ndarray, float] | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, float]]:
    """Evaluate restraint & penalty contributions to chi2, A, and g (0.5 * grad chi2)."""
    p = problem.n_params
    if (
        problem.eval_restraints is None
        and problem.eval_penalties is None
        and problem.eval_penalty_scalars is None
    ):
        if kp_override is not None:
            k_p_vec = np.asarray(kp_override[0], dtype=np.float64)
            k_p_scalar = float(kp_override[1])
        else:
            k_p_scalar = float(cfg.pen_weight) if cfg.pen_weight is not None else 1.0
            k_p_vec = np.full(p, k_p_scalar, dtype=np.float64)
        return (
            0.0,
            0.0,
            np.zeros((p, p), dtype=np.float64),
            np.zeros(p, dtype=np.float64),
            np.zeros(p, dtype=np.float64),
            np.zeros(p, dtype=np.float64),
            (k_p_vec, k_p_scalar),
        )
    r_rest, j_rest = (
        problem.compute_restraint_residuals_and_jac(theta)
        if need_derivs
        else (
            np.asarray(problem.eval_restraints(theta), dtype=np.float64)
            if problem.eval_restraints is not None
            else np.zeros(0, dtype=np.float64),
            np.zeros((0, p), dtype=np.float64),
        )
    )
    k_r = float(cfg.penalties_weighting_k1)
    if cfg.penalties_weighting_k1_expr is not None and fit_stats_hint is not None:
        stat_reserved = {
            "r_wp": float(fit_stats_hint.r_wp),
            "r_p": float(fit_stats_hint.r_p),
            "r_exp": float(fit_stats_hint.r_exp),
            "gof": float(fit_stats_hint.gof),
        }
        if fit_stats_hint.r_wp_dash is not None:
            stat_reserved["r_wp_dash"] = float(fit_stats_hint.r_wp_dash)
        if fit_stats_hint.r_p_dash is not None:
            stat_reserved["r_p_dash"] = float(fit_stats_hint.r_p_dash)
        if fit_stats_hint.r_exp_dash is not None:
            stat_reserved["r_exp_dash"] = float(fit_stats_hint.r_exp_dash)
        ctx = problem._make_ctx(theta, reserved=stat_reserved)
        try:
            k_val = float(cfg.penalties_weighting_k1_expr.eval_float(ctx))
            if math.isfinite(k_val) and k_val >= 0.0:
                k_r = k_val
        except ExprEvalError:
            pass

    if need_derivs:
        total_p, grad_p, hess_diag_p = problem.compute_penalty_terms(
            theta, need_hess=need_pen_hess, need_grs_hess=need_grs_hess
        )
    else:
        total_p = 0.0
        if problem.eval_penalty_scalars is not None:
            total_p += float(np.sum(np.asarray(problem.eval_penalty_scalars(theta), dtype=np.float64)))
        if problem.eval_penalties is not None:
            rp = np.asarray(problem.eval_penalties(theta), dtype=np.float64)
            total_p += float(np.sum(rp * rp))
        grad_p = np.zeros(p, dtype=np.float64)
        hess_diag_p = np.zeros(p, dtype=np.float64)

    a_rest_raw = (j_rest.T @ j_rest) if (need_derivs and r_rest.size > 0 and p > 0) else np.zeros((p, p), dtype=np.float64)
    g_rest_raw = (j_rest.T @ r_rest) if (need_derivs and r_rest.size > 0 and p > 0) else np.zeros(p, dtype=np.float64)

    p_diag_total = (np.diag(a_rest_raw) if p > 0 else np.zeros(0, dtype=np.float64)) + 0.5 * hess_diag_p
    p_grad_total = g_rest_raw + 0.5 * grad_p

    # Adaptive per-parameter penalty/restraint weighting K_P when pen_weight is not fixed
    if kp_override is not None:
        k_p_vec, k_p_scalar = np.asarray(kp_override[0], dtype=np.float64), float(kp_override[1])
    else:
        if cfg.pen_weight is not None:
            k_p_vec = np.full(p, float(cfg.pen_weight), dtype=np.float64)
        elif cfg.only_penalties or a0_diag is None or g0 is None:
            k_p_vec = np.ones(p, dtype=np.float64)
        else:
            k_p_vec = np.ones(p, dtype=np.float64)
            for j in range(p):
                a_jj = float(a0_diag[j])
                p_jj = float(p_diag_total[j])
                ap_jj = abs(p_jj)
                if a_jj > 0.0:
                    if ap_jj < 1e-14 * a_jj:
                        k_p_vec[j] = 0.0
                    else:
                        ratio = abs(float(p_grad_total[j]) / float(g0[j])) if abs(float(g0[j])) > 1e-30 else 0.05
                        denom = ap_jj + a_jj * min(ratio, 0.05)
                        k_p_vec[j] = min(21.0, (1.05 * a_jj / denom)) if denom > 1e-30 else 1.0

        active_mask = p_diag_total != 0.0 if p_diag_total.size > 0 else np.zeros(0, dtype=bool)
        if np.any(active_mask):
            k_p_scalar = float(np.mean(k_p_vec[active_mask]))
        elif k_p_vec.size > 0:
            k_p_scalar = float(np.mean(k_p_vec))
        else:
            k_p_scalar = 1.0

    w_eff_vec = k_r * k_p_vec
    w_eff_scalar = k_r * k_p_scalar

    restraint_chi2 = w_eff_scalar * float(np.sum(r_rest * r_rest)) if r_rest.size > 0 else 0.0
    penalty_chi2 = w_eff_scalar * total_p

    if need_derivs and r_rest.size > 0 and p > 0:
        w_sqrt_vec = np.sqrt(np.maximum(w_eff_vec, 0.0))
        a_rest = (w_sqrt_vec[:, None] * a_rest_raw) * w_sqrt_vec[None, :]
        g_rest = w_eff_vec * g_rest_raw
    else:
        a_rest = np.zeros((p, p), dtype=np.float64)
        g_rest = np.zeros(p, dtype=np.float64)

    a_pen_diag = w_eff_scalar * (0.5 * hess_diag_p) if need_derivs else np.zeros(p, dtype=np.float64)
    g_pen = w_eff_scalar * (0.5 * grad_p) if need_derivs else np.zeros(p, dtype=np.float64)

    return penalty_chi2, restraint_chi2, a_rest, g_rest, a_pen_diag, g_pen, (k_p_vec, k_p_scalar)


def _evaluate_objective(
    problem: OptimizationProblem,
    cfg: SolverConfig,
    theta: np.ndarray,
    *,
    weights_cached: np.ndarray | None = None,
    y_obs_cached: np.ndarray | None = None,
    bkg_cached: np.ndarray | None = None,
    kp_override: tuple[np.ndarray, float] | None = None,
    fit_stats_hint: FitStats | None = None,
) -> tuple[np.ndarray, np.ndarray, FitStats]:
    """Evaluate residuals, weights, and full FitStats (including penalties/restraints) at theta."""
    if problem.eval_chi2_override is not None:
        chi2_val = float(problem.eval_chi2_override(theta))
        stats = FitStats(
            chi2_data=chi2_val,
            chi2_total=chi2_val,
            r_wp=0.0,
            r_p=0.0,
            r_exp=0.0,
            gof=math.sqrt(max(0.0, chi2_val)),
            weighted_dw=0.0,
            dof=1,
        )
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), stats

    if cfg.only_penalties:
        r = np.zeros(0, dtype=np.float64)
        w = np.zeros(0, dtype=np.float64)
    else:
        r = np.asarray(problem.eval_residuals(theta), dtype=np.float64)
        if weights_cached is not None:
            w = weights_cached
        elif cfg.recal_weighting_on_iter and problem.eval_weights_for_theta is not None:
            w = np.asarray(problem.eval_weights_for_theta(theta), dtype=np.float64)
        else:
            w = np.asarray(problem.eval_weights(), dtype=np.float64)

    _fit_precomp = None
    _active_pc = getattr(problem, "_active_fit_stats_precomp", None)
    if _active_pc is not None and _active_pc[0] is y_obs_cached and _active_pc[1] is w and _active_pc[2] is bkg_cached:
        _fit_precomp = _active_pc[3]
    base_stats = compute_fit_stats(
        y_obs_cached,
        r,
        w,
        problem.n_params,
        bkg=bkg_cached,
        penalty_chi2=0.0,
        restraint_chi2=0.0,
        only_penalties=cfg.only_penalties,
        precomp=_fit_precomp,
    )
    if (
        problem.eval_restraints is None
        and problem.eval_penalties is None
        and problem.eval_penalty_scalars is None
    ):
        return r, w, base_stats
    pen_chi2, rest_chi2, _, _, _, _, _ = _eval_penalties_and_restraints(
        problem,
        cfg,
        theta,
        fit_stats_hint=(fit_stats_hint if fit_stats_hint is not None else base_stats),
        need_derivs=False,
        kp_override=kp_override,
    )
    if pen_chi2 == 0.0 and rest_chi2 == 0.0:
        return r, w, base_stats
    chi2_tot = base_stats.chi2_data + float(pen_chi2) + float(rest_chi2)
    stats = FitStats(
        chi2_data=base_stats.chi2_data,
        chi2_total=chi2_tot,
        r_wp=chi2_tot if (cfg.only_penalties or r.size == 0) else base_stats.r_wp,
        r_p=base_stats.r_p,
        r_exp=base_stats.r_exp,
        gof=base_stats.gof,
        weighted_dw=base_stats.weighted_dw,
        r_wp_dash=base_stats.r_wp_dash,
        r_p_dash=base_stats.r_p_dash,
        r_exp_dash=base_stats.r_exp_dash,
        dof=base_stats.dof,
    )
    return r, w, stats


def _eval_objective_consistent(
    problem: OptimizationProblem,
    cfg: SolverConfig,
    theta: np.ndarray,
    *,
    weights_cached: np.ndarray | None = None,
    y_obs_cached: np.ndarray | None = None,
    bkg_cached: np.ndarray | None = None,
    kp_override: tuple[np.ndarray, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, FitStats, tuple[np.ndarray, float] | None]:
    """Evaluate objective with consistent adaptive Pen_Wt (`k_p`) when active."""
    has_pen_or_rest = (
        problem.eval_restraints is not None
        or problem.eval_penalties is not None
        or problem.eval_penalty_scalars is not None
    )
    if (
        kp_override is None
        and problem.eval_chi2_override is None
        and not cfg.only_penalties
        and cfg.pen_weight is None
        and has_pen_or_rest
    ):
        r0, w0, base_stats = _evaluate_objective(
            problem,
            cfg,
            theta,
            weights_cached=weights_cached,
            y_obs_cached=y_obs_cached,
            bkg_cached=bkg_cached,
        )
        if r0.size > 0 and problem.n_params > 0:
            j0 = problem.compute_jacobian(theta, r0=r0)
            w_safe = np.where(np.isfinite(w0) & (w0 > 0.0), w0, 0.0)
            w_sqrt = np.sqrt(w_safe)
            j_eff = w_sqrt[:, None] * j0
            r_eff = w_sqrt * r0
            a0_diag = np.sum(j_eff * j_eff, axis=0)
            g0 = j_eff.T @ r_eff
            _, _, _, _, _, _, kp_cur = _eval_penalties_and_restraints(
                problem,
                cfg,
                theta,
                fit_stats_hint=base_stats,
                need_derivs=True,
                a0_diag=a0_diag,
                g0=g0,
            )
            r_eval, w_eval, stats_eval = _evaluate_objective(
                problem,
                cfg,
                theta,
                weights_cached=weights_cached,
                y_obs_cached=y_obs_cached,
                bkg_cached=bkg_cached,
                kp_override=kp_cur,
                fit_stats_hint=base_stats,
            )
            return r_eval, w_eval, stats_eval, kp_cur
        return r0, w0, base_stats, None

    r_eval, w_eval, stats_eval = _evaluate_objective(
        problem,
        cfg,
        theta,
        weights_cached=weights_cached,
        y_obs_cached=y_obs_cached,
        bkg_cached=bkg_cached,
        kp_override=kp_override,
    )
    return r_eval, w_eval, stats_eval, kp_override


def _solve_bounded_step(
    problem: OptimizationProblem,
    cfg: SolverConfig,
    theta: np.ndarray,
    a_mat: np.ndarray | sp_sparse.spmatrix | None,
    j_eff: np.ndarray | None,
    r_eff: np.ndarray | None,
    g_total: np.ndarray,
    lam: float,
    *,
    diag_extra: np.ndarray | None = None,
    diag_scale_override: np.ndarray | None = None,
    a_rest_mat: np.ndarray | None = None,
    bounds_override: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Solve damped normal equations with active-set box-bound projection."""
    dx_out = _solve_bounded_step_core(
        problem,
        cfg,
        theta,
        a_mat,
        j_eff,
        r_eff,
        g_total,
        lam,
        diag_extra=diag_extra,
        diag_scale_override=diag_scale_override,
        a_rest_mat=a_rest_mat,
        bounds_override=bounds_override,
    )
    p = problem.n_params
    if 0 < p <= 256 and isinstance(a_mat, np.ndarray) and a_mat.shape == (p, p):
        cand_tr = getattr(problem, "_floating_origin_tr_indices", None)
        if cand_tr is None or getattr(problem, "_floating_origin_tr_params", None) is not problem.params:
            cand_tr = tuple(
                j for j, sp in enumerate(problem.params) if sp.keyword in ("ta", "tb", "tc", "x", "y", "z")
            )
            try:
                setattr(problem, "_floating_origin_tr_indices", cand_tr)
                setattr(problem, "_floating_origin_tr_params", problem.params)
            except Exception:
                pass
        if cand_tr:
            ad = np.abs(np.diag(a_mat))
            md = float(np.max(ad)) if ad.size > 0 else 0.0
            gm = float(np.max(np.abs(g_total))) if g_total.size > 0 else 0.0
            if md > 0.0:
                for j_tr in cand_tr:
                    if ad[j_tr] <= 1e-26 * md and (gm <= 0.0 or abs(float(g_total[j_tr])) <= 1e-13 * gm):
                        off_j = float(
                            np.sum(np.abs(a_mat[j_tr, :])) + np.sum(np.abs(a_mat[:, j_tr])) - 2.0 * ad[j_tr]
                        )
                        if off_j <= 1e-13 * md:
                            dx_out[j_tr] = 0.0
    return dx_out


def _solve_bounded_step_core(
    problem: OptimizationProblem,
    cfg: SolverConfig,
    theta: np.ndarray,
    a_mat: np.ndarray | sp_sparse.spmatrix | None,
    j_eff: np.ndarray | None,
    r_eff: np.ndarray | None,
    g_total: np.ndarray,
    lam: float,
    *,
    diag_extra: np.ndarray | None = None,
    diag_scale_override: np.ndarray | None = None,
    a_rest_mat: np.ndarray | None = None,
    bounds_override: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Inner solver for damped normal equations with active-set box-bound projection."""
    p = problem.n_params
    if p == 0:
        return np.zeros(0, dtype=np.float64)

    if bounds_override is not None:
        min_vals = np.ascontiguousarray(bounds_override[0], dtype=np.float64)
        max_vals = np.ascontiguousarray(bounds_override[1], dtype=np.float64)
    else:
        _sb_vecs = getattr(problem, "_static_bounds_vecs", None)
        if _sb_vecs is not None and _sb_vecs[0] is problem.params:
            min_vals, max_vals = _sb_vecs[1], _sb_vecs[2]
        else:
            min_vals = np.array([float(s.min_val) for s in problem.params], dtype=np.float64)
            max_vals = np.array([float(s.max_val) for s in problem.params], dtype=np.float64)
            if all(getattr(s, "_static_bounds_done", False) for s in problem.params):
                problem._static_bounds_vecs = (problem.params, min_vals, max_vals)  # type: ignore[attr-defined]

    if (
        p >= 256
        and (isinstance(a_mat, np.ndarray) or (isinstance(a_mat, _NativeCscView) and p <= 2500))
        and not cfg.no_normal_equations
    ):
        try:
            native_lm = _get_native_solver()
            has_native_chol = native_lm is not None and hasattr(native_lm, "chol_factor_and_solve_spd")
            sp_linalg = None
            if not has_native_chol and p > 512:
                from scipy import linalg as sp_linalg

            if isinstance(a_mat, _NativeCscView):
                a_dense = a_mat._dense_backing if a_mat._dense_backing is not None else a_mat.toarray()
            else:
                a_dense = np.asarray(a_mat, dtype=np.float64)
            free_mask = np.ones(p, dtype=bool)
            at_min_mask = np.zeros(p, dtype=bool)
            at_max_mask = np.zeros(p, dtype=bool)

            fin_lo = np.isfinite(min_vals)
            if np.any(fin_lo):
                min_safe = np.where(fin_lo, min_vals, 0.0)
                tol_lo = np.where(min_safe != 0.0, 1e-12 * np.abs(min_safe), 1e-15)
                at_min_mask = fin_lo & (theta <= min_safe + tol_lo)
                free_mask &= ~(at_min_mask & (g_total >= 0.0))

            fin_hi = np.isfinite(max_vals)
            if np.any(fin_hi):
                max_safe = np.where(fin_hi, max_vals, 0.0)
                tol_hi = np.where(max_safe != 0.0, 1e-12 * np.abs(max_safe), 1e-15)
                at_max_mask = fin_hi & (theta >= max_safe - tol_hi)
                free_mask &= ~(at_max_mask & (g_total <= 0.0))

            free_idx_0 = np.flatnonzero(free_mask)
            if free_idx_0.size == 0:
                return np.zeros(p, dtype=np.float64)

            diag_ovr_arr = (
                np.asarray(diag_scale_override, dtype=np.float64)
                if diag_scale_override is not None
                else None
            )

            def _build_d_vec(diag_vals: np.ndarray, ovr_sub: np.ndarray | None) -> tuple[np.ndarray, float]:
                if ovr_sub is not None:
                    dv = np.where(np.isfinite(ovr_sub) & (ovr_sub > 1e-30), ovr_sub, 1.0)
                    return dv, float(np.max(np.abs(diag_vals))) if diag_vals.size > 0 else 0.0
                av = np.abs(diag_vals)
                fin_av = np.isfinite(av)
                d_max = float(np.max(av[fin_av])) if np.any(fin_av) else 0.0
                if d_max <= 1e-30:
                    return np.ones(diag_vals.size, dtype=np.float64), d_max
                thresh = max(1e-30, min(1e-12, 1e-12 * d_max))
                dv = np.where(fin_av & (av > 0.0), np.maximum(av, thresh), 1.0)
                return dv, d_max

            def _factor_equilibrated(f_idx: np.ndarray) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray] | None:
                n_s = int(f_idx.size)
                if has_native_chol and n_s >= 64 and hasattr(native_lm, "equilibrate_and_chol_spd"):
                    a_c = (
                        a_dense
                        if (a_dense.dtype == np.float64 and a_dense.flags.c_contiguous)
                        else np.ascontiguousarray(a_dense, dtype=np.float64)
                    )
                    f_c = (
                        f_idx
                        if (f_idx.dtype == np.int64 and f_idx.flags.c_contiguous)
                        else np.ascontiguousarray(f_idx, dtype=np.int64)
                    )
                    g_c = (
                        g_total
                        if (g_total.dtype == np.float64 and g_total.flags.c_contiguous)
                        else np.ascontiguousarray(g_total, dtype=np.float64)
                    )
                    ovr_c = (
                        None
                        if diag_ovr_arr is None
                        else (
                            diag_ovr_arr
                            if (diag_ovr_arr.dtype == np.float64 and diag_ovr_arr.flags.c_contiguous)
                            else np.ascontiguousarray(diag_ovr_arr, dtype=np.float64)
                        )
                    )
                    ok_ec, l_ec, sd_ec, dv_ec, dec_ec, dmax_ec, su_ec = native_lm.equilibrate_and_chol_spd(
                        a_c, f_c, g_c, float(lam), ovr_c
                    )
                    if ok_ec:
                        return (
                            (True, True, l_ec),
                            np.asarray(sd_ec, dtype=np.float64),
                            np.asarray(dv_ec, dtype=np.float64),
                            np.asarray(dec_ec, dtype=bool),
                            float(dmax_ec),
                            np.asarray(su_ec, dtype=np.float64),
                        )
                if n_s == p and a_dense.shape == (p, p):
                    a_sub = np.array(a_dense, dtype=np.float64, copy=True)
                else:
                    a_sub = np.array(a_dense[np.ix_(f_idx, f_idx)], dtype=np.float64, copy=True)
                ovr_sub = diag_ovr_arr[f_idx] if diag_ovr_arr is not None else None
                d_vec, d_max = _build_d_vec(np.diag(a_sub), ovr_sub)
                a_sub.flat[:: n_s + 1] += float(lam) * d_vec
                diag_sys = np.abs(np.diag(a_sub))
                max_diag = float(np.max(diag_sys))
                a_sub_raw_diag = np.abs(np.diag(a_dense)[f_idx])
                max_a_diag = float(np.max(a_sub_raw_diag)) if a_sub_raw_diag.size > 0 else 0.0
                g_sub_abs = np.abs(g_total[f_idx])
                g_sub_max = float(np.max(g_sub_abs)) if g_sub_abs.size > 0 else 0.0
                off_norm = 2.0 * (np.sum(np.abs(a_sub), axis=1) - diag_sys)
                decoupled = (
                    ((off_norm <= 1e-30) & (
                        (diag_sys <= 1e-12 * max_diag) | ((diag_sys <= 1e-5) & (diag_sys <= 1e-9 * max_diag))
                    ))
                    | (
                        (max_a_diag > 0.0)
                        & (a_sub_raw_diag <= 1e-20 * max_a_diag)
                        & (off_norm <= 1e-12 * max_diag)
                        & ((g_sub_max <= 0.0) | (g_sub_abs <= 1e-11 * g_sub_max))
                    )
                )
                diag_safe = np.where(diag_sys > 1e-30, diag_sys, 1.0)
                scale_d = np.where(decoupled, 0.0, np.where(diag_sys > 1e-30, 1.0 / np.sqrt(diag_safe), 1.0))
                np.multiply(a_sub, scale_d[:, None], out=a_sub)
                a_sub *= scale_d[None, :]
                sys_eq = a_sub
                if np.any(decoupled):
                    sys_eq.flat[:: n_s + 1] = np.where(decoupled, 1.0, np.diag(sys_eq))
                rhs_eq = scale_d * (-g_total[f_idx])
                is_cho = False
                is_native_cho = False
                fac_eq: Any = None
                sol_eq: np.ndarray | None = None
                if has_native_chol:
                    sys_eq = np.ascontiguousarray(sys_eq, dtype=np.float64)
                    rhs_eq = np.ascontiguousarray(rhs_eq, dtype=np.float64)
                    ok_nc, l_nc, sol_nc = native_lm.chol_factor_and_solve_spd(sys_eq, rhs_eq)
                    if ok_nc and np.all(np.isfinite(sol_nc)):
                        is_cho = True
                        is_native_cho = True
                        fac_eq = l_nc
                        sol_eq = np.asarray(sol_nc, dtype=np.float64)
                    if sol_eq is None:
                        sol_eq = np.linalg.solve(sys_eq, rhs_eq)
                        if not np.all(np.isfinite(sol_eq)):
                            return None
                        fac_eq = sys_eq
                elif sp_linalg is not None:
                    try:
                        c_fac = sp_linalg.cho_factor(sys_eq, check_finite=False)
                        cand_cho = sp_linalg.cho_solve(c_fac, rhs_eq, check_finite=False)
                        if np.all(np.isfinite(cand_cho)):
                            is_cho = True
                            fac_eq = c_fac
                            sol_eq = cand_cho
                    except sp_linalg.LinAlgError:
                        pass
                    if sol_eq is None:
                        lu_piv = sp_linalg.lu_factor(sys_eq, check_finite=False)
                        sol_eq = sp_linalg.lu_solve(lu_piv, rhs_eq, check_finite=False)
                        if not np.all(np.isfinite(sol_eq)):
                            return None
                        fac_eq = lu_piv
                else:
                    try:
                        np.linalg.cholesky(sys_eq)
                        cand_cho = np.linalg.solve(sys_eq, rhs_eq)
                        if np.all(np.isfinite(cand_cho)):
                            is_cho = True
                            fac_eq = sys_eq
                            sol_eq = cand_cho
                    except np.linalg.LinAlgError:
                        pass
                    if sol_eq is None:
                        sol_eq = np.linalg.solve(sys_eq, rhs_eq)
                        if not np.all(np.isfinite(sol_eq)):
                            return None
                        fac_eq = sys_eq
                rhs_eq_n = float(np.linalg.norm(rhs_eq))
                res_eq_n = float(np.linalg.norm(sys_eq @ sol_eq - rhs_eq))
                max_sol_eq = float(np.max(np.abs(sol_eq))) if sol_eq.size > 0 else 0.0
                if not (
                    (rhs_eq_n <= 1e-30 or res_eq_n <= 1e-4 * rhs_eq_n)
                    and max_sol_eq <= 1e8 * max(1.0, rhs_eq_n)
                ):
                    if is_cho:
                        if has_native_chol or sp_linalg is None:
                            sol_eq = np.linalg.solve(sys_eq, rhs_eq)
                            fac_eq = sys_eq
                        else:
                            lu_piv = sp_linalg.lu_factor(sys_eq, check_finite=False)
                            sol_eq = sp_linalg.lu_solve(lu_piv, rhs_eq, check_finite=False)
                            fac_eq = lu_piv
                        if not np.all(np.isfinite(sol_eq)):
                            return None
                        is_cho = False
                        is_native_cho = False
                        res_eq_n = float(np.linalg.norm(sys_eq @ sol_eq - rhs_eq))
                        max_sol_eq = float(np.max(np.abs(sol_eq))) if sol_eq.size > 0 else 0.0
                        if not (
                            (rhs_eq_n <= 1e-30 or res_eq_n <= 1e-4 * rhs_eq_n)
                            and max_sol_eq <= 1e8 * max(1.0, rhs_eq_n)
                        ):
                            return None
                    else:
                        return None
                sol_u = scale_d * sol_eq
                if not np.all(np.isfinite(sol_u)):
                    return None
                return (is_cho, is_native_cho, fac_eq), scale_d, d_vec, decoupled, d_max, sol_u

            fact0 = _factor_equilibrated(free_idx_0)
            if fact0 is not None:
                lu_piv_0, scale_d_0, d_vec_0, decoupled_0, d_max_0, sol_0 = fact0
                cur_free_idx = free_idx_0
                cur_sol = sol_0
                unlocked_list: list[int] = []
                B_cols: list[np.ndarray] = []
                V_cols: list[np.ndarray] = []
                used_fallback_refactor = False
                fast_ok = True

                max_kkt = min(p - int(free_idx_0.size), 16)
                for _kkt_pass in range(max_kkt):
                    clamped_idx = np.flatnonzero(~free_mask)
                    if clamped_idx.size == 0:
                        break
                    grad_clamped = g_total[clamped_idx] + a_dense[np.ix_(clamped_idx, cur_free_idx)] @ cur_sol
                    is_lo = at_min_mask[clamped_idx]
                    is_hi = at_max_mask[clamped_idx]
                    both_b = is_lo & is_hi
                    fin_g = np.isfinite(grad_clamped) & (~both_b)
                    tol_g = 1e-12 * np.maximum(1.0, np.abs(g_total[clamped_idx]))
                    viol = np.zeros(clamped_idx.size, dtype=np.float64)
                    lo_hit = fin_g & is_lo & (grad_clamped < -tol_g)
                    hi_hit = fin_g & is_hi & (grad_clamped > tol_g)
                    viol[lo_hit] = -grad_clamped[lo_hit]
                    viol[hi_hit] = grad_clamped[hi_hit]
                    best_ci = int(np.argmax(viol))
                    if viol[best_ci] <= 0.0:
                        break
                    bj = int(clamped_idx[best_ci])

                    if (
                        not used_fallback_refactor
                        and abs(float(a_dense[bj, bj])) <= d_max_0
                        and (not np.any(decoupled_0) or not np.any(a_dense[free_idx_0[decoupled_0], bj] != 0.0))
                    ):
                        b_col = a_dense[free_idx_0, bj]
                        is_cho_0, is_nat_cho_0, fac_0 = lu_piv_0
                        if is_nat_cho_0:
                            col_eq = np.asarray(
                                native_lm.chol_solve_from_factor(
                                    fac_0, np.ascontiguousarray(scale_d_0 * b_col, dtype=np.float64)
                                ),
                                dtype=np.float64,
                            )
                        elif is_cho_0 and sp_linalg is not None:
                            col_eq = sp_linalg.cho_solve(fac_0, scale_d_0 * b_col, check_finite=False)
                        elif sp_linalg is not None:
                            col_eq = sp_linalg.lu_solve(fac_0, scale_d_0 * b_col, check_finite=False)
                        else:
                            col_eq = np.linalg.solve(fac_0, scale_d_0 * b_col)
                        v_col = scale_d_0 * col_eq
                        if not np.all(np.isfinite(v_col)):
                            fast_ok = False
                            break
                        cand_unlocked = unlocked_list + [bj]
                        u_arr = np.asarray(cand_unlocked, dtype=np.int64)
                        B_mat = np.column_stack(B_cols + [b_col])
                        V_mat = np.column_stack(V_cols + [v_col])
                        if diag_ovr_arr is not None:
                            dv_u = np.where(np.isfinite(diag_ovr_arr[u_arr]) & (diag_ovr_arr[u_arr] > 1e-30), diag_ovr_arr[u_arr], 1.0)
                        elif d_max_0 <= 1e-30:
                            dv_u = np.ones(u_arr.size, dtype=np.float64)
                        else:
                            thresh_0 = max(1e-30, min(1e-12, 1e-12 * d_max_0))
                            av_u = np.abs(np.diag(a_dense)[u_arr])
                            dv_u = np.where(np.isfinite(av_u) & (av_u > 0.0), np.maximum(av_u, thresh_0), 1.0)
                        C_mat = np.array(a_dense[np.ix_(u_arr, u_arr)], dtype=np.float64, copy=True)
                        C_mat.flat[:: u_arr.size + 1] += float(lam) * dv_u
                        S_mat = C_mat - B_mat.T @ V_mat
                        rhs_u = (-g_total[u_arr]) - B_mat.T @ sol_0
                        try:
                            y_u = np.linalg.solve(S_mat, rhs_u)
                        except np.linalg.LinAlgError:
                            fast_ok = False
                            break
                        if not np.all(np.isfinite(y_u)):
                            fast_ok = False
                            break
                        step_best = float(y_u[-1])
                        if (at_min_mask[bj] and step_best <= 0.0) or (at_max_mask[bj] and step_best >= 0.0):
                            break
                        x_f0 = sol_0 - V_mat @ y_u
                        cand_free = np.concatenate([free_idx_0, u_arr])
                        cand_sol = np.concatenate([x_f0, y_u])
                        free_mask[bj] = True
                        unlocked_list = cand_unlocked
                        B_cols.append(b_col)
                        V_cols.append(v_col)
                        cur_free_idx = cand_free
                        cur_sol = cand_sol
                    else:
                        used_fallback_refactor = True
                        cand_free_mask = free_mask.copy()
                        cand_free_mask[bj] = True
                        cand_free = np.flatnonzero(cand_free_mask)
                        fact_k = _factor_equilibrated(cand_free)
                        if fact_k is None:
                            fast_ok = False
                            break
                        cand_sol = fact_k[5]
                        pos_b = int(np.searchsorted(cand_free, bj))
                        step_best = float(cand_sol[pos_b])
                        if (at_min_mask[bj] and step_best <= 0.0) or (at_max_mask[bj] and step_best >= 0.0):
                            break
                        free_mask[bj] = True
                        cur_free_idx = cand_free
                        cur_sol = cand_sol

                if fast_ok and np.all(np.isfinite(cur_sol)):
                    delta_fast = np.zeros(p, dtype=np.float64)
                    delta_fast[cur_free_idx] = cur_sol
                    return delta_fast
        except Exception:
            pass

    native_solver = _get_native_solver()
    if native_solver is not None:
        th_c = np.ascontiguousarray(theta, dtype=np.float64)
        g_c = np.ascontiguousarray(g_total, dtype=np.float64)
        d_ovr = np.ascontiguousarray(diag_scale_override, dtype=np.float64) if diag_scale_override is not None else None
        d_ext = np.ascontiguousarray(diag_extra, dtype=np.float64) if diag_extra is not None else None
        a_rest_c = np.ascontiguousarray(a_rest_mat, dtype=np.float64) if a_rest_mat is not None else None

        if cfg.no_normal_equations and a_mat is None and j_eff is not None and r_eff is not None:
            return native_solver.solve_bounded_step(
                th_c,
                g_c,
                min_vals,
                max_vals,
                float(lam),
                True,
                bool(cfg.use_lu),
                None,
                None,
                None,
                None,
                np.ascontiguousarray(j_eff, dtype=np.float64),
                np.ascontiguousarray(r_eff, dtype=np.float64),
                d_ext,
                d_ovr,
                a_rest_c,
            )

        assert a_mat is not None
        if isinstance(a_mat, _NativeCscView):
            return native_solver.solve_bounded_step(
                th_c,
                g_c,
                min_vals,
                max_vals,
                float(lam),
                False,
                bool(cfg.use_lu),
                None,
                a_mat.data,
                a_mat.indices,
                a_mat.indptr,
                None,
                None,
                d_ext,
                d_ovr,
                a_rest_c,
            )
        if not isinstance(a_mat, np.ndarray):
            from scipy import sparse as sp_sparse

            if sp_sparse.issparse(a_mat):
                a_csc = a_mat.tocsc()
                return native_solver.solve_bounded_step(
                    th_c,
                    g_c,
                    min_vals,
                    max_vals,
                    float(lam),
                    False,
                    bool(cfg.use_lu),
                    None,
                    np.ascontiguousarray(a_csc.data, dtype=np.float64),
                    np.ascontiguousarray(a_csc.indices, dtype=np.int64),
                    np.ascontiguousarray(a_csc.indptr, dtype=np.int64),
                    None,
                    None,
                    d_ext,
                    d_ovr,
                    a_rest_c,
                )
        return native_solver.solve_bounded_step(
            th_c,
            g_c,
            min_vals,
            max_vals,
            float(lam),
            False,
            bool(cfg.use_lu),
            np.ascontiguousarray(a_mat, dtype=np.float64),
            None,
            None,
            None,
            None,
            None,
            d_ext,
            d_ovr,
            a_rest_c,
        )

    # Identify active box constraints where negative gradient points strictly outside bounds
    free_mask = np.ones(p, dtype=bool)
    at_min_mask = np.zeros(p, dtype=bool)
    at_max_mask = np.zeros(p, dtype=bool)
    for j, spec in enumerate(problem.params):
        val = float(theta[j])
        step_dir = -float(g_total[j])
        lo_v = float(min_vals[j])
        hi_v = float(max_vals[j])
        if math.isfinite(lo_v):
            tol_lo = (1e-12 * abs(lo_v)) if lo_v != 0.0 else 1e-15
            if val <= lo_v + tol_lo:
                at_min_mask[j] = True
                if step_dir <= 0.0:
                    free_mask[j] = False
        if math.isfinite(hi_v):
            tol_hi = (1e-12 * abs(hi_v)) if hi_v != 0.0 else 1e-15
            if val >= hi_v - tol_hi:
                at_max_mask[j] = True
                if step_dir >= 0.0:
                    free_mask[j] = False

    free_idx = np.flatnonzero(free_mask)
    if free_idx.size == 0:
        return np.zeros(p, dtype=np.float64)

    delta_full = np.zeros(p, dtype=np.float64)

    def _solve_for_free(f_idx: np.ndarray) -> np.ndarray:
        if cfg.no_normal_equations and a_mat is None and j_eff is not None and r_eff is not None:
            j_sub = j_eff[:, f_idx]
            d_override_sub = diag_scale_override[f_idx] if diag_scale_override is not None else None
            a_rest_sub = (
                np.asarray(a_rest_mat, dtype=np.float64)[np.ix_(f_idx, f_idx)]
                if (a_rest_mat is not None and np.any(a_rest_mat != 0.0))
                else None
            )
            a_pen_sub = (
                np.maximum(np.asarray(diag_extra[f_idx], dtype=np.float64), 0.0)
                if (diag_extra is not None and np.any(diag_extra[f_idx] > 0.0))
                else None
            )
            has_extra_a = (a_rest_sub is not None) or (a_pen_sub is not None)

            if (
                (not has_extra_a)
                and j_sub.shape[0] > 0
                and np.allclose(j_sub.T @ r_eff, g_total[f_idx], rtol=1e-9, atol=1e-12)
            ):
                s_sub = solve_cg_normal_equations(j_sub, r_eff, lam, diag_scale=d_override_sub)
                if (
                    lam == 0.0
                    and float(np.linalg.norm(s_sub)) <= 1e-15
                    and float(np.linalg.norm(g_total[f_idx])) > 1e-12
                ):
                    s_sub = solve_cg_normal_equations(j_sub, r_eff, 1e-6, diag_scale=d_override_sub)
                return s_sub
            from scipy.sparse import linalg as sp_splinalg

            n_sub = f_idx.size
            j_col_sq = np.sum(j_sub * j_sub, axis=0) if j_sub.shape[0] > 0 else np.zeros(n_sub, dtype=np.float64)
            a_diag_sub = j_col_sq.copy()
            if a_rest_sub is not None:
                a_diag_sub = a_diag_sub + np.diag(a_rest_sub)
            if a_pen_sub is not None:
                a_diag_sub = a_diag_sub + a_pen_sub

            d_vec = _build_diag_scale(a_diag_sub, d_override_sub)
            lam_d = float(lam) * d_vec
            lam_d_eff = np.where((a_diag_sub + lam_d) > 1e-30, lam_d, np.maximum(lam_d, 1e-6 * d_vec))
            rhs_sub = -g_total[f_idx]

            def _cg_solve(cur_lam_d: np.ndarray) -> tuple[np.ndarray, int]:
                def _mv(v: np.ndarray) -> np.ndarray:
                    out = (j_sub.T @ (j_sub @ v)) if j_sub.shape[0] > 0 else np.zeros(n_sub, dtype=np.float64)
                    out = out + cur_lam_d * v
                    if a_rest_sub is not None:
                        out = out + (a_rest_sub @ v)
                    if a_pen_sub is not None:
                        out = out + (a_pen_sub * v)
                    return out

                op = sp_splinalg.LinearOperator((n_sub, n_sub), matvec=_mv, dtype=np.float64)
                m_diag = a_diag_sub + cur_lam_d
                m_inv = 1.0 / np.where(m_diag > 1e-30, m_diag, 1.0)
                m_op = sp_splinalg.LinearOperator((n_sub, n_sub), matvec=lambda v: m_inv * v, dtype=np.float64)
                sol, info = sp_splinalg.cg(op, rhs_sub, M=m_op, rtol=1e-10, maxiter=max(200, 10 * n_sub))
                return np.asarray(sol, dtype=np.float64), int(info)

            s_sub, _cg_info = _cg_solve(lam_d_eff)
            if not np.all(np.isfinite(s_sub)):
                lam_d_fb = np.maximum(lam_d_eff, 1e-6 * d_vec)
                s_sub, _cg_info = _cg_solve(lam_d_fb)
                if not np.all(np.isfinite(s_sub)):
                    denom_sd = np.maximum(a_diag_sub + lam_d_fb, 1.0)
                    s_sub = np.where(np.isfinite(rhs_sub), rhs_sub / denom_sd, 0.0)
            return s_sub

        assert a_mat is not None
        if isinstance(a_mat, _NativeCscView):
            a_sub = a_mat.submatrix_dense(f_idx, f_idx) if f_idx.size <= 512 else a_mat.submatrix_csc(f_idx)
        elif not isinstance(a_mat, np.ndarray):
            from scipy import sparse as sp_sparse

            if sp_sparse.issparse(a_mat):
                a_sub = a_mat.tocsc()[f_idx, :][:, f_idx]
            else:
                a_sub = np.asarray(a_mat, dtype=np.float64)[np.ix_(f_idx, f_idx)]
        else:
            a_sub = np.asarray(a_mat, dtype=np.float64)[np.ix_(f_idx, f_idx)]
        g_sub = g_total[f_idx]
        d_scale_sub = diag_scale_override[f_idx] if diag_scale_override is not None else None
        return solve_sparse_a(a_sub, g_sub, lam, diag_scale=d_scale_sub, use_lu=cfg.use_lu)

    a_mat_scipy = a_mat
    sol_sub = _solve_for_free(free_idx)

    # KKT active-set bound unlocking: coupled free steps can reverse the model gradient on pinned bounds
    max_kkt = min(int(p - free_idx.size), 16)
    for _kkt_pass in range(max_kkt):
        clamped_idx = np.flatnonzero(~free_mask)
        if clamped_idx.size == 0:
            break
        if cfg.no_normal_equations and a_mat is None and j_eff is not None and r_eff is not None:
            jv = (j_eff[:, free_idx] @ sol_sub) if j_eff.shape[0] > 0 else np.zeros(0, dtype=np.float64)
            grad_clamped = (
                (j_eff[:, clamped_idx].T @ jv)
                if j_eff.shape[0] > 0
                else np.zeros(clamped_idx.size, dtype=np.float64)
            )
            if a_rest_mat is not None and np.any(a_rest_mat != 0.0):
                grad_clamped = grad_clamped + (
                    np.asarray(a_rest_mat, dtype=np.float64)[np.ix_(clamped_idx, free_idx)] @ sol_sub
                )
            grad_clamped = grad_clamped + g_total[clamped_idx]
        elif isinstance(a_mat_scipy, _NativeCscView):
            grad_clamped = (a_mat_scipy.submatrix_dense(clamped_idx, free_idx) @ sol_sub) + g_total[clamped_idx]
        elif a_mat_scipy is not None:
            if not isinstance(a_mat_scipy, np.ndarray):
                from scipy import sparse as sp_sparse

                if sp_sparse.issparse(a_mat_scipy):
                    grad_clamped = (a_mat_scipy.tocsc()[clamped_idx, :][:, free_idx] @ sol_sub) + g_total[clamped_idx]
                else:
                    grad_clamped = (
                        np.asarray(a_mat_scipy, dtype=np.float64)[np.ix_(clamped_idx, free_idx)] @ sol_sub
                    ) + g_total[clamped_idx]
            else:
                grad_clamped = (
                    np.asarray(a_mat_scipy, dtype=np.float64)[np.ix_(clamped_idx, free_idx)] @ sol_sub
                ) + g_total[clamped_idx]
        else:
            break

        best_j = -1
        best_viol = 0.0
        for ci_k, j_c in enumerate(clamped_idx):
            is_lo = bool(at_min_mask[j_c])
            is_hi = bool(at_max_mask[j_c])
            if is_lo and is_hi:
                continue
            gj_mod = float(grad_clamped[ci_k])
            if not math.isfinite(gj_mod):
                continue
            tol_g = 1e-12 * max(1.0, abs(float(g_total[j_c])))
            if is_lo and gj_mod < -tol_g and (-gj_mod) > best_viol:
                best_viol = -gj_mod
                best_j = int(j_c)
            elif is_hi and gj_mod > tol_g and gj_mod > best_viol:
                best_viol = gj_mod
                best_j = int(j_c)
        if best_j < 0:
            break

        cand_mask = free_mask.copy()
        cand_mask[best_j] = True
        cand_free = np.flatnonzero(cand_mask)
        cand_sol = _solve_for_free(cand_free)
        pos_best = int(np.searchsorted(cand_free, best_j))
        step_best = float(cand_sol[pos_best])
        if (at_min_mask[best_j] and step_best <= 0.0) or (at_max_mask[best_j] and step_best >= 0.0):
            break
        free_mask = cand_mask
        free_idx = cand_free
        sol_sub = cand_sol

    delta_full[free_idx] = sol_sub
    return delta_full


def _populate_params_and_equations(
    problem: OptimizationProblem,
    theta: np.ndarray,
    esd_vec: np.ndarray | None,
    cov_matrix: np.ndarray | None,
    limit_hits: dict[int, tuple[str, float]],
    *,
    iters_run: int,
    no_limit_warnings: bool,
) -> tuple[dict[int | str, ParamResult], dict[int | str, float], dict[int | str, tuple[str, float]]]:
    """Populate SolveResult.params, esds, and limits including dependent AST equations."""
    params_out: dict[int | str, ParamResult] = {}
    esds_out: dict[int | str, float] = {}
    limits_out: dict[int | str, tuple[str, float]] = {}

    param_names = problem.param_names()
    param_ids = [sp.param_id for sp in problem.params]
    anon_name_counts = Counter(
        sp.name
        for sp in problem.params
        if sp.param_id is None and sp.name and not sp.name.startswith("__anon_")
    )

    for j, spec in enumerate(problem.params):
        val = float(theta[j])
        esd_val = float(esd_vec[j]) if esd_vec is not None and j < esd_vec.size else None
        hit = limit_hits.get(j) if iters_run > 0 else None
        ltag = _format_limit_tag_str(hit[0], hit[1]) if (hit is not None and not no_limit_warnings) else None

        pr = ParamResult(
            name=spec.name,
            value=val,
            esd=esd_val,
            limit_tag=ltag,
            limit_kind=hit[0] if hit is not None else None,
            limit_val=hit[1] if hit is not None else None,
            refined=spec.is_refined,
            param_id=spec.param_id,
        )
        qual_key: str | None = None
        if spec.param_id is None and spec.name and not spec.name.startswith("__anon_") and anon_name_counts[spec.name] > 1:
            qual_key = (
                f"{spec.name}#scope_{id(spec.scope_node)}"
                if spec.scope_node is not None
                else f"{spec.name}#idx_{j}"
            )

        if spec.param_id is not None:
            params_out[spec.param_id] = pr
        if spec.name and not spec.name.startswith("__anon_"):
            params_out.setdefault(spec.name, pr)
            if qual_key is not None:
                params_out[qual_key] = pr

        if esd_val is not None:
            if spec.param_id is not None:
                esds_out[spec.param_id] = esd_val
            if spec.name and not spec.name.startswith("__anon_"):
                esds_out.setdefault(spec.name, esd_val)
                if qual_key is not None:
                    esds_out[qual_key] = esd_val

        if hit is not None:
            if spec.param_id is not None:
                limits_out[spec.param_id] = hit
            if spec.name and not spec.name.startswith("__anon_"):
                limits_out.setdefault(spec.name, hit)
                if qual_key is not None:
                    limits_out[qual_key] = hit

    # Evaluate dependent / unrefined AST parameters (including `Error(...)` equations)
    if problem.doc is not None:
        doc = problem.doc
        id_values, name_overrides = problem.build_id_dict(theta)
        id_esds: dict[int, float] = {}
        name_esds: dict[str, float] = {}
        for j, sp in enumerate(problem.params):
            if esd_vec is not None and j < esd_vec.size:
                ev = float(esd_vec[j])
                if sp.param_id is not None:
                    id_esds[int(sp.param_id)] = ev
                if not sp.name.startswith("__anon_") and (sp.param_def is None or not sp.param_def.is_local):
                    name_esds[sp.name] = ev

        err_cb = None
        if cov_matrix is not None and cov_matrix.size > 0:
            from crystra.solver.errors_svd import make_error_callback

            err_cb = make_error_callback(cov_matrix, param_names, param_ids, doc=doc)  # type: ignore[arg-type]

        resolve_env = getattr(problem, "resolve_scope_eval_env", None)
        _env_by_scope_pop: dict[int, tuple[Any, Any, Any]] = {}
        pop_eval_caches: dict[tuple[Any, Any], dict[int, float]] = {}
        _static_esd = getattr(problem, "_esd_static_cache", None)
        if _static_esd is None:
            _static_esd = {(-1, -1): {}, (-5, -5): {}}
            try:
                setattr(problem, "_esd_static_cache", _static_esd)
            except Exception:
                pass
        sym_sens_cache: dict[tuple[int, int], Any] = {
            (-1, -1): _static_esd[(-1, -1)],
            (-5, -5): _static_esd[(-5, -5)],
        }
        ctx_cache: dict[tuple[int, tuple[Any, Any]], EvalContext] = {}
        restraint_param_vals: dict[int, float] = {}
        restraint_expr_vals: dict[int, float] = {}
        restraint_sys = getattr(problem, "_restraint_system", None)
        if restraint_sys is not None and getattr(restraint_sys, "objective_terms", None):
            try:
                rs_ev = restraint_sys.evaluate(
                    theta,
                    active_specs=tuple(problem.params),
                    unrefined_specs=tuple(problem.unrefined_params),
                )
                pen_i = 0
                rest_i = 0
                for term in restraint_sys.objective_terms:
                    if term.kind == "penalty":
                        if pen_i < rs_ev.penalty_scalars.size:
                            val_t = float(rs_ev.penalty_scalars[pen_i])
                            restraint_expr_vals[id(term.eqn)] = val_t
                            for tpid in getattr(term, "param_ids", ()):
                                restraint_param_vals[tpid] = val_t
                        pen_i += 1
                    else:
                        if rest_i < rs_ev.restraint_residuals.size:
                            val_t = float(rs_ev.restraint_residuals[rest_i])
                            restraint_expr_vals[id(term.eqn)] = val_t
                            for tpid in getattr(term, "param_ids", ()):
                                restraint_param_vals[tpid] = val_t
                        rest_i += 1
            except Exception:
                restraint_param_vals.clear()
                restraint_expr_vals.clear()

        str_cell_res_cache: dict[tuple[int, Any, Any], dict[str, float]] = {}

        def _get_str_cell_reserved(
            node: AstNode | None,
            eff_x_range: tuple[float, float] | None = None,
            eff_yobs_dx_cb: Any = None,
            eff_lam_a: float | None = None,
        ) -> dict[str, float] | None:
            cur_n = node
            while cur_n is not None:
                if getattr(cur_n, "node_type", None) == "str" or type(cur_n).__name__ == "StrNode":
                    nid = id(cur_n)
                    ckey = (nid, eff_x_range, eff_lam_a)
                    cached_c = str_cell_res_cache.get(ckey)
                    if cached_c is not None:
                        return cached_c
                    if eff_x_range is None and eff_lam_a is None and eff_yobs_dx_cb is None and callable(resolve_env):
                        eff_x_range, eff_yobs_dx_cb, eff_lam_a = resolve_env(cur_n)
                    c_out: dict[str, float] = {}
                    c_res_env: dict[str, float] = dict(getattr(problem, "default_reserved", {}) or {})
                    c_res_env.setdefault("Peak_Calculation_Step", 0.01)
                    if eff_x_range is not None:
                        c_res_env.setdefault("X1", float(eff_x_range[0]))
                        c_res_env.setdefault("X2", float(eff_x_range[1]))
                    if eff_lam_a is not None:
                        c_res_env.setdefault("Lam", float(eff_lam_a))
                    c_cbs_env: dict[str, Any] = dict(getattr(problem, "callbacks", {}) or {})
                    if eff_yobs_dx_cb is not None:
                        c_cbs_env.setdefault("Yobs_dx_at", eff_yobs_dx_cb)
                    for lp_k, ck in (("Lpa", "a"), ("Lpb", "b"), ("Lpc", "c"), ("a", "a"), ("b", "b"), ("c", "c"), ("al", "al"), ("be", "be"), ("ga", "ga")):
                        cpd = cur_n.node_params.get(ck)
                        if isinstance(cpd, ParamDef):
                            if cpd.id in id_values:
                                cv0 = float(id_values[cpd.id])
                                if math.isfinite(cv0) and cv0 > 0.0:
                                    c_out[lp_k] = cv0
                            elif cpd.expr is not None:
                                try:
                                    c_ctx = build_scoped_eval_context(
                                        doc,
                                        id_values,
                                        name_overrides=name_overrides or None,
                                        scope_node=cur_n,
                                        reserved=c_res_env or None,
                                        callbacks=c_cbs_env or None,
                                    )
                                    cv = float(cpd.expr.eval_float(c_ctx))
                                    if math.isfinite(cv) and cv > 0.0:
                                        c_out[lp_k] = cv
                                except Exception:
                                    cv_fb = float(cpd.initial_value)
                                    if math.isfinite(cv_fb) and cv_fb > 0.0:
                                        c_out[lp_k] = cv_fb
                            else:
                                cv_iv = float(cpd.initial_value)
                                if math.isfinite(cv_iv) and cv_iv > 0.0:
                                    c_out[lp_k] = cv_iv
                    if "Lpb" not in c_out and "Lpa" in c_out:
                        c_out["Lpb"] = c_out["Lpa"]
                    if "Lpc" not in c_out and "Lpa" in c_out:
                        c_out["Lpc"] = c_out["Lpa"]
                    if "a" in c_out and c_out["a"] > 0.0:
                        b_v = c_out.get("b", c_out["a"])
                        c_v = c_out.get("c", c_out["a"])
                        al_v = c_out.get("al", 90.0)
                        be_v = c_out.get("be", 90.0)
                        ga_v = c_out.get("ga", 90.0)
                        if b_v > 0.0 and c_v > 0.0 and al_v > 0.0 and be_v > 0.0 and ga_v > 0.0:
                            try:
                                from crystra.crystal.hkl import UnitCell as _UcEsd
                                _uc_e = _UcEsd(a=c_out["a"], b=b_v, c=c_v, al=al_v, be=be_v, ga=ga_v)
                                _rl_e = _uc_e.reciprocal_lengths
                                c_out["cell_volume"] = float(_uc_e.volume)
                                c_out["Cell_Volume"] = float(_uc_e.volume)
                                c_out["A_star"] = float(_rl_e[0])
                                c_out["B_star"] = float(_rl_e[1])
                                c_out["C_star"] = float(_rl_e[2])
                            except Exception:
                                pass
                    str_cell_res_cache[ckey] = c_out
                    return c_out
                cur_n = getattr(cur_n, "parent", None)
            return None

        unref_val_by_id = {
            sp.param_id: float(sp.value)
            for sp in problem.unrefined_params
            if sp.param_id is not None
        }
        vm_dep_esds: dict[int, float] = {}
        vm_dep_vals: dict[int, float] = {}
        _pwe_list = [
            pd
            for pd in doc.params.all_params
            if pd.has_error_param and pd.esd is not None and pd.esd > 0.0
        ]
        _n_act_cov = int(cov_matrix.shape[0]) if cov_matrix is not None else 0
        if cov_matrix is not None and len(doc.params.all_params) >= 32:
            try:
                from crystra.inp._vm_bridge import compile_shared_scalar_batch_to_vm, get_native_vm

                _vm_esd = get_native_vm()
                if _vm_esd is not None:
                    _cov_vm = np.asarray(cov_matrix, dtype=np.float64)
                    _act_id_to_idx: dict[int, int] = {}
                    _act_name_to_idx: dict[str, int] = {}
                    for _k_i, _sp_k in enumerate(problem.params):
                        if _sp_k.param_def is not None:
                            _act_id_to_idx[int(_sp_k.param_def.id)] = _k_i
                            if not _sp_k.param_def.is_anonymous and not _sp_k.param_def.is_local and _sp_k.param_def.name:
                                _act_name_to_idx[_sp_k.param_def.name] = _k_i
                        elif _sp_k.param_id is not None:
                            _act_id_to_idx[int(_sp_k.param_id)] = _k_i
                        if _sp_k.name and not _sp_k.name.startswith("__anon_"):
                            _act_name_to_idx.setdefault(_sp_k.name, _k_i)
                    _pwe_var_map: dict[int, float] = {}
                    _next_pwe_idx = len(problem.params)
                    for _pd_pw in _pwe_list:
                        if int(_pd_pw.id) in _act_id_to_idx:
                            continue
                        _act_id_to_idx[int(_pd_pw.id)] = _next_pwe_idx
                        if not _pd_pw.is_anonymous and not _pd_pw.is_local and _pd_pw.name:
                            _act_name_to_idx.setdefault(_pd_pw.name, _next_pwe_idx)
                        _pwe_var_map[_next_pwe_idx] = float(_pd_pw.esd) ** 2  # type: ignore[arg-type]
                        _next_pwe_idx += 1
                    _extra_st_vm = dict(name_overrides)
                    for _sp_u in problem.unrefined_params:
                        if _sp_u.param_def is None and _sp_u.name and not _sp_u.name.startswith("__anon_"):
                            _extra_st_vm.setdefault(_sp_u.name, float(_sp_u.value))
                    _esd_groups: dict[tuple[Any, Any, int], tuple[AstNode, dict[str, float], list[ParamDef]]] = {}
                    _str_r_by_sc_e: dict[int, Any] = {}
                    _env_res_keys_e = frozenset({
                        "X1", "X2", "Lam", "Peak_Calculation_Step",
                        "a", "b", "c", "al", "be", "ga", "cell_volume",
                        "A_star", "B_star", "C_star", "Lpa", "Lpb", "Lpc",
                    }) | frozenset((getattr(problem, "default_reserved", {}) or {}).keys())
                    _doc_fns_e = getattr(doc, "functions", None) or {}
                    _res_dep_memo_e: dict[tuple[int, int], bool] = {}
                    _res_active_e: set[int] = set()

                    def _expr_uses_env_res_e(nd_r: Any, sc_r: AstNode) -> bool:
                        if nd_r is None:
                            return False
                        rk_e = (id(nd_r), id(sc_r))
                        cached_r = _res_dep_memo_e.get(rk_e)
                        if cached_r is not None:
                            return cached_r
                        hit_r = False
                        if isinstance(nd_r, LiteralNode):
                            hit_r = False
                        elif isinstance(nd_r, VarNode):
                            if nd_r.name in _env_res_keys_e:
                                hit_r = True
                            else:
                                pd_sub = doc._lookup_param_in_scope(nd_r.name, sc_r)
                                if pd_sub is not None and pd_sub.expr is not None:
                                    if pd_sub.id in _res_active_e:
                                        return True
                                    _res_active_e.add(pd_sub.id)
                                    try:
                                        hit_r = _expr_uses_env_res_e(
                                            pd_sub.expr, pd_sub.owner_node or pd_sub.scope_node or sc_r
                                        )
                                    finally:
                                        _res_active_e.discard(pd_sub.id)
                        elif isinstance(nd_r, CallNode):
                            if nd_r.func in _doc_fns_e:
                                hit_r = True
                            else:
                                for _a_r in nd_r.args:
                                    if _expr_uses_env_res_e(_a_r, sc_r):
                                        hit_r = True
                                        break
                        elif isinstance(nd_r, UnaryOpNode):
                            hit_r = _expr_uses_env_res_e(nd_r.operand, sc_r)
                        elif isinstance(nd_r, BinaryOpNode):
                            hit_r = _expr_uses_env_res_e(nd_r.left, sc_r) or _expr_uses_env_res_e(nd_r.right, sc_r)
                        elif isinstance(nd_r, (ConstantNode, ScopedExprNode)):
                            hit_r = _expr_uses_env_res_e(nd_r.inner, getattr(nd_r, "scope_node", None) or sc_r)
                        else:
                            hit_r = True
                        _res_dep_memo_e[rk_e] = hit_r
                        return hit_r

                    for _pd_e in doc.params.all_params:
                        if (
                            _pd_e.id in params_out
                            or not _pd_e.is_equation
                            or _pd_e.expr is None
                            or _pd_e.is_anonymous
                            or (isinstance(_pd_e.expr, CallNode) and _pd_e.expr.func in ("Error", "Get_Prm_Error"))
                        ):
                            continue
                        _sc_e = _pd_e.owner_node or _pd_e.scope_node or doc.root
                        _sc_id_e = id(_sc_e)
                        if not _expr_uses_env_res_e(_pd_e.expr, _sc_e):
                            _xr_e = None
                            _lam_e = None
                            _str_r_e = None
                            _gk_e = (None, None, 0)
                        else:
                            if callable(resolve_env):
                                _env_c_e = _env_by_scope_pop.get(_sc_id_e)
                                if _env_c_e is None:
                                    _env_c_e = resolve_env(_sc_e)
                                    _env_by_scope_pop[_sc_id_e] = _env_c_e
                                _xr_e, _, _lam_e = _env_c_e
                            else:
                                _xr_e, _lam_e = problem.x_range, None
                            if _sc_id_e in _str_r_by_sc_e:
                                _str_r_e = _str_r_by_sc_e[_sc_id_e]
                            else:
                                _str_r_e = _get_str_cell_reserved(_sc_e)
                                _str_r_by_sc_e[_sc_id_e] = _str_r_e
                            _gk_e = (_xr_e, _lam_e, id(_str_r_e) if _str_r_e is not None else 0)
                        if _gk_e not in _esd_groups:
                            _rc_e: dict[str, float] = dict(getattr(problem, "default_reserved", {}) or {})
                            _rc_e.setdefault("Peak_Calculation_Step", 0.01)
                            if _xr_e is not None:
                                _rc_e.setdefault("X1", float(_xr_e[0]))
                                _rc_e.setdefault("X2", float(_xr_e[1]))
                            if _lam_e is not None:
                                _rc_e.setdefault("Lam", float(_lam_e))
                            if _str_r_e:
                                for _lpk, _lpv in _str_r_e.items():
                                    _rc_e.setdefault(_lpk, _lpv)
                            _esd_groups[_gk_e] = (_sc_e, _rc_e, [])
                        _esd_groups[_gk_e][2].append(_pd_e)
                    _esd_vm_cache = getattr(doc, "_esd_shared_vm_cache", None)
                    if _esd_vm_cache is None:
                        _esd_vm_cache = {}
                        try:
                            setattr(doc, "_esd_shared_vm_cache", _esd_vm_cache)
                        except Exception:
                            pass
                    _act_sig_e = (
                        tuple(sorted(_act_id_to_idx.items())),
                        tuple(sorted(_act_name_to_idx.items())),
                    )
                    for _sc_e, _rc_e, _pd_list_e in _esd_groups.values():
                        if not _pd_list_e:
                            continue
                        _rc_keys_e = frozenset(_rc_e.keys())
                        _sb_ck_e = (id(_sc_e), tuple(int(_p.id) for _p in _pd_list_e), _rc_keys_e, _act_sig_e)
                        _sb_e = _esd_vm_cache.get(_sb_ck_e)
                        if _sb_e is None and _sb_ck_e not in _esd_vm_cache:
                            _sb_e = compile_shared_scalar_batch_to_vm(
                                [(_pd_e.expr, _pd_e.owner_node or _pd_e.scope_node or doc.root) for _pd_e in _pd_list_e],
                                doc,
                                scalar_res_keys=_rc_keys_e,
                                active_id_to_idx=_act_id_to_idx,
                                active_name_to_idx=_act_name_to_idx,
                                allow_callbacks=False,
                            )
                            if len(_esd_vm_cache) < 256:
                                _esd_vm_cache[_sb_ck_e] = _sb_e
                        if _sb_e is None or not _sb_e.orig_to_term:
                            continue
                        _bp_e = np.empty(len(_sb_e.base_prm_specs), dtype=np.float64)
                        _slot_e: dict[int, int] = {}
                        for _sl_i, (_pid_s, _pnm_s, _alw_s, _ini_s, _act_s) in enumerate(_sb_e.base_prm_specs):
                            if 0 <= _act_s < _n_act_cov:
                                _bp_e[_sl_i] = float(theta[_act_s])
                                _slot_e[_act_s] = _sl_i
                            elif _act_s >= _n_act_cov:
                                if _pid_s in id_values:
                                    _bp_e[_sl_i] = float(id_values[_pid_s])
                                else:
                                    _pd_s = _sb_e.base_pdefs[_sl_i] if _sl_i < len(_sb_e.base_pdefs) else None
                                    _bp_e[_sl_i] = float(_pd_s.initial_value) if _pd_s is not None else _ini_s
                                _slot_e[_act_s] = _sl_i
                            elif _pid_s in id_values:
                                _bp_e[_sl_i] = float(id_values[_pid_s])
                            elif _alw_s and _pnm_s in _extra_st_vm:
                                _bp_e[_sl_i] = float(_extra_st_vm[_pnm_s])
                            else:
                                _pd_s = _sb_e.base_pdefs[_sl_i] if _sl_i < len(_sb_e.base_pdefs) else None
                                _bp_e[_sl_i] = float(_pd_s.initial_value) if _pd_s is not None else _ini_s
                        _rs_e = np.array([float(_rc_e.get(_kr, 0.0)) for _kdr, _kr in _sb_e.res_scalar_specs], dtype=np.float64)
                        _dep_map_e: dict[int, list[int]] = {}
                        for _ti_e, _dset_e in enumerate(_sb_e.term_dep_active):
                            for _jd_e in _dset_e:
                                _dep_map_e.setdefault(_jd_e, []).append(_ti_e)
                        _n_terms_e = len(_sb_e.term_to_orig)
                        _g_terms_e: list[dict[int, float]] = [{} for _ in range(_n_terms_e)]
                        _ok_terms_e = np.ones(_n_terms_e, dtype=bool)
                        for _jd_e, _tl_e in _dep_map_e.items():
                            _sl_seed = _slot_e.get(_jd_e, -1)
                            if _sl_seed < 0:
                                for _ti_e in _tl_e:
                                    _ok_terms_e[_ti_e] = False
                                continue
                            _t_arr_e = np.asarray(_tl_e, dtype=np.int32)
                            _dx_arr_e = np.empty(len(_tl_e), dtype=np.float64)
                            _ok_arr_e = np.empty(len(_tl_e), dtype=np.int8)
                            _call_ok = _vm_esd.eval_dual_terms_shared(
                                _sb_e.program, _sb_e.pc_starts, _sb_e.pc_ends, _sb_e.max_locs,
                                _bp_e, _sl_seed, _t_arr_e, _rs_e, _dx_arr_e, _ok_arr_e,
                            )
                            if not _call_ok:
                                for _ti_e in _tl_e:
                                    _ok_terms_e[_ti_e] = False
                                continue
                            for _kr_i, _ti_e in enumerate(_tl_e):
                                _dv_e = float(_dx_arr_e[_kr_i])
                                if _ok_arr_e[_kr_i] == 0 or not math.isfinite(_dv_e):
                                    _ok_terms_e[_ti_e] = False
                                elif _dv_e != 0.0:
                                    _g_terms_e[_ti_e][_jd_e] = _dv_e
                        for _orig_i_e, _ti_e in _sb_e.orig_to_term.items():
                            if _ok_terms_e[_ti_e]:
                                _gd_e = _g_terms_e[_ti_e]
                                _v_e = 0.0
                                if _gd_e:
                                    _act_keys = [_k for _k in _gd_e if _k < _n_act_cov]
                                    if len(_act_keys) == 1:
                                        _j0 = _act_keys[0]
                                        _g0 = _gd_e[_j0]
                                        _v_e += _g0 * _g0 * float(_cov_vm[_j0, _j0])
                                    elif len(_act_keys) > 1:
                                        _j_idx = np.asarray(_act_keys, dtype=np.intp)
                                        _g_sub = np.array([_gd_e[_k] for _k in _act_keys], dtype=np.float64)
                                        _v_e += float(_g_sub @ _cov_vm[np.ix_(_j_idx, _j_idx)] @ _g_sub)
                                    for _k, _gv in _gd_e.items():
                                        if _k >= _n_act_cov:
                                            _v_e += _gv * _gv * _pwe_var_map.get(_k, 0.0)
                                vm_dep_esds[_pd_list_e[_orig_i_e].id] = math.sqrt(max(0.0, _v_e))
                        _val_arr_e = np.empty(_n_terms_e, dtype=np.float64)
                        if _vm_esd.eval_terms_shared(
                            _sb_e.program, _sb_e.pc_starts, _sb_e.pc_ends, _sb_e.max_locs,
                            _bp_e, _rs_e, _val_arr_e,
                        ):
                            for _orig_i_e, _ti_e in _sb_e.orig_to_term.items():
                                _pd_v_e = _pd_list_e[_orig_i_e]
                                _vv_e = float(_val_arr_e[_ti_e])
                                if math.isfinite(_vv_e):
                                    vm_dep_vals[_pd_v_e.id] = _vv_e
            except Exception:
                vm_dep_esds.clear()
                vm_dep_vals.clear()
        for pdef in doc.params.all_params:
            if pdef.id in params_out:
                continue
            scope = pdef.owner_node or pdef.scope_node or doc.root

            def _get_pop_ctx() -> EvalContext:
                if callable(resolve_env):
                    _sc_id_pop = id(scope)
                    _env_cached_pop = _env_by_scope_pop.get(_sc_id_pop)
                    if _env_cached_pop is None:
                        _env_cached_pop = resolve_env(scope)
                        _env_by_scope_pop[_sc_id_pop] = _env_cached_pop
                    eff_x_range, eff_yobs_dx_cb, eff_lam_a = _env_cached_pop
                else:
                    eff_x_range = problem.x_range
                    eff_yobs_dx_cb = getattr(problem, "_yobs_dx_cb", None)
                    eff_lam_a = None

                str_cell_res = _get_str_cell_reserved(scope, eff_x_range=eff_x_range, eff_yobs_dx_cb=eff_yobs_dx_cb, eff_lam_a=eff_lam_a)
                str_id_k = id(str_cell_res) if str_cell_res is not None else 0
                env_key = (eff_x_range, eff_lam_a, str_id_k)
                ctx_cache_key = (id(scope), env_key)
                ctx_hit = ctx_cache.get(ctx_cache_key)
                if ctx_hit is not None:
                    return ctx_hit
                res_ctx: dict[str, float] = dict(getattr(problem, "default_reserved", {}) or {})
                res_ctx.setdefault("Peak_Calculation_Step", 0.01)
                if eff_x_range is not None:
                    res_ctx.setdefault("X1", float(eff_x_range[0]))
                    res_ctx.setdefault("X2", float(eff_x_range[1]))
                if eff_lam_a is not None:
                    res_ctx.setdefault("Lam", float(eff_lam_a))
                if str_cell_res:
                    for lp_k, lp_v in str_cell_res.items():
                        res_ctx.setdefault(lp_k, lp_v)

                cbs_ctx: dict[str, Any] = dict(getattr(problem, "callbacks", {}) or {})
                if err_cb is not None:
                    cbs_ctx["Error"] = err_cb
                if eff_yobs_dx_cb is not None:
                    cbs_ctx.setdefault("Yobs_dx_at", eff_yobs_dx_cb)

                pop_eval_cache = pop_eval_caches.setdefault(env_key, {})
                ctx_new = build_scoped_eval_context(
                    doc,
                    id_values,
                    name_overrides=name_overrides or None,
                    scope_node=scope,
                    param_esds=name_esds,
                    id_esds=id_esds,
                    reserved=res_ctx,
                    callbacks=cbs_ctx or None,
                    eval_cache=pop_eval_cache,
                    shared_eval_cache=False,
                )
                setattr(ctx_new, "_solver_param_names", param_names)
                setattr(ctx_new, "_solver_param_ids", param_ids)
                ctx_cache[ctx_cache_key] = ctx_new
                return ctx_new

            val = float(pdef.initial_value)
            if pdef.expr is not None:
                cached_rs_v = restraint_param_vals.get(pdef.id)
                if cached_rs_v is None:
                    cached_rs_v = restraint_expr_vals.get(id(pdef.expr))
                if cached_rs_v is not None:
                    val = cached_rs_v if math.isfinite(cached_rs_v) else float(pdef.initial_value)
                elif pdef.id in vm_dep_vals:
                    val = vm_dep_vals[pdef.id]
                else:
                    try:
                        raw = pdef.expr.eval(_get_pop_ctx())
                        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                            val = float(raw)
                            if not math.isfinite(val):
                                val = float(pdef.initial_value)
                    except ExprEvalError:
                        val = float(pdef.initial_value)
            else:
                if pdef.id in unref_val_by_id:
                    val = unref_val_by_id[pdef.id]

            dep_esd: float | None = pdef.esd
            is_err_expr = isinstance(pdef.expr, CallNode) and pdef.expr.func in ("Error", "Get_Prm_Error")
            if pdef.is_equation and pdef.expr is not None and cov_matrix is not None and not pdef.is_anonymous and not is_err_expr:
                if pdef.id in vm_dep_esds:
                    dep_esd = vm_dep_esds[pdef.id]
                    if dep_esd == 0.0 and pdef.esd is not None:
                        dep_esd = pdef.esd
                else:
                    # Skip ESD propagation if equation is itself Error(...)
                    try:
                        from crystra.solver.errors_svd import propagate_expr_esd

                        dep_esd = propagate_expr_esd(
                            pdef.expr,
                            cov_matrix,
                            param_names,
                            param_ids,  # type: ignore[arg-type]
                            _get_pop_ctx(),
                            doc=doc,
                            scope_node=scope,
                            sens_cache=sym_sens_cache,
                            root_pdef_id=pdef.id,
                        )
                        if dep_esd == 0.0 and pdef.esd is not None:
                            dep_esd = pdef.esd
                    except Exception:
                        dep_esd = pdef.esd

            pr_dep = ParamResult(
                name=pdef.name,
                value=val,
                esd=dep_esd,
                refined=False,
                param_id=pdef.id,
            )
            params_out[pdef.id] = pr_dep
            if not pdef.is_anonymous and not pdef.is_local:
                params_out.setdefault(pdef.name, pr_dep)
            if dep_esd is not None:
                esds_out[pdef.id] = float(dep_esd)
                if not pdef.is_anonymous and not pdef.is_local:
                    esds_out.setdefault(pdef.name, float(dep_esd))

    return params_out, esds_out, limits_out


def run_lm(
    problem: OptimizationProblem,
    config: SolverConfig | None = None,
    *,
    on_iteration: IterationCallback | None = None,
    initial_theta: np.ndarray | None = None,
    cycle_idx: int = 0,
    manage_cycles: bool = True,
    compute_errors: bool = True,
    populate_params: bool = True,
    rng: random.Random | None = None,
    initial_eval: tuple[np.ndarray, np.ndarray, ObjectiveStats] | None = None,
    pre_cached_data: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] | None = None,
    initial_lam: float | None = None,
) -> SolveResult:
    """Run damped Levenberg-Marquardt / Gauss-Newton optimization on `problem`."""
    cfg = config if config is not None else problem.config
    cfg.validate()

    p = problem.n_params
    theta = (
        np.asarray(initial_theta, dtype=np.float64).copy()
        if initial_theta is not None
        else problem.initial_theta()
    )

    if pre_cached_data is not None:
        y_obs_cached, bkg_cached, weights_cached = pre_cached_data
    else:
        y_obs_cached = np.asarray(problem.eval_yobs(), dtype=np.float64) if problem.eval_yobs is not None else None
        bkg_cached = np.asarray(problem.eval_bkg(), dtype=np.float64) if problem.eval_bkg is not None else None
        if cfg.only_penalties:
            weights_cached = np.zeros(0, dtype=np.float64)
        elif cfg.recal_weighting_on_iter and problem.eval_weights_for_theta is not None:
            weights_cached = None
        else:
            weights_cached = np.asarray(problem.eval_weights(), dtype=np.float64)

    if (
        weights_cached is not None
        and not cfg.only_penalties
        and (
            problem.eval_restraints is not None
            or problem.eval_penalties is not None
            or problem.eval_penalty_scalars is not None
            or not cfg.recal_weighting_on_iter
            or problem.eval_weights_for_theta is None
        )
    ):
        _cached_pc = getattr(problem, "_cached_fit_static_ref", None)
        if _cached_pc is not None and _cached_pc[0] is y_obs_cached and _cached_pc[1] is weights_cached and _cached_pc[2] is bkg_cached:
            _pc_data = _cached_pc[3]
        else:
            from crystra.solver.problem import _precompute_fit_stats_static

            _pc_data = _precompute_fit_stats_static(y_obs_cached, weights_cached, bkg_cached)
            problem._cached_fit_static_ref = (y_obs_cached, weights_cached, bkg_cached, _pc_data)  # type: ignore[attr-defined]
        problem._active_fit_stats_precomp = (  # type: ignore[attr-defined]
            y_obs_cached,
            weights_cached,
            bkg_cached,
            _pc_data,
        )
    else:
        problem._active_fit_stats_precomp = None  # type: ignore[attr-defined]

    try:
        if initial_eval is not None:
            r_cur, w_cur, stats_cur = initial_eval
        else:
            r_cur, w_cur, stats_cur = _evaluate_objective(
                problem,
                cfg,
                theta,
                weights_cached=weights_cached,
                y_obs_cached=y_obs_cached,
                bkg_cached=bkg_cached,
            )
    except SolverCancelled:
        problem._active_fit_stats_precomp = None  # type: ignore[attr-defined]
        params_out, esds_out, limits_out = _populate_params_and_equations(
            problem,
            theta,
            None,
            None,
            {},
            iters_run=0,
            no_limit_warnings=cfg.no_limit_warnings,
        )
        return SolveResult(
            theta=theta,
            esds=esds_out,
            params=params_out,
            limits=limits_out,
            converged=False,
            stop_reason="cancelled",
            iters_run=0,
            cycles_run=1,
            limit_hits={},
            callbacks=dict(problem.callbacks),
        )
    if cfg.recal_weighting_on_iter and problem.eval_weights_for_theta is not None and not cfg.only_penalties:
        from crystra.solver.problem import _precompute_fit_stats_static

        weights_cached = w_cur
        problem._active_fit_stats_precomp = (  # type: ignore[attr-defined]
            y_obs_cached,
            weights_cached,
            bkg_cached,
            _precompute_fit_stats_static(y_obs_cached, weights_cached, bkg_cached),
        )

    # iters == 0 or n_params == 0: forward evaluation only without modifying starting values
    if cfg.iters == 0 or p == 0:
        stop_reason = "iters_zero" if cfg.iters == 0 else "no_refined_params"
        params_out, esds_out, limits_out = _populate_params_and_equations(
            problem,
            theta,
            None,
            None,
            {},
            iters_run=0,
            no_limit_warnings=cfg.no_limit_warnings,
        )
        return SolveResult(
            theta=theta,
            esds=esds_out,
            params=params_out,
            limits=limits_out,
            chi2=stats_cur.chi2_total,
            chi2_data=stats_cur.chi2_data,
            r_wp=stats_cur.r_wp,
            r_p=stats_cur.r_p,
            r_exp=stats_cur.r_exp,
            gof=stats_cur.gof,
            r_wp_dash=stats_cur.r_wp_dash,
            r_p_dash=stats_cur.r_p_dash,
            r_exp_dash=stats_cur.r_exp_dash,
            weighted_dw=stats_cur.weighted_dw,
            converged=(p == 0 and cfg.iters > 0),
            stop_reason=stop_reason,
            iters_run=0,
            cycles_run=1,
            limit_hits={},
            rwp_history=[stats_cur.r_wp],
            callbacks=dict(problem.callbacks),
        )

    local_rng = rng if rng is not None else random.Random(12345 if cfg.seed is None else cfg.seed)
    lam = (
        max(float(initial_lam), 1e-12)
        if initial_lam is not None
        else (max(float(cfg.marquardt_constant), 1e-12) if cfg.marquardt_constant > 0.0 else 0.0)
    )

    best_chi2 = stats_cur.chi2_total
    best_chi2_theta = theta.copy()
    best_rwp = stats_cur.r_wp
    best_rwp_theta = theta.copy()

    history: list[IterationSnapshot] = []
    prm_history: list[dict[str, Any]] = []
    rwp_history: list[float] = [stats_cur.r_wp]

    a_approx: np.ndarray | None = None
    prev_grad_approx: np.ndarray | None = None
    prev_accepted_delta: np.ndarray | None = None
    min_g_norm_cycle: float = float("inf")
    a_matrix_report: dict[str, Any] | None = None
    last_a_dense: np.ndarray | None = None
    kp_final: tuple[np.ndarray, float] | None = None
    best_chi2_kp: tuple[np.ndarray, float] | None = None
    best_rwp_kp: tuple[np.ndarray, float] | None = None
    pending_voc_best_check = False
    _cached_act_pen_idx: np.ndarray | None = None
    _cached_h_act_unscaled_psd: np.ndarray | None = None
    _cached_act_pen_it: int = -1
    _cached_act_pen_gnorm: float = 0.0

    def _apply_voc_and_restart() -> None:
        nonlocal theta, r_cur, w_cur, stats_cur
        nonlocal best_chi2, best_chi2_theta, best_chi2_kp
        nonlocal best_rwp, best_rwp_theta, best_rwp_kp
        nonlocal lam, a_approx, prev_grad_approx, prev_accepted_delta
        nonlocal cur_cycle, cycles_run, cycle_iter, pending_voc_best_check
        nonlocal _cached_act_pen_idx, _cached_h_act_unscaled_psd, _cached_act_pen_it, _cached_act_pen_gnorm

        _cached_act_pen_idx = None
        _cached_h_act_unscaled_psd = None
        _cached_act_pen_it = -1
        _cached_act_pen_gnorm = 0.0
        theta = problem.apply_val_on_continue(theta, reserved=reserved_ctx, rng=local_rng, rand_xyz=cfg.rand_xyz)
        r_cur, w_cur, stats_cur = _evaluate_objective(
            problem,
            cfg,
            theta,
            weights_cached=weights_cached,
            y_obs_cached=y_obs_cached,
            bkg_cached=bkg_cached,
        )
        if cfg.only_penalties or problem.eval_chi2_override is not None:
            if stats_cur.chi2_total < best_chi2 or (
                cfg.only_penalties and 0.0 <= stats_cur.chi2_total <= 1e-28 and stats_cur.chi2_total <= best_chi2
            ):
                best_chi2 = stats_cur.chi2_total
                best_chi2_theta = theta.copy()
                best_chi2_kp = None
            if stats_cur.r_wp < best_rwp:
                best_rwp = stats_cur.r_wp
                best_rwp_theta = theta.copy()
                best_rwp_kp = None
            pending_voc_best_check = False
        else:
            pending_voc_best_check = True
        lam = max(float(cfg.marquardt_constant), 1e-6)
        a_approx = None
        prev_grad_approx = None
        prev_accepted_delta = None
        min_g_norm_cycle = float("inf")
        cur_cycle += 1
        cycles_run += 1
        cycle_iter = 0

    converged = False
    stop_reason = "max_iters"
    iters_run = 0
    cur_cycle = int(cycle_idx)
    cycles_run = 1
    cycle_iter = 0
    last_exact_jac: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    max_iters = (
        max(int(cfg.iters), 1000)
        if (cfg.interactive_continue and cfg.continue_after_convergence and not cfg.iters_explicit)
        else int(cfg.iters)
    )
    prev_bound_state: np.ndarray | None = None
    _bounds_are_static = bool(getattr(problem, "_all_bounds_static_ok", False))
    if not _bounds_are_static and p > 0:
        _init_rc = {
            "Iter": 0.0,
            "Cycle": float(cur_cycle),
            "Cycle_Iter": 0.0,
            "r_wp": stats_cur.r_wp,
            "r_p": stats_cur.r_p,
            "r_exp": stats_cur.r_exp,
            "gof": stats_cur.gof,
        }
        problem.refresh_dynamic_bounds(theta, _init_rc)
        if all(getattr(s, "_static_bounds_done", False) for s in problem.params):
            _bounds_are_static = True
            problem._all_bounds_static_ok = True  # type: ignore[attr-defined]

    j0: np.ndarray | None = None
    _j_ref_b: np.ndarray | None = None

    for it in range(1, max_iters + 1):
        if problem.should_stop is not None and problem.should_stop():
            converged = False
            stop_reason = "cancelled"
            break
        cycle_iter += 1
        reserved_ctx = {
            "Iter": float(it),
            "Cycle": float(cur_cycle),
            "Cycle_Iter": float(cycle_iter),
            "r_wp": stats_cur.r_wp,
            "r_p": stats_cur.r_p,
            "r_exp": stats_cur.r_exp,
            "gof": stats_cur.gof,
        }
        if not _bounds_are_static:
            problem.refresh_dynamic_bounds(theta, reserved_ctx)

        # Check exact zero chi2 in only_penalties mode (ignore negative penalty values)
        if cfg.only_penalties and 0.0 <= stats_cur.chi2_total <= 1e-28:
            if stats_cur.chi2_total < best_chi2 or (
                pending_voc_best_check and stats_cur.chi2_total <= best_chi2
            ):
                best_chi2 = stats_cur.chi2_total
                best_chi2_theta = theta.copy()
                best_chi2_kp = None
            if stats_cur.r_wp < best_rwp:
                best_rwp = stats_cur.r_wp
                best_rwp_theta = theta.copy()
                best_rwp_kp = None
            pending_voc_best_check = False
            converged = True
            stop_reason = "chi2_zero"
            break

        # Compute Jacobian and normal-equation components
        use_approx_a = False
        exact_reset_this_iter = False
        use_exact_pen_hess = False
        reset_period = 0
        a_rest: np.ndarray | None = None
        if problem.eval_chi2_override is not None:
            # Scalar chi2 override: FD gradient + BFGS Hessian
            j_eff = np.zeros((0, p), dtype=np.float64)
            r_eff = np.zeros(0, dtype=np.float64)
            c0 = stats_cur.chi2_total
            g_total = np.zeros(p, dtype=np.float64)
            h_diag = np.ones(p, dtype=np.float64)
            for j, spec in enumerate(problem.params):
                h = max(spec.del_step, 1e-5 * max(1.0, abs(float(theta[j]))))
                th_p = theta.copy()
                th_m = theta.copy()
                th_p[j] += h
                th_m[j] -= h
                cp = float(problem.eval_chi2_override(th_p))
                cm = float(problem.eval_chi2_override(th_m))
                g_total[j] = 0.5 * (cp - cm) / (2.0 * h)
                h_diag[j] = max(1e-6, 0.5 * (cp - 2.0 * c0 + cm) / (h * h))
            if a_approx is None:
                a_approx = np.diag(h_diag)
            elif prev_grad_approx is not None and prev_accepted_delta is not None:
                a_approx = bfgs_update_a(a_approx, prev_accepted_delta, g_total - prev_grad_approx)
            a_mat_cur: np.ndarray | sp_sparse.spmatrix | None = a_approx
            prev_grad_approx = g_total.copy()
        else:
            a0_unpruned_native: np.ndarray | None = None
            a_base_pre: Any = None
            rep_pre: dict[str, Any] | None = None
            native_solver_lm: Any = None
            use_chunked_ne = False
            if cfg.only_penalties:
                j_eff = np.zeros((0, p), dtype=np.float64)
                r_eff = np.zeros(0, dtype=np.float64)
                a0_diag = np.zeros(p, dtype=np.float64)
                g0 = np.zeros(p, dtype=np.float64)
            else:
                use_approx_a_pre = bool(cfg.approximate_a or (cfg.only_penalties and not cfg.no_normal_equations))
                has_data_or_rest_pre = bool(r_cur.size > 0 or problem.eval_restraints is not None)
                reset_period_pre = 6 if has_data_or_rest_pre else max(25, 3 * p)
                need_pruning_or_sparse = bool(
                    cfg.a_matrix_element_tol > 0.0
                    or cfg.a_matrix_memory_mb is not None
                    or cfg.percent_zeros_before_sparse_a < 100.0
                )
                skip_native_assemble = bool(
                    use_approx_a_pre and a_approx is not None and (it % reset_period_pre != 0)
                )
                _had_big_jac = (
                    (j0 is not None and j0.nbytes > 256 * 1024 * 1024)
                    or (_j_ref_b is not None and _j_ref_b.nbytes > 256 * 1024 * 1024)
                    or (
                        not skip_native_assemble
                        and last_exact_jac is not None
                        and last_exact_jac[1].nbytes > 256 * 1024 * 1024
                    )
                )
                if not skip_native_assemble:
                    last_exact_jac = None
                _j_ref_b = None
                j0 = None
                if _had_big_jac:
                    gc.collect()
                j_eff = np.zeros((0, p), dtype=np.float64)
                r_eff = np.zeros(0, dtype=np.float64)
                native_solver_lm = _get_native_solver()
                use_chunked_ne = bool(
                    problem.eval_normal_eqs is not None
                    and not cfg.no_normal_equations
                    and not cfg.only_penalties
                    and r_cur.size > 0
                    and p > 0
                    and (
                        (cfg.conserve_memory and r_cur.size * p * 8 > 32 * 1024 * 1024)
                        or (r_cur.size * p * 8 > 512 * 1024 * 1024)
                    )
                )
                _pre_a_fresh_ne: np.ndarray | None = None
                if use_chunked_ne:
                    try:
                        if skip_native_assemble:
                            _need_diag_ne = bool(
                                problem.eval_restraints is not None
                                or problem.eval_penalties is not None
                                or problem.eval_penalty_scalars is not None
                            )
                            _can_refresh_poor_pre = bool(
                                has_data_or_rest_pre
                                and not cfg.only_penalties
                                and prev_grad_approx is not None
                                and prev_accepted_delta is not None
                                and (p > 128 or r_cur.size * p > 1_500_000)
                                and p * p * 8 <= 256 * 1024 * 1024
                            )
                            _pre_a_fresh_ne, g0, a0_diag = problem.eval_normal_eqs(
                                theta,
                                w_cur,
                                r_cur,
                                need_a=_can_refresh_poor_pre,
                                need_g=True,
                                need_diag=_need_diag_ne,
                            )
                        else:
                            a0_unpruned_native, g0, a0_diag = problem.eval_normal_eqs(
                                theta,
                                w_cur,
                                r_cur,
                                need_a=True,
                                need_g=True,
                                need_diag=True,
                            )
                            if (use_approx_a_pre or need_pruning_or_sparse) and a0_unpruned_native is not None:
                                if cfg.a_matrix_element_tol > 0.0 and p > 1:
                                    a_work_ne = a0_unpruned_native.copy()
                                    diag_ne = np.abs(np.diag(a_work_ne))
                                    denom_ne = np.sqrt(np.outer(diag_ne, diag_ne))
                                    off_diag_ne = ~np.eye(p, dtype=bool)
                                    prune_ne = off_diag_ne & (
                                        (denom_ne <= 0.0)
                                        | (np.abs(a_work_ne) < (float(cfg.a_matrix_element_tol) * denom_ne))
                                    )
                                    a_work_ne[prune_ne] = 0.0
                                    a_work_ne = 0.5 * (a_work_ne + a_work_ne.T)
                                    a0_unpruned_native = None
                                else:
                                    a_work_ne = a0_unpruned_native
                                nz_ne = int(np.count_nonzero(a_work_ne))
                                tot_ne = max(1, p * p)
                                pz_ne = 100.0 * (tot_ne - nz_ne) / tot_ne
                                pnz_ne = 100.0 - pz_ne
                                is_sp_ne = bool(pz_ne >= cfg.percent_zeros_before_sparse_a and p > 0)
                                if is_sp_ne:
                                    if native_solver_lm is not None:
                                        a_base_pre = _dense_to_native_csc(a_work_ne, dense_backing=a_work_ne)
                                    else:
                                        from scipy import sparse as sp_sparse

                                        a_base_pre = sp_sparse.csc_matrix(a_work_ne)
                                else:
                                    a_base_pre = a_work_ne
                                if cfg.a_matrix_memory_mb is not None and cfg.a_matrix_memory_mb > 0.0:
                                    mem_bytes_pre = max(8 * p, int(cfg.a_matrix_memory_mb * 1024.0 * 1024.0))
                                    block_rows_pre = max(1, min(r_cur.size, mem_bytes_pre // (8 * max(p, 1))))
                                else:
                                    block_rows_pre = r_cur.size
                                rep_pre = {
                                    "shape": (p, p),
                                    "nonzero_count": nz_ne,
                                    "total_count": int(p * p),
                                    "percent_zeros": float(pz_ne),
                                    "percent_nonzero": float(pnz_ne),
                                    "is_sparse": is_sp_ne,
                                    "block_rows": int(block_rows_pre),
                                    "report_text": f"Non-zero elements in A matrix {float(pnz_ne):.3f}%",
                                }
                    except SolverCancelled:
                        converged = False
                        stop_reason = "cancelled"
                        break
                else:
                    try:
                        j0 = problem.compute_jacobian(theta, r0=r_cur)
                        _keep_last_jac_iter = bool(
                            (cfg.approximate_a and j0.nbytes <= 256 * 1024 * 1024)
                            or (cfg.randomize_on_errors and j0.nbytes <= 32 * 1024 * 1024)
                            or (
                                compute_errors
                                and (
                                    cfg.do_errors
                                    or cfg.c_matrix_normalized
                                    or cfg.c_matrix
                                    or cfg.a_matrix
                                    or cfg.a_matrix_normalized
                                )
                            )
                        )
                        if _keep_last_jac_iter:
                            last_exact_jac = (theta.copy(), j0, r_cur.copy())
                    except SolverCancelled:
                        converged = False
                        stop_reason = "cancelled"
                        break
                    if (
                        native_solver_lm is not None
                        and not cfg.no_normal_equations
                        and not skip_native_assemble
                        and p > 0
                        and r_cur.size > 0
                        and (
                            r_cur.size * p >= 8_000_000
                            or (p >= 256 and r_cur.size * p >= 2_000_000)
                            or (
                                not use_approx_a_pre
                                and (p > 128 or r_cur.size * p > 1_500_000)
                            )
                        )
                    ):
                        if use_approx_a_pre or need_pruning_or_sparse:
                            mem_lim = float(cfg.a_matrix_memory_mb) if cfg.a_matrix_memory_mb is not None else -1.0
                            (
                                a_dense_pre,
                                g0,
                                a0_diag,
                                is_sp_pre,
                                csc_d_pre,
                                csc_i_pre,
                                csc_p_pre,
                                nz_pre,
                                pz_pre,
                                pnz_pre,
                            ) = native_solver_lm.assemble_normal_eqs(
                                np.ascontiguousarray(j0, dtype=np.float64),
                                np.ascontiguousarray(r_cur, dtype=np.float64),
                                np.ascontiguousarray(w_cur, dtype=np.float64),
                                float(cfg.a_matrix_element_tol),
                                float(cfg.percent_zeros_before_sparse_a),
                                bool(use_approx_a_pre),
                                mem_lim,
                                False,
                            )
                            if cfg.a_matrix_element_tol == 0.0:
                                a0_unpruned_native = a_dense_pre
                            if is_sp_pre:
                                a_base_pre = _NativeCscView(
                                    csc_d_pre,
                                    csc_i_pre,
                                    csc_p_pre,
                                    shape=(p, p),
                                    dense_backing=a0_unpruned_native,
                                )
                            else:
                                a_base_pre = a_dense_pre
                            if cfg.a_matrix_memory_mb is not None and cfg.a_matrix_memory_mb > 0.0:
                                mem_bytes_pre = max(8 * p, int(cfg.a_matrix_memory_mb * 1024.0 * 1024.0))
                                block_rows_pre = max(1, min(r_cur.size, mem_bytes_pre // (8 * max(p, 1))))
                            else:
                                block_rows_pre = r_cur.size
                            rep_pre = {
                                "shape": (p, p),
                                "nonzero_count": int(nz_pre),
                                "total_count": int(p * p),
                                "percent_zeros": float(pz_pre),
                                "percent_nonzero": float(pnz_pre),
                                "is_sparse": bool(is_sp_pre),
                                "block_rows": int(block_rows_pre),
                                "report_text": f"Non-zero elements in A matrix {float(pnz_pre):.3f}%",
                            }
                        else:
                            a0_unpruned_native, g0, a0_diag, *_ = native_solver_lm.assemble_normal_eqs(
                                np.ascontiguousarray(j0, dtype=np.float64),
                                np.ascontiguousarray(r_cur, dtype=np.float64),
                                np.ascontiguousarray(w_cur, dtype=np.float64),
                                0.0,
                                100.0,
                                False,
                                -1.0,
                                True,
                            )
                        j_eff = np.zeros((0, p), dtype=np.float64)
                        r_eff = np.zeros(0, dtype=np.float64)
                    elif skip_native_assemble and not cfg.no_normal_equations:
                        w_safe = np.where(np.isfinite(w_cur) & (w_cur > 0.0), w_cur, 0.0)
                        g0 = j0.T @ (w_safe * r_cur)
                        if (
                            problem.eval_restraints is not None
                            or problem.eval_penalties is not None
                            or problem.eval_penalty_scalars is not None
                        ):
                            a0_diag = np.einsum("i,ij,ij->j", w_safe, j0, j0)
                        else:
                            a0_diag = np.zeros(p, dtype=np.float64)
                        j_eff = np.zeros((0, p), dtype=np.float64)
                        r_eff = np.zeros(0, dtype=np.float64)
                    else:
                        w_safe = np.where(np.isfinite(w_cur) & (w_cur > 0.0), w_cur, 0.0)
                        w_sqrt = np.sqrt(w_safe)
                        j_eff = w_sqrt[:, None] * j0
                        r_eff = w_sqrt * r_cur
                        a0_diag = np.einsum("ij,ij->j", j_eff, j_eff)
                        g0 = j_eff.T @ r_eff

            _need_pen_hess_cur = not (
                cfg.only_penalties
                and not cfg.no_normal_equations
                and not cfg.approximate_a
                and not getattr(problem, "prefer_bfgs_pen_hess", False)
                and j_eff.shape[0] == 0
                and 0 < p <= 64
                and (problem.eval_penalty_scalars is not None or problem.eval_penalties is not None)
            )
            _pc2, _rc2, a_rest, g_rest, a_pen_diag, g_pen, kp_cur = _eval_penalties_and_restraints(
                problem,
                cfg,
                theta,
                fit_stats_hint=stats_cur,
                need_derivs=True,
                need_pen_hess=_need_pen_hess_cur,
                need_grs_hess=not bool(getattr(cfg, "skip_pen_hess_act", False)),
                a0_diag=a0_diag,
                g0=g0,
            )
            kp_final = kp_cur
            g_total = g0 + g_rest + g_pen
            if not problem.eval_chi2_override:
                if (
                    problem.eval_restraints is not None
                    or problem.eval_penalties is not None
                    or problem.eval_penalty_scalars is not None
                ):
                    # Re-baseline current chi2 with consistent K_P and K_R for step acceptance comparison
                    _, _, stats_cur = _evaluate_objective(
                        problem,
                        cfg,
                        theta,
                        weights_cached=weights_cached,
                        y_obs_cached=y_obs_cached,
                        bkg_cached=bkg_cached,
                        kp_override=kp_cur,
                        fit_stats_hint=stats_cur,
                    )
                if best_chi2_kp is None or (pending_voc_best_check and stats_cur.chi2_total < best_chi2):
                    best_chi2 = stats_cur.chi2_total
                    best_chi2_theta = theta.copy()
                    best_chi2_kp = kp_cur
                if best_rwp_kp is None or (pending_voc_best_check and stats_cur.r_wp < best_rwp):
                    best_rwp = stats_cur.r_wp
                    best_rwp_theta = theta.copy()
                    best_rwp_kp = kp_cur
                pending_voc_best_check = False

            has_data_or_rest = bool(
                (not cfg.only_penalties and r_cur.size > 0)
                or (a_rest is not None and np.any(a_rest != 0.0))
            )
            if (
                has_data_or_rest
                and not cfg.only_penalties
                and not cfg.no_normal_equations
                and problem.eval_chi2_override is None
                and (problem.eval_penalty_scalars is not None or problem.eval_penalties is not None)
                and p > 0
            ):
                act_pen = np.where((g_pen != 0.0) | (a_pen_diag != 0.0))[0]
                kp_vec_0 = np.asarray(kp_cur[0], dtype=np.float64)
                if (
                    2 <= act_pen.size <= 64
                    and not getattr(problem, "prefer_bfgs_pen_hess", False)
                    and not getattr(cfg, "skip_pen_hess_act", False)
                    and kp_vec_0.shape == (p,)
                ):
                    k_act = int(act_pen.size)
                    g_act_norm = float(np.linalg.norm(g_pen[act_pen]))
                    need_recompute_act = (
                        _cached_h_act_unscaled_psd is None
                        or _cached_act_pen_idx is None
                        or not np.array_equal(act_pen, _cached_act_pen_idx)
                        or (it - _cached_act_pen_it) >= 4
                        or g_act_norm > 2.5 * max(_cached_act_pen_gnorm, 1e-12)
                    )
                    if need_recompute_act:
                        steps_act = np.array(
                            [max(1e-5 * max(1.0, abs(float(theta[j_h]))), float(problem.params[j_h].del_step)) for j_h in act_pen],
                            dtype=np.float64,
                        )
                        h_act = problem.compute_penalty_hessian_act(theta, act_pen, steps_act)
                        evals_ha, evecs_ha = np.linalg.eigh(h_act)
                        _cached_h_act_unscaled_psd = (evecs_ha * np.maximum(evals_ha, 0.0)) @ evecs_ha.T
                        _cached_act_pen_idx = act_pen.copy()
                        _cached_act_pen_it = it
                        _cached_act_pen_gnorm = g_act_norm
                    w_pen_sc = float(cfg.penalties_weighting_k1) * float(kp_cur[1])
                    h_act_psd = _cached_h_act_unscaled_psd * w_pen_sc
                    if a_rest is None:
                        a_rest = np.zeros((p, p), dtype=np.float64)
                    else:
                        a_rest = a_rest.copy()
                    a_rest[np.ix_(act_pen, act_pen)] += h_act_psd
                    a_pen_diag = a_pen_diag.copy()
                    a_pen_diag[act_pen] = 0.0
            use_exact_pen_hess = bool(
                cfg.only_penalties
                and not cfg.no_normal_equations
                and not cfg.approximate_a
                and not getattr(problem, "prefer_bfgs_pen_hess", False)
                and j_eff.shape[0] == 0
                and 0 < p <= 64
                and (problem.eval_penalty_scalars is not None or problem.eval_penalties is not None)
            )
            use_approx_a = cfg.approximate_a or (cfg.only_penalties and not cfg.no_normal_equations)
            exact_reset_this_iter = False
            if cfg.no_normal_equations:
                a_mat_cur = None
            elif use_exact_pen_hess:
                _hess_period = max(4, p // 2) if p <= 24 else max(6, p // 4)
                if a_approx is None or (it % _hess_period == 0):
                    _, gp_0_exact, _ = problem.compute_penalty_terms(theta, need_hess=False)
                    h_fd_pen = np.zeros((p, p), dtype=np.float64)
                    for j_h in range(p):
                        step_h = 1e-5 * max(1.0, abs(float(theta[j_h])))
                        th_p = theta.copy()
                        th_p[j_h] += step_h
                        _, gp_p, _ = problem.compute_penalty_terms(th_p, need_hess=False)
                        h_fd_pen[:, j_h] = 0.5 * (gp_p - gp_0_exact) / step_h
                    w_pen_eff = float(cfg.penalties_weighting_k1) * kp_cur[0]
                    h_fd_pen = h_fd_pen * w_pen_eff[:, None]
                    h_fd_pen = 0.5 * (h_fd_pen + h_fd_pen.T)
                    if a_rest is not None and np.any(a_rest != 0.0):
                        h_fd_pen = h_fd_pen + a_rest
                    evals_h, evecs_h = np.linalg.eigh(h_fd_pen)
                    max_abs_ev_h = float(np.max(np.abs(evals_h))) if evals_h.size > 0 else 0.0
                    ev_floor = max(1e-4, 1e-5 * max_abs_ev_h)
                    # Guard negative-curvature/pole directions by preserving |lambda_i| floor
                    reg_evals = np.maximum(np.abs(evals_h), ev_floor)
                    if evals_h.size > 0 and float(np.min(evals_h)) < -ev_floor:
                        reg_evals = np.where(evals_h < 0.0, np.maximum(2.0 * np.abs(evals_h), ev_floor), reg_evals)
                    a_approx = (evecs_h * reg_evals) @ evecs_h.T
                elif prev_grad_approx is not None and prev_accepted_delta is not None:
                    a_approx = bfgs_update_a(a_approx, prev_accepted_delta, g_total - prev_grad_approx)
                a_mat_cur = a_approx
                prev_grad_approx = g_total.copy()
            elif use_approx_a:
                reset_period = 6 if has_data_or_rest else max(25, 3 * p)
                if a_approx is None or (it % reset_period == 0):
                    exact_reset_this_iter = True
                    if a_base_pre is not None and rep_pre is not None:
                        a_base, rep = a_base_pre, rep_pre
                    else:
                        a_base, rep = build_normal_matrix(
                            j_eff,
                            element_tol=cfg.a_matrix_element_tol,
                            percent_zeros_threshold=cfg.percent_zeros_before_sparse_a,
                            approximate_a=True,
                            memory_limit_mb=cfg.a_matrix_memory_mb,
                            native_csc_factory=_NativeCscView,
                        )
                    a_matrix_report = rep
                    if isinstance(a_base, _NativeCscView):
                        a_dense_b = a_base.toarray()
                    elif not isinstance(a_base, np.ndarray):
                        from scipy import sparse as sp_sparse

                        a_dense_b = a_base.toarray() if sp_sparse.issparse(a_base) else np.asarray(a_base, dtype=np.float64)
                    else:
                        a_dense_b = a_base
                    a_approx = a_dense_b + a_rest + np.diag(a_pen_diag)
                    if cfg.only_penalties and p > 0:
                        np.fill_diagonal(a_approx, np.maximum(np.diag(a_approx), 1e-6))
                elif prev_grad_approx is not None and prev_accepted_delta is not None:
                    _y_bfgs = g_total - prev_grad_approx
                    _did_refresh_poor = False
                    _j_ref_b = last_exact_jac[1] if last_exact_jac is not None else j0
                    if (
                        has_data_or_rest
                        and not cfg.only_penalties
                        and ((_j_ref_b is not None and _j_ref_b.shape[0] > 0) or use_chunked_ne)
                        and r_cur.size > 0
                        and (p > 128 or r_cur.size * p > 1_500_000)
                    ):
                        _d_sc_b = np.sqrt(np.maximum(np.abs(np.diag(a_approx)), 1e-30))
                        _s_wb = prev_accepted_delta * _d_sc_b
                        _y_wb = _y_bfgs / _d_sc_b
                        _as_wb = (a_approx @ prev_accepted_delta) / _d_sc_b
                        _sy_wb = float(np.dot(_s_wb, _y_wb))
                        _sn_wb = float(np.linalg.norm(_s_wb))
                        _yn_wb = float(np.linalg.norm(_y_wb))
                        _asn_wb = float(np.linalg.norm(_as_wb))
                        if (
                            _sn_wb > 1e-30
                            and _yn_wb > 1e-30
                            and (
                                _sy_wb <= 0.1 * _sn_wb * _yn_wb
                                or float(np.linalg.norm(_y_wb - _as_wb)) > 0.75 * max(_yn_wb, _asn_wb, 1e-30)
                            )
                        ):
                            if use_chunked_ne and problem.eval_normal_eqs is not None:
                                if _pre_a_fresh_ne is not None:
                                    a0_unpruned_native = _pre_a_fresh_ne
                                    _pre_a_fresh_ne = None
                                else:
                                    a0_unpruned_native, _, _ = problem.eval_normal_eqs(
                                        theta,
                                        w_cur,
                                        r_cur,
                                        need_a=True,
                                        need_g=False,
                                        need_diag=False,
                                    )
                            elif native_solver_lm is not None and (r_cur.size * p >= 8_000_000 or (p >= 256 and r_cur.size * p >= 2_000_000)):
                                a0_unpruned_native, *_ = native_solver_lm.assemble_normal_eqs(
                                    np.ascontiguousarray(_j_ref_b, dtype=np.float64),
                                    None,
                                    np.ascontiguousarray(w_cur, dtype=np.float64),
                                    0.0,
                                    100.0,
                                    False,
                                    -1.0,
                                    True,
                                )
                            elif r_cur.size * p >= 2_000_000:
                                assert _j_ref_b is not None
                                _a_bnm_b, _ = build_normal_matrix(
                                    _j_ref_b,
                                    weights=w_cur,
                                    element_tol=0.0,
                                    percent_zeros_threshold=100.0,
                                    approximate_a=False,
                                    memory_limit_mb=cfg.a_matrix_memory_mb or 128.0,
                                )
                                a0_unpruned_native = np.asarray(_a_bnm_b, dtype=np.float64)
                            else:
                                assert _j_ref_b is not None
                                _w_s_b = np.where(np.isfinite(w_cur) & (w_cur > 0.0), w_cur, 0.0)
                                _j_w_b = np.sqrt(_w_s_b)[:, None] * _j_ref_b
                                a0_unpruned_native = _j_w_b.T @ _j_w_b
                                a0_unpruned_native = 0.5 * (a0_unpruned_native + a0_unpruned_native.T)
                            assert a0_unpruned_native is not None
                            a_approx = a0_unpruned_native + a_rest + np.diag(a_pen_diag)
                            exact_reset_this_iter = True
                            _did_refresh_poor = True
                    if not _did_refresh_poor:
                        a_approx = bfgs_update_a(a_approx, prev_accepted_delta, _y_bfgs)
                _pre_a_fresh_ne = None

                a_pruned = a_approx.copy()
                if cfg.a_matrix_element_tol > 0.0 and p > 1:
                    diag_v = np.abs(np.diag(a_pruned))
                    denom_v = np.sqrt(np.outer(diag_v, diag_v))
                    off_diag_mask = ~np.eye(p, dtype=bool)
                    prune_mask = off_diag_mask & (
                        (denom_v <= 0.0) | (np.abs(a_pruned) < (float(cfg.a_matrix_element_tol) * denom_v))
                    )
                    a_pruned[prune_mask] = 0.0
                    a_pruned = 0.5 * (a_pruned + a_pruned.T)

                a_mat_cur = a_pruned
                if (
                    (cfg.a_matrix_element_tol > 0.0 or cfg.percent_zeros_before_sparse_a < 100.0)
                    and not (cfg.only_penalties and not has_data_or_rest)
                ):
                    diag_v = np.abs(np.diag(a_pruned))
                    n_nz = int(np.count_nonzero(a_pruned))
                    n_tot = p * p
                    pct_z = 100.0 * (n_tot - n_nz) / max(1, n_tot)
                    if pct_z >= cfg.percent_zeros_before_sparse_a and diag_v.size > 0:
                        if native_solver_lm is not None:
                            a_mat_cur = _dense_to_native_csc(a_pruned, dense_backing=a_pruned)
                        else:
                            from scipy import sparse as sp_sparse

                            a_mat_cur = sp_sparse.csc_matrix(a_pruned)
                prev_grad_approx = g_total.copy()
                if not (
                    (cfg.randomize_on_errors and last_exact_jac is not None and last_exact_jac[1].nbytes <= 32 * 1024 * 1024)
                    or (
                        compute_errors
                        and (
                            cfg.do_errors
                            or cfg.c_matrix_normalized
                            or cfg.c_matrix
                            or cfg.a_matrix
                            or cfg.a_matrix_normalized
                        )
                    )
                ):
                    last_exact_jac = None
            else:
                if (
                    cfg.a_matrix_element_tol > 0.0
                    or cfg.a_matrix_memory_mb is not None
                    or cfg.percent_zeros_before_sparse_a < 100.0
                ):
                    if a_base_pre is not None and rep_pre is not None:
                        a_base, rep = a_base_pre, rep_pre
                    else:
                        a_base, rep = build_normal_matrix(
                            j_eff,
                            element_tol=cfg.a_matrix_element_tol,
                            percent_zeros_threshold=cfg.percent_zeros_before_sparse_a,
                            approximate_a=False,
                            memory_limit_mb=cfg.a_matrix_memory_mb,
                            native_csc_factory=_NativeCscView,
                        )
                    a_matrix_report = rep
                    if isinstance(a_base, _NativeCscView):
                        if np.any(a_rest != 0.0) or np.any(a_pen_diag != 0.0):
                            a_sum_b = a_base.toarray() + a_rest + np.diag(a_pen_diag)
                            a_mat_cur = _dense_to_native_csc(a_sum_b, dense_backing=a_sum_b)
                        else:
                            a_mat_cur = a_base
                    elif not isinstance(a_base, np.ndarray):
                        from scipy import sparse as sp_sparse

                        if sp_sparse.issparse(a_base):
                            if np.any(a_rest != 0.0) or np.any(a_pen_diag != 0.0):
                                a_mat_cur = sp_sparse.csc_matrix(
                                    a_base.toarray() + a_rest + np.diag(a_pen_diag)
                                )
                            else:
                                a_mat_cur = a_base
                        else:
                            a_mat_cur = a_base + a_rest + np.diag(a_pen_diag)
                    else:
                        a_mat_cur = a_base + a_rest + np.diag(a_pen_diag)
                else:
                    if a0_unpruned_native is not None:
                        a_mat_cur = a0_unpruned_native + a_rest + np.diag(a_pen_diag)
                    else:
                        a_mat_cur = (j_eff.T @ j_eff) + a_rest + np.diag(a_pen_diag)

            if a_mat_cur is not None:
                if isinstance(a_mat_cur, _NativeCscView):
                    last_a_dense = a_mat_cur._dense_backing if a_mat_cur._dense_backing is not None else a_mat_cur.toarray()
                elif not isinstance(a_mat_cur, np.ndarray):
                    from scipy import sparse as sp_sparse

                    last_a_dense = a_mat_cur.toarray() if sp_sparse.issparse(a_mat_cur) else np.asarray(a_mat_cur, dtype=np.float64)
                else:
                    last_a_dense = np.asarray(a_mat_cur, dtype=np.float64)

        # Zero gradient -> already at stationary point
        if float(np.linalg.norm(g_total)) <= 1e-18:
            if pending_voc_best_check:
                if stats_cur.chi2_total < best_chi2:
                    best_chi2 = stats_cur.chi2_total
                    best_chi2_theta = theta.copy()
                    best_chi2_kp = kp_final
                if stats_cur.r_wp < best_rwp:
                    best_rwp = stats_cur.r_wp
                    best_rwp_theta = theta.copy()
                    best_rwp_kp = kp_final
                pending_voc_best_check = False

            prev_theta_zg = theta.copy()
            theta_upd, stop_req, trig_reason = problem.apply_updates_and_check_stop(
                theta,
                theta,
                reserved=reserved_ctx,
                rng=local_rng,
            )
            theta_moved = False
            if not np.allclose(theta_upd, theta, rtol=0.0, atol=1e-15):
                clamped_upd, _ = problem.clamp_theta(
                    theta_upd,
                    record_hits=False,
                    skip_default_step_guards=True,
                    rand_xyz_only=True,
                    cfg_rand_xyz=cfg.rand_xyz,
                    wrap_xyz_mod_one=False,
                )
                if not np.allclose(clamped_upd, prev_theta_zg, rtol=0.0, atol=1e-15):
                    theta_moved = True
                    theta, _ = problem.clamp_theta(
                        theta_upd,
                        record_hits=True,
                        skip_default_step_guards=True,
                        rand_xyz_only=True,
                        cfg_rand_xyz=cfg.rand_xyz,
                        wrap_xyz_mod_one=False,
                    )
                    r_cur, w_cur, stats_cur = _evaluate_objective(
                        problem,
                        cfg,
                        theta,
                        weights_cached=weights_cached,
                        y_obs_cached=y_obs_cached,
                        bkg_cached=bkg_cached,
                        kp_override=kp_final,
                    )
                    if stats_cur.chi2_total < best_chi2:
                        best_chi2 = stats_cur.chi2_total
                        best_chi2_theta = theta.copy()
                        best_chi2_kp = kp_final
                    if stats_cur.r_wp < best_rwp:
                        best_rwp = stats_cur.r_wp
                        best_rwp_theta = theta.copy()
                        best_rwp_kp = kp_final

                    iters_run = it
                    step_norm = float(np.linalg.norm(theta - prev_theta_zg))
                    _skip_snap_d = on_iteration is None and cfg.verbose < 0
                    _snap_params = {} if _skip_snap_d else {spec.name: float(theta[j]) for j, spec in enumerate(problem.params)}
                    snap = IterationSnapshot(
                        cycle=cur_cycle,
                        iter=it,
                        chi2=stats_cur.chi2_total,
                        r_wp=stats_cur.r_wp,
                        r_p=stats_cur.r_p,
                        r_exp=stats_cur.r_exp,
                        gof=stats_cur.gof,
                        marquardt_lambda=lam,
                        step_norm=step_norm,
                        accepted=True,
                        temperature=cfg.temperature,
                        theta=theta.copy(),
                        params=_snap_params,
                    )
                    history.append(snap)
                    if not _skip_snap_d:
                        prm_history.append(
                            {
                                "cycle": cur_cycle,
                                "iter": it,
                                "r_wp": stats_cur.r_wp,
                                "params": dict(_snap_params),
                            }
                        )
                    rwp_history.append(stats_cur.r_wp)
                    if on_iteration is not None:
                        if (
                            not cfg.only_penalties
                            and r_cur.size > 0
                            and y_obs_cached is not None
                            and y_obs_cached.size == r_cur.size
                            and problem.pattern_plot_meta
                            and getattr(on_iteration, "animate_enabled", False)
                        ):
                            snap.patterns_snapshot = (
                                _build_live_pattern_frames(
                                    problem.pattern_plot_meta, y_obs_cached, r_cur
                                )
                                or None
                            )
                        try:
                            cb_res = on_iteration(snap)
                        finally:
                            snap.patterns_snapshot = None
                        if cb_res is False:
                            converged = False
                            stop_reason = "cancelled"
                            break

            if stop_req:
                converged = True
                stop_reason = trig_reason or "stop_when"
                break
            if problem.last_break_cycle_requested:
                if (
                    manage_cycles
                    and cfg.continue_after_convergence
                    and not cfg.temperature_schedule
                    and it < cfg.iters
                    and (cfg.num_cycles is None or cycles_run < cfg.num_cycles)
                ):
                    _apply_voc_and_restart()
                    continue
                converged = True
                stop_reason = trig_reason or "break_flag"
                break
            if theta_moved:
                if (cfg.only_penalties or (r_cur.size == 0 and problem.eval_chi2_override is None)) and 0.0 <= stats_cur.chi2_total <= 1e-28:
                    converged = True
                    stop_reason = "chi2_zero"
                    break
                a_approx = None
                prev_grad_approx = None
                prev_accepted_delta = None
                min_g_norm_cycle = float("inf")
                continue
            if (
                manage_cycles
                and cfg.continue_after_convergence
                and not cfg.temperature_schedule
                and it < cfg.iters
                and (cfg.num_cycles is None or cycles_run < cfg.num_cycles)
            ):
                _apply_voc_and_restart()
                continue
            converged = True
            stop_reason = "gradient_zero"
            break

        # Inner Marquardt damping / step acceptance loop
        accepted = False
        cand_theta = theta.copy()
        cand_r = r_cur
        cand_w = w_cur
        cand_stats = stats_cur
        raw_step = np.zeros(p, dtype=np.float64)

        lam_try = lam
        step_diag_scale: np.ndarray | None = None
        refreshed_exact_a = False
        a_step_cur = a_mat_cur
        if (
            cfg.only_penalties
            and not getattr(problem, "_has_interaction_specs", False)
            and not getattr(problem, "_has_grs_terms", False)
            and isinstance(a_mat_cur, np.ndarray)
            and a_mat_cur.size > 0
        ):
            _d_op = np.abs(np.diag(a_mat_cur))
            _md_op = float(np.max(_d_op))
            if _md_op > 0.0 and bool(np.any(_d_op < 1e-4 * _md_op)):
                a_step_cur = a_mat_cur.copy()
                np.fill_diagonal(a_step_cur, np.maximum(np.diag(a_step_cur), 1e-4 * _md_op))

        for _sub in range(25):
            raw_step = _solve_bounded_step(
                problem,
                cfg,
                theta,
                a_step_cur,
                j_eff,
                r_eff,
                g_total,
                lam_try,
                diag_extra=(a_pen_diag if (cfg.no_normal_equations and not problem.eval_chi2_override) else None),
                diag_scale_override=step_diag_scale,
                a_rest_mat=(a_rest if (cfg.no_normal_equations and not problem.eval_chi2_override) else None),
            )
            step_len = float(np.linalg.norm(raw_step))
            if step_len <= 1e-15:
                break

            # Enforce TOPAS default per-iteration step caps on fractional coordinates
            # (`0.5 / cell_edge` = half of Table 2-1 `1 / Get(a|b|c)` half-span),
            # isotropic displacement `beq` (`5.0` = half of Table 2-1 `10` half-span),
            # and `prm`-aliased lattice (`a/b/c`) links whenever the user did not
            # supply explicit `min`/`max` bounds.
            allow_lattice_caps = (
                not cfg.only_penalties
                and problem.eval_chi2_override is None
            )
            raw_step = _clamp_step_caps(
                problem,
                theta,
                raw_step,
                allow_lattice_caps=allow_lattice_caps,
            )

            # Prevent single-step >50% collapse of positive `scale` / Soller parameters
            # (or homogeneous `prm` aliases with `scale_collapse_sign != 0`), even when
            # global `r_wp <= 25.0`, so `scale` does not clamp to `min_val` before
            # lattice/atomic coordinates can align. Also prevent >0.5% lattice jumps
            # across Bragg peaks when pattern fit is still coarse (r_wp > 15).
            scale_capped = False
            fixed_scale_caps: dict[int, float] = {}
            if allow_lattice_caps:
                if r_cur.size > 0 and stats_cur.r_wp > 15.0:
                    _lc_idxs = getattr(problem, "_lm_lc_cap_indices", None)
                    if _lc_idxs is None or getattr(problem, "_lm_cap_params_ref", None) is not problem.params:
                        _lc_list: list[int] = []
                        _sc_list: list[int] = []
                        _soller_kws = (
                            "secondary_soller_angle",
                            "primary_soller_angle",
                            "slit_secondary_soller_angle",
                            "slit_primary_soller_angle",
                        )
                        for _j_cp, _sp_cp in enumerate(problem.params):
                            _pd_cp = _sp_cp.param_def
                            if not (_pd_cp is not None and "min" in _pd_cp.attrs and "max" in _pd_cp.attrs):
                                if _sp_cp.keyword in ("a", "b", "c") or _sp_cp.lattice_step_links:
                                    _lc_list.append(_j_cp)
                            if (
                                _sp_cp.keyword in ("scale", "march_dollase")
                                or int(_sp_cp.scale_collapse_sign) != 0
                                or _sp_cp.keyword in _soller_kws
                                or _sp_cp.is_width_driver
                            ):
                                _sc_list.append(_j_cp)
                        _lc_idxs = tuple(_lc_list)
                        try:
                            setattr(problem, "_lm_lc_cap_indices", _lc_idxs)
                            setattr(problem, "_lm_sc_cap_indices", tuple(_sc_list))
                            setattr(problem, "_lm_cap_params_ref", problem.params)
                        except Exception:
                            pass
                    for j_lc in _lc_idxs:
                        spec_lc = problem.params[j_lc]
                        if spec_lc.keyword in ("a", "b", "c"):
                            cap_lc = 0.005 * abs(float(theta[j_lc])) + 0.005
                            if abs(float(raw_step[j_lc])) > cap_lc:
                                raw_step[j_lc] = math.copysign(cap_lc, float(raw_step[j_lc]))
                        elif spec_lc.lattice_step_links:
                            th_lc = float(theta[j_lc])
                            for c0_lc, c1_lc in spec_lc.lattice_step_links:
                                if c1_lc == 0.0 or not math.isfinite(c0_lc) or not math.isfinite(c1_lc):
                                    continue
                                l_cur_lc = c0_lc + c1_lc * th_lc
                                cap_lc = 0.005 * abs(l_cur_lc) + 0.005
                                dl_lc = c1_lc * float(raw_step[j_lc])
                                if abs(dl_lc) > cap_lc:
                                    raw_step[j_lc] = math.copysign(cap_lc, dl_lc) / c1_lc

                def _collect_scale_caps(
                    step_vec: np.ndarray,
                    cur_fixed: dict[int, float],
                    *,
                    include_non_scale: bool = True,
                ) -> dict[int, float]:
                    newly: dict[int, float] = {}
                    _sc_idxs = getattr(problem, "_lm_sc_cap_indices", None)
                    if _sc_idxs is None or getattr(problem, "_lm_cap_params_ref", None) is not problem.params:
                        _lc_list2: list[int] = []
                        _sc_list2: list[int] = []
                        _soller_kws2 = (
                            "secondary_soller_angle",
                            "primary_soller_angle",
                            "slit_secondary_soller_angle",
                            "slit_primary_soller_angle",
                        )
                        for _j_cp, _sp_cp in enumerate(problem.params):
                            _pd_cp = _sp_cp.param_def
                            if not (_pd_cp is not None and "min" in _pd_cp.attrs and "max" in _pd_cp.attrs):
                                if _sp_cp.keyword in ("a", "b", "c") or _sp_cp.lattice_step_links:
                                    _lc_list2.append(_j_cp)
                            if (
                                _sp_cp.keyword in ("scale", "march_dollase")
                                or int(_sp_cp.scale_collapse_sign) != 0
                                or _sp_cp.keyword in _soller_kws2
                                or _sp_cp.is_width_driver
                            ):
                                _sc_list2.append(_j_cp)
                        _sc_idxs = tuple(_sc_list2)
                        try:
                            setattr(problem, "_lm_lc_cap_indices", tuple(_lc_list2))
                            setattr(problem, "_lm_sc_cap_indices", _sc_idxs)
                            setattr(problem, "_lm_cap_params_ref", problem.params)
                        except Exception:
                            pass
                    for j_sc in _sc_idxs:
                        if j_sc in cur_fixed:
                            continue
                        spec_sc = problem.params[j_sc]
                        is_soller = spec_sc.keyword in (
                            "secondary_soller_angle",
                            "primary_soller_angle",
                            "slit_secondary_soller_angle",
                            "slit_primary_soller_angle",
                        )
                        is_non_scale_driver = is_soller or spec_sc.is_width_driver
                        if spec_sc.keyword in ("scale", "march_dollase"):
                            c_sign = 1
                        elif int(spec_sc.scale_collapse_sign) != 0:
                            c_sign = int(spec_sc.scale_collapse_sign)
                        elif include_non_scale and is_non_scale_driver:
                            c_sign = 1
                        else:
                            continue
                        pdef_sc = spec_sc.param_def
                        has_explicit_min = pdef_sc is not None and "min" in pdef_sc.attrs
                        has_explicit_max = pdef_sc is not None and "max" in pdef_sc.attrs
                        th_sc = float(theta[j_sc])
                        if (
                            include_non_scale
                            and spec_sc.is_width_driver
                            and not has_explicit_max
                            and th_sc > 0.0
                        ):
                            cap_up_sc = max(2.0 * th_sc, 0.25)
                            if step_vec[j_sc] > cap_up_sc:
                                newly[j_sc] = cap_up_sc
                                continue
                        if c_sign > 0:
                            eff_min = (
                                spec_sc.min_val
                                if (math.isfinite(spec_sc.min_val) and (spec_sc.min_val >= 0.0 or has_explicit_min))
                                else 0.0
                            )
                            if (
                                th_sc > eff_min
                                and eff_min >= 0.0
                                and step_vec[j_sc] < -0.5 * (th_sc - eff_min)
                            ):
                                newly[j_sc] = -0.5 * (th_sc - eff_min)
                                continue
                        else:
                            eff_max = (
                                spec_sc.max_val
                                if (math.isfinite(spec_sc.max_val) and (spec_sc.max_val <= 0.0 or has_explicit_max))
                                else 0.0
                            )
                            if (
                                th_sc < eff_max
                                and eff_max <= 0.0
                                and step_vec[j_sc] > 0.5 * (eff_max - th_sc)
                            ):
                                newly[j_sc] = 0.5 * (eff_max - th_sc)
                    return newly

                scale_only_caps = _collect_scale_caps(raw_step, fixed_scale_caps, include_non_scale=False)
                has_scale_cap = bool(scale_only_caps)
                allow_non_scale_caps = bool(
                    has_scale_cap
                    or problem.eval_yobs is None
                    or r_cur.size == 0
                    or stats_cur.r_wp > 25.0
                )
                if allow_non_scale_caps:
                    fixed_scale_caps = _collect_scale_caps(raw_step, fixed_scale_caps, include_non_scale=True)
                else:
                    fixed_scale_caps = scale_only_caps
                if fixed_scale_caps:
                    scale_capped = has_scale_cap
                    has_width_cap = any(problem.params[j_c].is_width_driver for j_c in fixed_scale_caps)
                    # Active-set QP re-solve for remaining free coordinates when scale
                    # (or width-driver with yobs) steps are capped at 50%, so coupled
                    # parameters (e.g. Biso/cell/I_k) absorb the remaining residual
                    # accurately in the same iteration.
                    can_resolve_caps = (
                        (
                            has_scale_cap
                            or (
                                has_width_cap
                                and problem.eval_yobs is not None
                                and r_cur.size > 0
                            )
                        )
                        and problem.eval_chi2_override is None
                        and not cfg.only_penalties
                        and (
                            a_mat_cur is not None
                            or (cfg.no_normal_equations and j_eff is not None and r_eff is not None)
                        )
                    )
                    if can_resolve_caps:
                        base_min_v = np.array([float(s.min_val) for s in problem.params], dtype=np.float64)
                        base_max_v = np.array([float(s.max_val) for s in problem.params], dtype=np.float64)
                        cur_dx = raw_step.copy()
                        for _cap_pass in range(4):
                            c_idx = np.array(sorted(fixed_scale_caps.keys()), dtype=np.int64)
                            if c_idx.size >= p:
                                for j_c, v_c in fixed_scale_caps.items():
                                    cur_dx[j_c] = v_c
                                break
                            c_vals = np.array([fixed_scale_caps[j_c] for j_c in c_idx], dtype=np.float64)
                            if cfg.no_normal_equations and a_mat_cur is None and j_eff is not None and r_eff is not None:
                                jc_v = (j_eff[:, c_idx] @ c_vals) if j_eff.shape[0] > 0 else np.zeros(0, dtype=np.float64)
                                r_eff_mod = (r_eff + jc_v) if r_eff.size > 0 else r_eff
                                a_c_mul = (j_eff.T @ jc_v) if j_eff.shape[0] > 0 else np.zeros(p, dtype=np.float64)
                                if a_rest is not None and a_rest.size > 0:
                                    a_c_mul = a_c_mul + np.asarray(a_rest, dtype=np.float64)[:, c_idx] @ c_vals
                            elif isinstance(a_mat_cur, _NativeCscView):
                                r_eff_mod = r_eff
                                a_c_mul = a_mat_cur.col_matvec(c_idx, c_vals)
                            elif not isinstance(a_mat_cur, np.ndarray):
                                r_eff_mod = r_eff
                                a_c_mul = np.asarray(a_mat_cur[:, c_idx] @ c_vals, dtype=np.float64).ravel()
                            else:
                                r_eff_mod = r_eff
                                a_c_mul = np.asarray(a_mat_cur, dtype=np.float64)[:, c_idx] @ c_vals
                            g_mod = g_total + a_c_mul
                            min_ovr = base_min_v.copy()
                            max_ovr = base_max_v.copy()
                            min_ovr[c_idx] = theta[c_idx]
                            max_ovr[c_idx] = theta[c_idx]
                            dx_free = _solve_bounded_step(
                                problem,
                                cfg,
                                theta,
                                a_mat_cur,
                                j_eff,
                                r_eff_mod,
                                g_mod,
                                lam_try,
                                diag_extra=(a_pen_diag if (cfg.no_normal_equations and not problem.eval_chi2_override) else None),
                                diag_scale_override=step_diag_scale,
                                a_rest_mat=(a_rest if (cfg.no_normal_equations and not problem.eval_chi2_override) else None),
                                bounds_override=(min_ovr, max_ovr),
                            )
                            dx_cand = dx_free.copy()
                            dx_cand[c_idx] = c_vals
                            dx_cand = _clamp_step_caps(
                                problem,
                                theta,
                                dx_cand,
                                allow_lattice_caps=allow_lattice_caps,
                            )
                            if r_cur.size > 0 and stats_cur.r_wp > 15.0:
                                _lc_idxs2 = getattr(problem, "_lm_lc_cap_indices", None)
                                if _lc_idxs2 is None or getattr(problem, "_lm_cap_params_ref", None) is not problem.params:
                                    _lc_idxs2 = range(p)
                                for j_lc in _lc_idxs2:
                                    if j_lc in fixed_scale_caps:
                                        continue
                                    spec_lc = problem.params[j_lc]
                                    if spec_lc.keyword in ("a", "b", "c"):
                                        cap_lc = 0.005 * abs(float(theta[j_lc])) + 0.005
                                        if abs(float(dx_cand[j_lc])) > cap_lc:
                                            dx_cand[j_lc] = math.copysign(cap_lc, float(dx_cand[j_lc]))
                                    elif spec_lc.lattice_step_links:
                                        th_lc = float(theta[j_lc])
                                        for c0_lc, c1_lc in spec_lc.lattice_step_links:
                                            if c1_lc == 0.0 or not math.isfinite(c0_lc) or not math.isfinite(c1_lc):
                                                continue
                                            l_cur_lc = c0_lc + c1_lc * th_lc
                                            cap_lc = 0.005 * abs(l_cur_lc) + 0.005
                                            dl_lc = c1_lc * float(dx_cand[j_lc])
                                            if abs(dl_lc) > cap_lc:
                                                dx_cand[j_lc] = math.copysign(cap_lc, dl_lc) / c1_lc
                            cur_dx = dx_cand
                            more_caps = _collect_scale_caps(cur_dx, fixed_scale_caps, include_non_scale=allow_non_scale_caps)
                            if not more_caps:
                                break
                            fixed_scale_caps.update(more_caps)
                        if np.all(np.isfinite(cur_dx)) and float(np.dot(g_total, cur_dx)) < 0.0:
                            raw_step = cur_dx
                        else:
                            cand_step = raw_step.copy()
                            for j_c, v_c in fixed_scale_caps.items():
                                cand_step[j_c] = v_c
                            if np.all(np.isfinite(cand_step)) and float(np.dot(g_total, cand_step)) < 0.0:
                                raw_step = cand_step
                    else:
                        cand_step = raw_step.copy()
                        for j_c, v_c in fixed_scale_caps.items():
                            cand_step[j_c] = v_c
                        if np.all(np.isfinite(cand_step)) and float(np.dot(g_total, cand_step)) < 0.0:
                            raw_step = cand_step

            if cfg.line_min:
                kp_opt = kp_cur if not problem.eval_chi2_override else None
                hint_opt = stats_cur if not problem.eval_chi2_override else None
                best_alpha = 1.0
                best_ls_theta, _ = problem.clamp_theta(theta + raw_step, record_hits=False)
                try:
                    best_ls_r, best_ls_w, best_ls_stats = _evaluate_objective(
                        problem,
                        cfg,
                        best_ls_theta,
                        weights_cached=weights_cached,
                        y_obs_cached=y_obs_cached,
                        bkg_cached=bkg_cached,
                        kp_override=kp_opt,
                        fit_stats_hint=hint_opt,
                    )
                except (ValueError, ExprEvalError, ArithmeticError):
                    best_ls_r = r_cur
                    best_ls_w = w_cur
                    best_ls_stats = replace(stats_cur, chi2_total=math.inf, chi2_data=math.inf)
                ls_alphas = (0.5, 0.25, 0.1, 1.5) if scale_capped else (0.5, 0.25, 0.1, 1.5, 2.0)
                for alpha in ls_alphas:
                    step_a = _clamp_step_caps(
                        problem,
                        theta,
                        alpha * raw_step,
                        allow_lattice_caps=allow_lattice_caps,
                    )
                    th_a, _ = problem.clamp_theta(theta + step_a, record_hits=False)
                    try:
                        r_a, w_a, st_a = _evaluate_objective(
                            problem,
                            cfg,
                            th_a,
                            weights_cached=weights_cached,
                            y_obs_cached=y_obs_cached,
                            bkg_cached=bkg_cached,
                            kp_override=kp_opt,
                            fit_stats_hint=hint_opt,
                        )
                    except (ValueError, ExprEvalError, ArithmeticError):
                        continue
                    if st_a.chi2_total < best_ls_stats.chi2_total:
                        best_alpha = alpha
                        best_ls_theta = th_a
                        best_ls_r = r_a
                        best_ls_w = w_a
                        best_ls_stats = st_a
                cand_theta = best_ls_theta
                cand_r = best_ls_r
                cand_w = best_ls_w
                cand_stats = best_ls_stats
                raw_step = best_alpha * raw_step
            else:
                cand_theta, _ = problem.clamp_theta(theta + raw_step, record_hits=False)
                try:
                    cand_r, cand_w, cand_stats = _evaluate_objective(
                        problem,
                        cfg,
                        cand_theta,
                        weights_cached=weights_cached,
                        y_obs_cached=y_obs_cached,
                        bkg_cached=bkg_cached,
                        kp_override=kp_cur if not problem.eval_chi2_override else None,
                        fit_stats_hint=stats_cur if not problem.eval_chi2_override else None,
                    )
                except (ValueError, ExprEvalError, ArithmeticError):
                    cand_r = r_cur
                    cand_w = w_cur
                    cand_stats = replace(stats_cur, chi2_total=math.inf, chi2_data=math.inf)

            # Optional quadratic/trajectory extrapolation along accepted direction
            if (
                cfg.use_extrapolation
                and not scale_capped
                and prev_accepted_delta is not None
                and cand_stats.chi2_total < stats_cur.chi2_total
            ):
                d_cur = cand_theta - theta
                if float(np.dot(d_cur, prev_accepted_delta)) > 0.0:
                    for gamma in (1.5, 2.0):
                        step_ex = _clamp_step_caps(
                            problem,
                            theta,
                            gamma * d_cur,
                            allow_lattice_caps=allow_lattice_caps,
                        )
                        th_ex, _ = problem.clamp_theta(theta + step_ex, record_hits=False)
                        try:
                            r_ex, w_ex, st_ex = _evaluate_objective(
                                problem,
                                cfg,
                                th_ex,
                                weights_cached=weights_cached,
                                y_obs_cached=y_obs_cached,
                                bkg_cached=bkg_cached,
                                kp_override=kp_cur if not problem.eval_chi2_override else None,
                                fit_stats_hint=stats_cur if not problem.eval_chi2_override else None,
                            )
                        except (ValueError, ExprEvalError, ArithmeticError):
                            continue
                        if st_ex.chi2_total < cand_stats.chi2_total:
                            cand_theta = th_ex
                            cand_r = r_ex
                            cand_w = w_ex
                            cand_stats = st_ex

            g_cur_total_norm = float(np.linalg.norm(g_total))
            if cfg.only_penalties and math.isfinite(g_cur_total_norm) and g_cur_total_norm > 0.0:
                min_g_norm_cycle = min(min_g_norm_cycle, g_cur_total_norm)
            pole_jump = False
            if (
                cfg.only_penalties
                and cand_stats.chi2_total < 0.0
                and cand_stats.chi2_total < stats_cur.chi2_total
                and problem.eval_penalty_scalars is not None
                and problem.eval_chi2_override is None
            ):
                _, g_cand_p, _ = problem.compute_penalty_terms(cand_theta, need_hess=False)
                w_cand_sc = 0.5 * float(cfg.penalties_weighting_k1) * kp_cur[0]
                g_cand_norm = float(np.linalg.norm(w_cand_sc * g_cand_p))
                ref_g_norm = min(g_cur_total_norm, min_g_norm_cycle) if math.isfinite(min_g_norm_cycle) else g_cur_total_norm
                if math.isfinite(g_cand_norm) and (
                    g_cand_norm > 5.0 * max(ref_g_norm, 100.0)
                    or (stats_cur.chi2_total >= 0.0 and g_cand_norm > 4.0 * max(ref_g_norm, 100.0))
                ):
                    pole_jump = True

            if not pole_jump and (
                cand_stats.chi2_total < stats_cur.chi2_total
                or (
                    abs(cand_stats.chi2_total - stats_cur.chi2_total) <= 1e-15 * max(1.0, stats_cur.chi2_total)
                    and float(np.linalg.norm(cand_theta - theta)) > 0.0
                )
            ):
                accepted = True
                if lam_try > 0.0 and ((use_approx_a and not exact_reset_this_iter) or cfg.only_penalties or cfg.no_normal_equations):
                    lam = max(lam_try * 0.3, cfg.min_lambda)
                elif lam_try > 0.0:
                    d_lm = cand_theta - theta
                    pred_red = 0.0
                    if cfg.no_normal_equations and a_mat_cur is None:
                        ad_lm = (
                            (j_eff.T @ (j_eff @ d_lm))
                            if (j_eff is not None and j_eff.shape[0] > 0)
                            else np.zeros(p, dtype=np.float64)
                        )
                        if a_rest is not None and np.any(a_rest != 0.0):
                            ad_lm = ad_lm + np.asarray(a_rest, dtype=np.float64) @ d_lm
                        if a_pen_diag.size == p and np.any(a_pen_diag != 0.0):
                            ad_lm = ad_lm + a_pen_diag * d_lm
                        pred_red = -(2.0 * float(np.dot(g_total, d_lm)) + float(np.dot(d_lm, ad_lm)))
                    elif isinstance(a_mat_cur, np.ndarray):
                        ad_lm = a_mat_cur @ d_lm
                        pred_red = -(2.0 * float(np.dot(g_total, d_lm)) + float(np.dot(d_lm, ad_lm)))
                    elif isinstance(a_mat_cur, _NativeCscView):
                        ad_lm = a_mat_cur.matvec(d_lm)
                        pred_red = -(2.0 * float(np.dot(g_total, d_lm)) + float(np.dot(d_lm, ad_lm)))
                    elif a_mat_cur is not None:
                        ad_lm = np.asarray(a_mat_cur @ d_lm, dtype=np.float64).ravel()
                        pred_red = -(2.0 * float(np.dot(g_total, d_lm)) + float(np.dot(d_lm, ad_lm)))
                    if math.isfinite(pred_red) and pred_red > 1e-30:
                        rho_lm = (stats_cur.chi2_total - cand_stats.chi2_total) / pred_red
                        if rho_lm < 0.25 and (
                            problem.eval_restraints is not None
                            or problem.eval_penalties is not None
                            or problem.eval_penalty_scalars is not None
                        ):
                            lam = min(cfg.max_lambda, max(lam_try * 2.0, cfg.min_lambda))
                        elif rho_lm > 0.75:
                            decay_lm = 0.1 if (lam_try > 100.0 and _sub == 0) else 0.3
                            lam = max(lam_try * decay_lm, cfg.min_lambda)
                        else:
                            lam = max(lam_try * 0.3, cfg.min_lambda)
                    else:
                        decay_lm = 0.1 if lam_try > 100.0 else 0.3
                        lam = max(lam_try * decay_lm, cfg.min_lambda)
                else:
                    lam = 0.0
                break

            # If BFGS approximate_A stalled, refresh exact J^T W J once (when data or restraints Jacobian exists)
            if (
                not refreshed_exact_a
                and not exact_reset_this_iter
                and problem.eval_chi2_override is None
                and use_approx_a
                and not use_exact_pen_hess
                and a_approx is not None
                and _sub == 0
                and has_data_or_rest
                and (it % reset_period != 0)
            ):
                if (
                    a0_unpruned_native is None
                    and use_chunked_ne
                    and problem.eval_normal_eqs is not None
                    and r_cur.size > 0
                ):
                    a0_unpruned_native, _, _ = problem.eval_normal_eqs(
                        theta,
                        w_cur,
                        r_cur,
                        need_a=True,
                        need_g=False,
                        need_diag=False,
                    )
                elif (
                    a0_unpruned_native is None
                    and native_solver_lm is not None
                    and j0 is not None
                    and r_cur.size > 0
                    and (r_cur.size * p >= 8_000_000 or (p >= 256 and r_cur.size * p >= 2_000_000))
                ):
                    a0_unpruned_native, *_ = native_solver_lm.assemble_normal_eqs(
                        np.ascontiguousarray(j0, dtype=np.float64),
                        None,
                        np.ascontiguousarray(w_cur, dtype=np.float64),
                        0.0,
                        100.0,
                        False,
                        -1.0,
                        True,
                    )
                if a0_unpruned_native is not None:
                    a_approx = a0_unpruned_native + a_rest + np.diag(a_pen_diag)
                elif j_eff.shape[0] > 0:
                    a_approx = (j_eff.T @ j_eff) + a_rest + np.diag(a_pen_diag)
                elif j0 is not None and r_cur.size > 0:
                    if r_cur.size * p >= 2_000_000:
                        _a_bnm_r, _ = build_normal_matrix(
                            j0,
                            weights=w_cur,
                            element_tol=0.0,
                            percent_zeros_threshold=100.0,
                            approximate_a=False,
                            memory_limit_mb=cfg.a_matrix_memory_mb or 128.0,
                        )
                        a_approx = np.asarray(_a_bnm_r, dtype=np.float64) + a_rest + np.diag(a_pen_diag)
                    else:
                        w_safe_r = np.where(np.isfinite(w_cur) & (w_cur > 0.0), w_cur, 0.0)
                        w_sqrt_r = np.sqrt(w_safe_r)
                        j_eff_r = w_sqrt_r[:, None] * j0
                        a_approx = (j_eff_r.T @ j_eff_r) + a_rest + np.diag(a_pen_diag)
                if cfg.only_penalties and p > 0:
                    np.fill_diagonal(a_approx, np.maximum(np.diag(a_approx), 1e-6))
                a_ref = a_approx.copy()
                if cfg.a_matrix_element_tol > 0.0 and p > 1:
                    diag_r = np.abs(np.diag(a_ref))
                    denom_r = np.sqrt(np.outer(diag_r, diag_r))
                    off_diag_r = ~np.eye(p, dtype=bool)
                    prune_r = off_diag_r & (
                        (denom_r <= 0.0) | (np.abs(a_ref) < (float(cfg.a_matrix_element_tol) * denom_r))
                    )
                    a_ref[prune_r] = 0.0
                    a_ref = 0.5 * (a_ref + a_ref.T)
                a_mat_cur = a_ref
                if (
                    (cfg.a_matrix_element_tol > 0.0 or cfg.percent_zeros_before_sparse_a < 100.0)
                    and not (cfg.only_penalties and not has_data_or_rest)
                ):
                    diag_r = np.abs(np.diag(a_ref))
                    n_nz_r = int(np.count_nonzero(a_ref))
                    n_tot_r = p * p
                    pct_zr = 100.0 * (n_tot_r - n_nz_r) / max(1, n_tot_r)
                    if pct_zr >= cfg.percent_zeros_before_sparse_a and diag_r.size > 0:
                        if native_solver_lm is not None:
                            a_mat_cur = _dense_to_native_csc(a_ref, dense_backing=a_ref)
                        else:
                            from scipy import sparse as sp_sparse

                            a_mat_cur = sp_sparse.csc_matrix(a_ref)
                a_step_cur = a_mat_cur
                refreshed_exact_a = True
                continue

            # On a rejected step, if any small-curvature coordinate overshot wildly
            # (e.g., quadratic parameter near zero where A_diag ~ p^2 while g ~ p),
            # apply a per-coordinate trust-region diagonal floor before escalating lam globally.
            diag_vec: np.ndarray | None = None
            if problem.eval_chi2_override is None and not cfg.only_penalties and r_cur.size > 0:
                if cfg.no_normal_equations:
                    diag_vec = a0_diag.copy()
                    if a_rest is not None and a_rest.size > 0:
                        diag_vec = diag_vec + np.diag(a_rest)
                    if a_pen_diag.size == p:
                        diag_vec = diag_vec + a_pen_diag
                    diag_vec = np.abs(diag_vec)
                elif a_mat_cur is not None:
                    if isinstance(a_mat_cur, _NativeCscView):
                        diag_vec = np.abs(a_mat_cur.diagonal())
                    elif not isinstance(a_mat_cur, np.ndarray):
                        from scipy import sparse as sp_sparse

                        diag_vec = np.abs(
                            a_mat_cur.diagonal() if sp_sparse.issparse(a_mat_cur) else np.diag(a_mat_cur)
                        )
                    else:
                        diag_vec = np.abs(np.diag(a_mat_cur))
            if diag_vec is not None:
                abs_theta = np.abs(theta)
                max_diag_cur = float(np.max(diag_vec)) if diag_vec.size > 0 else 0.0
                scaled_diag = diag_vec * (abs_theta * abs_theta)
                sd_max_cur = float(np.max(scaled_diag)) if scaled_diag.size > 0 else 0.0
                if math.isfinite(sd_max_cur) and sd_max_cur > 1e-30:
                    cur_d_vec = _build_diag_scale(diag_vec, step_diag_scale)
                    updated_trust = False
                    lam_eff_tr = max(lam_try, 1e-6)
                    _ref_abs_arr = np.maximum(1.0, abs_theta)
                    _tr_mask = (
                        (scaled_diag <= 1e-3 * sd_max_cur)
                        & ((max_diag_cur <= 0.0) | (diag_vec <= min(1e-4, 1e-3 * max_diag_cur)))
                        & (np.abs(raw_step) > 10.0 * _ref_abs_arr)
                    )
                    if np.any(_tr_mask):
                        for j_tr in np.flatnonzero(_tr_mask):
                            spec_tr = problem.params[j_tr]
                            if spec_tr.keyword == "bkg" or spec_tr.keyword.startswith("bkg_"):
                                continue
                            ref_abs_th = float(_ref_abs_arr[j_tr])
                            step_cap = ref_abs_th
                            eff_rhs = max(
                                abs(float(g_total[j_tr])),
                                (float(diag_vec[j_tr]) + lam_eff_tr * float(cur_d_vec[j_tr]))
                                * abs(float(raw_step[j_tr])),
                            )
                            need_d = eff_rhs / (lam_eff_tr * step_cap)
                            if need_d > cur_d_vec[j_tr] * 1.01:
                                if step_diag_scale is None:
                                    step_diag_scale = cur_d_vec.copy()
                                step_diag_scale[j_tr] = need_d
                                updated_trust = True
                    if updated_trust:
                        continue

            if (pole_jump and _sub >= 6) or lam_try >= cfg.max_lambda:
                break
            lam_try = min(max(lam_try * 10.0, 1e-6), cfg.max_lambda)
            lam = lam_try

        prev_theta = theta.copy()
        prev_chi2 = stats_cur.chi2_total

        if accepted:
            prev_accepted_delta = cand_theta - theta
            theta = cand_theta
            r_cur = cand_r
            w_cur = cand_w
            stats_cur = cand_stats
        else:
            # Still execute update/stop_when and snapshot before terminating on lambda saturation
            pass

        # Apply `update` and `stop_when` triggers
        theta_upd, stop_req, trig_reason = problem.apply_updates_and_check_stop(
            theta,
            prev_theta,
            reserved=reserved_ctx,
            rng=local_rng,
        )
        if not np.allclose(theta_upd, theta, rtol=0.0, atol=1e-15):
            theta, _ = problem.clamp_theta(
                theta_upd,
                record_hits=False,
                skip_default_step_guards=True,
                rand_xyz_only=True,
                cfg_rand_xyz=cfg.rand_xyz,
                wrap_xyz_mod_one=False,
            )
            r_cur, w_cur, stats_cur = _evaluate_objective(
                problem,
                cfg,
                theta,
                weights_cached=(None if cfg.recal_weighting_on_iter else weights_cached),
                y_obs_cached=y_obs_cached,
                bkg_cached=bkg_cached,
                kp_override=kp_final,
            )
            if cfg.recal_weighting_on_iter and problem.eval_weights_for_theta is not None and not cfg.only_penalties:
                weights_cached = w_cur
        elif accepted and cfg.recal_weighting_on_iter and problem.eval_weights_for_theta is not None and not cfg.only_penalties:
            weights_cached = np.asarray(problem.eval_weights_for_theta(theta), dtype=np.float64)
            w_cur = weights_cached
            base_st_rw = compute_fit_stats(
                y_obs_cached,
                r_cur,
                w_cur,
                problem.n_params,
                bkg=bkg_cached,
                penalty_chi2=0.0,
                restraint_chi2=0.0,
                only_penalties=cfg.only_penalties,
            )
            pen_rw, rest_rw, _, _, _, _, _ = _eval_penalties_and_restraints(
                problem,
                cfg,
                theta,
                fit_stats_hint=base_st_rw,
                need_derivs=False,
                kp_override=kp_final,
            )
            if pen_rw == 0.0 and rest_rw == 0.0:
                stats_cur = base_st_rw
            else:
                stats_cur = compute_fit_stats(
                    y_obs_cached,
                    r_cur,
                    w_cur,
                    problem.n_params,
                    bkg=bkg_cached,
                    penalty_chi2=pen_rw,
                    restraint_chi2=rest_rw,
                    only_penalties=cfg.only_penalties,
                )

        if stats_cur.chi2_total < best_chi2:
            best_chi2 = stats_cur.chi2_total
            best_chi2_theta = theta.copy()
            best_chi2_kp = kp_final
        if stats_cur.r_wp < best_rwp:
            best_rwp = stats_cur.r_wp
            best_rwp_theta = theta.copy()
            best_rwp_kp = kp_final

        iters_run = it
        step_norm = float(np.linalg.norm(theta - prev_theta))
        _skip_snap_d = (on_iteration is None or not getattr(on_iteration, "needs_snapshots", True)) and cfg.verbose < 0
        _snap_params = {} if _skip_snap_d else {spec.name: float(theta[j]) for j, spec in enumerate(problem.params)}
        snap = IterationSnapshot(
            cycle=cur_cycle,
            iter=it,
            chi2=stats_cur.chi2_total,
            r_wp=stats_cur.r_wp,
            r_p=stats_cur.r_p,
            r_exp=stats_cur.r_exp,
            gof=stats_cur.gof,
            marquardt_lambda=lam,
            step_norm=step_norm,
            accepted=accepted,
            temperature=cfg.temperature,
            theta=theta if _skip_snap_d else theta.copy(),
            params=_snap_params,
        )
        history.append(snap)
        if not _skip_snap_d:
            prm_history.append(
                {
                    "cycle": cur_cycle,
                    "iter": it,
                    "r_wp": stats_cur.r_wp,
                    "params": dict(_snap_params),
                }
            )
        rwp_history.append(stats_cur.r_wp)

        if on_iteration is not None:
            if (
                accepted
                and not cfg.only_penalties
                and r_cur.size > 0
                and y_obs_cached is not None
                and y_obs_cached.size == r_cur.size
                and problem.pattern_plot_meta
                and getattr(on_iteration, "animate_enabled", False)
            ):
                snap.patterns_snapshot = (
                    _build_live_pattern_frames(
                        problem.pattern_plot_meta, y_obs_cached, r_cur
                    )
                    or None
                )
            try:
                cb_res = on_iteration(snap)
            finally:
                snap.patterns_snapshot = None
            if cb_res is False:
                converged = False
                stop_reason = "cancelled"
                break

        if stop_req:
            converged = True
            stop_reason = trig_reason or "stop_when"
            break

        if problem.last_break_cycle_requested:
            if (
                manage_cycles
                and cfg.continue_after_convergence
                and not cfg.temperature_schedule
                and it < max_iters
                and (cfg.num_cycles is None or cycles_run < cfg.num_cycles)
            ):
                _apply_voc_and_restart()
                continue
            converged = True
            stop_reason = trig_reason or "break_flag"
            break

        if cfg.only_penalties and 0.0 <= stats_cur.chi2_total <= 1e-28:
            converged = True
            stop_reason = "chi2_zero"
            break

        if not accepted:
            if (
                manage_cycles
                and cfg.continue_after_convergence
                and not cfg.temperature_schedule
                and it < max_iters
                and (cfg.num_cycles is None or cycles_run < cfg.num_cycles)
                and (
                    cfg.rand_xyz is not None
                    or any(
                        sp.val_on_continue_expr is not None or sp.rand_xyz_expr is not None
                        for sp in problem.params
                    )
                )
            ):
                _apply_voc_and_restart()
                continue
            converged = True
            stop_reason = "lambda_saturated"
            break

        cur_bound_state = np.zeros(p, dtype=np.int8)
        for _jb, _spb in enumerate(problem.params):
            _vb = float(theta[_jb])
            if math.isfinite(_spb.min_val):
                _tlo = (1e-12 * abs(_spb.min_val)) if _spb.min_val != 0.0 else 1e-15
                if _vb <= _spb.min_val + _tlo:
                    cur_bound_state[_jb] = -1
                    continue
            if math.isfinite(_spb.max_val):
                _thi = (1e-12 * abs(_spb.max_val)) if _spb.max_val != 0.0 else 1e-15
                if _vb >= _spb.max_val - _thi:
                    cur_bound_state[_jb] = 1
        active_bounds_changed = bool(
            accepted
            and prev_bound_state is not None
            and not np.array_equal(cur_bound_state, prev_bound_state)
        )
        prev_bound_state = cur_bound_state

        abs_change = abs(prev_chi2 - stats_cur.chi2_total)
        rel_change = abs_change / max(abs(stats_cur.chi2_total), 1e-30)
        at_mach_floor = (
            abs_change <= 1e-14 * max(1.0, abs(stats_cur.chi2_total))
            and step_norm < 1e-6 * max(1.0, float(np.linalg.norm(theta)))
        )
        cycle_converged = (
            not active_bounds_changed
            and (
                (rel_change < cfg.chi2_convergence_criteria and step_norm < 1e-4 * max(1.0, float(np.linalg.norm(theta))))
                or (rel_change < 0.1 * cfg.chi2_convergence_criteria)
                or at_mach_floor
            )
        )

        if cycle_converged:
            if (
                manage_cycles
                and cfg.continue_after_convergence
                and not cfg.temperature_schedule
                and it < max_iters
                and (cfg.num_cycles is None or cycles_run < cfg.num_cycles)
            ):
                prev_voc_th = theta.copy()
                _apply_voc_and_restart()
                if (
                    np.allclose(theta, prev_voc_th, atol=1e-15, rtol=0.0)
                    and cfg.rand_xyz is None
                    and not any(sp.rand_xyz_expr is not None for sp in problem.params)
                ):
                    converged = True
                    stop_reason = "chi2_converged"
                    break
                continue
            converged = True
            stop_reason = "chi2_converged"
            break

    # Release large per-iteration Jacobian buffers before post-solve objective/error analysis
    _had_big_jac_end = (
        (j0 is not None and j0.nbytes > 256 * 1024 * 1024)
        or (_j_ref_b is not None and _j_ref_b.nbytes > 256 * 1024 * 1024)
    )
    j0 = None
    _j_ref_b = None
    j_eff = None
    r_eff = None
    if _had_big_jac_end:
        gc.collect()

    # Select final parameter vector according to TOPAS V6 save_best_chi2 / continue_after_convergence rules
    use_chi2_metric = bool(
        cfg.save_best_chi2
        or cfg.only_penalties
        or problem.eval_chi2_override is not None
        or r_cur.size == 0
    )
    if cfg.save_best_chi2:
        theta = best_chi2_theta.copy()
        kp_final = best_chi2_kp
    elif cfg.continue_after_convergence and manage_cycles:
        if use_chi2_metric:
            theta = best_chi2_theta.copy()
            kp_final = best_chi2_kp
        else:
            theta = best_rwp_theta.copy()
            kp_final = best_rwp_kp

    problem.refresh_dynamic_bounds(theta, {"Iter": float(iters_run), "Cycle": float(cur_cycle)})
    theta, limit_hits = problem.clamp_theta(theta, record_hits=(iters_run > 0))
    if stop_reason == "cancelled":
        r_final, w_final, stats_final = r_cur, w_cur, stats_cur
    else:
        try:
            r_final, w_final, stats_final = _evaluate_objective(
                problem,
                cfg,
                theta,
                weights_cached=(None if cfg.recal_weighting_on_iter else weights_cached),
                y_obs_cached=y_obs_cached,
                bkg_cached=bkg_cached,
                kp_override=kp_final,
            )
        except SolverCancelled:
            stop_reason = "cancelled"
            converged = False
            r_final, w_final, stats_final = r_cur, w_cur, stats_cur

    # Error analysis
    err_res: ErrorAnalysisResult | None = None
    suppress_c_norm = False
    if compute_errors and iters_run > 0 and stop_reason != "cancelled":
        from crystra.solver.errors_svd import compute_bootstrap_errors, compute_svd_errors

        if cfg.bootstrap_errors is not None and not cfg.only_penalties:
            err_res = compute_bootstrap_errors(
                problem,
                theta,
                cfg.bootstrap_errors,
                fraction=cfg.fraction_of_yobs_to_resample,
                resample_from_ycalc=cfg.resample_from_current_ycalc,
                determine_values_from_samples=cfg.determine_values_from_samples,
                seed=cfg.seed,
                config=cfg,
            )
            suppress_c_norm = True
            if cfg.determine_values_from_samples and err_res.bootstrap_means is not None:
                theta = err_res.bootstrap_means.copy()
                problem.refresh_dynamic_bounds(theta, {"Iter": float(iters_run), "Cycle": float(cur_cycle)})
                theta, limit_hits = problem.clamp_theta(theta, record_hits=True)
                r_final, w_final, stats_final, kp_final = _eval_objective_consistent(
                    problem,
                    cfg,
                    theta,
                    weights_cached=weights_cached,
                    y_obs_cached=y_obs_cached,
                    bkg_cached=bkg_cached,
                )
        elif (
            (cfg.do_errors or cfg.c_matrix_normalized or cfg.c_matrix or cfg.a_matrix or cfg.a_matrix_normalized)
            and not cfg.only_penalties
            and not cfg.no_normal_equations
            and r_final.size > 0
        ):
            if (
                last_exact_jac is not None
                and np.array_equal(last_exact_jac[0], theta)
                and np.array_equal(last_exact_jac[2], r_final)
            ):
                j_final = last_exact_jac[1]
            else:
                j_final = problem.compute_jacobian(theta, r0=r_final)
            w_safe = np.where(np.isfinite(w_final) & (w_final > 0.0), w_final, 0.0)
            w_sqrt = np.sqrt(w_safe)
            j_w = w_sqrt[:, None] * j_final
            a0_diag_f = np.sum(j_w * j_w, axis=0)
            g0_f = j_w.T @ (w_sqrt * r_final)
            last_a_dense = a_base_f = j_w.T @ j_w

            extra_a: np.ndarray | None = None
            if cfg.do_errors_include_restraints or cfg.do_errors_include_penalties:
                _, _, a_rest_f, _, a_pen_diag_f, _, _ = _eval_penalties_and_restraints(
                    problem,
                    cfg,
                    theta,
                    fit_stats_hint=stats_final,
                    need_derivs=True,
                    a0_diag=a0_diag_f,
                    g0=g0_f,
                )
                extra_a = np.zeros((p, p), dtype=np.float64)
                if cfg.do_errors_include_restraints:
                    extra_a = extra_a + a_rest_f
                if cfg.do_errors_include_penalties:
                    extra_a = extra_a + np.diag(a_pen_diag_f)
                last_a_dense = a_base_f + extra_a

            err_res = compute_svd_errors(
                j_w,
                stats_final.dof,
                stats_final.chi2_data,
                svd_tol=cfg.svd_rcond,
                use_lu=cfg.use_lu_for_errors,
                extra_a=extra_a,
            )

        if problem.callbacks and not cfg.only_penalties and problem.eval_chi2_override is None:
            problem.eval_residuals(theta)

    esd_vec = err_res.esds if err_res is not None else None
    cov_mat = err_res.cov_matrix if err_res is not None else None
    c_mat = err_res.c_matrix if err_res is not None else None
    corr_norm = (
        err_res.corr_matrix_normalized
        if (err_res is not None and not suppress_c_norm and (cfg.do_errors or cfg.c_matrix_normalized))
        else None
    )

    a_mat_out = last_a_dense
    if cfg.a_matrix_normalized and corr_norm is not None:
        a_mat_norm_out = corr_norm.copy()
    elif cfg.a_matrix_normalized and last_a_dense is not None:
        from crystra.solver.errors_svd import compute_normalized_corr_matrix

        a_mat_norm_out = compute_normalized_corr_matrix(last_a_dense)
    else:
        a_mat_norm_out = None

    if cfg.out_a_matrix_path and last_a_dense is not None:
        out_a_path = Path(cfg.out_a_matrix_path)
        if not out_a_path.is_absolute():
            base_dir = getattr(cfg, "base_dir", None)
            if base_dir is not None:
                out_a_path = Path(base_dir) / out_a_path
            elif problem.doc is not None and getattr(problem.doc, "source_name", ""):
                src_n = str(problem.doc.source_name)
                if not src_n.startswith("<"):
                    p_src = Path(src_n)
                    if p_src.parent != Path(".") or p_src.is_absolute():
                        out_a_path = p_src.parent / out_a_path
        write_a_matrix_file(
            out_a_path,
            last_a_dense,
            problem.param_names(),
            theta,
            prm_filter=cfg.a_matrix_prm_filter,
        )

    if populate_params:
        params_out, esds_out, limits_out = _populate_params_and_equations(
            problem,
            theta,
            esd_vec,
            cov_mat,
            limit_hits,
            iters_run=iters_run,
            no_limit_warnings=cfg.no_limit_warnings,
        )
    else:
        params_out, esds_out, limits_out = {}, {}, {}

    named_hits: dict[int | str, tuple[str, float]] = {}
    anon_hit_counts = Counter(
        sp.name
        for sp in problem.params
        if sp.param_id is None and sp.name and not sp.name.startswith("__anon_")
    )
    for j, hit in limit_hits.items():
        spec = problem.params[j]
        if spec.param_id is not None:
            named_hits[spec.param_id] = hit
        if spec.name and not spec.name.startswith("__anon_"):
            named_hits.setdefault(spec.name, hit)
            if spec.param_id is None and anon_hit_counts[spec.name] > 1:
                qual_key = (
                    f"{spec.name}#scope_{id(spec.scope_node)}"
                    if spec.scope_node is not None
                    else f"{spec.name}#idx_{j}"
                )
                named_hits[qual_key] = hit

    return SolveResult(
        theta=theta,
        esds=esds_out,
        cov_matrix=cov_mat,
        c_matrix=c_mat,
        corr_matrix_normalized=corr_norm,
        corr_labels=problem.corr_labels(),
        a_matrix=a_mat_out,
        a_matrix_normalized=a_mat_norm_out,
        params=params_out,
        limits=limits_out,
        chi2=stats_final.chi2_total,
        chi2_data=stats_final.chi2_data,
        r_wp=stats_final.r_wp,
        r_p=stats_final.r_p,
        r_exp=stats_final.r_exp,
        gof=stats_final.gof,
        r_wp_dash=stats_final.r_wp_dash,
        r_p_dash=stats_final.r_p_dash,
        r_exp_dash=stats_final.r_exp_dash,
        weighted_dw=stats_final.weighted_dw,
        converged=converged,
        stop_reason=stop_reason,
        iters_run=iters_run,
        cycles_run=cycles_run,
        limit_hits=named_hits,
        history=history,
        prm_history=prm_history,
        rwp_history=rwp_history,
        a_matrix_report=a_matrix_report,
        extra_state=(
            {
                **({"kp_final": kp_final} if kp_final is not None else {}),
                **({"_last_exact_jac": last_exact_jac} if last_exact_jac is not None else {}),
            }
            if (manage_cycles or compute_errors)
            else {
                **({"kp_final": kp_final} if kp_final is not None else {}),
                **({"_last_exact_jac": last_exact_jac} if last_exact_jac is not None else {}),
                "_last_eval": (theta.copy(), r_cur, w_cur, stats_cur),
                "_lam_final": float(lam),
            }
        ),
        callbacks=dict(problem.callbacks),
    )


__all__ = [
    "IterationCallback",
    "run_lm",
]
