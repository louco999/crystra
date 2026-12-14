"""SVD/LU covariance, bootstrap error estimation, and CAS ESD propagation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence
import warnings

import numpy as np

from crystra.inp.ast_nodes import AstNode, InpDocument, ParamDef
from crystra.inp.expr import (
    BinaryOpNode,
    BlockExprNode,
    CallNode,
    ConstantNode,
    EvalContext,
    ExprEvalError,
    ExprNode,
    ScopedExprNode,
    UnaryOpNode,
    UserFunction,
    VarNode,
)
from crystra.solver.problem import (
    OptimizationProblem,
    SolverConfig,
    SolverConfigError,
    build_scoped_eval_context,
)


@dataclass
class ErrorAnalysisResult:
    """Covariance, unscaled C-matrix, ESDs, and normalized correlation matrix."""

    esds: np.ndarray
    cov_matrix: np.ndarray
    c_matrix: np.ndarray
    corr_matrix_normalized: np.ndarray
    rank: int
    singular_values: np.ndarray
    method: str = "svd"
    bootstrap_means: np.ndarray | None = None
    suppress_corr_matrix: bool = False


def compute_normalized_corr_matrix(mat: np.ndarray) -> np.ndarray:
    """Compute symmetric integer percentage correlation matrix in [-100, 100]."""
    arr = np.asarray(mat, dtype=np.float64)
    p = arr.shape[0]
    if p == 0:
        return np.zeros((0, 0), dtype=np.int64)

    diag = np.diag(arr)
    valid_d = np.isfinite(diag) & (np.abs(diag) > 1e-30)
    abs_d = np.where(valid_d, np.abs(diag), 0.0)
    denom = np.sqrt(abs_d[:, None] * abs_d[None, :])
    valid_pair = valid_d[:, None] & valid_d[None, :] & (denom > 0.0) & np.isfinite(arr)
    pct = np.zeros((p, p), dtype=np.float64)
    np.divide(100.0 * arr, denom, out=pct, where=valid_pair)
    pct = np.clip(pct, -100.0, 100.0)
    out = np.where(pct != 0.0, np.copysign(np.floor(np.abs(pct) + 0.5), pct), 0.0).astype(np.int64)
    if p > 1:
        il = np.tril_indices(p, -1)
        out[il] = out.T[il]
    diag_vals = np.where(valid_d, np.where(diag > 0.0, 100, -100), 100).astype(np.int64)
    np.fill_diagonal(out, diag_vals)
    return out


def compute_svd_errors(
    J: np.ndarray,
    w: np.ndarray | Sequence[float] | int | float | None = None,
    dof: int | float | None = None,
    use_lu: bool = False,
    *,
    chi2: float | None = None,
    residuals: np.ndarray | None = None,
    svd_tol: float = 1e-12,
    extra_a: np.ndarray | None = None,
) -> ErrorAnalysisResult:
    """Compute covariance, C-matrix, ESDs, and normalized correlations via SVD or LU.

    Supports both calling conventions:
      - ``compute_svd_errors(J_unweighted, w=w, dof=2, use_lu=False, chi2=..., residuals=...)``
      - ``compute_svd_errors(J_weighted, dof, chi2, use_lu=False)``
    """
    j_arr = np.asarray(J, dtype=np.float64)
    if j_arr.ndim != 2:
        raise ValueError(f"Expected 2D Jacobian, got shape {j_arr.shape}")
    m, p = j_arr.shape

    if w is None:
        j_w = j_arr
        eff_dof = max(1, int(dof) if dof is not None else max(1, m - p))
        if chi2 is not None:
            chi2_val = float(chi2)
        elif residuals is not None:
            r_arr = np.asarray(residuals, dtype=np.float64)
            chi2_val = float(np.sum(r_arr * r_arr))
        else:
            chi2_val = float(eff_dof)
    elif isinstance(w, (int, np.integer)):
        eff_dof = max(1, int(w))
        j_w = j_arr
        if chi2 is not None:
            chi2_val = float(chi2)
        elif dof is not None:
            chi2_val = float(dof)
        elif residuals is not None:
            r_arr = np.asarray(residuals, dtype=np.float64)
            chi2_val = float(np.sum(r_arr * r_arr))
        else:
            chi2_val = float(eff_dof)
    elif isinstance(w, (float, np.floating)):
        w_val = float(w) if math.isfinite(float(w)) and float(w) > 0.0 else 0.0
        j_w = math.sqrt(w_val) * j_arr
        eff_dof = max(1, int(dof) if dof is not None else max(1, m - p))
        if chi2 is not None:
            chi2_val = float(chi2)
        elif residuals is not None:
            r_arr = np.asarray(residuals, dtype=np.float64)
            chi2_val = float(w_val * np.sum(r_arr * r_arr))
        else:
            chi2_val = float(eff_dof)
    else:
        w_arr = np.asarray(w, dtype=np.float64)
        if w_arr.size != m:
            raise ValueError(f"Weight vector length {w_arr.size} != Jacobian rows {m}")
        w_safe = np.where(np.isfinite(w_arr) & (w_arr > 0.0), w_arr, 0.0)
        w_sqrt = np.sqrt(w_safe)
        j_w = w_sqrt[:, None] * j_arr
        eff_dof = max(1, int(dof) if dof is not None else max(1, m - p))
        if chi2 is not None:
            chi2_val = float(chi2)
        elif residuals is not None:
            r_arr = np.asarray(residuals, dtype=np.float64)
            chi2_val = float(np.sum(w_safe * (r_arr * r_arr)))
        else:
            chi2_val = float(eff_dof)

    if p == 0:
        return ErrorAnalysisResult(
            esds=np.zeros(0, dtype=np.float64),
            cov_matrix=np.zeros((0, 0), dtype=np.float64),
            c_matrix=np.zeros((0, 0), dtype=np.float64),
            corr_matrix_normalized=np.zeros((0, 0), dtype=np.int64),
            rank=0,
            singular_values=np.zeros(0, dtype=np.float64),
            method="lu" if use_lu else "svd",
        )

    s2 = max(0.0, chi2_val) / float(max(1, eff_dof))

    def _svd_invert_j() -> tuple[np.ndarray, int, np.ndarray]:
        if extra_a is None:
            if m == 0:
                return np.zeros((p, p), dtype=np.float64), 0, np.zeros(p, dtype=np.float64)
            if m > 2 * p:
                r_mat = np.linalg.qr(j_w, mode="r")
                _u, s_vals, vt = np.linalg.svd(r_mat, full_matrices=False)
            else:
                _u, s_vals, vt = np.linalg.svd(j_w, full_matrices=False)
            s_max = float(np.max(s_vals)) if s_vals.size > 0 else 0.0
            cutoff = float(svd_tol) * s_max
            keep = s_vals > cutoff
            rank_val = int(np.count_nonzero(keep))
            inv_s2 = np.zeros_like(s_vals)
            if s_max > 0.0:
                inv_s2[keep] = 1.0 / (s_vals[keep] ** 2)
            c_mat = (vt.T * inv_s2) @ vt
            c_mat = 0.5 * (c_mat + c_mat.T)
            return c_mat, rank_val, s_vals
        a_mat = j_w.T @ j_w + np.asarray(extra_a, dtype=np.float64)
        a_mat = 0.5 * (a_mat + a_mat.T)
        u_a, s_vals, vt_a = np.linalg.svd(a_mat)
        s_max = float(np.max(s_vals)) if s_vals.size > 0 else 0.0
        cutoff = float(svd_tol) * s_max
        keep = s_vals > cutoff
        rank_val = int(np.count_nonzero(keep))
        inv_s = np.zeros_like(s_vals)
        if s_max > 0.0:
            inv_s[keep] = 1.0 / s_vals[keep]
        c_mat = (vt_a.T * inv_s) @ u_a.T
        c_mat = 0.5 * (c_mat + c_mat.T)
        return c_mat, rank_val, np.sqrt(np.maximum(s_vals, 0.0))

    method_used = "svd"
    c_mat: np.ndarray
    rank_val: int
    s_vals: np.ndarray

    if use_lu:
        a_mat = j_w.T @ j_w
        if extra_a is not None:
            a_mat = a_mat + np.asarray(extra_a, dtype=np.float64)
        a_mat = 0.5 * (a_mat + a_mat.T)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                c_lu = np.linalg.inv(a_mat)
            c_lu = 0.5 * (c_lu + c_lu.T)
            if not np.all(np.isfinite(c_lu)):
                raise np.linalg.LinAlgError("Non-finite LU inverse")
            c_mat = c_lu
            if m > 0:
                if extra_a is None and p >= 256:
                    eig_vals = np.linalg.eigvalsh(a_mat)[::-1]
                    if eig_vals.size > 0 and (
                        float(eig_vals[-1]) >= 1e-10 * max(0.0, float(eig_vals[0]))
                        or float(svd_tol) >= 1e-7
                    ):
                        s_vals = np.sqrt(np.maximum(0.0, eig_vals))
                    elif m > 2 * p:
                        r_err = np.linalg.qr(j_w, mode="r")
                        s_vals = np.linalg.svd(r_err, compute_uv=False)
                    else:
                        s_vals = np.linalg.svd(j_w, compute_uv=False)
                elif m > 2 * p:
                    r_err = np.linalg.qr(j_w, mode="r")
                    s_vals = np.linalg.svd(r_err, compute_uv=False)
                else:
                    s_vals = np.linalg.svd(j_w, compute_uv=False)
            else:
                s_vals = np.zeros(p)
            s_max = float(np.max(s_vals)) if s_vals.size > 0 else 0.0
            rank_val = int(np.count_nonzero(s_vals > float(svd_tol) * s_max)) if s_max > 0.0 else 0
            method_used = "lu"
        except Exception:
            c_mat, rank_val, s_vals = _svd_invert_j()
            method_used = "svd_fallback"
    else:
        c_mat, rank_val, s_vals = _svd_invert_j()

    cov_mat = s2 * c_mat
    cov_mat = np.where(np.isfinite(cov_mat), cov_mat, 0.0)
    c_mat = np.where(np.isfinite(c_mat), c_mat, 0.0)

    esds = np.sqrt(np.maximum(0.0, np.abs(np.diag(cov_mat))))
    corr_norm = compute_normalized_corr_matrix(c_mat)

    return ErrorAnalysisResult(
        esds=esds,
        cov_matrix=cov_mat,
        c_matrix=c_mat,
        corr_matrix_normalized=corr_norm,
        rank=rank_val,
        singular_values=s_vals,
        method=method_used,
    )


def compute_bootstrap_errors(
    problem: OptimizationProblem,
    theta_opt: np.ndarray,
    n_samples: int,
    *,
    fraction: float = 0.37,
    resample_from_ycalc: bool = False,
    determine_values_from_samples: bool = False,
    seed: int | None = None,
    config: SolverConfig | None = None,
) -> ErrorAnalysisResult:
    """Estimate parameter ESDs and covariance by bootstrap resampling."""
    if n_samples <= 0:
        raise SolverConfigError(f"bootstrap_errors requires >= 1 sample, got {n_samples}")
    if not math.isfinite(fraction) or not (0.0 < fraction <= 1.0):
        raise SolverConfigError(f"fraction_of_yobs_to_resample must be in (0, 1], got {fraction}")

    from crystra.solver.lsq_lm import run_lm

    th_opt = np.asarray(theta_opt, dtype=np.float64)
    p = th_opt.size
    if p == 0:
        return ErrorAnalysisResult(
            esds=np.zeros(0, dtype=np.float64),
            cov_matrix=np.zeros((0, 0), dtype=np.float64),
            c_matrix=np.zeros((0, 0), dtype=np.float64),
            corr_matrix_normalized=np.zeros((0, 0), dtype=np.int64),
            rank=0,
            singular_values=np.zeros(0, dtype=np.float64),
            method="bootstrap",
            bootstrap_means=np.zeros(0, dtype=np.float64),
            suppress_corr_matrix=True,
        )

    r_opt = np.asarray(problem.eval_residuals(th_opt), dtype=np.float64)
    w_base = np.asarray(problem.eval_weights(), dtype=np.float64)
    m = int(r_opt.size)
    if m == 0:
        return ErrorAnalysisResult(
            esds=np.zeros(p, dtype=np.float64),
            cov_matrix=np.zeros((p, p), dtype=np.float64),
            c_matrix=np.zeros((p, p), dtype=np.float64),
            corr_matrix_normalized=np.eye(p, dtype=np.int64) * 100,
            rank=0,
            singular_values=np.zeros(p, dtype=np.float64),
            method="bootstrap",
            bootstrap_means=th_opt.copy(),
            suppress_corr_matrix=True,
        )

    w_safe = np.where(np.isfinite(w_base) & (w_base > 0.0), w_base, 0.0)
    y_obs_base = (
        np.asarray(problem.eval_yobs(), dtype=np.float64)
        if problem.eval_yobs is not None
        else None
    )
    y_calc_cur = (y_obs_base - r_opt) if y_obs_base is not None else None

    rng = np.random.default_rng(12345 if seed is None else int(seed))
    k_draw = max(1, int(round(float(fraction) * m)))

    base_cfg = config if config is not None else problem.config
    j_opt = np.asarray(problem.compute_jacobian(th_opt, r0=r_opt), dtype=np.float64)
    if j_opt.ndim == 1:
        j_opt = j_opt[:, None]
    orig_eval_jac = problem.eval_jacobian

    boot_fast_cfg = SolverConfig(
        iters=max(3, min(int(base_cfg.iters), 4)),
        marquardt_constant=max(1e-4, float(base_cfg.marquardt_constant)),
        chi2_convergence_criteria=max(float(base_cfg.chi2_convergence_criteria), 1e-5),
        do_errors=False,
        use_lu=base_cfg.use_lu,
        approximate_a=base_cfg.approximate_a,
        a_matrix_element_tol=base_cfg.a_matrix_element_tol,
        percent_zeros_before_sparse_a=base_cfg.percent_zeros_before_sparse_a,
        no_normal_equations=base_cfg.no_normal_equations,
        line_min=base_cfg.line_min,
        use_extrapolation=base_cfg.use_extrapolation,
        recal_weighting_on_iter=base_cfg.recal_weighting_on_iter,
        only_penalties=False,
        pen_weight=base_cfg.pen_weight,
        penalties_weighting_k1=base_cfg.penalties_weighting_k1,
        penalties_weighting_k1_expr=base_cfg.penalties_weighting_k1_expr,
        bootstrap_errors=None,
        del_approx=base_cfg.del_approx,
    )
    boot_fallback_cfg = SolverConfig(
        iters=max(4, min(int(base_cfg.iters), 12)),
        marquardt_constant=boot_fast_cfg.marquardt_constant,
        chi2_convergence_criteria=boot_fast_cfg.chi2_convergence_criteria,
        do_errors=False,
        use_lu=base_cfg.use_lu,
        approximate_a=base_cfg.approximate_a,
        a_matrix_element_tol=base_cfg.a_matrix_element_tol,
        percent_zeros_before_sparse_a=base_cfg.percent_zeros_before_sparse_a,
        no_normal_equations=base_cfg.no_normal_equations,
        line_min=base_cfg.line_min,
        use_extrapolation=base_cfg.use_extrapolation,
        recal_weighting_on_iter=base_cfg.recal_weighting_on_iter,
        only_penalties=False,
        pen_weight=base_cfg.pen_weight,
        penalties_weighting_k1=base_cfg.penalties_weighting_k1,
        penalties_weighting_k1_expr=base_cfg.penalties_weighting_k1_expr,
        bootstrap_errors=None,
        del_approx=base_cfg.del_approx,
    )

    samples = np.empty((int(n_samples), p), dtype=np.float64)
    sigma_pts = np.where(w_safe > 0.0, 1.0 / np.sqrt(np.maximum(w_safe, 1e-30)), 0.0)

    for b in range(int(n_samples)):
        idx = rng.integers(0, m, size=k_draw)
        counts = np.bincount(idx, minlength=m).astype(np.float64)

        if resample_from_ycalc:
            noise = rng.normal(0.0, sigma_pts)
            if y_obs_base is not None and y_calc_cur is not None:
                y_star = y_calc_cur + noise

                def _res_boot(th: np.ndarray, y_s: np.ndarray = y_star) -> np.ndarray:
                    r_orig = r_opt if np.array_equal(th, th_opt) else np.asarray(problem.eval_residuals(th), dtype=np.float64)
                    return r_orig + (y_s - y_obs_base)  # type: ignore[operator]
            else:
                def _res_boot(th: np.ndarray, nz: np.ndarray = noise) -> np.ndarray:
                    r_orig = r_opt if np.array_equal(th, th_opt) else np.asarray(problem.eval_residuals(th), dtype=np.float64)
                    return r_orig + nz

            w_boot = w_safe * counts
        else:
            def _res_boot(th: np.ndarray) -> np.ndarray:
                if np.array_equal(th, th_opt):
                    return r_opt
                return np.asarray(problem.eval_residuals(th), dtype=np.float64)

            w_boot = w_safe * counts

        ew_theta_boot = None
        if problem.eval_weights_for_theta is not None:
            orig_ew_theta = problem.eval_weights_for_theta
            cnt_arr = counts
            ew_theta_boot = lambda th, _ew=orig_ew_theta, _c=cnt_arr: (
                np.asarray(_ew(th), dtype=np.float64) * _c
            )

        use_exact_jac = [False]

        def _jac_boot(th: np.ndarray) -> np.ndarray:
            if not use_exact_jac[0] or np.array_equal(th, th_opt):
                return j_opt
            if orig_eval_jac is not None:
                return np.asarray(orig_eval_jac(th), dtype=np.float64)
            return np.asarray(problem.compute_jacobian(th), dtype=np.float64)

        sub_prob = OptimizationProblem(
            params=problem.params,
            eval_residuals=_res_boot,
            eval_weights=lambda wb=w_boot: wb,
            eval_yobs=problem.eval_yobs,
            eval_bkg=problem.eval_bkg,
            eval_weights_for_theta=ew_theta_boot,
            eval_penalties=problem.eval_penalties,
            eval_penalty_scalars=problem.eval_penalty_scalars,
            eval_restraints=problem.eval_restraints,
            eval_jacobian=_jac_boot,
            doc=problem.doc,
            config=boot_fast_cfg,
            unrefined_params=problem.unrefined_params,
            x_range=problem.x_range,
            yobs_dx_callback=getattr(problem, "_yobs_dx_cb", None),
        )
        if "_make_ctx" in problem.__dict__:
            orig_sub_make_ctx = sub_prob._make_ctx
            parent_make_ctx = problem._make_ctx

            def _boot_make_ctx(
                th: np.ndarray,
                scope_node: Any = None,
                reserved: dict[str, float] | None = None,
                rng: Any = None,
                val_override: float | None = None,
                change_override: float | None = None,
            ) -> Any:
                ctx_sub = orig_sub_make_ctx(
                    th,
                    scope_node=scope_node,
                    reserved=reserved,
                    rng=rng,
                    val_override=val_override,
                    change_override=change_override,
                )
                ctx_par = parent_make_ctx(
                    th,
                    scope_node=scope_node,
                    reserved=reserved,
                    rng=rng,
                    val_override=val_override,
                    change_override=change_override,
                )
                for cb_k, cb_v in ctx_par.callbacks.items():
                    ctx_sub.callbacks.setdefault(cb_k, cb_v)
                return ctx_sub

            sub_prob._make_ctx = _boot_make_ctx  # type: ignore[method-assign]
        r0_b = _res_boot(th_opt)
        w0_b = ew_theta_boot(th_opt) if ew_theta_boot is not None else w_boot
        chi2_0_b = float(np.sum(np.where(np.isfinite(w0_b) & (w0_b > 0.0), w0_b, 0.0) * (r0_b * r0_b)))
        res_b = run_lm(sub_prob, boot_fast_cfg, initial_theta=th_opt)
        if not math.isfinite(res_b.chi2) or res_b.chi2 > chi2_0_b * (1.0 + 1e-6):
            use_exact_jac[0] = True
            sub_prob.config = boot_fallback_cfg
            res_b = run_lm(sub_prob, boot_fallback_cfg, initial_theta=th_opt)
        samples[b] = res_b.theta
        if resample_from_ycalc and y_obs_base is not None:
            r_b = np.asarray(problem.eval_residuals(res_b.theta), dtype=np.float64)
            y_calc_cur = y_obs_base - r_b

    means = np.mean(samples, axis=0)
    if n_samples == 1:
        cov_mat = np.zeros((p, p), dtype=np.float64)
    else:
        cov_raw = np.cov(samples, rowvar=False, ddof=1)
        cov_mat = np.atleast_2d(np.asarray(cov_raw, dtype=np.float64))
        cov_mat = 0.5 * (cov_mat + cov_mat.T)
        cov_mat = np.where(np.isfinite(cov_mat), cov_mat, 0.0)

    esds = np.sqrt(np.maximum(0.0, np.diag(cov_mat)))
    corr_norm = compute_normalized_corr_matrix(cov_mat)

    return ErrorAnalysisResult(
        esds=esds,
        cov_matrix=cov_mat,
        c_matrix=cov_mat.copy(),
        corr_matrix_normalized=corr_norm,
        rank=p,
        singular_values=np.zeros(p, dtype=np.float64),
        method="bootstrap",
        bootstrap_means=means if determine_values_from_samples else th_opt.copy(),
        suppress_corr_matrix=True,
    )


def _contains_nondiff_or_get(expr: ExprNode, functions: dict[str, UserFunction] | None = None) -> bool:
    """Return True if expr uses Get(), Error(), user functions, or control-flow blocks."""
    if isinstance(expr, CallNode):
        if expr.func in ("Get", "Error", "Get_Prm_Error", "If", "Sum", "For", "Prm_There", "Obj_There"):
            return True
        if functions and expr.func in functions:
            return True
        return any(_contains_nondiff_or_get(a, functions) for a in expr.args)
    if isinstance(expr, BinaryOpNode):
        return _contains_nondiff_or_get(expr.left, functions) or _contains_nondiff_or_get(expr.right, functions)
    if isinstance(expr, UnaryOpNode):
        return _contains_nondiff_or_get(expr.operand, functions)
    if isinstance(expr, ConstantNode):
        return _contains_nondiff_or_get(expr.inner, functions)
    if isinstance(expr, ScopedExprNode):
        return _contains_nondiff_or_get(expr.inner, functions)
    if isinstance(expr, BlockExprNode):
        return True
    return False


def _collect_all_expr_refs(
    expr: ExprNode,
    functions: dict[str, UserFunction] | None = None,
) -> set[str]:
    """Collect variable names plus single-argument Get(name) references."""
    refs = set(expr.referenced_params(functions))

    def _walk(node: ExprNode) -> None:
        if isinstance(node, CallNode):
            if node.func == "Get" and len(node.args) == 1:
                a0 = node.args[0]
                if isinstance(a0, VarNode):
                    refs.add(a0.name)
            for a in node.args:
                _walk(a)
        elif isinstance(node, BinaryOpNode):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, UnaryOpNode):
            _walk(node.operand)
        elif isinstance(node, ConstantNode):
            _walk(node.inner)
        elif isinstance(node, ScopedExprNode):
            _walk(node.inner)

    _walk(expr)
    return refs


def propagate_expr_esd(
    expr: ExprNode,
    cov_matrix: np.ndarray | ErrorAnalysisResult,
    param_names: Sequence[str] | EvalContext | None = None,
    param_ids: Sequence[int] | None = None,
    ctx: EvalContext | None = None,
    doc: InpDocument | None = None,
    scope_node: AstNode | None = None,
    *,
    correlated: bool = False,
    sens_cache: dict[tuple[int, int], tuple[np.ndarray, dict[int | str, float]] | None] | None = None,
    root_pdef_id: int | None = None,
) -> float:
    """Propagate parameter uncertainties through a CAS expression DAG.

    Supports both the concise ``SCOPE.md`` 3-argument signature
    ``propagate_expr_esd(expr, param_cov, ctx)`` (accepting ``np.ndarray`` or
    ``ErrorAnalysisResult``) and the full explicit signature
    ``propagate_expr_esd(expr, cov_matrix, param_names, param_ids, ctx, doc=..., scope_node=...)``.

    Walks dependent `ParamDef` equations back to independent active parameters
    and any `prm_with_error` parameters, using symbolic differentiation where
    available and central finite differences for `Get()` / `If()` / `Sum()` / blocks.

    By default (`correlated=False`), uses diagonal variance summation across
    independent parameters matching standard crystallographic convention:
        sigma_f = sqrt(sum((df/dp_k * sigma_k)^2))
    Setting `correlated=True` computes the full quadratic form sqrt(max(0, g^T C g)).
    """
    if isinstance(param_names, EvalContext):
        ctx = param_names
        param_names = None
    if ctx is None:
        raise TypeError("propagate_expr_esd() missing required argument 'ctx'")

    cov_raw = cov_matrix.cov_matrix if isinstance(cov_matrix, ErrorAnalysisResult) else cov_matrix
    cov = np.asarray(cov_raw, dtype=np.float64)
    if cov.ndim == 0:
        cov = cov.reshape(1, 1) if cov.size == 1 else np.zeros((0, 0), dtype=np.float64)
    elif cov.ndim == 1:
        cov = np.diag(cov)
    p_cov = int(cov.shape[0]) if cov.ndim == 2 and cov.size > 0 else 0

    if doc is None:
        doc = getattr(ctx, "_solver_doc", None) or getattr(ctx, "doc", None)
    if scope_node is None:
        scope_node = getattr(ctx, "_solver_scope_node", None) or (doc.root if doc is not None else None)

    resolved_names: list[str]
    resolved_ids: Sequence[int] | None = param_ids
    if param_names is None:
        ctx_names = getattr(ctx, "_solver_param_names", None)
        ctx_ids = getattr(ctx, "_solver_param_ids", None)
        if ctx_names is not None and len(ctx_names) == p_cov:
            resolved_names = [str(n) for n in ctx_names]
            if resolved_ids is None and ctx_ids is not None:
                resolved_ids = list(ctx_ids)
        elif doc is not None:
            ref_pdefs = doc.params.refined_params()
            if len(ref_pdefs) == p_cov:
                resolved_names = [pd.name for pd in ref_pdefs]
                if resolved_ids is None:
                    resolved_ids = [pd.id for pd in ref_pdefs]
            elif p_cov > 0 and len(ref_pdefs) > p_cov:
                resolved_names = [pd.name for pd in ref_pdefs[:p_cov]]
                if resolved_ids is None:
                    resolved_ids = [pd.id for pd in ref_pdefs[:p_cov]]
            else:
                resolved_names = [str(k) for k in list(ctx.params.keys())[:p_cov]]
        else:
            keys = [str(k) for k in ctx.params.keys()]
            if len(keys) >= p_cov:
                resolved_names = keys[:p_cov]
            elif len(ctx.param_esds) >= p_cov:
                resolved_names = [str(k) for k in list(ctx.param_esds.keys())[:p_cov]]
            else:
                refs = sorted(_collect_all_expr_refs(expr, ctx.functions))
                if len(refs) >= p_cov:
                    resolved_names = refs[:p_cov]
                else:
                    resolved_names = [f"_p{i}" for i in range(p_cov)]
    else:
        resolved_names = [str(n) for n in param_names]

    p = len(resolved_names)
    if cov.shape != (p, p) and p > 0:
        raise ValueError(f"cov_matrix shape {cov.shape} != ({p}, {p})")

    _meta_hit = None
    if sens_cache is not None:
        _meta_entry = sens_cache.get((-3, -3))
        if (
            isinstance(_meta_entry, tuple)
            and len(_meta_entry) == 7
            and _meta_entry[0] is cov_raw
            and _meta_entry[1] is resolved_names
            and _meta_entry[2] is resolved_ids
            and _meta_entry[3] is doc
        ):
            _meta_hit = _meta_entry

    if _meta_hit is not None:
        diag_esds = _meta_hit[4]
        id_to_idx = _meta_hit[5]
        name_to_idx = _meta_hit[6]
    else:
        diag_esds = (
            np.sqrt(np.maximum(0.0, np.abs(np.diag(cov))))
            if p > 0
            else np.zeros(0, dtype=np.float64)
        )

        # Map active independent parameters by param_id and by name
        id_to_idx = {}
        if resolved_ids is not None:
            for idx, pid in enumerate(resolved_ids):
                if pid is not None:
                    id_to_idx[int(pid)] = idx
        name_to_idx = {str(nm): idx for idx, nm in enumerate(resolved_names)}
        if sens_cache is not None:
            sens_cache[(-3, -3)] = (cov_raw, resolved_names, resolved_ids, doc, diag_esds, id_to_idx, name_to_idx)  # type: ignore[assignment]

    pwe_esds: dict[int | str, tuple[float, float]] = {}
    if doc is not None:
        pwe_list = getattr(doc.params, "_cached_pwe_params", None)
        if pwe_list is None:
            pwe_list = [
                pd for pd in doc.params.all_params
                if pd.has_error_param and pd.esd is not None and pd.esd > 0.0
            ]
            try:
                setattr(doc.params, "_cached_pwe_params", pwe_list)
            except Exception:
                pass
        if pwe_list:
            for pdef in pwe_list:
                val = pdef.initial_value
                if pdef.name in ctx.params:
                    val = float(ctx.params[pdef.name])
                pwe_esds[pdef.id] = (val, float(pdef.esd))
                if not pdef.is_local and not pdef.is_auto:
                    pwe_esds[pdef.name] = (val, float(pdef.esd))

    # Build symbolic sensitivity vector when clean; fallback to central FD when needed
    local_sens_cache: dict[tuple[int, int], tuple[np.ndarray, dict[int | str, float]] | None] = (
        sens_cache if sens_cache is not None else {}
    )
    diff_cache: dict[tuple[int, str], ExprNode] | None = None
    if sens_cache is not None:
        raw_dfc = sens_cache.get((-5, -5))
        if isinstance(raw_dfc, dict):
            diff_cache = raw_dfc
        else:
            diff_cache = {}
            sens_cache[(-5, -5)] = diff_cache  # type: ignore[assignment]

    def _symbolic_sens(
        cur_expr: ExprNode,
        cur_scope: AstNode | None,
        visiting: frozenset[int],
    ) -> tuple[tuple[np.ndarray, dict[int | str, float]] | None, bool]:
        if _contains_nondiff_or_get(cur_expr, ctx.functions):
            return None, False
        grad_active = np.zeros(p, dtype=np.float64)
        grad_pwe: dict[int | str, float] = {}
        hit_cycle = False
        try:
            refs = cur_expr.referenced_params(ctx.functions)
        except Exception:
            return None, False

        for rname in refs:
            pdef: ParamDef | None = None
            if doc is not None:
                pdef = doc._lookup_param_in_scope(rname, cur_scope)
                if pdef is None:
                    found = doc._find_attr_on_scope(rname, cur_scope)
                    if isinstance(found, ParamDef):
                        pdef = found

            idx: int | None = None
            if pdef is not None and pdef.id in id_to_idx:
                idx = id_to_idx[pdef.id]
            elif rname in name_to_idx:
                idx = name_to_idx[rname]

            is_pwe = (
                (pdef is not None and pdef.has_error_param and (pdef.esd or 0.0) > 0.0)
                or (pdef is None and ctx.get_esd(rname) > 0.0 and idx is None)
            )

            if idx is not None or is_pwe:
                try:
                    if diff_cache is not None:
                        _dk = (id(cur_expr), rname)
                        d_expr = diff_cache.get(_dk)
                        if d_expr is None:
                            d_expr = cur_expr.diff(rname, ctx.functions)
                            diff_cache[_dk] = d_expr
                    else:
                        d_expr = cur_expr.diff(rname, ctx.functions)
                    if ctx.eval_in_scope is not None and cur_scope is not None:
                        deriv = float(ctx.eval_in_scope(d_expr, cur_scope, ctx))
                    else:
                        deriv = float(d_expr.eval_float(ctx))
                except Exception:
                    return None, hit_cycle
                if not math.isfinite(deriv):
                    return None, hit_cycle
                if idx is not None:
                    grad_active[idx] += deriv
                else:
                    pwe_key: int | str = pdef.id if pdef is not None else rname
                    grad_pwe[pwe_key] = grad_pwe.get(pwe_key, 0.0) + deriv
            elif pdef is not None and pdef.expr is not None:
                if pdef.id in visiting:
                    hit_cycle = True
                    continue
                sub_scope = pdef.owner_node or pdef.scope_node or cur_scope
                cache_key = (pdef.id, id(sub_scope))
                if cache_key in local_sens_cache:
                    sub = local_sens_cache[cache_key]
                else:
                    sub, sub_cycle = _symbolic_sens(pdef.expr, sub_scope, visiting | {pdef.id})
                    if sub_cycle:
                        hit_cycle = True
                    else:
                        local_sens_cache[cache_key] = sub
                if sub is None:
                    return None, hit_cycle
                sub_active, sub_pwe = sub
                if np.any(sub_active != 0.0) or sub_pwe:
                    try:
                        if diff_cache is not None:
                            _dk = (id(cur_expr), rname)
                            d_expr = diff_cache.get(_dk)
                            if d_expr is None:
                                d_expr = cur_expr.diff(rname, ctx.functions)
                                diff_cache[_dk] = d_expr
                        else:
                            d_expr = cur_expr.diff(rname, ctx.functions)
                        if ctx.eval_in_scope is not None and cur_scope is not None:
                            deriv = float(ctx.eval_in_scope(d_expr, cur_scope, ctx))
                        else:
                            deriv = float(d_expr.eval_float(ctx))
                    except Exception:
                        return None, hit_cycle
                    if not math.isfinite(deriv):
                        return None, hit_cycle
                    grad_active += deriv * sub_active
                    for pk, pv in sub_pwe.items():
                        grad_pwe[pk] = grad_pwe.get(pk, 0.0) + deriv * pv

        return (grad_active, grad_pwe), hit_cycle

    from crystra.inp.expr import (
        AssignNode,
        DefStmt,
        IfBlockStmt,
        LiteralNode,
        LocalFnStmt,
        ReturnStmt,
    )

    def _collect_direct_refs_and_dyn(node: ExprNode, functions: dict[str, UserFunction] | None) -> tuple[set[str], bool]:
        refs_out = set(node.referenced_params(functions))
        dyn = False
        stack: list[ExprNode] = [node]
        seen_uf: set[str] = set()
        while stack:
            cur = stack.pop()
            if isinstance(cur, CallNode):
                if cur.func in ("Error", "Get_Prm_Error", "Find_Child"):
                    dyn = True
                elif cur.func == "Get":
                    if len(cur.args) == 1 and isinstance(cur.args[0], VarNode):
                        refs_out.add(cur.args[0].name)
                    elif len(cur.args) == 1 and isinstance(cur.args[0], LiteralNode) and isinstance(cur.args[0].value, str):
                        refs_out.add(cur.args[0].value)
                    else:
                        dyn = True
                elif functions and cur.func in functions and cur.func not in seen_uf:
                    seen_uf.add(cur.func)
                    stack.append(functions[cur.func].body)
                stack.extend(cur.args)
            elif isinstance(cur, BinaryOpNode):
                stack.append(cur.left)
                stack.append(cur.right)
            elif isinstance(cur, UnaryOpNode):
                stack.append(cur.operand)
            elif isinstance(cur, (ConstantNode, ScopedExprNode)):
                stack.append(cur.inner)
            elif isinstance(cur, ReturnStmt):
                stack.append(cur.value)
            elif isinstance(cur, AssignNode):
                stack.append(cur.value)
            elif isinstance(cur, DefStmt):
                for _dn, de in cur.declarations:
                    if de is not None:
                        stack.append(de)
            elif isinstance(cur, BlockExprNode):
                stack.extend(cur.stmts)
                for uf in cur.local_functions.values():
                    stack.append(uf.body)
            elif isinstance(cur, LocalFnStmt):
                stack.append(cur.fn_def.body)
            elif isinstance(cur, IfBlockStmt):
                for c_br, sts_br in cur.branches:
                    stack.append(c_br)
                    stack.extend(sts_br)
                stack.extend(cur.else_stmts)
        return refs_out, dyn

    dep_cache: dict[tuple[int, int], tuple[frozenset[int], frozenset[str], bool]] | None = None
    if sens_cache is not None:
        raw_dc = sens_cache.get((-1, -1))
        if isinstance(raw_dc, dict):
            dep_cache = raw_dc
        else:
            dep_cache = {}
            sens_cache[(-1, -1)] = dep_cache  # type: ignore[assignment]
    else:
        dep_cache = {}

    def _collect_transitive_deps(
        cur_expr: ExprNode,
        cur_scope: AstNode | None,
        visiting: frozenset[int],
    ) -> tuple[frozenset[int], frozenset[str], bool]:
        d_refs, dyn = _collect_direct_refs_and_dyn(cur_expr, ctx.functions)
        ids_out: set[int] = set()
        names_out: set[str] = set(d_refs)
        if dyn:
            return frozenset(ids_out), frozenset(names_out), True
        if doc is None:
            return frozenset(ids_out), frozenset(names_out), False
        for rname in d_refs:
            pdef_r = doc._lookup_param_in_scope(rname, cur_scope)
            if pdef_r is None:
                found_r = doc._find_attr_on_scope(rname, cur_scope)
                if isinstance(found_r, ParamDef):
                    pdef_r = found_r
            if pdef_r is None:
                continue
            ids_out.add(int(pdef_r.id))
            if pdef_r.expr is not None and pdef_r.id not in visiting:
                sub_sc = pdef_r.owner_node or pdef_r.scope_node or cur_scope
                dkey = (int(pdef_r.id), id(sub_sc))
                cached_d = dep_cache.get(dkey)
                if cached_d is None:
                    cached_d = _collect_transitive_deps(pdef_r.expr, sub_sc, visiting | {pdef_r.id})
                    dep_cache[dkey] = cached_d
                sub_ids, sub_names, sub_dyn = cached_d
                ids_out.update(sub_ids)
                names_out.update(sub_names)
                if sub_dyn:
                    return frozenset(ids_out), frozenset(names_out), True
        return frozenset(ids_out), frozenset(names_out), False

    _root_ck = (int(root_pdef_id), id(scope_node)) if (root_pdef_id is not None and scope_node is not None) else None
    if _root_ck is not None and _root_ck in local_sens_cache:
        sym_res = local_sens_cache[_root_ck]
    else:
        sym_res, _sym_cycle = _symbolic_sens(expr, scope_node, frozenset())
        if _root_ck is not None and not _sym_cycle:
            local_sens_cache[_root_ck] = sym_res
    if sym_res is not None:
        grad_active, grad_pwe = sym_res
    else:
        vm_used = False
        dep_ids_fd, dep_names_fd, dyn_fd = _collect_transitive_deps(expr, scope_node, frozenset())
        grad_active = np.zeros(p, dtype=np.float64)
        grad_pwe = {}

        # Fast exact AD via scalar C++ VM when available and no dynamic/pwe terms block it
        _any_active_dep = bool(dep_ids_fd.intersection(id_to_idx)) or bool(dep_names_fd.intersection(name_to_idx))
        _any_pwe_dep = bool(pwe_esds) and (
            bool(dep_ids_fd.intersection(pwe_esds)) or bool(dep_names_fd.intersection(pwe_esds))
        )
        if not dyn_fd and not _any_active_dep and not _any_pwe_dep and not pwe_esds:
            vm_used = True
        elif (
            doc is not None
            and scope_node is not None
            and not dyn_fd
            and p > 0
        ):
            try:
                from crystra.inp._vm_bridge import VmActiveIndexMap, compile_expr_to_vm, get_native_vm

                vm_mod = get_native_vm()
                if vm_mod is not None:
                    has_extra_pwe = any(
                        rname not in name_to_idx and ctx.get_esd(rname) > 0.0
                        for rname in dep_names_fd
                    )
                    if not has_extra_pwe:
                        vm_prep_cache = sens_cache.get((-2, -2)) if sens_cache is not None else None
                        if isinstance(vm_prep_cache, tuple) and len(vm_prep_cache) == 6 and vm_prep_cache[0] == id(cov_matrix) and vm_prep_cache[1] == id(ctx.reserved):
                            _, _, res_keys_vm, active_id_to_idx_vm, active_name_to_idx_vm, base_vals_pair = vm_prep_cache
                            base_id_vals_vm, base_nm_ov_vm = base_vals_pair
                        else:
                            res_keys_vm = frozenset(str(k) for k in ctx.reserved.keys())
                            active_id_to_idx_vm = VmActiveIndexMap(id_to_idx, is_int_key=True)
                            active_name_to_idx_vm = VmActiveIndexMap(
                                {nm: idx for nm, idx in name_to_idx.items() if nm and not nm.startswith("__anon_")},
                                is_int_key=False,
                            )
                            base_id_vals_vm = dict(getattr(ctx, "_solver_id_values", None) or {})
                            base_nm_ov_vm = dict(getattr(ctx, "_solver_name_overrides", None) or {})
                            if sens_cache is not None:
                                sens_cache[(-2, -2)] = (
                                    id(cov_matrix),
                                    id(ctx.reserved),
                                    res_keys_vm,
                                    active_id_to_idx_vm,
                                    active_name_to_idx_vm,
                                    (base_id_vals_vm, base_nm_ov_vm),
                                )  # type: ignore[assignment]
                        def _has_scoped_param(nm_k: str) -> bool:
                            if doc.params.lookup(nm_k, scope_node) is not None:
                                return True
                            cur_sc = scope_node
                            while cur_sc is not None:
                                np_v = cur_sc.node_params.get(nm_k)
                                if isinstance(np_v, ParamDef):
                                    return True
                                av_v = cur_sc.attrs.get(nm_k)
                                if isinstance(av_v, ParamDef):
                                    return True
                                cur_sc = getattr(cur_sc, "parent", None)
                            return False

                        _eff_res_keys_vm = (
                            frozenset(
                                k for k in res_keys_vm
                                if not _has_scoped_param(k)
                            )
                            if res_keys_vm
                            else res_keys_vm
                        )
                        comp_vm = compile_expr_to_vm(
                            expr,
                            doc,
                            scope_node=scope_node,
                            mode="scalar",
                            scalar_res_keys=_eff_res_keys_vm,
                            active_id_to_idx=active_id_to_idx_vm,
                            active_name_to_idx=active_name_to_idx_vm,
                            allow_callbacks=False,
                        )
                        if comp_vm is not None:
                            n_base_vm = len(comp_vm.base_prm_specs)
                            base_prms_vm = np.empty(n_base_vm, dtype=np.float64)
                            pwe_slots_vm: list[tuple[int, int | str]] = []
                            vm_ok = True
                            for slot, (pid_s, pname_s, allow_nm_s, init_v_s, act_i_s) in enumerate(comp_vm.base_prm_specs):
                                is_pwe_slot = False
                                pwe_key_slot: int | str = pid_s
                                if pid_s in pwe_esds:
                                    is_pwe_slot = True
                                    pwe_key_slot = pid_s
                                elif allow_nm_s and pname_s in pwe_esds:
                                    is_pwe_slot = True
                                    pwe_key_slot = pname_s
                                elif allow_nm_s and pname_s not in name_to_idx and ctx.get_esd(pname_s) > 0.0:
                                    vm_ok = False
                                    break
                                if is_pwe_slot:
                                    pwe_slots_vm.append((slot, pwe_key_slot))
                                if pid_s in base_id_vals_vm:
                                    base_prms_vm[slot] = float(base_id_vals_vm[pid_s])
                                elif allow_nm_s and pname_s in base_nm_ov_vm:
                                    base_prms_vm[slot] = float(base_nm_ov_vm[pname_s])
                                elif act_i_s >= 0 and resolved_names[act_i_s] in ctx.params:
                                    base_prms_vm[slot] = float(ctx.params[resolved_names[act_i_s]])
                                elif allow_nm_s:
                                    try:
                                        base_prms_vm[slot] = float(ctx.lookup_var(pname_s))
                                    except Exception:
                                        pd_s = comp_vm.base_pdefs[slot] if slot < len(comp_vm.base_pdefs) else None
                                        base_prms_vm[slot] = float(pd_s.initial_value) if pd_s is not None else float(init_v_s)
                                else:
                                    pd_s = comp_vm.base_pdefs[slot] if slot < len(comp_vm.base_pdefs) else None
                                    base_prms_vm[slot] = float(pd_s.initial_value) if pd_s is not None else float(init_v_s)
                            if vm_ok:
                                res_scalars_vm = np.array(
                                    [float(ctx.reserved[k]) for _kd, k in comp_vm.res_scalar_specs],
                                    dtype=np.float64,
                                )
                                for slot, (_pid_s, _pname_s, _allow_s, _init_s, act_i_s) in enumerate(comp_vm.base_prm_specs):
                                    if act_i_s < 0:
                                        continue
                                    if diag_esds[act_i_s] == 0.0 and not correlated:
                                        continue
                                    ok_d, _v_d, dx_d, ad_sing_d = vm_mod.eval_dual_scalar(
                                        comp_vm.program, base_prms_vm, slot, res_scalars_vm
                                    )
                                    if not ok_d or ad_sing_d or not math.isfinite(dx_d):
                                        vm_ok = False
                                        break
                                    grad_active[act_i_s] += float(dx_d)
                                if vm_ok and pwe_slots_vm:
                                    for slot_pw, pwe_key_pw in pwe_slots_vm:
                                        ok_d, _v_d, dx_d, ad_sing_d = vm_mod.eval_dual_scalar(
                                            comp_vm.program, base_prms_vm, slot_pw, res_scalars_vm
                                        )
                                        if not ok_d or ad_sing_d or not math.isfinite(dx_d):
                                            vm_ok = False
                                            break
                                        grad_pwe[pwe_key_pw] = grad_pwe.get(pwe_key_pw, 0.0) + float(dx_d)
                            if vm_ok:
                                vm_used = True
                            else:
                                grad_active.fill(0.0)
            except Exception:
                grad_active.fill(0.0)
                vm_used = False

        if not vm_used:
            # Central finite-difference propagation over active + prm_with_error parameters
            base_id_values: dict[int, float] = dict(getattr(ctx, "_solver_id_values", None) or {})
            base_name_overrides: dict[str, Any] = dict(getattr(ctx, "_solver_name_overrides", None) or {})
            base_id_esds: dict[int, float] | None = getattr(ctx, "_solver_id_esds", None)
            if doc is not None and not base_id_values:
                for idx_k, nm_k in enumerate(resolved_names):
                    pid_k = resolved_ids[idx_k] if (resolved_ids is not None and idx_k < len(resolved_ids)) else None
                    if pid_k is not None:
                        try:
                            base_id_values[int(pid_k)] = float(ctx.lookup_var(nm_k))
                        except Exception:
                            pass
                    elif nm_k and not nm_k.startswith("__anon_"):
                        try:
                            base_name_overrides[nm_k] = float(ctx.lookup_var(nm_k))
                        except Exception:
                            pass

            fd_ctx_cache: dict[tuple[Any, ...], EvalContext] | None = None
            if sens_cache is not None:
                raw_fc = sens_cache.get((-4, -4))
                if isinstance(raw_fc, dict):
                    fd_ctx_cache = raw_fc
                else:
                    fd_ctx_cache = {}
                    sens_cache[(-4, -4)] = fd_ctx_cache  # type: ignore[assignment]

            def _eval_with_override(
                id_ov: dict[int, float] | None = None,
                name_ov: dict[str, float] | None = None,
            ) -> float:
                if doc is not None:
                    sub_ctx = None
                    if fd_ctx_cache is not None:
                        ov_k = (
                            id(cov_raw),
                            id(scope_node),
                            tuple(sorted(id_ov.items())) if id_ov else (),
                            tuple(sorted(name_ov.items())) if name_ov else (),
                        )
                        sub_ctx = fd_ctx_cache.get(ov_k)
                    if sub_ctx is None:
                        merged_ids = dict(base_id_values)
                        if id_ov:
                            merged_ids.update(id_ov)
                        merged_names = dict(base_name_overrides)
                        if name_ov:
                            merged_names.update(name_ov)
                        sub_ctx = build_scoped_eval_context(
                            doc,
                            merged_ids,
                            name_overrides=merged_names or None,
                            scope_node=scope_node,
                            reserved=ctx.reserved,
                            callbacks=ctx.callbacks,
                            param_esds=ctx.param_esds,
                            id_esds=base_id_esds,
                            eval_cache={},
                            shared_eval_cache=False,
                        )
                        if fd_ctx_cache is not None:
                            if len(fd_ctx_cache) > 256:
                                fd_ctx_cache.clear()
                            fd_ctx_cache[ov_k] = sub_ctx
                    return float(expr.eval_float(sub_ctx))
                merged_params = dict(ctx.params)
                if name_ov:
                    merged_params.update(name_ov)
                sub_ctx = EvalContext(
                    params=merged_params,
                    param_esds=dict(ctx.param_esds),
                    functions=dict(ctx.functions),
                    reserved=dict(ctx.reserved),
                    callbacks=dict(ctx.callbacks),
                )
                return float(expr.eval_float(sub_ctx))

            for idx, nm in enumerate(resolved_names):
                if diag_esds[idx] == 0.0 and not correlated:
                    continue
                pid_k = int(resolved_ids[idx]) if (resolved_ids is not None and idx < len(resolved_ids) and resolved_ids[idx] is not None) else None
                if not dyn_fd:
                    if not ((pid_k is not None and pid_k in dep_ids_fd) or (nm in dep_names_fd)):
                        continue
                try:
                    if pid_k is not None and pid_k in base_id_values:
                        base_val = float(base_id_values[pid_k])
                    else:
                        base_val = float(ctx.lookup_var(nm))
                except Exception:
                    continue
                h = 1e-6 * max(1.0, abs(base_val))
                try:
                    if doc is not None and pid_k is not None:
                        fp = _eval_with_override(id_ov={pid_k: base_val + h})
                        fm = _eval_with_override(id_ov={pid_k: base_val - h})
                    else:
                        fp = _eval_with_override(name_ov={nm: base_val + h})
                        fm = _eval_with_override(name_ov={nm: base_val - h})
                    deriv = (fp - fm) / (2.0 * h)
                    if math.isfinite(deriv):
                        grad_active[idx] = deriv
                except Exception:
                    pass

            # Also differentiate wrt prm_with_error parameters
            seen_pwe_ids: set[int] = set()
            seen_pwe_names: set[str] = set()
            if doc is not None:
                for pdef in doc.params.all_params:
                    if pdef.has_error_param and (pdef.esd or 0.0) > 0.0 and pdef.id not in seen_pwe_ids:
                        seen_pwe_ids.add(pdef.id)
                        if not pdef.is_local:
                            seen_pwe_names.add(pdef.name)
                        try:
                            if pdef.id in base_id_values:
                                base_val = float(base_id_values[pdef.id])
                            else:
                                base_val = float(pdef.initial_value)
                            h = 1e-6 * max(1.0, abs(base_val))
                            fp = _eval_with_override(id_ov={pdef.id: base_val + h})
                            fm = _eval_with_override(id_ov={pdef.id: base_val - h})
                            deriv = (fp - fm) / (2.0 * h)
                            if math.isfinite(deriv) and deriv != 0.0:
                                grad_pwe[pdef.id] = deriv
                        except Exception:
                            pass
            for rname in _collect_all_expr_refs(expr, ctx.functions):
                if rname not in name_to_idx and rname not in seen_pwe_names:
                    sig = ctx.get_esd(rname)
                    if sig > 0.0:
                        seen_pwe_names.add(rname)
                        try:
                            base_val = float(ctx.lookup_var(rname))
                            h = 1e-6 * max(1.0, abs(base_val))
                            fp = _eval_with_override(name_ov={rname: base_val + h})
                            fm = _eval_with_override(name_ov={rname: base_val - h})
                            deriv = (fp - fm) / (2.0 * h)
                            if math.isfinite(deriv) and deriv != 0.0:
                                grad_pwe[rname] = deriv
                        except Exception:
                            pass

    var_total = 0.0
    if p > 0:
        if correlated:
            var_total += max(0.0, float(grad_active @ cov @ grad_active))
        else:
            var_total += float(np.sum((grad_active * diag_esds) ** 2))

    for pk, deriv in grad_pwe.items():
        sig = 0.0
        if pk in pwe_esds:
            sig = pwe_esds[pk][1]
        elif isinstance(pk, str):
            sig = ctx.get_esd(pk)
        var_total += (deriv * sig) ** 2

    if not math.isfinite(var_total) or var_total <= 0.0:
        return 0.0
    return math.sqrt(var_total)


def make_error_callback(
    cov_matrix: np.ndarray,
    param_names: Sequence[str],
    param_ids: Sequence[int] | None,
    doc: InpDocument | None = None,
    *,
    correlated: bool = False,
) -> Callable[[ExprNode, EvalContext], float]:
    """Build an `EvalContext.callbacks['Error']` handler supporting DAG & covariance ESDs."""
    _cb_sens_caches: dict[tuple[int, int, int], dict[tuple[int, int], Any]] = {}

    def _error_cb(inner_expr: ExprNode, call_ctx: EvalContext) -> float:
        # Handle Error(Get(p)) or Error(p) where p might be a dependent equation param
        target_expr: ExprNode = inner_expr
        target_scope: AstNode | None = (
            getattr(call_ctx, "_solver_scope_node", None)
            or (doc.root if doc is not None else None)
        )

        if doc is not None:
            pname: str | None = None
            if isinstance(inner_expr, VarNode):
                pname = inner_expr.name
            elif isinstance(inner_expr, CallNode) and inner_expr.func == "Get" and len(inner_expr.args) == 1:
                a0 = inner_expr.args[0]
                if isinstance(a0, VarNode):
                    pname = a0.name
            if pname is not None:
                pdef = doc.params.lookup(pname, target_scope)
                if pdef is not None and pdef.expr is not None:
                    target_expr = pdef.expr
                    target_scope = pdef.owner_node or pdef.scope_node or target_scope

        _skey = (
            id(getattr(call_ctx, "_solver_id_values", None)),
            id(call_ctx.reserved),
            id(call_ctx.params),
        )
        _scache = _cb_sens_caches.get(_skey)
        if _scache is None:
            if len(_cb_sens_caches) >= 8:
                _cb_sens_caches.clear()
            _scache = {}
            _cb_sens_caches[_skey] = _scache

        return propagate_expr_esd(
            target_expr,
            cov_matrix,
            param_names,
            param_ids,
            call_ctx,
            doc=doc,
            scope_node=target_scope,
            correlated=correlated,
            sens_cache=_scache,
        )

    return _error_cb


__all__ = [
    "ErrorAnalysisResult",
    "compute_bootstrap_errors",
    "compute_normalized_corr_matrix",
    "compute_svd_errors",
    "make_error_callback",
    "propagate_expr_esd",
]
