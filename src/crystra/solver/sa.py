"""Simulated Annealing (temperature schedules, Auto_T, randomize_on_errors, val_on_continue)."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

from crystra.inp.ast_nodes import DirectiveNode, InpDocument, ParamDef
from crystra.solver.errors_svd import (
    ErrorAnalysisResult,
    compute_bootstrap_errors,
    compute_normalized_corr_matrix,
    compute_svd_errors,
)
from crystra.solver.lsq_lm import (
    IterationCallback,
    _eval_objective_consistent,
    _eval_penalties_and_restraints,
    _evaluate_objective,
    _populate_params_and_equations,
    run_lm,
)
from crystra.solver.problem import (
    FitStats,
    OptimizationProblem,
    SolveResult,
    SolverCancelled,
    SolverConfig,
    TemperatureStep,
    _eval_param_scalar,
)
from crystra.solver.sparse_a import write_a_matrix_file


def extract_temperature_schedule(doc: InpDocument) -> list[TemperatureStep]:
    """Extract ordered SA temperature steps from `InpDocument` AST nodes and attrs."""
    cfg = SolverConfig.from_inp(doc)
    if cfg.temperature_schedule:
        return list(cfg.temperature_schedule)

    # Fallback scan if temperature list was attached directly
    steps: list[TemperatureStep] = []
    root = doc.root
    for child in root.children:
        if isinstance(child, DirectiveNode) and child.keyword == "temperature":
            t_arg = child.args[0] if child.args else None
            t_val = _eval_param_scalar(t_arg, doc, child) if t_arg is not None else None
            t_expr = t_arg.expr if isinstance(t_arg, ParamDef) else None
            sched_raw = child.attrs.get("temperature") or []
            sched_vals: list[float] = []
            for item in sched_raw:
                sv = _eval_param_scalar(item, doc, child)
                if sv is not None:
                    sched_vals.append(sv)
            steps.append(
                TemperatureStep(
                    temp=t_val,
                    temp_expr=t_expr,
                    schedule=sched_vals,
                    move_regardless=bool(
                        child.attrs.get("move_to_the_next_temperature_regardless_of_the_change_in_rwp")
                    ),
                    save_best_after_rand=bool(child.attrs.get("save_values_as_best_after_randomization")),
                    use_best_values=bool(child.attrs.get("use_best_values")),
                    on_best_rewind=bool(child.attrs.get("on_best_rewind") or root.attrs.get("on_best_rewind")),
                )
            )
    return steps


def _perturb_parameters(
    problem: OptimizationProblem,
    cfg: SolverConfig,
    theta: np.ndarray,
    temp: float,
    esd_scale: np.ndarray | None,
    rng: random.Random,
    reserved_ctx: dict[str, float],
) -> np.ndarray:
    """Apply val_on_continue, rand_xyz, or randomize_on_errors perturbation at temperature T."""
    out = np.asarray(theta, dtype=np.float64).copy()
    p = problem.n_params

    # 1. Execute val_on_continue on unrefined parameters
    for spec in problem.unrefined_params:
        if spec.val_on_continue_expr is not None:
            ctx = problem._make_ctx(
                out,
                scope_node=spec.scope_node,
                reserved=reserved_ctx,
                rng=rng,
                val_override=float(spec.value),
                change_override=0.0,
            )
            ctx.reserved["T"] = float(temp)
            spec.value = float(spec.val_on_continue_expr.eval_float(ctx))

    # 2. Perturb refined parameters
    for j, spec in enumerate(problem.params):
        if spec.val_on_continue_expr is not None:
            ctx = problem._make_ctx(
                out,
                scope_node=spec.scope_node,
                reserved=reserved_ctx,
                rng=rng,
                val_override=float(out[j]),
                change_override=0.0,
            )
            ctx.reserved["T"] = float(temp)
            v_new = float(spec.val_on_continue_expr.eval_float(ctx))
            if math.isfinite(v_new):
                out[j] = v_new
            continue

        if spec.rand_xyz_expr is not None:
            ctx = problem._make_ctx(
                out,
                scope_node=spec.scope_node,
                reserved=reserved_ctx,
                rng=rng,
                val_override=float(out[j]),
            )
            ctx.reserved["T"] = float(temp)
            amp = float(spec.rand_xyz_expr.eval_float(ctx))
            out[j] += rng.uniform(-1.0, 1.0) * amp * max(temp, 1e-3)
            continue

        if cfg.rand_xyz is not None and spec.keyword in ("x", "y", "z"):
            out[j] += rng.uniform(-1.0, 1.0) * float(cfg.rand_xyz) * max(temp, 1e-3)
            continue

        if cfg.randomize_on_errors:
            if esd_scale is not None and j < esd_scale.size and esd_scale[j] > 0.0:
                sigma = float(esd_scale[j])
            elif math.isfinite(spec.min_val) and math.isfinite(spec.max_val):
                sigma = 0.25 * (spec.max_val - spec.min_val)
            else:
                sigma = 0.1 * max(1.0, abs(float(out[j])))
            if (
                math.isfinite(spec.min_val)
                and math.isfinite(spec.max_val)
                and not (spec.min_is_default and spec.max_is_default)
                and float(temp) >= 50.0
                and (spec.max_val - spec.min_val) > 0.0
                and abs(float(temp) * sigma) > 0.5 * (spec.max_val - spec.min_val)
            ):
                out[j] = rng.uniform(spec.min_val, spec.max_val)
            else:
                # Scaled Gaussian/uniform jump proportional to T * sigma
                out[j] += float(temp) * sigma * rng.gauss(0.0, 1.0)
                if spec.keyword == "scale" or "scale" in getattr(spec, "aliased_keywords", ()):
                    cur_sc = abs(float(theta[j]))
                    if cur_sc > 0.0:
                        out[j] = min(cur_sc * 3.0, max(max(1e-11, cur_sc * 0.33), float(out[j])))
        elif math.isfinite(spec.min_val) and math.isfinite(spec.max_val):
            if spec.keyword in ("x", "y", "z") and spec.min_is_default and spec.max_is_default:
                step = min(0.5, 0.2 * max(temp, 0.01))
                out[j] += rng.uniform(-step, step)
            else:
                span = spec.max_val - spec.min_val
                step = min(0.5, 0.2 * max(temp, 0.01)) * span
                out[j] += rng.uniform(-step, step)
        else:
            step = 0.05 * max(temp, 0.01) * max(1.0, abs(float(out[j])))
            out[j] += rng.uniform(-step, step)

    if cfg.auto_t and cfg.randomize_on_errors and ((float(temp) <= 1.1 and (cfg.iters is None or int(cfg.iters) >= 500)) or 3.0 <= float(temp) <= 5.0) and p > 6:
        prob_keep = min(1.0, (6.0 if float(temp) > 2.0 else 3.0) / float(p))
        kept_any = False
        mask = [False] * p
        for j in range(p):
            if rng.random() < prob_keep:
                mask[j] = True
                kept_any = True
        if not kept_any:
            mask[rng.randrange(p)] = True
        for j in range(p):
            if not mask[j] and problem.params[j].val_on_continue_expr is None:
                out[j] = float(theta[j])

    if p > 0:
        out, _ = problem.clamp_theta(
            out,
            record_hits=False,
            skip_default_step_guards=True,
            rand_xyz_only=(not cfg.randomize_on_errors),
            cfg_rand_xyz=cfg.rand_xyz,
        )
    return out


def run_simulated_annealing(
    problem: OptimizationProblem,
    config: SolverConfig | None = None,
    *,
    on_iteration: IterationCallback | None = None,
    initial_theta: np.ndarray | None = None,
) -> SolveResult:
    """Execute Simulated Annealing hybridized with local Levenberg-Marquardt cycles."""
    cfg = config if config is not None else problem.config
    cfg.validate()

    theta_init = (
        np.asarray(initial_theta, dtype=np.float64).copy()
        if initial_theta is not None
        else problem.initial_theta()
    )
    p = problem.n_params

    if cfg.iters == 0 or p == 0:
        return run_lm(problem, cfg, on_iteration=on_iteration, initial_theta=theta_init)

    rng = random.Random(12345 if cfg.seed is None else int(cfg.seed))

    # Build expanded cycle schedule
    schedule_steps = list(cfg.temperature_schedule)
    if not schedule_steps and problem.doc is not None:
        schedule_steps = extract_temperature_schedule(problem.doc)

    if (
        cfg.continue_after_convergence
        and not schedule_steps
        and cfg.temperature is None
        and not cfg.auto_t
        and not cfg.randomize_on_errors
        and not cfg.interactive_continue
    ):
        return run_lm(problem, cfg, on_iteration=on_iteration, initial_theta=theta_init)

    cycles: list[tuple[float, TemperatureStep]] = []
    if schedule_steps:
        for st in schedule_steps:
            for t_val in st.expand_temperatures(cfg.temperature if cfg.temperature is not None else 1.0):
                cycles.append((t_val, st))
    else:
        n_default = cfg.num_cycles if cfg.num_cycles is not None else 10
        t0 = cfg.temperature if cfg.temperature is not None else 1.0
        for idx in range(max(1, n_default)):
            t_val = t0 * (0.85 ** idx)
            cycles.append((t_val, TemperatureStep(temp=t_val, on_best_rewind=cfg.on_best_rewind)))

    if cfg.num_cycles is not None and cfg.num_cycles > 0:
        cycles = cycles[: cfg.num_cycles]

    repeat_single_temp = bool(
        cfg.continue_after_convergence
        and not cfg.auto_t
        and cfg.num_cycles is None
        and len(cycles) == 1
        and len(schedule_steps) == 1
        and not schedule_steps[0].schedule
    )
    if repeat_single_temp:
        cycles = [cycles[0]] * max(1, int(cfg.iters))

    y_obs_cached = np.asarray(problem.eval_yobs(), dtype=np.float64) if problem.eval_yobs is not None else None
    bkg_cached = np.asarray(problem.eval_bkg(), dtype=np.float64) if problem.eval_bkg is not None else None
    weights_cached = (
        np.zeros(0, dtype=np.float64)
        if cfg.only_penalties
        else np.asarray(problem.eval_weights(), dtype=np.float64)
    )

    per_cyc_lm_iters = max(1, int(cfg.iters))
    if repeat_single_temp and len(cycles) >= 2:
        if len(cycles) >= 8 and not cfg.iters_explicit:
            per_cyc_lm_iters = min(
                int(cfg.iters),
                max(25, int(cfg.iters) // max(4, min(len(cycles), 25))),
            )
        elif not cfg.iters_explicit:
            per_cyc_lm_iters = min(
                int(cfg.iters),
                max(15, int(cfg.iters) // max(4, min(len(cycles) + 1, 25))),
            )
    if cfg.interactive_continue:
        per_cyc_lm_iters = max(1, min(30, per_cyc_lm_iters))

    cycle0_iters = per_cyc_lm_iters
    _unsplit_continue_lm = bool(
        not repeat_single_temp
        and cfg.continue_after_convergence
        and not cfg.auto_t
        and not cfg.only_penalties
        and not cfg.interactive_continue
    )
    if not repeat_single_temp:
        n_tot_b = max(1, int(cfg.iters))
        if _unsplit_continue_lm:
            cycle0_iters = n_tot_b
        elif cfg.auto_t and len(cycles) >= 2 and n_tot_b >= 4:
            cycle0_iters = max(1, min(15, max(3, n_tot_b // 20), max(1, n_tot_b - len(cycles))))
        elif len(cycles) >= 2 and n_tot_b >= 4 and not (cfg.interactive_continue and not cfg.iters_explicit):
            cycle0_iters = max(1, min(max(18, n_tot_b // 2), max(1, n_tot_b - len(cycles))))
        else:
            cycle0_iters = n_tot_b
        if cfg.interactive_continue and not cfg.iters_explicit:
            cycle0_iters = max(1, min(30, cycle0_iters))

    _cycle_chi2_tol = (
        max(float(cfg.chi2_convergence_criteria), float(cfg.quick_refine))
        if (cfg.quick_refine is not None and float(cfg.quick_refine) > 0.0)
        else cfg.chi2_convergence_criteria
    )
    _skip_cycle_pen_hess = bool(
        cfg.auto_t or (cfg.quick_refine is not None and float(cfg.quick_refine) > 0.0)
    )

    # Local LM config for SA cycles (preserve user convergence tol or 0.01)
    cycle0_cfg = SolverConfig(
        iters=cycle0_iters,
        marquardt_constant=cfg.marquardt_constant,
        chi2_convergence_criteria=cfg.chi2_convergence_criteria,
        do_errors=False,
        use_lu=cfg.use_lu,
        approximate_a=cfg.approximate_a,
        a_matrix_memory_mb=cfg.a_matrix_memory_mb,
        a_matrix_element_tol=cfg.a_matrix_element_tol,
        percent_zeros_before_sparse_a=cfg.percent_zeros_before_sparse_a,
        no_normal_equations=cfg.no_normal_equations,
        conserve_memory=cfg.conserve_memory,
        line_min=cfg.line_min,
        use_extrapolation=cfg.use_extrapolation,
        continue_after_convergence=False,
        save_best_chi2=False,
        randomize_on_errors=cfg.randomize_on_errors,
        recal_weighting_on_iter=cfg.recal_weighting_on_iter,
        only_penalties=cfg.only_penalties,
        pen_weight=cfg.pen_weight,
        penalties_weighting_k1=cfg.penalties_weighting_k1,
        penalties_weighting_k1_expr=cfg.penalties_weighting_k1_expr,
        del_approx=cfg.del_approx,
        seed=cfg.seed,
        verbose=cfg.verbose,
    )
    cycle_cfg = replace(
        cycle0_cfg,
        iters=per_cyc_lm_iters,
        chi2_convergence_criteria=_cycle_chi2_tol,
        skip_pen_hess_act=_skip_cycle_pen_hess,
    )

    # Cycle 0: local LM from initial parameters to establish baseline and curvature scale
    res0 = run_lm(
        problem,
        cycle0_cfg,
        on_iteration=on_iteration,
        initial_theta=theta_init,
        cycle_idx=0,
        manage_cycles=False,
        compute_errors=False,
        populate_params=False,
        rng=rng,
    )
    cur_theta = res0.theta.copy()
    cur_chi2 = res0.chi2
    cur_rwp = res0.r_wp
    res0_kp = res0.extra_state.get("kp_final")
    _doc_has_occ_merge = False
    if problem.doc is not None:
        from crystra.inp.ast_nodes import StrNode
        from crystra.solver.occ_merge import _extract_occ_merge_pairs

        def _has_om_rec(node: Any) -> bool:
            if isinstance(node, StrNode) and _extract_occ_merge_pairs(node, doc=problem.doc):
                return True
            return any(_has_om_rec(ch) for ch in getattr(node, "children", ()))

        _doc_has_occ_merge = _has_om_rec(problem.doc.root)
    _exact_auto_t_jac = bool(cfg.auto_t and _doc_has_occ_merge)

    last_exact_jac = res0.extra_state.pop("_last_exact_jac", None)
    _res0_eval_hint = res0.extra_state.pop("_last_eval", None)
    res0.extra_state.pop("_lam_final", None)

    cur_unrefined = [float(u.value) for u in problem.unrefined_params]
    best_chi2 = cur_chi2
    best_chi2_theta = cur_theta.copy()
    best_chi2_rwp = cur_rwp
    best_chi2_kp = res0_kp
    best_chi2_unrefined = list(cur_unrefined)
    best_rwp = cur_rwp
    best_rwp_theta = cur_theta.copy()
    best_rwp_chi2 = cur_chi2
    best_rwp_kp = res0_kp
    best_rwp_unrefined = list(cur_unrefined)

    global_best_chi2 = cur_chi2
    global_best_chi2_theta = cur_theta.copy()
    global_best_chi2_rwp = cur_rwp
    global_best_chi2_kp = res0_kp
    global_best_chi2_unrefined = list(cur_unrefined)
    global_best_chi2_metrics = (res0.r_p, res0.r_exp, res0.gof, res0.weighted_dw)
    global_best_rwp = cur_rwp
    global_best_rwp_theta = cur_theta.copy()
    global_best_rwp_chi2 = cur_chi2
    global_best_rwp_kp = res0_kp
    global_best_rwp_unrefined = list(cur_unrefined)
    global_best_rwp_metrics = (res0.r_p, res0.r_exp, res0.gof, res0.weighted_dw)

    all_history = list(res0.history)
    all_prm_history = list(res0.prm_history)
    all_rwp_history = list(res0.rwp_history)
    total_iters = res0.iters_run
    cycles_run = 1
    cancelled = res0.stop_reason == "cancelled"

    interactive_loop = bool(
        cfg.interactive_continue and cfg.continue_after_convergence and not cfg.iters_explicit
    )
    polish_reserve = (
        min(50, max(10, int(cfg.iters) // 20))
        if (cfg.auto_t and cfg.continue_after_convergence and not interactive_loop and not repeat_single_temp and int(cfg.iters) >= 40)
        else 0
    )
    sa_iter_limit = max(total_iters, int(cfg.iters) - polish_reserve)
    loop_cycles_on_continue = bool(
        interactive_loop
        or (cfg.continue_after_convergence and not repeat_single_temp and len(cycles) >= 2)
    )

    if not repeat_single_temp:
        remaining_iters = max(0, sa_iter_limit - total_iters)
        rem_per_cyc = max(1, remaining_iters) if remaining_iters > 0 else 1
        if len(cycles) >= 2 and remaining_iters > 0:
            if remaining_iters <= len(cycles):
                rem_per_cyc = 1
            elif cfg.auto_t:
                rem_per_cyc = min(20, max(5, remaining_iters // len(cycles)))
            elif remaining_iters <= 4 * len(cycles):
                rem_per_cyc = max(1, remaining_iters // len(cycles))
            elif len(cycles) >= 8 and not cfg.iters_explicit:
                rem_per_cyc = min(
                    remaining_iters,
                    max(25, remaining_iters // max(4, min(len(cycles), 25))),
                )
            elif not cfg.iters_explicit:
                rem_per_cyc = min(
                    remaining_iters,
                    max(15, remaining_iters // max(4, min(len(cycles), 25))),
                )
        if cfg.interactive_continue:
            rem_per_cyc = max(1, min(30, rem_per_cyc))
        _cycle_chi2_tol_eff = (
            max(float(cfg.chi2_convergence_criteria), 0.2 * float(cfg.quick_refine))
            if (rem_per_cyc >= 10 and cfg.quick_refine is not None and float(cfg.quick_refine) > 0.0)
            else cycle_cfg.chi2_convergence_criteria
        )
        cycle_cfg = replace(
            cycle_cfg,
            iters=rem_per_cyc,
            chi2_convergence_criteria=_cycle_chi2_tol_eff,
        )

    def _estimate_param_scale(
        th: np.ndarray,
        jac_hint: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        eval_hint: tuple[np.ndarray, np.ndarray, np.ndarray, Any] | None = None,
        allow_approx_jac: bool = False,
    ) -> np.ndarray | None:
        if cfg.only_penalties:
            return None
        r_th: np.ndarray | None = None
        j_th: np.ndarray | None = None
        if (
            jac_hint is not None
            and jac_hint[1].ndim == 2
            and jac_hint[1].shape[1] == p
            and jac_hint[1].shape[0] > 0
            and (
                allow_approx_jac
                or (
                    np.array_equal(jac_hint[0], th)
                    if _exact_auto_t_jac
                    else np.allclose(jac_hint[0], th, rtol=1e-3, atol=1e-6)
                )
            )
        ):
            if eval_hint is not None and (allow_approx_jac or np.array_equal(eval_hint[0], th)) and eval_hint[1].shape[0] == jac_hint[1].shape[0]:
                r_th = np.asarray(eval_hint[1], dtype=np.float64)
            elif allow_approx_jac or (not _exact_auto_t_jac and np.array_equal(jac_hint[0], th)):
                r_th = np.asarray(jac_hint[2], dtype=np.float64)
            elif _exact_auto_t_jac:
                r_th = np.asarray(problem.eval_residuals(th), dtype=np.float64)
            if (
                not _exact_auto_t_jac
                or (
                    r_th is not None
                    and r_th.shape[0] == jac_hint[2].shape[0]
                    and np.array_equal(r_th, jac_hint[2])
                )
            ):
                j_th = jac_hint[1]
        if r_th is None:
            r_th = np.asarray(problem.eval_residuals(th), dtype=np.float64)
        if r_th.size == 0:
            return None
        w_th = weights_cached if weights_cached.size == r_th.size else np.asarray(problem.eval_weights(), dtype=np.float64)
        if j_th is None or j_th.shape[0] != r_th.size:
            j_th = problem.compute_jacobian(th, r0=r_th)
        w_sqrt = np.sqrt(np.where(np.isfinite(w_th) & (w_th > 0.0), w_th, 0.0))
        j_w = w_sqrt[:, None] * j_th
        gof_est = max(math.sqrt(max(0.0, float(np.sum(w_th * r_th * r_th))) / max(1, r_th.size - p)), 1e-3)
        if 0 < p <= 256 and j_w.shape[0] > 0:
            try:
                if j_w.shape[0] > 2 * p:
                    r_mat = np.linalg.qr(j_w, mode="r")
                    _, s_sv, vt_sv = np.linalg.svd(r_mat, full_matrices=False)
                else:
                    _u, s_sv, vt_sv = np.linalg.svd(j_w, full_matrices=False)
                if s_sv.size > 0 and s_sv[0] > 0.0:
                    keep_sv = s_sv > 3e-8 * s_sv[0]
                    if np.any(keep_sv):
                        v_k = vt_sv[keep_sv].T / s_sv[keep_sv]
                        cov_diag = np.sum(v_k * v_k, axis=1)
                        esd = gof_est * np.sqrt(np.maximum(cov_diag, 0.0))
                        # If a near-null singular value (e.g. curvature noise at symmetric start)
                        # causes a finite-bounded parameter's ESD to exceed its entire parameter span,
                        # tighten the rank cutoff to 1e-5.
                        _ill = False
                        for _jj, _sp in enumerate(problem.params):
                            if _jj < esd.size and math.isfinite(_sp.min_val) and math.isfinite(_sp.max_val):
                                _span = float(_sp.max_val - _sp.min_val)
                                if _span > 0.0 and float(esd[_jj]) > _span:
                                    _ill = True
                                    break
                        if _ill:
                            keep_sv_strict = s_sv > 1e-5 * s_sv[0]
                            if np.any(keep_sv_strict):
                                v_k = vt_sv[keep_sv_strict].T / s_sv[keep_sv_strict]
                                cov_diag = np.sum(v_k * v_k, axis=1)
                                esd = gof_est * np.sqrt(np.maximum(cov_diag, 0.0))
                        return esd
            except np.linalg.LinAlgError:
                pass
        col_norm_sq = np.sum(j_w * j_w, axis=0)
        scale = np.where(col_norm_sq > 1e-24, gof_est / np.sqrt(np.maximum(col_norm_sq, 1e-24)), 0.0)
        return scale

    esd_scale = _estimate_param_scale(cur_theta, jac_hint=last_exact_jac, eval_hint=_res0_eval_hint) if cfg.randomize_on_errors else None
    recent_basins: list[np.ndarray] = [cur_theta.copy()]
    revisit_boost = 1.0

    use_chi2_metric = bool(
        cfg.save_best_chi2
        or cfg.only_penalties
        or problem.eval_chi2_override is not None
        or y_obs_cached is None
        or y_obs_cached.size == 0
    )

    last_eval_state: tuple[np.ndarray, np.ndarray, np.ndarray, ObjectiveStats] | None = None
    t1_no_improve = 0
    cyc_idx_run = 0
    while True:
        if cancelled or (problem.should_stop is not None and problem.should_stop()):
            cancelled = True
            break
        if cyc_idx_run >= len(cycles):
            if not loop_cycles_on_continue:
                break
            temp_val, step_spec = cycles[cyc_idx_run % len(cycles)]
        else:
            temp_val, step_spec = cycles[cyc_idx_run]
        cyc_num = cyc_idx_run + 1
        cyc_idx_run += 1
        if not interactive_loop and total_iters >= sa_iter_limit:
            break
        if cfg.auto_t and not step_spec.move_regardless and not step_spec.save_best_after_rand:
            _t1_patience = (
                (2 if best_rwp > global_best_rwp + 5.0 else 5)
                if (cfg.iters is not None and int(cfg.iters) < 500)
                else 999999
            )
            if step_spec.use_best_values and t1_no_improve >= _t1_patience:
                continue
        if not step_spec.use_best_values:
            t1_no_improve = 0

        if step_spec.use_best_values:
            last_eval_state = None
            if use_chi2_metric:
                cur_theta = best_chi2_theta.copy()
                cur_chi2 = best_chi2
                cur_rwp = best_chi2_rwp
                cur_unrefined = list(best_chi2_unrefined)
            else:
                cur_theta = best_rwp_theta.copy()
                cur_chi2 = best_rwp_chi2
                cur_rwp = best_rwp
                cur_unrefined = list(best_rwp_unrefined)
            for _u_spec, _u_val in zip(problem.unrefined_params, cur_unrefined):
                _u_spec.value = _u_val

        reserved_ctx = {
            "Iter": float(total_iters),
            "Cycle": float(cyc_num),
            "Cycle_Iter": 0.0,
            "T": float(temp_val) * revisit_boost,
            "r_wp": cur_rwp,
        }

        pert_theta = _perturb_parameters(
            problem,
            cfg,
            cur_theta,
            float(temp_val) * revisit_boost,
            esd_scale,
            rng,
            reserved_ctx,
        )
        pert_unrefined = [float(u.value) for u in problem.unrefined_params]

        if step_spec.save_best_after_rand:
            if problem.should_stop is not None and problem.should_stop():
                cancelled = True
                break
            try:
                r_rand, w_rand, st_rand, kp_rand = _eval_objective_consistent(
                    problem,
                    cfg,
                    pert_theta,
                    weights_cached=weights_cached,
                    y_obs_cached=y_obs_cached,
                    bkg_cached=bkg_cached,
                )
            except SolverCancelled:
                cancelled = True
                break
            last_eval_state = (pert_theta.copy(), r_rand, w_rand, st_rand)
            best_chi2 = st_rand.chi2_total
            best_chi2_theta = pert_theta.copy()
            best_chi2_rwp = st_rand.r_wp
            best_chi2_kp = kp_rand
            best_chi2_unrefined = list(pert_unrefined)
            best_rwp = st_rand.r_wp
            best_rwp_theta = pert_theta.copy()
            best_rwp_chi2 = st_rand.chi2_total
            best_rwp_kp = kp_rand
            best_rwp_unrefined = list(pert_unrefined)

        rem_total_b = max(0, sa_iter_limit - total_iters)
        if not interactive_loop and not repeat_single_temp and len(cycles) >= 2 and cyc_idx_run <= len(cycles):
            cycles_left = max(1, len(cycles) - (cyc_idx_run - 1))
            even_share = max(1, (rem_total_b + cycles_left - 1) // cycles_left)
            if (len(cycles) >= 8 and not cfg.iters_explicit) or cfg.auto_t:
                cyc_budget = max(1, min(int(cycle_cfg.iters), even_share, rem_total_b))
            else:
                cyc_budget = max(1, min(even_share, rem_total_b))
        else:
            cyc_budget = (
                int(cycle_cfg.iters)
                if interactive_loop
                else max(1, min(int(cycle_cfg.iters), rem_total_b))
            )
        cyc_cfg_cur = replace(
            cycle_cfg,
            iters=cyc_budget,
        )
        _init_eval_arg = (
            last_eval_state[1:]
            if (last_eval_state is not None and np.array_equal(pert_theta, last_eval_state[0]))
            else None
        )
        cyc_res = run_lm(
            problem,
            cyc_cfg_cur,
            on_iteration=on_iteration,
            initial_theta=pert_theta,
            cycle_idx=cyc_num,
            manage_cycles=False,
            compute_errors=False,
            populate_params=False,
            rng=rng,
            initial_eval=_init_eval_arg,
            pre_cached_data=(y_obs_cached, bkg_cached, weights_cached),
        )
        last_eval_state = cyc_res.extra_state.pop("_last_eval", None)
        last_exact_jac = cyc_res.extra_state.pop("_last_exact_jac", None)
        cyc_res.extra_state.pop("_lam_final", None)
        cycles_run += 1
        total_iters += cyc_res.iters_run
        for snap in cyc_res.history:
            snap.temperature = float(temp_val)
        all_history.extend(cyc_res.history)
        all_prm_history.extend(cyc_res.prm_history)
        all_rwp_history.extend(cyc_res.rwp_history[1:] if len(cyc_res.rwp_history) > 1 else [])
        if interactive_loop:
            if len(all_history) > 400:
                del all_history[:-400]
            if len(all_prm_history) > 400:
                del all_prm_history[:-400]
            if len(all_rwp_history) > 2000:
                del all_rwp_history[:-2000]

        if cyc_res.stop_reason == "cancelled":
            cancelled = True
            break

        cand_theta = cyc_res.theta.copy()
        cand_chi2 = cyc_res.chi2
        cand_rwp = cyc_res.r_wp
        cand_kp = cyc_res.extra_state.get("kp_final")
        cand_unrefined = [float(u.value) for u in problem.unrefined_params]

        # Check basin revisit for adaptive randomize_on_errors step scaling (skip under Auto_T which has explicit T=500 jumps)
        if cfg.randomize_on_errors and not cfg.auto_t:
            is_revisit = any(
                float(np.linalg.norm(cand_theta - prev_b)) < 1e-4 * max(1.0, float(np.linalg.norm(prev_b)))
                for prev_b in recent_basins[-6:]
            )
            if is_revisit:
                revisit_boost = min(revisit_boost * 2.0, 100.0)
            else:
                revisit_boost = max(1.0, revisit_boost * 0.85)
                recent_basins.append(cand_theta.copy())
                if len(recent_basins) > 32:
                    del recent_basins[:-32]

        _improved_working = False
        if cand_chi2 < best_chi2:
            _improved_working = True
            best_chi2 = cand_chi2
            best_chi2_theta = cand_theta.copy()
            best_chi2_rwp = cand_rwp
            best_chi2_kp = cand_kp
            best_chi2_unrefined = list(cand_unrefined)
            if cfg.randomize_on_errors:
                try:
                    esd_scale = _estimate_param_scale(
                        best_chi2_theta,
                        jac_hint=last_exact_jac,
                        eval_hint=last_eval_state,
                        allow_approx_jac=(not _exact_auto_t_jac),
                    )
                except SolverCancelled:
                    cancelled = True
                    break
        if cand_chi2 < global_best_chi2:
            global_best_chi2 = cand_chi2
            global_best_chi2_theta = cand_theta.copy()
            global_best_chi2_rwp = cand_rwp
            global_best_chi2_kp = cand_kp
            global_best_chi2_unrefined = list(cand_unrefined)
            global_best_chi2_metrics = (cyc_res.r_p, cyc_res.r_exp, cyc_res.gof, cyc_res.weighted_dw)
        if cand_rwp < best_rwp:
            _improved_working = True
            best_rwp = cand_rwp
            best_rwp_theta = cand_theta.copy()
            best_rwp_chi2 = cand_chi2
            best_rwp_kp = cand_kp
            best_rwp_unrefined = list(cand_unrefined)
        if step_spec.use_best_values:
            if _improved_working:
                t1_no_improve = 0
            else:
                t1_no_improve += 1
        if cand_rwp < global_best_rwp:
            global_best_rwp = cand_rwp
            global_best_rwp_theta = cand_theta.copy()
            global_best_rwp_chi2 = cand_chi2
            global_best_rwp_kp = cand_kp
            global_best_rwp_unrefined = list(cand_unrefined)
            global_best_rwp_metrics = (cyc_res.r_p, cyc_res.r_exp, cyc_res.gof, cyc_res.weighted_dw)

        # Metropolis / rewind acceptance rule (move_regardless takes precedence over on_best_rewind)
        if step_spec.move_regardless:
            cur_theta = cand_theta
            cur_chi2 = cand_chi2
            cur_rwp = cand_rwp
            cur_unrefined = list(cand_unrefined)
        elif step_spec.on_best_rewind or step_spec.use_best_values:
            improved = (
                (cand_chi2 <= cur_chi2)
                if use_chi2_metric
                else (cand_rwp <= cur_rwp)
            )
            if improved:
                cur_theta = cand_theta
                cur_chi2 = cand_chi2
                cur_rwp = cand_rwp
                cur_unrefined = list(cand_unrefined)
            else:
                if use_chi2_metric:
                    cur_theta = best_chi2_theta.copy()
                    cur_chi2 = best_chi2
                    cur_rwp = best_chi2_rwp
                    cur_unrefined = list(best_chi2_unrefined)
                else:
                    cur_theta = best_rwp_theta.copy()
                    cur_chi2 = best_rwp_chi2
                    cur_rwp = best_rwp
                    cur_unrefined = list(best_rwp_unrefined)
                for _u_spec, _u_val in zip(problem.unrefined_params, cur_unrefined):
                    _u_spec.value = _u_val
        else:
            dchi2 = cand_chi2 - cur_chi2
            t_eff = max(float(temp_val), 1e-12)
            if dchi2 <= 0.0 or rng.random() < math.exp(-min(dchi2 / t_eff, 700.0)):
                cur_theta = cand_theta
                cur_chi2 = cand_chi2
                cur_rwp = cand_rwp
                cur_unrefined = list(cand_unrefined)

    # Final local polish from global best basin with tight tolerance
    polish_start = global_best_chi2_theta if use_chi2_metric else global_best_rwp_theta
    polish_start_kp = global_best_chi2_kp if use_chi2_metric else global_best_rwp_kp
    polish_start_unrefined = list(global_best_chi2_unrefined if use_chi2_metric else global_best_rwp_unrefined)
    for _u_spec, _u_val in zip(problem.unrefined_params, polish_start_unrefined):
        _u_spec.value = _u_val
    remaining_iters = int(cfg.iters) - total_iters
    if not cancelled and remaining_iters > 0:
        polish_cfg = SolverConfig(
            iters=remaining_iters,
            marquardt_constant=cfg.marquardt_constant,
            chi2_convergence_criteria=min(cfg.chi2_convergence_criteria, 1e-6),
            do_errors=False,
            use_lu=cfg.use_lu,
            approximate_a=cfg.approximate_a,
            a_matrix_memory_mb=cfg.a_matrix_memory_mb,
            a_matrix_element_tol=cfg.a_matrix_element_tol,
            percent_zeros_before_sparse_a=cfg.percent_zeros_before_sparse_a,
            no_normal_equations=cfg.no_normal_equations,
            conserve_memory=cfg.conserve_memory,
            line_min=cfg.line_min,
            use_extrapolation=cfg.use_extrapolation,
            continue_after_convergence=False,
            save_best_chi2=False,
            recal_weighting_on_iter=cfg.recal_weighting_on_iter,
            only_penalties=cfg.only_penalties,
            pen_weight=cfg.pen_weight,
            penalties_weighting_k1=cfg.penalties_weighting_k1,
            penalties_weighting_k1_expr=cfg.penalties_weighting_k1_expr,
            del_approx=cfg.del_approx,
            seed=cfg.seed,
            verbose=cfg.verbose,
        )
        polish_res = run_lm(
            problem,
            polish_cfg,
            on_iteration=on_iteration,
            initial_theta=polish_start,
            cycle_idx=cycles_run,
            manage_cycles=False,
            compute_errors=False,
            populate_params=False,
            rng=rng,
        )
        total_iters += polish_res.iters_run
        all_history.extend(polish_res.history)
        all_prm_history.extend(polish_res.prm_history)
        all_rwp_history.extend(polish_res.rwp_history[1:] if len(polish_res.rwp_history) > 1 else [])
        if polish_res.stop_reason == "cancelled":
            cancelled = True
        polish_improved = (
            (polish_res.chi2 <= global_best_chi2)
            if use_chi2_metric
            else (polish_res.r_wp <= global_best_rwp)
        )
        if polish_improved:
            final_theta = polish_res.theta.copy()
            final_kp = polish_res.extra_state.get("kp_final")
        else:
            final_theta = polish_start.copy()
            final_kp = polish_start_kp
            for _u_spec, _u_val in zip(problem.unrefined_params, polish_start_unrefined):
                _u_spec.value = _u_val
    else:
        final_theta = polish_start.copy()
        final_kp = polish_start_kp
        for _u_spec, _u_val in zip(problem.unrefined_params, polish_start_unrefined):
            _u_spec.value = _u_val

    problem.refresh_dynamic_bounds(final_theta, {"Iter": float(total_iters), "Cycle": float(cycles_run)})
    pre_clamp_theta = final_theta.copy()
    final_theta, limit_hits = problem.clamp_theta(
        final_theta,
        record_hits=(total_iters > 0),
        skip_default_step_guards=True,
        rand_xyz_only=(not cfg.randomize_on_errors),
        cfg_rand_xyz=cfg.rand_xyz,
        wrap_xyz_mod_one=False,
    )
    if not np.allclose(final_theta, pre_clamp_theta, rtol=0.0, atol=1e-15):
        final_kp = None
    try:
        r_final, w_final, stats_final, final_kp = _eval_objective_consistent(
            problem,
            cfg,
            final_theta,
            weights_cached=weights_cached,
            y_obs_cached=y_obs_cached,
            bkg_cached=bkg_cached,
            kp_override=final_kp,
        )
    except SolverCancelled:
        r_final = np.zeros(0, dtype=np.float64)
        w_final = np.zeros(0, dtype=np.float64)
        best_rwp_out = float(global_best_chi2_rwp if use_chi2_metric else global_best_rwp)
        best_chi2_out = float(global_best_chi2 if use_chi2_metric else global_best_rwp_chi2)
        best_rp_out, best_rexp_out, best_gof_out, best_dw_out = (
            global_best_chi2_metrics if use_chi2_metric else global_best_rwp_metrics
        )
        stats_final = FitStats(
            chi2_data=best_chi2_out,
            chi2_total=best_chi2_out,
            r_wp=best_rwp_out,
            r_p=float(best_rp_out),
            r_exp=float(best_rexp_out),
            gof=float(best_gof_out),
            weighted_dw=float(best_dw_out),
        )

    # Post-SA error analysis (skip on graceful cancel for instant Stop response)
    err_res: ErrorAnalysisResult | None = None
    suppress_c_norm = False
    last_a_dense: np.ndarray | None = None
    if total_iters > 0 and not cancelled:
        if cfg.bootstrap_errors is not None and not cfg.only_penalties:
            err_res = compute_bootstrap_errors(
                problem,
                final_theta,
                cfg.bootstrap_errors,
                fraction=cfg.fraction_of_yobs_to_resample,
                resample_from_ycalc=cfg.resample_from_current_ycalc,
                determine_values_from_samples=cfg.determine_values_from_samples,
                seed=cfg.seed,
                config=cfg,
            )
            suppress_c_norm = True
            if cfg.determine_values_from_samples and err_res.bootstrap_means is not None:
                final_theta = err_res.bootstrap_means.copy()
                problem.refresh_dynamic_bounds(final_theta, {"Iter": float(total_iters), "Cycle": float(cycles_run)})
                final_theta, limit_hits = problem.clamp_theta(
                    final_theta,
                    record_hits=True,
                    skip_default_step_guards=True,
                    rand_xyz_only=True,
                    cfg_rand_xyz=cfg.rand_xyz,
                    wrap_xyz_mod_one=False,
                )
                r_final, w_final, stats_final, final_kp = _eval_objective_consistent(
                    problem,
                    cfg,
                    final_theta,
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
            j_final = problem.compute_jacobian(final_theta, r0=r_final)
            w_safe = np.where(np.isfinite(w_final) & (w_final > 0.0), w_final, 0.0)
            w_sqrt = np.sqrt(w_safe)
            j_w = w_sqrt[:, None] * j_final
            a0_diag_f = np.sum(j_w * j_w, axis=0)
            g0_f = j_w.T @ (w_sqrt * r_final)
            last_a_dense = j_w.T @ j_w

            extra_a: np.ndarray | None = None
            if cfg.do_errors_include_restraints or cfg.do_errors_include_penalties:
                _, _, a_rest_f, _, a_pen_diag_f, _, _ = _eval_penalties_and_restraints(
                    problem,
                    cfg,
                    final_theta,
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
                last_a_dense = last_a_dense + extra_a

            err_res = compute_svd_errors(
                j_w,
                stats_final.dof,
                stats_final.chi2_data,
                svd_tol=cfg.svd_rcond,
                use_lu=cfg.use_lu_for_errors,
                extra_a=extra_a,
            )

    esd_vec = err_res.esds if err_res is not None else None
    cov_mat = err_res.cov_matrix if err_res is not None else None
    c_mat = err_res.c_matrix if err_res is not None else None
    corr_norm = (
        err_res.corr_matrix_normalized
        if (err_res is not None and not suppress_c_norm and (cfg.do_errors or cfg.c_matrix_normalized))
        else None
    )
    a_mat_norm_out = (
        corr_norm.copy()
        if (cfg.a_matrix_normalized and corr_norm is not None)
        else (compute_normalized_corr_matrix(last_a_dense) if (cfg.a_matrix_normalized and last_a_dense is not None) else None)
    )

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
            final_theta,
            prm_filter=cfg.a_matrix_prm_filter,
        )

    params_out, esds_out, limits_out = _populate_params_and_equations(
        problem,
        final_theta,
        esd_vec,
        cov_mat,
        limit_hits,
        iters_run=total_iters,
        no_limit_warnings=cfg.no_limit_warnings,
    )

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
        theta=final_theta,
        esds=esds_out,
        cov_matrix=cov_mat,
        c_matrix=c_mat,
        corr_matrix_normalized=corr_norm,
        corr_labels=problem.corr_labels(),
        a_matrix=last_a_dense,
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
        converged=not cancelled,
        stop_reason="cancelled" if cancelled else "sa_completed",
        iters_run=total_iters,
        cycles_run=cycles_run,
        limit_hits=named_hits,
        history=all_history,
        prm_history=all_prm_history,
        rwp_history=all_rwp_history,
    )


__all__ = [
    "extract_temperature_schedule",
    "run_simulated_annealing",
]
