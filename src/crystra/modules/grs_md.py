"""Energy Minimization (GRS) and Molecular Dynamics engine (Feature #21)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import functools
import itertools
import math
from pathlib import Path
import random
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from crystra.modules._native_bridge import compile_repulsion_rpn, get_native_domain


def _has_numba_grs() -> bool:
    g = globals()
    if "_grs_njit" in g:
        return g["_grs_njit"] is not None
    try:
        from numba import njit as _nb_njit  # type: ignore[import-untyped]
    except ImportError:  # pragma: no cover
        g["_grs_njit"] = None
        return False
    g["_grs_njit"] = _nb_njit
    return True


def __getattr__(name: str) -> Any:
    if name == "_grs_njit":
        _has_numba_grs()
        return globals()["_grs_njit"]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"_grs_njit"})


def _lazy_grs_njit(*njit_args: Any, **njit_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Defer ``import numba`` until first fallback invocation while preserving ``.py_func``."""

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        compiled: Any = None

        @functools.wraps(fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            nonlocal compiled
            if compiled is None:
                try:
                    from numba import njit as _nb_njit  # type: ignore[import-untyped]

                    compiled = _nb_njit(*njit_args, **njit_kwargs)(fn)
                except ImportError:  # pragma: no cover
                    compiled = fn
                globals()[fn.__name__] = compiled
            return compiled(*args, **kwargs)

        _wrapper.py_func = fn  # type: ignore[attr-defined]
        return _wrapper

    return _decorator


def _build_native_group_masks(
    n_atoms: int,
    site_labels: Sequence[str],
    s1_indices: Sequence[int] | None,
    s2_indices: Sequence[int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    if s1_indices is None:
        in_a = np.ones(n_atoms, dtype=np.uint8)
    else:
        in_a = np.zeros(n_atoms, dtype=np.uint8)
        for idx in s1_indices:
            in_a[int(idx)] = 1
    if s2_indices is None:
        in_b = np.ones(n_atoms, dtype=np.uint8)
    else:
        in_b = np.zeros(n_atoms, dtype=np.uint8)
        for idx in s2_indices:
            in_b[int(idx)] = 1
    lbl_to_id: dict[str, int] = {}
    group_ids = np.empty(n_atoms, dtype=np.int32)
    for i, lbl in enumerate(site_labels):
        gid = lbl_to_id.get(lbl)
        if gid is None:
            gid = len(lbl_to_id)
            lbl_to_id[lbl] = gid
        group_ids[i] = gid
    return in_a, in_b, group_ids, len(lbl_to_id)

from crystra.crystal.hkl import UnitCell
from crystra.crystal.structure_factor import SiteModel
from crystra.crystal.symmetry import SpaceGroup
from crystra.crystal.wyckoff import constrain_site
from crystra.data.registry import DataRegistry, get_default_registry
from crystra.inp.ast_nodes import (
    AstNode,
    DirectiveNode,
    InpDocument,
    ParamAttr,
    ParamDef,
    RestraintNode,
    RigidNode,
    SiteNode,
    StrNode,
)
from crystra.inp.expr import EvalContext, ExprEvalError, ExprNode, ScopedExprNode
from crystra.physics.simulator import _build_unit_cell_from_phase, _extract_site_models
from crystra.solver.lsq_lm import run_lm
from crystra.solver.problem import (
    ActiveParamSpec,
    IterationSnapshot,
    OptimizationProblem,
    ParamResult,
    SolveResult,
    SolverConfig,
    SolverError,
    build_scoped_eval_context,
)
from crystra.solver.restraints import (
    PhaseStructureRef,
    RestraintSystem,
    match_site_pattern,
)
from crystra.solver.rigid_body import PhaseRigidCoordinator
from crystra.solver.runner import (
    RefinementResult,
    SessionContext,
    StructureResult,
    register_mode,
)
from crystra.solver.sa import run_simulated_annealing

# Conversion from internal electrostatic energy units (e^2 / A, 1 unit = 14.399645478 eV)
# to Da * A^2 / fs^2 for Velocity-Verlet dynamics:
# 1 eV = 0.009648533212 Da * A^2 / fs^2  =>  14.399645478 * 0.009648533212 = 0.1389354576
_ENERGY_TO_DA_A2_FS2: float = 0.1389354576
# Boltzmann constant in internal [e^2 / A] / K units:
# k_B(eV/K) / 14.399645478 = 8.617333262e-5 / 14.399645478
_KB_INTERNAL: float = 5.98440654e-6


class GrsMdError(SolverError):
    """Raised on invalid GRS / Molecular Dynamics input or evaluation failure."""


@dataclass(frozen=True)
class GrsInteractionTerm:
    """Parsed specification for a single ``grs_interaction`` block."""

    name: str
    phase_idx: int
    sites_1_pattern: str
    sites_2_pattern: str
    qi: float = 0.0
    qj: float = 0.0
    eqn: ExprNode | None = None
    r_max: float | None = None
    no_coulomb: bool = False
    no_self_interaction: bool = False
    from_n: int | None = None
    to_n: int | None = None
    siv_s1_s2: tuple[float, float] | None = None
    scope_node: AstNode | None = None
    restraint_node: RestraintNode | None = None


@dataclass(frozen=True)
class MolecularDynamicsConfig:
    """Configuration for Velocity-Verlet Molecular Dynamics (``molecular_dynamics``)."""

    enabled: bool = False
    time_step_fs: float = 1.0
    total_time_fs: float | None = None
    md_scale: float = 1.0
    target_temp_k: float | None = None
    thermostat_tau_fs: float = 20.0
    seed: int = 12345
    init_velocities: bool = False


@dataclass
class GrsMdPhaseTelemetry:
    """Per-phase energy and site telemetry from GRS/MD evaluation."""

    phase_idx: int
    phase_name: str
    coulomb_mode: str
    coulomb_energy: float
    repulsion_energy: float
    total_energy: float
    term_energies: dict[str, float] = field(default_factory=dict)
    site_energies: dict[str, float] = field(default_factory=dict)


@dataclass
class GrsMdResult:
    """Summary output from ``GrsMdEngine`` or ``handle_grs_md``."""

    mode: str
    converged: bool
    iters_run: int
    coulomb_mode: str
    total_energy: float
    coulomb_energy: float
    repulsion_energy: float
    kinetic_energy: float = 0.0
    temperature_k: float = 0.0
    steps_run: int = 0
    energy_history: list[float] = field(default_factory=list)
    temperature_history: list[float] = field(default_factory=list)
    term_energies: dict[str, float] = field(default_factory=dict)
    site_energies: dict[str, float] = field(default_factory=dict)
    phase_telemetry: list[GrsMdPhaseTelemetry] = field(default_factory=list)
    final_coords: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    md_config: MolecularDynamicsConfig | None = None
    messages: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _ExpandedAtom:
    """Expanded symmetry-equivalent atom in the conventional/primitive unit cell."""

    site_label: str
    asym_idx: int
    ep: int
    frac: np.ndarray
    cart: np.ndarray
    rot: np.ndarray


def _eval_opt_param(
    raw: Any,
    doc: InpDocument,
    scope_node: AstNode | None,
    eval_ctx: EvalContext | None,
) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, ParamAttr):
        return _eval_opt_param(raw.expr, doc, scope_node, eval_ctx)
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, ParamDef):
        if raw.expr is None:
            return float(raw.initial_value)
        ctx = eval_ctx
        if ctx is None:
            id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
            ctx = build_scoped_eval_context(doc, id_vals, scope_node=scope_node or raw.owner_node or doc.root)
        try:
            return float(raw.expr.eval_float(ctx))
        except ExprEvalError:
            return float(raw.initial_value) if math.isfinite(float(raw.initial_value)) else None
    if isinstance(raw, ExprNode):
        ctx = eval_ctx
        if ctx is None:
            id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
            ctx = build_scoped_eval_context(doc, id_vals, scope_node=scope_node or doc.root)
        try:
            return float(raw.eval_float(ctx))
        except ExprEvalError:
            return None
    return None


def _project_q_to_box_polytope(
    q_target: np.ndarray,
    q_feasible_prev: np.ndarray,
    f0_s: np.ndarray,
    b_q: np.ndarray,
    lo_b: np.ndarray,
    hi_b: np.ndarray,
) -> np.ndarray:
    """Exact Cartesian closest-point projection of q_target onto {q : lo_b <= f0_s + b_q @ q <= hi_b}."""
    q_t = np.asarray(q_target, dtype=np.float64)
    k_dof = int(q_t.shape[0])
    if k_dof == 0:
        return q_t.copy()

    rows_a: list[np.ndarray] = []
    vals_b: list[float] = []
    rows_a_norm: list[np.ndarray] = []
    vals_b_norm: list[float] = []

    for ax_i in range(3):
        row = np.asarray(b_q[ax_i, :], dtype=np.float64)
        row_norm = float(np.linalg.norm(row))
        if row_norm <= 1e-14:
            continue
        f0_i = float(f0_s[ax_i])
        if math.isfinite(float(lo_b[ax_i])):
            a_m = -row
            b_m = f0_i - float(lo_b[ax_i])
            rows_a.append(a_m)
            vals_b.append(b_m)
            rows_a_norm.append(a_m / row_norm)
            vals_b_norm.append(b_m / row_norm)
        if math.isfinite(float(hi_b[ax_i])):
            a_m = row
            b_m = float(hi_b[ax_i]) - f0_i
            rows_a.append(a_m)
            vals_b.append(b_m)
            rows_a_norm.append(a_m / row_norm)
            vals_b_norm.append(b_m / row_norm)

    if not rows_a:
        return q_t.copy()

    a_mat = np.vstack(rows_a)
    b_vec = np.asarray(vals_b, dtype=np.float64)
    if float(np.max(a_mat @ q_t - b_vec)) <= 1e-13:
        return q_t.copy()

    a_norm = np.vstack(rows_a_norm)
    b_norm = np.asarray(vals_b_norm, dtype=np.float64)
    m_con = int(a_norm.shape[0])

    best_q: np.ndarray | None = None
    best_dist2 = math.inf
    max_act = min(k_dof, m_con)

    for r_sz in range(1, max_act + 1):
        for comb in itertools.combinations(range(m_con), r_sz):
            idx_list = list(comb)
            a_act = a_norm[idx_list, :]
            b_act = b_norm[idx_list]
            if r_sz > 1:
                s_vals = np.linalg.svd(a_act, compute_uv=False)
                if float(s_vals[-1]) <= 1e-10:
                    continue
            gram = a_act @ a_act.T
            rhs = a_act @ q_t - b_act
            try:
                lam = np.linalg.solve(gram, rhs)
            except np.linalg.LinAlgError:
                continue
            if float(np.min(lam)) < -1e-12:
                continue
            q_cand = q_t - a_act.T @ lam
            if float(np.max(a_mat @ q_cand - b_vec)) <= 1e-12:
                diff = q_cand - q_t
                dist2 = float(diff @ diff)
                if dist2 < best_dist2:
                    best_dist2 = dist2
                    best_q = q_cand

    if best_q is not None:
        return best_q

    q_prev = np.asarray(q_feasible_prev, dtype=np.float64)
    dq = q_t - q_prev
    alpha = 1.0
    if float(np.max(a_mat @ q_prev - b_vec)) <= 1e-12:
        for m_i in range(m_con):
            d_m = float(a_mat[m_i] @ dq)
            if d_m > 1e-14 and float(a_mat[m_i] @ q_t - b_vec[m_i]) > 1e-12:
                a_i = (float(b_vec[m_i]) - float(a_mat[m_i] @ q_prev)) / d_m
                alpha = min(alpha, max(0.0, a_i))
        return q_prev + alpha * dq
    return q_prev.copy()


def _get_attr_or_param(node: AstNode, key: str) -> Any:
    if key in node.node_params:
        return node.node_params[key]
    return node.attrs.get(key)


def _extract_siv_limits(
    nodes: Sequence[AstNode | None],
    doc: InpDocument,
    eval_ctx: EvalContext | None,
) -> tuple[float, float] | None:
    for nd in nodes:
        if nd is None:
            continue
        raw = nd.attrs.get("siv_s1_s2", nd.node_params.get("siv_s1_s2"))
        if raw is None or isinstance(raw, bool):
            continue
        if isinstance(raw, (tuple, list)):
            if len(raw) >= 2:
                v1 = _eval_opt_param(raw[0], doc, nd, eval_ctx)
                v2 = _eval_opt_param(raw[1], doc, nd, eval_ctx)
                if v1 is not None and v2 is not None:
                    return (float(v1), float(v2))
            elif len(raw) == 1:
                v1 = _eval_opt_param(raw[0], doc, nd, eval_ctx)
                if v1 is not None:
                    return (float(v1), max(float(v1) + 0.5, 2.0))
        else:
            v1 = _eval_opt_param(raw, doc, nd, eval_ctx)
            if v1 is not None:
                return (float(v1), max(float(v1) + 0.5, 2.0))
    return None


def _extract_md_config(doc: InpDocument, eval_ctx: EvalContext | None = None) -> MolecularDynamicsConfig:
    enabled = False
    dt_raw: Any = None
    t_tot_raw: Any = None
    scale_raw: Any = None
    temp_raw: Any = None
    seed_val: int = 12345

    for nd in doc.root.iter_subtree():
        if "molecular_dynamics" in nd.attrs or "molecular_dynamics" in nd.node_params:
            enabled = True
        if dt_raw is None:
            dt_raw = _get_attr_or_param(nd, "md_time_step")
        if t_tot_raw is None:
            t_tot_raw = _get_attr_or_param(nd, "md_time")
        if scale_raw is None:
            scale_raw = _get_attr_or_param(nd, "md_scale")
        if temp_raw is None:
            temp_raw = _get_attr_or_param(nd, "temperature")
        if "seed" in nd.attrs and not isinstance(nd.attrs["seed"], bool):
            sv = _eval_opt_param(nd.attrs["seed"], doc, nd, eval_ctx)
            if sv is not None and math.isfinite(sv):
                seed_val = int(round(sv))

    dt_val = _eval_opt_param(dt_raw, doc, doc.root, eval_ctx)
    t_tot_val = _eval_opt_param(t_tot_raw, doc, doc.root, eval_ctx)
    scale_val = _eval_opt_param(scale_raw, doc, doc.root, eval_ctx)
    temp_val = _eval_opt_param(temp_raw, doc, doc.root, eval_ctx)

    target_temp_k = None if (temp_val is None or not enabled) else float(temp_val)
    return MolecularDynamicsConfig(
        enabled=enabled,
        time_step_fs=1.0 if dt_val is None else float(dt_val),
        total_time_fs=None if t_tot_val is None else float(t_tot_val),
        md_scale=1.0 if scale_val is None else float(scale_val),
        target_temp_k=target_temp_k,
        seed=seed_val,
        init_velocities=bool(target_temp_k is not None and target_temp_k > 0.0),
    )


def _expand_phase_atoms_arrays(
    site_fracs: Mapping[str, np.ndarray] | Sequence[tuple[str, np.ndarray]],
    sg: SpaceGroup,
    cell: UnitCell,
    *,
    dedup_tol_ang: float = 1e-4,
    str_node: StrNode | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized symmetry expansion returning ``(labels, asym_idx, ep_idx, fracs, carts, r_ops)``."""
    l_mat = cell.orthogonalization_matrix
    items = list(site_fracs.items()) if isinstance(site_fracs, Mapping) else list(site_fracs)
    _sg_rt = getattr(sg, "_grs_rt_cache", None)
    if _sg_rt is None:
        _r_arr = np.stack([np.asarray(op.R, dtype=np.float64) for op in sg.ops], axis=0)
        _t_arr = np.stack([np.asarray(op.t, dtype=np.float64) for op in sg.ops], axis=0)
        _sg_rt = (_r_arr, _t_arr)
        try:
            setattr(sg, "_grs_rt_cache", _sg_rt)
        except Exception:
            pass
    _r_ops, _t_ops = _sg_rt
    n_ops = len(sg.ops)
    n_asym = len(items)
    if n_asym == 0:
        empty3 = np.zeros((0, 3), dtype=np.float64)
        empty_i = np.zeros(0, dtype=np.int64)
        return [], empty_i, empty_i, empty3, empty3, _r_ops

    f0_mat = np.empty((n_asym, 3), dtype=np.float64)
    in_labels: list[str] = []
    for i_a, (lbl, f_raw) in enumerate(items):
        in_labels.append(lbl)
        f0_mat[i_a] = f_raw
    # Shape: (n_asym, n_ops, 3)
    f_all = np.mod(np.einsum("mij,nj->nmi", _r_ops, f0_mat) + _t_ops[None, :, :], 1.0)
    if n_ops == 1:
        fracs_arr = np.ascontiguousarray(f_all[:, 0, :], dtype=np.float64)
        carts_arr = np.ascontiguousarray(fracs_arr @ l_mat.T, dtype=np.float64)
        asym_idx_arr = np.arange(n_asym, dtype=np.int64)
        ep_arr = np.zeros(n_asym, dtype=np.int64)
        return in_labels, asym_idx_arr, ep_arr, fracs_arr, carts_arr, _r_ops

    site_free_axes: list[tuple[int, ...]]
    if str_node is None:
        site_free_axes = [() for _ in range(n_asym)]
    else:
        site_nodes = [ch for ch in str_node.children if isinstance(ch, SiteNode)]
        rigid_sites: set[str] = set()

        def _has_var_val(v: Any) -> bool:
            if isinstance(v, ParamDef):
                return bool(v.is_refined or v.expr is not None)
            return isinstance(v, ExprNode)

        for rn in str_node.children:
            if not isinstance(rn, RigidNode):
                continue
            rn_has_var = any(_has_var_val(v) for v in rn.node_params.values()) or any(
                _has_var_val(v) for v in rn.attrs.values()
            )
            dn_list = [
                dn
                for dn in (*rn.children, *rn.points, *rn.z_matrix, *rn.ops)
                if isinstance(dn, DirectiveNode)
            ]
            if not rn_has_var:
                for dn in dn_list:
                    if (
                        any(_has_var_val(v) for v in dn.args)
                        or any(_has_var_val(v) for v in dn.node_params.values())
                        or any(_has_var_val(v) for v in dn.attrs.values())
                    ):
                        rn_has_var = True
                        break
            if not rn_has_var:
                for ch_r in rn.children:
                    if getattr(ch_r, "node_type", "") == "load":
                        for row_r in getattr(ch_r, "rows", ()):
                            if any(_has_var_val(cell_v) for cell_v in row_r):
                                rn_has_var = True
                                break
                    if rn_has_var:
                        break
            if not rn_has_var:
                continue
            for dn in dn_list:
                if dn.keyword in ("point_for_site", "z_matrix", "append_cartesian", "append_fractional") and dn.args:
                    rigid_sites.add(str(dn.args[0]))
                oop = dn.attrs.get("operate_on_points") or dn.attrs.get("operate_on_points_skip_site_check")
                if isinstance(oop, str):
                    rigid_sites.update(oop.split())
                elif isinstance(oop, Sequence):
                    for tok in oop:
                        rigid_sites.update(str(tok).split())
                if dn.keyword == "operate_on_points":
                    for tok in dn.args:
                        rigid_sites.update(str(tok).split())
            for ch_r in rn.children:
                if getattr(ch_r, "node_type", "") == "load":
                    rows_r = getattr(ch_r, "rows", ())
                    cols_r = getattr(ch_r, "columns", ())
                    for ci, cname in enumerate(cols_r):
                        if cname in ("point_for_site", "z_matrix"):
                            for row_r in rows_r:
                                if ci < len(row_r):
                                    rigid_sites.add(str(row_r[ci]))

        def _site_node_free_axes(sn: SiteNode) -> tuple[int, ...]:
            if sn.site_name in rigid_sites:
                return (0, 1, 2)
            axes: list[int] = []
            for ax_i, ax_k in enumerate(("x", "y", "z")):
                pv = sn.node_params.get(ax_k)
                if (isinstance(pv, ParamDef) and (pv.is_refined or pv.expr is not None)) or isinstance(pv, ExprNode):
                    axes.append(ax_i)
            return tuple(axes)

        if not isinstance(site_fracs, Mapping) and len(site_nodes) == n_asym:
            site_free_axes = [_site_node_free_axes(site_nodes[i]) for i in range(n_asym)]
        else:
            by_name: dict[str, list[SiteNode]] = {}
            for sn in site_nodes:
                by_name.setdefault(sn.site_name, []).append(sn)
            site_free_axes = []
            for lbl in in_labels:
                if lbl in by_name:
                    merged_ax: set[int] = set()
                    for sn in by_name[lbl]:
                        merged_ax.update(_site_node_free_axes(sn))
                    site_free_axes.append(tuple(sorted(merged_ax)))
                else:
                    site_free_axes.append(())

    dedup_tol2 = dedup_tol_ang * dedup_tol_ang
    out_labels: list[str] = []
    out_asym: list[int] = []
    out_ep: list[int] = []
    out_fracs: list[np.ndarray] = []
    # Precompute pairwise deltas per site in bulk when at least one site can deduplicate (< 3 free axes)
    need_dedup_any = any(len(fa) < 3 for fa in site_free_axes)
    if need_dedup_any:
        df_all = (f_all[:, :, None, :] - f_all[:, None, :, :] + 0.5) % 1.0 - 0.5
        dv_all = np.einsum("ij,nmpj->nmpi", l_mat, df_all)
        dist2_all: np.ndarray | None = np.sum(dv_all * dv_all, axis=3)
    else:
        dist2_all = None
    for asym_idx in range(n_asym):
        lbl = in_labels[asym_idx]
        f_site = f_all[asym_idx]
        free_ax = site_free_axes[asym_idx]
        if len(free_ax) >= 3 or dist2_all is None:
            for ep in range(n_ops):
                out_labels.append(lbl)
                out_asym.append(asym_idx)
                out_ep.append(ep)
                out_fracs.append(f_site[ep])
            continue
        d2_site = dist2_all[asym_idx]
        kept_eps: list[int] = []
        for ep in range(n_ops):
            is_dup = False
            r_ep = _r_ops[ep]
            for kp in kept_eps:
                if float(d2_site[ep, kp]) < dedup_tol2 and (
                    not free_ax or np.array_equal(r_ep[:, free_ax], _r_ops[kp][:, free_ax])
                ):
                    is_dup = True
                    break
            if is_dup:
                continue
            kept_eps.append(ep)
            out_labels.append(lbl)
            out_asym.append(asym_idx)
            out_ep.append(ep)
            out_fracs.append(f_site[ep])
    fracs_arr = np.ascontiguousarray(np.vstack(out_fracs) if out_fracs else np.zeros((0, 3), dtype=np.float64), dtype=np.float64)
    carts_arr = np.ascontiguousarray(fracs_arr @ l_mat.T, dtype=np.float64)
    return (
        out_labels,
        np.asarray(out_asym, dtype=np.int64),
        np.asarray(out_ep, dtype=np.int64),
        fracs_arr,
        carts_arr,
        _r_ops,
    )


def _expand_phase_atoms(
    site_fracs: Mapping[str, np.ndarray] | Sequence[tuple[str, np.ndarray]],
    sg: SpaceGroup,
    cell: UnitCell,
    *,
    dedup_tol_ang: float = 1e-4,
    str_node: StrNode | None = None,
) -> list[_ExpandedAtom]:
    """Expand asymmetric-unit sites via ``sg.ops`` deduplicating fixed special positions per site."""
    labels, asym_arr, ep_arr, fracs_arr, carts_arr, r_ops = _expand_phase_atoms_arrays(
        site_fracs, sg, cell, dedup_tol_ang=dedup_tol_ang, str_node=str_node
    )
    return [
        _ExpandedAtom(
            site_label=labels[i],
            asym_idx=int(asym_arr[i]),
            ep=int(ep_arr[i]),
            frac=fracs_arr[i],
            cart=carts_arr[i],
            rot=r_ops[int(ep_arr[i])],
        )
        for i in range(len(labels))
    ]


_SIV_R0_SMOOTH = 0.2


def _siv_kernel_and_deriv(r: float, l_max: float, s1: float, s2: float) -> tuple[float, float]:
    """Return ``(W_SIV(r) / r, d/dr[W_SIV(r) / r])`` for Coelho-Cheary (1997) SIV.

    For ``0 <= r < r_0 = 0.2`` A, replaces ``1/r`` with its C2 2nd-order Taylor
    polynomial around ``r_0`` while keeping the smooth remainder finite as ``r -> 0``.
    """
    if r < 0.0 or l_max <= 0.0 or s2 <= s1:
        return 0.0, 0.0
    cr = r / (2.0 * l_max)
    a0 = max(s1, cr)
    if a0 >= s2:
        return 0.0, 0.0
    if a0 <= 0.0:
        raise GrsMdError("Invalid SIV integration limit: siv_s1_s2 requires s1 > 0 when r == 0.")

    inv_span = 1.0 / (s2 - s1)
    if r < _SIV_R0_SMOOTH:
        u = r / _SIV_R0_SMOOTH
        f_inv_r = (3.0 - 3.0 * u + u * u) / _SIV_R0_SMOOTH
        df_inv_r = (-3.0 + 2.0 * u) / (_SIV_R0_SMOOTH * _SIV_R0_SMOOTH)
    else:
        inv_r = 1.0 / r
        f_inv_r = inv_r
        df_inv_r = -(inv_r * inv_r)
    inv_l = 1.0 / l_max
    inv_l3 = inv_l * inv_l * inv_l
    inv_l4 = inv_l3 * inv_l

    def _antideriv(s_val: float) -> tuple[float, float]:
        inv_s2 = 1.0 / (s_val * s_val)
        inv_s3 = inv_s2 / s_val
        val = (
            s_val * f_inv_r
            - inv_l * math.log(s_val)
            - (r * r) * (0.125 * inv_l3) * inv_s2
            + (r * r * r) * (inv_l4 / 48.0) * inv_s3
        )
        dval = (
            s_val * df_inv_r
            - r * (0.25 * inv_l3) * inv_s2
            + (r * r) * (inv_l4 / 16.0) * inv_s3
        )
        return val, dval

    v2, dv2 = _antideriv(s2)
    v0, dv0 = _antideriv(a0)
    if cr > s1:
        # Leibniz boundary term -(integrand at a0) * (d(a0)/dr) for a0 = r / (2 * l_max) > s1
        inv_a2 = 1.0 / (a0 * a0)
        inv_a3 = inv_a2 / a0
        inv_a4 = inv_a3 / a0
        phi_a0 = (
            f_inv_r
            - inv_l / a0
            + (r * r) * (0.25 * inv_l3) * inv_a3
            - (r * r * r) * (inv_l4 / 16.0) * inv_a4
        )
        dv0 += phi_a0 * (0.5 * inv_l)
    return (v2 - v0) * inv_span, (dv2 - dv0) * inv_span


def _siv_kernel_and_deriv_vec(
    r_arr: np.ndarray, l_max: float, s1: float, s2: float
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy version of ``_siv_kernel_and_deriv`` over 1D array ``r_arr``."""
    r = np.asarray(r_arr, dtype=np.float64)
    w_out = np.zeros_like(r, dtype=np.float64)
    dw_out = np.zeros_like(r, dtype=np.float64)
    if r.size == 0 or l_max <= 0.0 or s2 <= s1:
        return w_out, dw_out

    inv_span = 1.0 / (s2 - s1)
    inv_l = 1.0 / l_max
    inv_l3 = inv_l * inv_l * inv_l
    inv_l4 = inv_l3 * inv_l

    cr = r * (0.5 * inv_l)
    a0 = np.maximum(s1, cr)
    active = (r >= 0.0) & (a0 < s2)
    if not np.any(active):
        return w_out, dw_out

    ra = r[active]
    a0a = a0[active]
    cra = cr[active]
    if np.any(a0a <= 0.0):
        raise GrsMdError("Invalid SIV integration limit: siv_s1_s2 requires s1 > 0 when r == 0.")

    smooth_m = ra < _SIV_R0_SMOOTH
    u = ra / _SIV_R0_SMOOTH
    inv_r_safe = np.where(smooth_m, 1.0, 1.0 / np.where(smooth_m, 1.0, ra))
    f_inv_r = np.where(
        smooth_m,
        (3.0 - 3.0 * u + u * u) / _SIV_R0_SMOOTH,
        inv_r_safe,
    )
    df_inv_r = np.where(
        smooth_m,
        (-3.0 + 2.0 * u) / (_SIV_R0_SMOOTH * _SIV_R0_SMOOTH),
        -(inv_r_safe * inv_r_safe),
    )

    ra2 = ra * ra
    ra3 = ra2 * ra
    inv_s2_v = 1.0 / (s2 * s2)
    inv_s2_3 = inv_s2_v / s2
    v2 = (
        s2 * f_inv_r
        - inv_l * math.log(s2)
        - ra2 * (0.125 * inv_l3) * inv_s2_v
        + ra3 * (inv_l4 / 48.0) * inv_s2_3
    )
    dv2 = (
        s2 * df_inv_r
        - ra * (0.25 * inv_l3) * inv_s2_v
        + ra2 * (inv_l4 / 16.0) * inv_s2_3
    )

    inv_a2 = 1.0 / (a0a * a0a)
    inv_a3 = inv_a2 / a0a
    v0 = (
        a0a * f_inv_r
        - inv_l * np.log(a0a)
        - ra2 * (0.125 * inv_l3) * inv_a2
        + ra3 * (inv_l4 / 48.0) * inv_a3
    )
    dv0 = (
        a0a * df_inv_r
        - ra * (0.25 * inv_l3) * inv_a2
        + ra2 * (inv_l4 / 16.0) * inv_a3
    )

    cr_gt = cra > s1
    if np.any(cr_gt):
        inv_a4 = inv_a3 / a0a
        phi_a0 = (
            f_inv_r
            - inv_l / a0a
            + ra2 * (0.25 * inv_l3) * inv_a3
            - ra3 * (inv_l4 / 16.0) * inv_a4
        )
        dv0 = np.where(cr_gt, dv0 + phi_a0 * (0.5 * inv_l), dv0)

    w_out[active] = (v2 - v0) * inv_span
    dw_out[active] = (dv2 - dv0) * inv_span
    return w_out, dw_out


@_lazy_grs_njit(cache=True)
def _siv_coulomb_njit(
    fracs: np.ndarray,
    carts: np.ndarray,
    l_mat: np.ndarray,
    shift_carts: np.ndarray,
    q_prod_mat: np.ndarray,
    l_max: float,
    s1: float,
    s2: float,
    r_cut: float,
    dedup_tol: float,
    r0_smooth: float,
) -> tuple[float, np.ndarray]:
    n_atoms = fracs.shape[0]
    n_shifts = shift_carts.shape[0]
    forces = np.zeros((n_atoms, 3), dtype=np.float64)
    if l_max <= 0.0 or s2 <= s1 or r_cut <= 0.0:
        return 0.0, forces

    r_cut2 = r_cut * r_cut
    inv_span = 1.0 / (s2 - s1)
    inv_l = 1.0 / l_max
    inv_l3 = inv_l * inv_l * inv_l
    inv_l4 = inv_l3 * inv_l
    inv_s2_v = 1.0 / (s2 * s2)
    inv_s2_3 = inv_s2_v / s2
    log_s2 = math.log(s2)
    inv_r0 = 1.0 / r0_smooth
    inv_r0_2 = inv_r0 * inv_r0

    energy = 0.0
    for i in range(n_atoms):
        fi0 = fracs[i, 0]
        fi1 = fracs[i, 1]
        fi2 = fracs[i, 2]
        ci0 = carts[i, 0]
        ci1 = carts[i, 1]
        ci2 = carts[i, 2]
        for j in range(n_atoms):
            qp = q_prod_mat[i, j]
            if qp == 0.0:
                continue
            bs0 = round(fi0 - fracs[j, 0])
            bs1 = round(fi1 - fracs[j, 1])
            bs2 = round(fi2 - fracs[j, 2])
            bc0 = l_mat[0, 0] * bs0 + l_mat[0, 1] * bs1 + l_mat[0, 2] * bs2
            bc1 = l_mat[1, 0] * bs0 + l_mat[1, 1] * bs1 + l_mat[1, 2] * bs2
            bc2 = l_mat[2, 0] * bs0 + l_mat[2, 1] * bs1 + l_mat[2, 2] * bs2
            dx_base = carts[j, 0] + bc0 - ci0
            dy_base = carts[j, 1] + bc1 - ci1
            dz_base = carts[j, 2] + bc2 - ci2

            fx_acc = 0.0
            fy_acc = 0.0
            fz_acc = 0.0
            for k in range(n_shifts):
                dx = dx_base + shift_carts[k, 0]
                dy = dy_base + shift_carts[k, 1]
                dz = dz_base + shift_carts[k, 2]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 >= r_cut2:
                    continue
                r = math.sqrt(r2)
                cr = r * (0.5 * inv_l)
                a0 = s1 if s1 >= cr else cr
                if a0 >= s2:
                    continue
                if r < r0_smooth:
                    u = r * inv_r0
                    f_inv_r = (3.0 - 3.0 * u + u * u) * inv_r0
                    df_inv_r = (-3.0 + 2.0 * u) * inv_r0_2
                else:
                    inv_r = 1.0 / r
                    f_inv_r = inv_r
                    df_inv_r = -(inv_r * inv_r)

                ra2 = r * r
                ra3 = ra2 * r
                v2 = (
                    s2 * f_inv_r
                    - inv_l * log_s2
                    - ra2 * (0.125 * inv_l3) * inv_s2_v
                    + ra3 * (inv_l4 / 48.0) * inv_s2_3
                )
                dv2 = (
                    s2 * df_inv_r
                    - r * (0.25 * inv_l3) * inv_s2_v
                    + ra2 * (inv_l4 / 16.0) * inv_s2_3
                )

                inv_a2 = 1.0 / (a0 * a0)
                inv_a3 = inv_a2 / a0
                v0 = (
                    a0 * f_inv_r
                    - inv_l * math.log(a0)
                    - ra2 * (0.125 * inv_l3) * inv_a2
                    + ra3 * (inv_l4 / 48.0) * inv_a3
                )
                dv0 = (
                    a0 * df_inv_r
                    - r * (0.25 * inv_l3) * inv_a2
                    + ra2 * (inv_l4 / 16.0) * inv_a3
                )

                if cr > s1:
                    inv_a4 = inv_a3 / a0
                    phi_a0 = (
                        f_inv_r
                        - inv_l / a0
                        + ra2 * (0.25 * inv_l3) * inv_a3
                        - ra3 * (inv_l4 / 16.0) * inv_a4
                    )
                    dv0 += phi_a0 * (0.5 * inv_l)

                energy += qp * (v2 - v0) * inv_span
                if r > dedup_tol:
                    dw_dr = (dv2 - dv0) * inv_span
                    c_f = qp * dw_dr / r
                    fx_acc += c_f * dx
                    fy_acc += c_f * dy
                    fz_acc += c_f * dz
            forces[i, 0] += fx_acc
            forces[i, 1] += fy_acc
            forces[i, 2] += fz_acc
            forces[j, 0] -= fx_acc
            forces[j, 1] -= fy_acc
            forces[j, 2] -= fz_acc
    return energy, forces


@_lazy_grs_njit(cache=True)
def _count_rep_nbrs_njit(
    fracs: np.ndarray,
    carts: np.ndarray,
    l_mat: np.ndarray,
    shifts: np.ndarray,
    shift_carts: np.ndarray,
    pair_active: np.ndarray,
    is_siv_mode: bool,
    r_cut2: float,
) -> np.ndarray:
    n_atoms = fracs.shape[0]
    n_shifts = shifts.shape[0]
    counts = np.zeros(n_atoms, dtype=np.int64)
    for i in range(n_atoms):
        fi0 = fracs[i, 0]
        fi1 = fracs[i, 1]
        fi2 = fracs[i, 2]
        ci0 = carts[i, 0]
        ci1 = carts[i, 1]
        ci2 = carts[i, 2]
        cnt = 0
        for j in range(n_atoms):
            if not pair_active[i, j]:
                continue
            if is_siv_mode and i == j:
                continue
            bs0 = round(fi0 - fracs[j, 0])
            bs1 = round(fi1 - fracs[j, 1])
            bs2 = round(fi2 - fracs[j, 2])
            bc0 = l_mat[0, 0] * bs0 + l_mat[0, 1] * bs1 + l_mat[0, 2] * bs2
            bc1 = l_mat[1, 0] * bs0 + l_mat[1, 1] * bs1 + l_mat[1, 2] * bs2
            bc2 = l_mat[2, 0] * bs0 + l_mat[2, 1] * bs1 + l_mat[2, 2] * bs2
            dx_b = carts[j, 0] + bc0 - ci0
            dy_b = carts[j, 1] + bc1 - ci1
            dz_b = carts[j, 2] + bc2 - ci2
            same_ij = (i == j)
            for k in range(n_shifts):
                if same_ij:
                    if (
                        abs(shifts[k, 0] + bs0) < 0.5
                        and abs(shifts[k, 1] + bs1) < 0.5
                        and abs(shifts[k, 2] + bs2) < 0.5
                    ):
                        continue
                dx = dx_b + shift_carts[k, 0]
                dy = dy_b + shift_carts[k, 1]
                dz = dz_b + shift_carts[k, 2]
                if dx * dx + dy * dy + dz * dz <= r_cut2:
                    cnt += 1
        counts[i] = cnt
    return counts


@_lazy_grs_njit(cache=True)
def _fill_rep_nbrs_njit(
    fracs: np.ndarray,
    carts: np.ndarray,
    l_mat: np.ndarray,
    shifts: np.ndarray,
    shift_carts: np.ndarray,
    pair_active: np.ndarray,
    is_siv_mode: bool,
    r_cut2: float,
    offsets: np.ndarray,
    out_j: np.ndarray,
    out_r: np.ndarray,
    out_dr: np.ndarray,
) -> None:
    n_atoms = fracs.shape[0]
    n_shifts = shifts.shape[0]
    for i in range(n_atoms):
        fi0 = fracs[i, 0]
        fi1 = fracs[i, 1]
        fi2 = fracs[i, 2]
        ci0 = carts[i, 0]
        ci1 = carts[i, 1]
        ci2 = carts[i, 2]
        pos = offsets[i]
        for j in range(n_atoms):
            if not pair_active[i, j]:
                continue
            if is_siv_mode and i == j:
                continue
            bs0 = round(fi0 - fracs[j, 0])
            bs1 = round(fi1 - fracs[j, 1])
            bs2 = round(fi2 - fracs[j, 2])
            bc0 = l_mat[0, 0] * bs0 + l_mat[0, 1] * bs1 + l_mat[0, 2] * bs2
            bc1 = l_mat[1, 0] * bs0 + l_mat[1, 1] * bs1 + l_mat[1, 2] * bs2
            bc2 = l_mat[2, 0] * bs0 + l_mat[2, 1] * bs1 + l_mat[2, 2] * bs2
            dx_b = carts[j, 0] + bc0 - ci0
            dy_b = carts[j, 1] + bc1 - ci1
            dz_b = carts[j, 2] + bc2 - ci2
            same_ij = (i == j)
            for k in range(n_shifts):
                if same_ij:
                    if (
                        abs(shifts[k, 0] + bs0) < 0.5
                        and abs(shifts[k, 1] + bs1) < 0.5
                        and abs(shifts[k, 2] + bs2) < 0.5
                    ):
                        continue
                dx = dx_b + shift_carts[k, 0]
                dy = dy_b + shift_carts[k, 1]
                dz = dz_b + shift_carts[k, 2]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 <= r_cut2:
                    out_j[pos] = j
                    out_r[pos] = math.sqrt(r2)
                    out_dr[pos, 0] = dx
                    out_dr[pos, 1] = dy
                    out_dr[pos, 2] = dz
                    pos += 1


def siv_coulomb(
    positions_frac: np.ndarray | Sequence[Sequence[float]],
    charges_a: Sequence[float] | np.ndarray,
    site_labels: Sequence[str],
    cell: UnitCell,
    *,
    charges_b: Sequence[float] | np.ndarray | None = None,
    s1_indices: Sequence[int] | None = None,
    s2_indices: Sequence[int] | None = None,
    s1: float = 1.5,
    s2: float = 2.0,
    no_self_interaction: bool = False,
    r_max: float | None = None,
    dedup_tol: float = 1e-12,
    need_forces: bool = True,
) -> tuple[float, np.ndarray]:
    """Compute Coelho-Cheary (1997) Spherical Interaction Volume (SIV) Coulomb energy and forces.

    Uses ordered distinct atom pairs ``i != j`` (without 1/2 factor, unweighted by
    occupancy), spherical overlap weight ``w(u) = (1-u)^3(1+u)`` for ``u = r/(2*S*L)``,
    ``L = max(a, b, c)``, integrated analytically over ``S in [s1, s2]``.
    """
    if s1 < 0.0 or s2 <= s1:
        raise GrsMdError(f"Invalid SIV limits siv_s1_s2: expected 0 <= s1 < s2, got ({s1}, {s2}).")

    fracs = np.asarray(positions_frac, dtype=np.float64)
    n_atoms = int(fracs.shape[0])
    forces = np.zeros((n_atoms, 3), dtype=np.float64)
    if n_atoms == 0:
        return 0.0, forces

    qa = np.asarray(charges_a, dtype=np.float64)
    qb = qa if charges_b is None else np.asarray(charges_b, dtype=np.float64)
    if s1_indices is not None and len(s1_indices) == 0:
        return 0.0, forces
    if s2_indices is not None and len(s2_indices) == 0:
        return 0.0, forces

    l_mat = cell.orthogonalization_matrix
    carts = fracs @ l_mat.T
    l_max = max(float(cell.a), float(cell.b), float(cell.c))
    r_cut = 2.0 * float(s2) * l_max
    if r_max is not None and r_max > 0.0:
        r_cut = min(r_cut, float(r_max))

    rec_len = cell.reciprocal_lengths
    n1_lim = int(math.ceil(r_cut * rec_len[0] + 1.0))
    n2_lim = int(math.ceil(r_cut * rec_len[1] + 1.0))
    n3_lim = int(math.ceil(r_cut * rec_len[2] + 1.0))

    dom = get_native_domain()
    if dom is not None:
        in_a, in_b, group_ids, _ = _build_native_group_masks(n_atoms, site_labels, s1_indices, s2_indices)
        energy_nat, forces_nat, err_code = dom.siv_coulomb_native(
            np.ascontiguousarray(fracs, dtype=np.float64),
            np.ascontiguousarray(carts, dtype=np.float64),
            np.ascontiguousarray(l_mat, dtype=np.float64),
            np.ascontiguousarray(qa, dtype=np.float64),
            np.ascontiguousarray(qb, dtype=np.float64),
            in_a,
            in_b,
            group_ids,
            n1_lim,
            n2_lim,
            n3_lim,
            float(l_max),
            float(s1),
            float(s2),
            float(r_cut),
            float(dedup_tol),
            float(_SIV_R0_SMOOTH),
            bool(no_self_interaction),
            bool(need_forces),
        )
        if err_code == 1:
            raise GrsMdError("Invalid SIV integration limit: siv_s1_s2 requires s1 > 0 when r == 0.")
        return float(energy_nat), forces_nat

    set_a = set(range(n_atoms)) if s1_indices is None else set(int(i) for i in s1_indices)
    set_b = set(range(n_atoms)) if s2_indices is None else set(int(i) for i in s2_indices)
    if not set_a or not set_b:
        return 0.0, forces

    ix_r = np.arange(-n1_lim, n1_lim + 1, dtype=np.float64)
    iy_r = np.arange(-n2_lim, n2_lim + 1, dtype=np.float64)
    iz_r = np.arange(-n3_lim, n3_lim + 1, dtype=np.float64)
    gx, gy, gz = np.meshgrid(ix_r, iy_r, iz_r, indexing="ij")
    shifts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    shift_carts = shifts @ l_mat.T

    energy = 0.0
    if _has_numba_grs() and s1 > 0.0:
        q_prod_mat = np.zeros((n_atoms, n_atoms), dtype=np.float64)
        for i in range(n_atoms):
            in_a_i = i in set_a
            in_b_i = i in set_b
            if not (in_a_i or in_b_i):
                continue
            for j in range(n_atoms):
                if i == j:
                    continue
                if no_self_interaction and site_labels[i] == site_labels[j]:
                    continue
                if in_a_i and (j in set_b):
                    qp = float(qa[i] * qb[j])
                elif in_b_i and (j in set_a):
                    qp = float(qb[i] * qa[j])
                else:
                    continue
                if abs(qp) >= 1e-30:
                    q_prod_mat[i, j] = qp
        return _siv_coulomb_njit(
            np.ascontiguousarray(fracs, dtype=np.float64),
            np.ascontiguousarray(carts, dtype=np.float64),
            np.ascontiguousarray(l_mat, dtype=np.float64),
            np.ascontiguousarray(shift_carts, dtype=np.float64),
            q_prod_mat,
            float(l_max),
            float(s1),
            float(s2),
            float(r_cut),
            float(dedup_tol),
            float(_SIV_R0_SMOOTH),
        )

    for i in range(n_atoms):
        in_a_i = i in set_a
        in_b_i = i in set_b
        if not (in_a_i or in_b_i):
            continue
        for j in range(n_atoms):
            if i == j:
                continue
            if no_self_interaction and site_labels[i] == site_labels[j]:
                continue
            if in_a_i and (j in set_b):
                q_prod = float(qa[i] * qb[j])
            elif in_b_i and (j in set_a):
                q_prod = float(qb[i] * qa[j])
            else:
                continue
            if abs(q_prod) < 1e-30:
                continue

            base_shift_f = np.round(fracs[i] - fracs[j])
            base_shift_c = base_shift_f @ l_mat.T
            dr_all = (carts[j] + base_shift_c - carts[i])[None, :] + shift_carts
            rs = np.linalg.norm(dr_all, axis=1)
            mask = rs < r_cut
            if not np.any(mask):
                continue
            r_sel = rs[mask]
            dr_sel = dr_all[mask]
            w_over_r, dw_dr = _siv_kernel_and_deriv_vec(r_sel, l_max, s1, s2)
            energy += q_prod * float(np.sum(w_over_r))
            nz = r_sel > dedup_tol
            if np.any(nz):
                coeff = (q_prod * dw_dr[nz] / r_sel[nz])[:, None]
                f_sum = np.sum(coeff * dr_sel[nz], axis=0)
                forces[i] += f_sum
                forces[j] -= f_sum

    return float(energy), forces


def ewald_coulomb(
    positions_frac: np.ndarray | Sequence[Sequence[float]],
    charges_a: Sequence[float] | np.ndarray,
    site_labels: Sequence[str],
    cell: UnitCell,
    *,
    charges_b: Sequence[float] | np.ndarray | None = None,
    s1_indices: Sequence[int] | None = None,
    s2_indices: Sequence[int] | None = None,
    eta: float | None = None,
    no_self_interaction: bool = False,
    allow_non_neutral: bool = False,
    dedup_tol: float = 1e-12,
    need_forces: bool = True,
) -> tuple[float, np.ndarray]:
    """Compute standard 3D Ewald electrostatic energy (``k_e = 1.0``) and analytical forces.

    Uses symmetric ``0.5`` pair weighting so decomposing into ``(S1, S2)`` sub-terms
    sums identically to the full periodic Ewald lattice energy.
    """
    fracs = np.asarray(positions_frac, dtype=np.float64)
    n_atoms = int(fracs.shape[0])
    forces = np.zeros((n_atoms, 3), dtype=np.float64)
    if n_atoms == 0:
        return 0.0, forces

    qa = np.asarray(charges_a, dtype=np.float64)
    qb = qa if charges_b is None else np.asarray(charges_b, dtype=np.float64)
    if s1_indices is not None and len(s1_indices) == 0:
        return 0.0, forces
    if s2_indices is not None and len(s2_indices) == 0:
        return 0.0, forces

    if s1_indices is None and s2_indices is None and not allow_non_neutral:
        q_tot = float(np.sum(qa))
        if abs(q_tot) > 1e-6:
            raise GrsMdError(
                f"Non-neutral unit cell charge sum ({q_tot:.6g}) in Ewald summation; "
                "Ewald summation requires net charge 0."
            )

    l_mat = cell.orthogonalization_matrix
    vol = abs(float(np.linalg.det(l_mat)))
    if vol <= 1e-12:
        raise GrsMdError("Degenerate unit cell volume in Ewald summation.")

    l_inv = np.linalg.inv(l_mat)
    b_mat = 2.0 * math.pi * l_inv.T
    carts = fracs @ l_mat.T

    if eta is None:
        eta_eff = (float(n_atoms) ** (1.0 / 6.0)) * math.sqrt(math.pi) / (vol ** (1.0 / 3.0))
        eta_eff = max(0.15, min(eta_eff, 1.0))
    else:
        eta_eff = float(eta)

    r_cut = 5.5 / eta_eff
    k_cut = 11.0 * eta_eff

    rec_norms = np.linalg.norm(l_inv, axis=0)
    cell_norms = np.linalg.norm(l_mat, axis=0)
    n_lim = [int(math.ceil(r_cut * float(rn))) + 1 for rn in rec_norms]
    m_lim = [int(math.ceil(k_cut * float(cn) / (2.0 * math.pi))) + 1 for cn in cell_norms]

    dom = get_native_domain()
    if dom is not None:
        in_a, in_b, group_ids, n_groups = _build_native_group_masks(n_atoms, site_labels, s1_indices, s2_indices)
        energy_nat, forces_nat, err_i, err_j = dom.ewald_coulomb_native(
            np.ascontiguousarray(fracs, dtype=np.float64),
            np.ascontiguousarray(carts, dtype=np.float64),
            np.ascontiguousarray(l_mat, dtype=np.float64),
            np.ascontiguousarray(b_mat, dtype=np.float64),
            np.ascontiguousarray(qa, dtype=np.float64),
            np.ascontiguousarray(qb, dtype=np.float64),
            in_a,
            in_b,
            group_ids,
            int(n_groups),
            int(n_lim[0]),
            int(n_lim[1]),
            int(n_lim[2]),
            int(m_lim[0]),
            int(m_lim[1]),
            int(m_lim[2]),
            float(vol),
            float(eta_eff),
            float(r_cut),
            float(k_cut),
            float(dedup_tol),
            bool(no_self_interaction),
            bool(need_forces),
        )
        if err_i >= 0:
            if err_i == err_j:
                raise GrsMdError(
                    f"Zero periodic distance (R=0) for site {site_labels[err_i]!r} with active Coulomb interaction."
                )
            raise GrsMdError(
                f"Zero interatomic distance (R=0) between sites {site_labels[err_i]!r} and {site_labels[err_j]!r} "
                "with active Coulomb interaction."
            )
        return float(energy_nat), forces_nat

    set_a = set(range(n_atoms)) if s1_indices is None else set(int(i) for i in s1_indices)
    set_b = set(range(n_atoms)) if s2_indices is None else set(int(i) for i in s2_indices)
    if not set_a or not set_b:
        return 0.0, forces
    set_ab = set_a & set_b

    shifts = np.array(
        [
            [ix, iy, iz]
            for ix in range(-n_lim[0], n_lim[0] + 1)
            for iy in range(-n_lim[1], n_lim[1] + 1)
            for iz in range(-n_lim[2], n_lim[2] + 1)
        ],
        dtype=np.float64,
    )
    shift_carts = shifts @ l_mat.T

    # 1. Real-space sum
    e_real = 0.0
    two_eta_over_sqrt_pi = 2.0 * eta_eff / math.sqrt(math.pi)
    for i in range(n_atoms):
        in_a_i = i in set_a
        in_b_i = i in set_b
        if not (in_a_i or in_b_i):
            continue
        for j in range(n_atoms):
            if no_self_interaction and site_labels[i] == site_labels[j]:
                continue
            if in_a_i and (j in set_b):
                q_prod = float(qa[i] * qb[j])
            elif in_b_i and (j in set_a):
                q_prod = float(qb[i] * qa[j])
            else:
                continue
            if abs(q_prod) < 1e-30:
                continue

            base_shift_f = np.round(fracs[i] - fracs[j])
            base_shift_c = base_shift_f @ l_mat.T
            dr_all = (carts[j] + base_shift_c - carts[i])[None, :] + shift_carts
            rs = np.linalg.norm(dr_all, axis=1)
            if i == j:
                is_home = np.all(np.abs(shifts + base_shift_f[None, :]) < 0.5, axis=1)
                rs_check = rs[~is_home]
                if rs_check.size > 0 and np.any(rs_check <= dedup_tol):
                    raise GrsMdError(
                        f"Zero periodic distance (R=0) for site {site_labels[i]!r} with active Coulomb interaction."
                    )
                mask = (~is_home) & (rs <= r_cut)
            else:
                if np.any(rs <= dedup_tol):
                    raise GrsMdError(
                        f"Zero interatomic distance (R=0) between sites {site_labels[i]!r} and {site_labels[j]!r} "
                        "with active Coulomb interaction."
                    )
                mask = rs <= r_cut

            if not np.any(mask):
                continue
            r_m = rs[mask]
            dr_m = dr_all[mask]
            erfc_v = np.fromiter((math.erfc(eta_eff * float(rv)) for rv in r_m), dtype=np.float64, count=r_m.size)
            exp_v = np.exp(-((eta_eff * r_m) ** 2))
            e_real += 0.5 * q_prod * float(np.sum(erfc_v / r_m))

            dphi_dr = -(erfc_v / (r_m * r_m) + two_eta_over_sqrt_pi * exp_v / r_m)
            f_contrib = (0.5 * q_prod) * np.sum((dphi_dr / r_m)[:, None] * dr_m, axis=0)
            forces[i] += f_contrib
            forces[j] -= f_contrib

    # 2. Reciprocal-space sum, k=0 background term & 3. Self term
    # Exact bilinear decomposition: E(u, v; C) = E_bilin(u, v) - 0.5 * E_bilin(u_C, v_C),
    # with C = set_a & set_b, subtracting same-site-label blocks when no_self_interaction=True.
    q_a_vec = np.array([qa[i] if i in set_a else 0.0 for i in range(n_atoms)], dtype=np.float64)
    q_b_vec = np.array([qb[i] if i in set_b else 0.0 for i in range(n_atoms)], dtype=np.float64)
    q_ca_vec = np.array([qa[i] if i in set_ab else 0.0 for i in range(n_atoms)], dtype=np.float64)
    q_cb_vec = np.array([qb[i] if i in set_ab else 0.0 for i in range(n_atoms)], dtype=np.float64)

    q_a_sum = float(np.sum(q_a_vec))
    q_b_sum = float(np.sum(q_b_vec))
    q_ca_sum = float(np.sum(q_ca_vec))
    q_cb_sum = float(np.sum(q_cb_vec))

    e_k0 = -(math.pi / (vol * eta_eff * eta_eff)) * (q_a_sum * q_b_sum - 0.5 * q_ca_sum * q_cb_sum)
    by_label: dict[str, list[int]] = {}
    if no_self_interaction:
        e_self = 0.0
        for idx_a, lbl in enumerate(site_labels):
            by_label.setdefault(lbl, []).append(idx_a)
        for lbl_idxs in by_label.values():
            la_sub = q_a_vec[lbl_idxs]
            lb_sub = q_b_vec[lbl_idxs]
            if np.all(la_sub == 0.0) and np.all(lb_sub == 0.0):
                continue
            lca_sub = q_ca_vec[lbl_idxs]
            lcb_sub = q_cb_vec[lbl_idxs]
            q_la = float(np.sum(la_sub))
            q_lb = float(np.sum(lb_sub))
            q_lca = float(np.sum(lca_sub))
            q_lcb = float(np.sum(lcb_sub))
            e_k0 += (math.pi / (vol * eta_eff * eta_eff)) * (q_la * q_lb - 0.5 * q_lca * q_lcb)
    else:
        e_self = -(eta_eff / math.sqrt(math.pi)) * float(np.sum(q_ca_vec * q_cb_vec))

    e_rec = 0.0
    ms = np.array(
        [
            [mx, my, mz]
            for mx in range(-m_lim[0], m_lim[0] + 1)
            for my in range(-m_lim[1], m_lim[1] + 1)
            for mz in range(-m_lim[2], m_lim[2] + 1)
            if not (mx == 0 and my == 0 and mz == 0)
        ],
        dtype=np.float64,
    )
    if ms.size > 0:
        ks = ms @ b_mat.T
        k2 = np.sum(ks * ks, axis=1)
        kmask = k2 <= (k_cut * k_cut)
        ks = ks[kmask]
        k2 = k2[kmask]
        if ks.size > 0:
            g_k = (2.0 * math.pi / vol) * np.exp(-k2 / (4.0 * eta_eff * eta_eff)) / k2
            phases = ks @ carts.T
            cos_p = np.cos(phases)
            sin_p = np.sin(phases)
            sa_r = cos_p @ q_a_vec
            sa_i = sin_p @ q_a_vec
            sb_r = cos_p @ q_b_vec
            sb_i = sin_p @ q_b_vec
            sca_r = cos_p @ q_ca_vec
            sca_i = sin_p @ q_ca_vec
            scb_r = cos_p @ q_cb_vec
            scb_i = sin_p @ q_cb_vec

            spec_k = 2.0 * (sa_r * sb_r + sa_i * sb_i) - (sca_r * scb_r + sca_i * scb_i)
            de_a = 2.0 * q_a_vec[None, :] * (cos_p * sb_i[:, None] - sin_p * sb_r[:, None])
            de_b = 2.0 * q_b_vec[None, :] * (cos_p * sa_i[:, None] - sin_p * sa_r[:, None])
            de_ab = -(
                q_ca_vec[None, :] * (cos_p * scb_i[:, None] - sin_p * scb_r[:, None])
                + q_cb_vec[None, :] * (cos_p * sca_i[:, None] - sin_p * sca_r[:, None])
            )
            coeff_ki = de_a + de_b + de_ab

            if no_self_interaction:
                for lbl_idxs in by_label.values():
                    la_sub = q_a_vec[lbl_idxs]
                    lb_sub = q_b_vec[lbl_idxs]
                    if np.all(la_sub == 0.0) and np.all(lb_sub == 0.0):
                        continue
                    lca_sub = q_ca_vec[lbl_idxs]
                    lcb_sub = q_cb_vec[lbl_idxs]
                    cp_s = cos_p[:, lbl_idxs]
                    sp_s = sin_p[:, lbl_idxs]
                    ssa_r, ssa_i = cp_s @ la_sub, sp_s @ la_sub
                    ssb_r, ssb_i = cp_s @ lb_sub, sp_s @ lb_sub
                    ssca_r, ssca_i = cp_s @ lca_sub, sp_s @ lca_sub
                    sscb_r, sscb_i = cp_s @ lcb_sub, sp_s @ lcb_sub
                    spec_k -= 2.0 * (ssa_r * ssb_r + ssa_i * ssb_i) - (ssca_r * sscb_r + ssca_i * sscb_i)
                    coeff_ki[:, lbl_idxs] -= (
                        2.0 * la_sub[None, :] * (cp_s * ssb_i[:, None] - sp_s * ssb_r[:, None])
                        + 2.0 * lb_sub[None, :] * (cp_s * ssa_i[:, None] - sp_s * ssa_r[:, None])
                        - lca_sub[None, :] * (cp_s * sscb_i[:, None] - sp_s * sscb_r[:, None])
                        - lcb_sub[None, :] * (cp_s * ssca_i[:, None] - sp_s * ssca_r[:, None])
                    )

            e_rec = float(np.sum(g_k * spec_k))
            forces -= (coeff_ki * g_k[:, None]).T @ ks

    return float(e_real + e_rec + e_self + e_k0), forces


def _resolve_term_charges(
    terms: Sequence[GrsInteractionTerm],
    site_labels: Sequence[str],
) -> tuple[np.ndarray, bool]:
    """Assign per-atom formal charge from Coulomb-active terms and report nonzero presence."""
    n = len(site_labels)
    charges = np.zeros(n, dtype=np.float64)
    assigned = np.zeros(n, dtype=bool)
    any_nonzero = False
    for tm in terms:
        if tm.no_coulomb:
            continue
        if abs(tm.qi) > 1e-12 or abs(tm.qj) > 1e-12:
            any_nonzero = True
        for i, lbl in enumerate(site_labels):
            if match_site_pattern(lbl, tm.sites_1_pattern):
                if not assigned[i]:
                    charges[i] = tm.qi
                    assigned[i] = True
            if match_site_pattern(lbl, tm.sites_2_pattern):
                if not assigned[i]:
                    charges[i] = tm.qj
                    assigned[i] = True
    return charges, any_nonzero


def _extract_grs_terms_for_phase(
    doc: InpDocument,
    str_node: StrNode,
    phase_idx: int,
    eval_ctx: EvalContext | None,
) -> list[GrsInteractionTerm]:
    ancestors: list[AstNode] = []
    cur: AstNode | None = str_node
    while cur is not None:
        ancestors.append(cur)
        cur = cur.parent

    phase_no_coul = any(bool(nd.attrs.get("no_coulomb")) for nd in ancestors)
    phase_siv = _extract_siv_limits(ancestors, doc, eval_ctx)
    phase_rmax: float | None = None
    for nd in ancestors:
        raw_rm = _get_attr_or_param(nd, "grs_interaction_r_max")
        if raw_rm is not None and not isinstance(raw_rm, bool):
            v_rm = _eval_opt_param(raw_rm, doc, nd, eval_ctx)
            if v_rm is not None:
                phase_rmax = v_rm
                break

    terms: list[GrsInteractionTerm] = []
    for node in str_node.children:
        if not isinstance(node, RestraintNode) or node.kind != "grs_interaction":
            continue
        sites_pair = node.attrs.get("sites")
        if isinstance(sites_pair, (tuple, list)) and len(sites_pair) >= 2:
            s1_pat, s2_pat = str(sites_pair[0]), str(sites_pair[1])
        else:
            s1_pat, s2_pat = "*", "*"

        qi_val = _eval_opt_param(node.attrs.get("qi"), doc, str_node, eval_ctx)
        qj_val = _eval_opt_param(node.attrs.get("qj"), doc, str_node, eval_ctx)
        term_rmax = _eval_opt_param(_get_attr_or_param(node, "grs_interaction_r_max"), doc, node, eval_ctx)
        eff_rmax = term_rmax if term_rmax is not None else phase_rmax
        term_no_coul = phase_no_coul or bool(node.attrs.get("no_coulomb"))
        no_self = bool(
            node.attrs.get("no_self_interaction")
            or node.attrs.get("ai_no_self_inter")
        )
        fn_v = _eval_opt_param(node.attrs.get("from_N"), doc, str_node, eval_ctx)
        tn_v = _eval_opt_param(node.attrs.get("to_N"), doc, str_node, eval_ctx)
        term_siv = _extract_siv_limits((node,), doc, eval_ctx) or phase_siv
        rname = node.name or f"_grs_interaction_{len(terms)}"

        terms.append(
            GrsInteractionTerm(
                name=rname,
                phase_idx=phase_idx,
                sites_1_pattern=s1_pat,
                sites_2_pattern=s2_pat,
                qi=0.0 if qi_val is None else float(qi_val),
                qj=0.0 if qj_val is None else float(qj_val),
                eqn=node.eqn,
                r_max=eff_rmax,
                no_coulomb=term_no_coul,
                no_self_interaction=no_self,
                from_n=int(round(fn_v)) if fn_v is not None else None,
                to_n=int(round(tn_v)) if tn_v is not None else None,
                siv_s1_s2=term_siv,
                scope_node=node.parent or str_node,
                restraint_node=node,
            )
        )
    return terms


def _make_reusable_repulsion_ctx(
    doc: InpDocument,
    scope_node: AstNode | None,
    base_ctx: EvalContext | None,
) -> EvalContext:
    if base_ctx is not None:
        if getattr(base_ctx, "_solver_doc", None) is not None:
            id_vals = dict(getattr(base_ctx, "_solver_id_values", None) or {})
            nm_ov = dict(getattr(base_ctx, "_solver_name_overrides", None) or {})
            nm_ov["R"] = 1.0
            nm_ov["Ri"] = 0.0
            res = dict(base_ctx.reserved)
            res["R"] = 1.0
            res["Ri"] = 0.0
            sub = build_scoped_eval_context(
                doc,
                id_vals,
                name_overrides=nm_ov,
                scope_node=scope_node or doc.root,
                reserved=res,
                rng=base_ctx._rng_box[0],
                callbacks=dict(base_ctx.callbacks),
                param_esds=base_ctx.param_esds,
                id_esds=getattr(base_ctx, "_solver_id_esds", None),
            )
            return sub
        res = dict(base_ctx.reserved)
        res["R"] = 1.0
        res["Ri"] = 0.0
        out_ctx = EvalContext(
            params=dict(base_ctx.params),
            param_esds=dict(base_ctx.param_esds),
            functions=dict(base_ctx.functions),
            reserved=res,
            callbacks=dict(base_ctx.callbacks),
            resolve_param=base_ctx.resolve_param,
            resolve_error=base_ctx.resolve_error,
            get_attr=base_ctx.get_attr,
            prm_there=base_ctx.prm_there,
            obj_there=base_ctx.obj_there,
            eval_in_scope=base_ctx.eval_in_scope,
            is_bang_fixed=base_ctx.is_bang_fixed,
        )
        out_ctx.share_rng_from(base_ctx)
        return out_ctx
    id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
    return build_scoped_eval_context(
        doc,
        id_vals,
        name_overrides={"R": 1.0, "Ri": 0.0},
        scope_node=scope_node or doc.root,
        reserved={"R": 1.0, "Ri": 0.0},
    )


def _infer_eqn_upper_r_bound(eqn: ExprNode, ctx: EvalContext) -> float:
    """Inspect ``If``/comparison AST nodes for finite upper distance thresholds on ``R``."""
    from crystra.inp.expr import (
        AssignNode,
        BinaryOpNode,
        BlockExprNode,
        CallNode,
        ConstantNode,
        DefStmt,
        IfBlockStmt,
        LocalFnStmt,
        ReturnStmt,
        ScopedExprNode,
        UnaryOpNode,
        VarNode,
    )

    def _is_r_var(node: ExprNode) -> bool:
        return isinstance(node, VarNode) and node.name == "R"

    def _eval_bound(node: ExprNode) -> float | None:
        if "R" in node.referenced_vars(ctx.functions):
            return None
        try:
            v = float(node.eval_float(ctx))
            return v if math.isfinite(v) else None
        except Exception:
            return None

    def _is_literal_zero(node: ExprNode) -> bool:
        if "R" in node.referenced_vars(ctx.functions):
            return False
        try:
            v = float(node.eval_float(ctx))
            return abs(v) <= 1e-30
        except Exception:
            return False

    max_r = 0.0
    visited_fns: set[str] = set()

    def _walk_cond_for_upper_r(cond: ExprNode, *, invert_zero_branch: bool) -> None:
        nonlocal max_r
        if isinstance(cond, BinaryOpNode):
            if cond.op in ("<", "<=") and _is_r_var(cond.left):
                bv = _eval_bound(cond.right)
                if bv is not None and bv > max_r:
                    max_r = bv
            elif cond.op in (">", ">=") and _is_r_var(cond.right):
                bv = _eval_bound(cond.left)
                if bv is not None and bv > max_r:
                    max_r = bv
            elif invert_zero_branch:
                if cond.op in (">", ">=") and _is_r_var(cond.left):
                    bv = _eval_bound(cond.right)
                    if bv is not None and bv > max_r:
                        max_r = bv
                elif cond.op in ("<", "<=") and _is_r_var(cond.right):
                    bv = _eval_bound(cond.left)
                    if bv is not None and bv > max_r:
                        max_r = bv
            _walk_cond_for_upper_r(cond.left, invert_zero_branch=invert_zero_branch)
            _walk_cond_for_upper_r(cond.right, invert_zero_branch=invert_zero_branch)
        elif isinstance(cond, CallNode) and cond.func.lower() == "and":
            for arg in cond.args:
                _walk_cond_for_upper_r(arg, invert_zero_branch=invert_zero_branch)
        elif isinstance(cond, (ConstantNode, ScopedExprNode)):
            _walk_cond_for_upper_r(cond.inner, invert_zero_branch=invert_zero_branch)

    def _walk(node: ExprNode) -> None:
        nonlocal max_r
        if isinstance(node, CallNode):
            if node.func.lower() == "if" and len(node.args) == 3:
                _walk_cond_for_upper_r(
                    node.args[0],
                    invert_zero_branch=_is_literal_zero(node.args[1]),
                )
            elif ctx.functions and node.func in ctx.functions and node.func not in visited_fns:
                visited_fns.add(node.func)
                _walk(ctx.functions[node.func].body)
            for arg in node.args:
                _walk(arg)
        elif isinstance(node, BinaryOpNode):
            if node.op in ("<", "<=") and _is_r_var(node.left):
                bv = _eval_bound(node.right)
                if bv is not None and bv > max_r:
                    max_r = bv
            elif node.op in (">", ">=") and _is_r_var(node.right):
                bv = _eval_bound(node.left)
                if bv is not None and bv > max_r:
                    max_r = bv
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, UnaryOpNode):
            _walk(node.operand)
        elif isinstance(node, (ConstantNode, ScopedExprNode)):
            _walk(node.inner)
        elif isinstance(node, (AssignNode, ReturnStmt)):
            _walk(node.value)
        elif isinstance(node, DefStmt):
            for _, init_e in node.declarations:
                if init_e is not None:
                    _walk(init_e)
        elif isinstance(node, IfBlockStmt):
            for cond, stmts in node.branches:
                inv = len(stmts) == 1 and _is_literal_zero(stmts[0])
                _walk_cond_for_upper_r(cond, invert_zero_branch=inv)
                _walk(cond)
                for st in stmts:
                    _walk(st)
            for st in node.else_stmts:
                _walk(st)
        elif isinstance(node, BlockExprNode):
            for st in node.stmts:
                _walk(st)
        elif isinstance(node, LocalFnStmt):
            _walk(node.fn_def.body)

    _walk(eqn)
    return max_r


def compute_grs_energy_and_forces(
    doc: InpDocument,
    str_node: StrNode,
    cell: UnitCell,
    sg: SpaceGroup,
    site_fracs: Mapping[str, np.ndarray] | Sequence[tuple[str, np.ndarray]],
    terms: Sequence[GrsInteractionTerm],
    eval_ctx: EvalContext | None = None,
    *,
    coulomb_mode: str | None = None,
    need_forces: bool = True,
    allow_non_neutral: bool = False,
    out_term_forces: dict[str, np.ndarray] | None = None,
    _out_grad_meta: dict[str, Any] | None = None,
) -> tuple[
    float,
    float,
    float,
    dict[str, float],
    dict[str, float],
    np.ndarray,
    list[_ExpandedAtom],
    str,
]:
    """Evaluate total GRS Coulomb + repulsion energies and Cartesian forces on expanded atoms."""
    if _out_grad_meta is not None:
        site_labels, _asym_arr, _ep_arr, fracs_arr, carts_arr, _r_ops = _expand_phase_atoms_arrays(
            site_fracs, sg, cell, str_node=str_node
        )
        _out_grad_meta["asym_idx"] = _asym_arr
        _out_grad_meta["ep_idx"] = _ep_arr
        _out_grad_meta["r_ops"] = _r_ops
        atoms: list[_ExpandedAtom] = []
    else:
        atoms = _expand_phase_atoms(site_fracs, sg, cell, str_node=str_node)
        fracs_arr = np.vstack([a.frac for a in atoms]) if atoms else np.zeros((0, 3), dtype=np.float64)
        carts_arr = np.vstack([a.cart for a in atoms]) if atoms else np.zeros((0, 3), dtype=np.float64)
        site_labels = [a.site_label for a in atoms]
    n_atoms = len(site_labels)
    forces = np.zeros((n_atoms, 3), dtype=np.float64)
    term_energies: dict[str, float] = {tm.name: 0.0 for tm in terms}
    site_energies: dict[str, float] = {lbl: 0.0 for lbl in dict.fromkeys(site_labels)}

    if n_atoms == 0 or not terms:
        return 0.0, 0.0, 0.0, term_energies, site_energies, forces, atoms, coulomb_mode or "ewald"

    l_mat = cell.orthogonalization_matrix
    rec_len = cell.reciprocal_lengths

    # Resolve Coulomb mode ("siv" vs "ewald" vs "none")
    explicit_siv = next((tm.siv_s1_s2 for tm in terms if tm.siv_s1_s2 is not None), None)
    all_no_coul = all(tm.no_coulomb for tm in terms)
    all_charges, any_nonzero_q = _resolve_term_charges(terms, site_labels)
    cell_q_sum = float(np.sum(all_charges))

    if coulomb_mode is not None:
        eff_mode = coulomb_mode.strip().lower()
    elif all_no_coul or not any_nonzero_q:
        eff_mode = "none"
    elif explicit_siv is not None:
        eff_mode = "siv"
    elif (bool(doc.xdds) or ("yobs_eqn" in doc.root.attrs) or ("pdf_data" in doc.root.attrs)) and "only_penalties" not in doc.root.attrs:
        # Joint diffraction/PDF refinements use SIV [1.5, 2.0]
        eff_mode = "siv"
    else:
        eff_mode = "ewald"

    if eff_mode == "ewald" and abs(cell_q_sum) > 1e-6 and not allow_non_neutral:
        raise GrsMdError(
            f"Non-neutral unit cell charge sum ({cell_q_sum:.6g}) for Ewald grs_interaction; "
            "Ewald summation requires net charge 0."
        )

    vol = abs(float(np.linalg.det(l_mat)))
    eta_ewald = max(0.15, min((float(n_atoms) ** (1.0 / 6.0)) * math.sqrt(math.pi) / (max(vol, 1e-12) ** (1.0 / 3.0)), 1.0))

    total_coul = 0.0
    total_rep = 0.0
    _prep_cache: dict[Any, Any] | None = getattr(str_node, "_grs_prep_cache", None)
    if _prep_cache is None:
        _prep_cache = {}
        try:
            setattr(str_node, "_grs_prep_cache", _prep_cache)
        except Exception:
            _prep_cache = None
    _lbls_key = tuple(site_labels)

    _tm_cache_g: dict[Any, Any] | None = getattr(str_node, "_grs_term_masks_cache", None)
    if _tm_cache_g is None:
        _tm_cache_g = {}
        try:
            setattr(str_node, "_grs_term_masks_cache", _tm_cache_g)
        except Exception:
            _tm_cache_g = None
    elif len(_tm_cache_g) > 16:
        _tm_cache_g.clear()
    _tm_key_g = (id(terms), len(terms), _lbls_key)
    _term_masks_hit = _tm_cache_g.get(_tm_key_g) if _tm_cache_g is not None else None
    if _term_masks_hit is not None:
        _term_masks = _term_masks_hit
    else:
        _term_masks = []
        for tm in terms:
            _tm_pkey = (tm.name, tm.sites_1_pattern, tm.sites_2_pattern, _lbls_key)
            _tm_hit = _prep_cache.get(_tm_pkey) if _prep_cache is not None else None
            if _tm_hit is not None:
                _tm_m = _tm_hit
            else:
                _s1_i = [i for i, lbl in enumerate(site_labels) if match_site_pattern(lbl, tm.sites_1_pattern)]
                _s2_i = [i for i, lbl in enumerate(site_labels) if match_site_pattern(lbl, tm.sites_2_pattern)]
                _ia_c, _ib_c, _gids_c, _ = _build_native_group_masks(n_atoms, site_labels, _s1_i, _s2_i)
                _tl_c = tuple(dict.fromkeys([site_labels[idx] for idx in _s1_i] + [site_labels[idx] for idx in _s2_i]))
                _tm_m = (_s1_i, _s2_i, _ia_c, _ib_c, _gids_c, _tl_c)
                if _prep_cache is not None:
                    if len(_prep_cache) > 128:
                        _prep_cache.clear()
                    _prep_cache[_tm_pkey] = _tm_m
            _term_masks.append(_tm_m)
        if _tm_cache_g is not None:
            _tm_cache_g[_tm_key_g] = _term_masks

    _fracs_cb = np.ascontiguousarray(fracs_arr, dtype=np.float64)
    _carts_cb = np.ascontiguousarray(carts_arr, dtype=np.float64)
    _lmat_cb = np.ascontiguousarray(l_mat, dtype=np.float64)

    _batched_coul_e: dict[int, float] = {}
    _batched_coul_f: dict[int, np.ndarray] = {}
    if eff_mode == "siv":
        _dom_siv_b = get_native_domain()
        _has_batch_no_tf = _dom_siv_b is not None and out_term_forces is None and hasattr(_dom_siv_b, "siv_coulomb_batch_native")
        _has_batch_tf = _dom_siv_b is not None and out_term_forces is not None and hasattr(_dom_siv_b, "siv_coulomb_batch_term_forces_native")
        if _has_batch_no_tf or _has_batch_tf:
            _siv_pack_cache: dict[Any, Any] | None = getattr(str_node, "_grs_siv_pack_cache", None)
            if _siv_pack_cache is None:
                _siv_pack_cache = {}
                try:
                    setattr(str_node, "_grs_siv_pack_cache", _siv_pack_cache)
                except Exception:
                    _siv_pack_cache = None
            elif len(_siv_pack_cache) > 16:
                _siv_pack_cache.clear()
            _siv_pk_key = (id(terms), len(terms), _lbls_key)
            _siv_packed_groups = _siv_pack_cache.get(_siv_pk_key) if _siv_pack_cache is not None else None
            if _siv_packed_groups is None:
                _siv_groups: dict[tuple[float, float, bool], list[int]] = {}
                for _t_idx, _tm in enumerate(terms):
                    _s1_i, _s2_i, _, _, _, _ = _term_masks[_t_idx]
                    if not _s1_i or not _s2_i:
                        continue
                    if _tm.no_coulomb or (abs(_tm.qi) <= 1e-15 and abs(_tm.qj) <= 1e-15):
                        continue
                    _s1_l, _s2_l = _tm.siv_s1_s2 if _tm.siv_s1_s2 is not None else (1.5, 2.0)
                    _gkey = (float(_s1_l), float(_s2_l), bool(_tm.no_self_interaction))
                    _siv_groups.setdefault(_gkey, []).append(_t_idx)
                _siv_packed_groups = []
                for (_s1_lim, _s2_lim, _no_self_b), _t_idxs in _siv_groups.items():
                    if len(_t_idxs) < 2:
                        continue
                    _n_g = len(_t_idxs)
                    _qa_m = np.empty((_n_g, n_atoms), dtype=np.float64)
                    _qb_m = np.empty((_n_g, n_atoms), dtype=np.float64)
                    _ia_m = np.empty((_n_g, n_atoms), dtype=np.uint8)
                    _ib_m = np.empty((_n_g, n_atoms), dtype=np.uint8)
                    _rmax_cap = np.full(_n_g, float("inf"), dtype=np.float64)
                    _gids_b = _term_masks[_t_idxs[0]][4]
                    for _gi, _ti in enumerate(_t_idxs):
                        _tm = terms[_ti]
                        _qa_m[_gi, :] = float(_tm.qi)
                        _qb_m[_gi, :] = float(_tm.qj)
                        _ia_m[_gi, :] = _term_masks[_ti][2]
                        _ib_m[_gi, :] = _term_masks[_ti][3]
                        if _tm.r_max is not None and _tm.r_max > 0.0:
                            _rmax_cap[_gi] = float(_tm.r_max)
                    _siv_packed_groups.append((_s1_lim, _s2_lim, _no_self_b, _t_idxs, _n_g, _qa_m, _qb_m, _ia_m, _ib_m, _rmax_cap, _gids_b))
                if _siv_pack_cache is not None:
                    _siv_pack_cache[_siv_pk_key] = _siv_packed_groups

            _l_max_b = float(max(float(cell.a), float(cell.b), float(cell.c)))
            for _s1_lim, _s2_lim, _no_self_b, _t_idxs, _n_g, _qa_m, _qb_m, _ia_m, _ib_m, _rmax_cap, _gids_b in _siv_packed_groups:
                _rcut_v = np.minimum(2.0 * float(_s2_lim) * _l_max_b, _rmax_cap)
                _rc_max_b = float(np.max(_rcut_v))
                if out_term_forces is None:
                    _e_vec_b, _f_c_b, _err_siv_b = _dom_siv_b.siv_coulomb_batch_native(
                        _fracs_cb,
                        _carts_cb,
                        _lmat_cb,
                        _qa_m,
                        _qb_m,
                        _ia_m,
                        _ib_m,
                        _rcut_v,
                        _gids_b,
                        int(math.ceil(_rc_max_b * rec_len[0] + 1.0)),
                        int(math.ceil(_rc_max_b * rec_len[1] + 1.0)),
                        int(math.ceil(_rc_max_b * rec_len[2] + 1.0)),
                        _l_max_b,
                        _s1_lim,
                        _s2_lim,
                        _rc_max_b,
                        1e-4,
                        float(_SIV_R0_SMOOTH),
                        _no_self_b,
                        bool(need_forces),
                    )
                else:
                    _e_vec_b, _tf_flat_b, _err_siv_b = _dom_siv_b.siv_coulomb_batch_term_forces_native(
                        _fracs_cb,
                        _carts_cb,
                        _lmat_cb,
                        _qa_m,
                        _qb_m,
                        _ia_m,
                        _ib_m,
                        _rcut_v,
                        _gids_b,
                        int(math.ceil(_rc_max_b * rec_len[0] + 1.0)),
                        int(math.ceil(_rc_max_b * rec_len[1] + 1.0)),
                        int(math.ceil(_rc_max_b * rec_len[2] + 1.0)),
                        _l_max_b,
                        _s1_lim,
                        _s2_lim,
                        _rc_max_b,
                        1e-4,
                        float(_SIV_R0_SMOOTH),
                        _no_self_b,
                        bool(need_forces),
                    )
                    _tf_3d_b = _tf_flat_b.reshape((_n_g, n_atoms, 3))
                if _err_siv_b == 1:
                    raise GrsMdError("Invalid SIV integration limit: siv_s1_s2 requires s1 > 0 when r == 0.")
                for _gi, _ti in enumerate(_t_idxs):
                    _batched_coul_e[_ti] = float(_e_vec_b[_gi])
                    if out_term_forces is not None and need_forces:
                        _tf_g = _tf_3d_b[_gi].copy()
                        _batched_coul_f[_ti] = _tf_g
                        forces += _tf_g
                if out_term_forces is None and need_forces:
                    forces += _f_c_b

    _batched_rep_e: dict[int, float] = {}
    _batched_rep_f: dict[int, np.ndarray] = {}
    _dom_rep_b = get_native_domain()
    _rep_has_no_tf = _dom_rep_b is not None and out_term_forces is None and hasattr(_dom_rep_b, "eval_repulsion_pairs_batch_native")
    _rep_has_tf = _dom_rep_b is not None and out_term_forces is not None and hasattr(_dom_rep_b, "eval_repulsion_pairs_batch_term_forces_native")
    if _rep_has_no_tf or _rep_has_tf:
        _doc_fns_b = getattr(doc, "functions", None)
        _rep_pack_cache: dict[Any, Any] | None = getattr(str_node, "_grs_rep_pack_cache", None)
        if _rep_pack_cache is None:
            _rep_pack_cache = {}
            try:
                setattr(str_node, "_grs_rep_pack_cache", _rep_pack_cache)
            except Exception:
                _rep_pack_cache = None
        elif len(_rep_pack_cache) > 16:
            _rep_pack_cache.clear()
        _rep_pk_key = (id(terms), len(terms), _lbls_key, eff_mode, id(_doc_fns_b))
        _rep_packed = _rep_pack_cache.get(_rep_pk_key) if _rep_pack_cache is not None else None
        if _rep_packed is None:
            _rep_b_items: list[tuple[int, float, float, Any, np.ndarray, tuple[str, ...], Any, Any]] = []
            _eqn_rcut_cache_b: dict[int, float] | None = getattr(doc, "_grs_eqn_rcut_cache", None)
            if _eqn_rcut_cache_b is None:
                _eqn_rcut_cache_b = {}
                try:
                    setattr(doc, "_grs_eqn_rcut_cache", _eqn_rcut_cache_b)
                except Exception:
                    _eqn_rcut_cache_b = None
            _rpn_cache_b: dict[tuple[int, int], Any] | None = getattr(str_node, "_grs_rpn_cache", None)
            if _rpn_cache_b is None:
                _rpn_cache_b = {}
                try:
                    setattr(str_node, "_grs_rpn_cache", _rpn_cache_b)
                except Exception:
                    _rpn_cache_b = None
            _vol_deps_cache_b = getattr(doc, "_grs_vol_deps_cache", None)
            if _vol_deps_cache_b is None:
                _vol_deps_cache_b = {}
                try:
                    setattr(doc, "_grs_vol_deps_cache", _vol_deps_cache_b)
                except Exception:
                    _vol_deps_cache_b = None
            _rep_ctx_b_box: list[EvalContext | None] = [None]
            def _get_rep_ctx_b() -> EvalContext:
                if _rep_ctx_b_box[0] is None:
                    _rep_ctx_b_box[0] = _make_reusable_repulsion_ctx(doc, str_node, eval_ctx)
                return _rep_ctx_b_box[0]
            _ext_slots_b: list[tuple[int, Any, str, Any, int]] = []
            _cn_cursor_b = 0
            for _t_idx, _tm in enumerate(terms):
                _s1_i, _s2_i, _, _, _, _ = _term_masks[_t_idx]
                if not _s1_i or not _s2_i or _tm.eqn is None or _tm.from_n is not None or _tm.to_n is not None:
                    continue
                _rk_b = (id(_tm.eqn), id(_doc_fns_b))
                if _rk_b in _rpn_cache_b:
                    _rpn_c = _rpn_cache_b[_rk_b]
                else:
                    _rpn_c = compile_repulsion_rpn(_tm.eqn, _doc_fns_b)
                    _rpn_cache_b[_rk_b] = _rpn_c
                if _rpn_c is None:
                    continue
                _ops_b, _lits_b, _exts_b = _rpn_c
                _ext_vals_b: list[float] = []
                _ext_ok_b = True
                _v_sc_b = _tm.scope_node or str_node
                _term_ext_slots: list[tuple[int, Any, str, Any, int]] = []
                if _exts_b:
                    _rctx_b = _make_reusable_repulsion_ctx(doc, _v_sc_b, eval_ctx) if (_tm.scope_node is not None and _tm.scope_node is not str_node) else _get_rep_ctx_b()
                    _ext_off = _cn_cursor_b + int(_lits_b.size)
                    for _ei_b, _nm_b in enumerate(_exts_b):
                        _pd_b = doc._lookup_param_in_scope(_nm_b, _v_sc_b)
                        if _pd_b is not None and _pd_b.expr is not None:
                            _vdk_b = (id(_pd_b.expr), id(_v_sc_b))
                            _vd_hit_b = _vol_deps_cache_b.get(_vdk_b) if _vol_deps_cache_b is not None else None
                            if _vd_hit_b is not None:
                                _vd_b, _himp_b = _vd_hit_b
                            else:
                                _vd_b, _himp_b = doc.collect_expr_volatile_deps(_pd_b.expr, _v_sc_b)
                                if _vol_deps_cache_b is not None:
                                    _vol_deps_cache_b[_vdk_b] = (_vd_b, _himp_b)
                            if _himp_b or ("R" in _vd_b) or ("Ri" in _vd_b):
                                _ext_ok_b = False
                                break
                        try:
                            _vv_b = _rctx_b.lookup_var(_nm_b, _tm.eqn.source_file, _tm.eqn.source_line)
                        except Exception:
                            _ext_ok_b = False
                            break
                        if isinstance(_vv_b, bool) or not isinstance(_vv_b, (int, float)) or not math.isfinite(float(_vv_b)):
                            _ext_ok_b = False
                            break
                        _ext_vals_b.append(float(_vv_b))
                        _term_ext_slots.append((_ext_off + _ei_b, _v_sc_b, _nm_b, _tm.eqn.source_file, _tm.eqn.source_line))
                if not _ext_ok_b:
                    continue
                if _tm.r_max is not None and _tm.r_max > 0.0:
                    _rc_r = float(_tm.r_max)
                else:
                    _rck_b = id(_tm.eqn)
                    _rch_b = _eqn_rcut_cache_b.get(_rck_b) if _eqn_rcut_cache_b is not None else None
                    if _rch_b is not None:
                        _rc_r = _rch_b
                    else:
                        _rctx_rc = _make_reusable_repulsion_ctx(doc, _v_sc_b, eval_ctx) if (_tm.scope_node is not None and _tm.scope_node is not str_node) else _get_rep_ctx_b()
                        _rc_r = max(12.0, _infer_eqn_upper_r_bound(_tm.eqn, _rctx_rc))
                        if _eqn_rcut_cache_b is not None:
                            _eqn_rcut_cache_b[_rck_b] = _rc_r
                _cnst_b = (
                    np.concatenate((_lits_b, np.asarray(_ext_vals_b, dtype=np.float64)))
                    if _ext_vals_b
                    else _lits_b
                )
                _pwt_r = 1.0 if eff_mode == "siv" else 0.5
                _rep_b_items.append((_t_idx, _rc_r, _pwt_r, _ops_b, np.ascontiguousarray(_cnst_b, dtype=np.float64), _exts_b, _v_sc_b, _tm.eqn))
                _ext_slots_b.extend(_term_ext_slots)
                _cn_cursor_b += int(_cnst_b.size)
            if len(_rep_b_items) >= 2:
                _n_rb = len(_rep_b_items)
                _rep_t_idxs = [it[0] for it in _rep_b_items]
                _ia_rb = np.empty((_n_rb, n_atoms), dtype=np.uint8)
                _ib_rb = np.empty((_n_rb, n_atoms), dtype=np.uint8)
                _rc2_rb = np.empty(_n_rb, dtype=np.float64)
                _ns_rb = np.empty(_n_rb, dtype=np.uint8)
                _pwt_rb = np.empty(_n_rb, dtype=np.float64)
                _op_offs_rb = np.empty(_n_rb + 1, dtype=np.int32)
                _cn_offs_rb = np.empty(_n_rb + 1, dtype=np.int32)
                _op_offs_rb[0] = 0
                _cn_offs_rb[0] = 0
                _ops_chunks_rb: list[np.ndarray] = []
                _cn_chunks_rb: list[np.ndarray] = []
                _rc_max_rb = 0.0
                for _ri_b, (_t_idx_r, _rc_r, _pwt_r, _ops_r, _cnst_r, _, _, _) in enumerate(_rep_b_items):
                    _ia_rb[_ri_b, :] = _term_masks[_t_idx_r][2]
                    _ib_rb[_ri_b, :] = _term_masks[_t_idx_r][3]
                    _rc2_rb[_ri_b] = (_rc_r + 1e-12) ** 2
                    if _rc_r > _rc_max_rb:
                        _rc_max_rb = _rc_r
                    _ns_rb[_ri_b] = 1 if terms[_t_idx_r].no_self_interaction else 0
                    _pwt_rb[_ri_b] = _pwt_r
                    _ops_chunks_rb.append(_ops_r)
                    _cn_chunks_rb.append(_cnst_r)
                    _op_offs_rb[_ri_b + 1] = _op_offs_rb[_ri_b] + int(_ops_r.size)
                    _cn_offs_rb[_ri_b + 1] = _cn_offs_rb[_ri_b] + int(_cnst_r.size)
                _gids_rb = _term_masks[_rep_b_items[0][0]][4]
                _flat_ops_rb = np.ascontiguousarray(np.concatenate(_ops_chunks_rb), dtype=np.int32)
                _flat_cn_rb_base = np.ascontiguousarray(np.concatenate(_cn_chunks_rb), dtype=np.float64) if _cn_offs_rb[-1] > 0 else np.empty(0, dtype=np.float64)
                _rep_packed = (_n_rb, _rep_t_idxs, _ia_rb, _ib_rb, _gids_rb, _rc2_rb, _ns_rb, _pwt_rb, _rc_max_rb, _op_offs_rb, _flat_ops_rb, _cn_offs_rb, _flat_cn_rb_base, tuple(_ext_slots_b))
                if _rep_pack_cache is not None:
                    _rep_pack_cache[_rep_pk_key] = _rep_packed
            else:
                _rep_packed = False
                if _rep_pack_cache is not None:
                    _rep_pack_cache[_rep_pk_key] = False
        if _rep_packed:
            _n_rb, _rep_t_idxs, _ia_rb, _ib_rb, _gids_rb, _rc2_rb, _ns_rb, _pwt_rb, _rc_max_rb, _op_offs_rb, _flat_ops_rb, _cn_offs_rb, _flat_cn_rb_base, _ext_slots_rb = _rep_packed
            if _ext_slots_rb:
                _flat_cn_rb = _flat_cn_rb_base.copy()
                _rctx_b_hit: EvalContext | None = None
                _rctx_b_sc_cache: dict[int, EvalContext] = {}
                for _cn_pos_h, _sc_h, _nm_h, _sf_h, _sl_h in _ext_slots_rb:
                    _sc_id_h = id(_sc_h)
                    _rctx_h = _rctx_b_sc_cache.get(_sc_id_h)
                    if _rctx_h is None:
                        _rctx_h = _make_reusable_repulsion_ctx(doc, _sc_h, eval_ctx)
                        _rctx_b_sc_cache[_sc_id_h] = _rctx_h
                    _flat_cn_rb[_cn_pos_h] = float(_rctx_h.lookup_var(_nm_h, _sf_h, _sl_h))
            else:
                _flat_cn_rb = _flat_cn_rb_base
            if out_term_forces is None:
                _e_rb_vec, _f_rb_mat, _ok_rb = _dom_rep_b.eval_repulsion_pairs_batch_native(
                    _fracs_cb,
                    _carts_cb,
                    _lmat_cb,
                    _ia_rb,
                    _ib_rb,
                    _gids_rb,
                    _rc2_rb,
                    _ns_rb,
                    _pwt_rb,
                    int(math.ceil(_rc_max_rb * rec_len[0] + 1.0)),
                    int(math.ceil(_rc_max_rb * rec_len[1] + 1.0)),
                    int(math.ceil(_rc_max_rb * rec_len[2] + 1.0)),
                    float((_rc_max_rb + 1e-12) ** 2),
                    bool(eff_mode == "siv"),
                    bool(need_forces),
                    _op_offs_rb,
                    _flat_ops_rb,
                    _cn_offs_rb,
                    _flat_cn_rb,
                )
                if _ok_rb == 1:
                    if need_forces:
                        forces += _f_rb_mat
                    for _ri_b, _t_idx_r in enumerate(_rep_t_idxs):
                        _batched_rep_e[_t_idx_r] = float(_e_rb_vec[_ri_b])
            else:
                _e_rb_vec, _tf_flat_rb, _ok_rb = _dom_rep_b.eval_repulsion_pairs_batch_term_forces_native(
                    _fracs_cb,
                    _carts_cb,
                    _lmat_cb,
                    _ia_rb,
                    _ib_rb,
                    _gids_rb,
                    _rc2_rb,
                    _ns_rb,
                    _pwt_rb,
                    int(math.ceil(_rc_max_rb * rec_len[0] + 1.0)),
                    int(math.ceil(_rc_max_rb * rec_len[1] + 1.0)),
                    int(math.ceil(_rc_max_rb * rec_len[2] + 1.0)),
                    float((_rc_max_rb + 1e-12) ** 2),
                    bool(eff_mode == "siv"),
                    bool(need_forces),
                    _op_offs_rb,
                    _flat_ops_rb,
                    _cn_offs_rb,
                    _flat_cn_rb,
                )
                if _ok_rb == 1:
                    _tf_3d_rb = _tf_flat_rb.reshape((_n_rb, n_atoms, 3))
                    for _ri_b, _t_idx_r in enumerate(_rep_t_idxs):
                        _batched_rep_e[_t_idx_r] = float(_e_rb_vec[_ri_b])
                        if need_forces:
                            _rf_g = _tf_3d_rb[_ri_b]
                            _batched_rep_f[_t_idx_r] = _rf_g
                            forces += _rf_g

    for _t_idx, tm in enumerate(terms):
        s1_idx, s2_idx, in_a_c, in_b_c, group_ids_c, _touched_lbls_t = _term_masks[_t_idx]
        if not s1_idx or not s2_idx:
            term_energies[tm.name] = 0.0
            if out_term_forces is not None:
                out_term_forces[tm.name] = np.zeros((n_atoms, 3), dtype=np.float64)
            continue

        f_term_acc = _batched_coul_f.get(_t_idx) if (need_forces and out_term_forces is not None) else None
        if f_term_acc is None and need_forces and out_term_forces is not None:
            f_term_acc = np.zeros((n_atoms, 3), dtype=np.float64)
        e_term_coul = 0.0
        if _t_idx in _batched_coul_e:
            e_term_coul = _batched_coul_e[_t_idx]
        elif not tm.no_coulomb and (abs(tm.qi) > 1e-15 or abs(tm.qj) > 1e-15) and eff_mode != "none":
            qa_arr = np.full(n_atoms, float(tm.qi), dtype=np.float64)
            qb_arr = np.full(n_atoms, float(tm.qj), dtype=np.float64)
            if eff_mode == "siv":
                s1_lim, s2_lim = tm.siv_s1_s2 if tm.siv_s1_s2 is not None else (1.5, 2.0)
                dom_siv = get_native_domain()
                if dom_siv is not None:
                    r_cut_siv = 2.0 * float(s2_lim) * max(float(cell.a), float(cell.b), float(cell.c))
                    if tm.r_max is not None and tm.r_max > 0.0:
                        r_cut_siv = min(r_cut_siv, float(tm.r_max))
                    e_siv_nat, f_c, err_siv = dom_siv.siv_coulomb_native(
                        _fracs_cb,
                        _carts_cb,
                        _lmat_cb,
                        qa_arr,
                        qb_arr,
                        in_a_c,
                        in_b_c,
                        group_ids_c,
                        int(math.ceil(r_cut_siv * rec_len[0] + 1.0)),
                        int(math.ceil(r_cut_siv * rec_len[1] + 1.0)),
                        int(math.ceil(r_cut_siv * rec_len[2] + 1.0)),
                        float(max(float(cell.a), float(cell.b), float(cell.c))),
                        float(s1_lim),
                        float(s2_lim),
                        float(r_cut_siv),
                        1e-4,
                        float(_SIV_R0_SMOOTH),
                        bool(tm.no_self_interaction),
                        bool(need_forces),
                    )
                    if err_siv == 1:
                        raise GrsMdError("Invalid SIV integration limit: siv_s1_s2 requires s1 > 0 when r == 0.")
                    e_term_coul = float(e_siv_nat)
                else:
                    e_term_coul, f_c = siv_coulomb(
                        fracs_arr,
                        qa_arr,
                        site_labels,
                        cell,
                        charges_b=qb_arr,
                        s1_indices=s1_idx,
                        s2_indices=s2_idx,
                        s1=s1_lim,
                        s2=s2_lim,
                        no_self_interaction=tm.no_self_interaction,
                        r_max=tm.r_max,
                        need_forces=need_forces,
                    )
            else:
                e_term_coul, f_c = ewald_coulomb(
                    fracs_arr,
                    qa_arr,
                    site_labels,
                    cell,
                    charges_b=qb_arr,
                    s1_indices=s1_idx,
                    s2_indices=s2_idx,
                    eta=eta_ewald,
                    no_self_interaction=tm.no_self_interaction,
                    allow_non_neutral=True,
                    need_forces=need_forces,
                )
            if need_forces:
                forces += f_c
                if f_term_acc is not None:
                    f_term_acc += f_c

        e_term_rep = 0.0
        if _t_idx in _batched_rep_e:
            e_term_rep = _batched_rep_e[_t_idx]
            e_term_tot = float(e_term_coul + e_term_rep)
            total_coul += float(e_term_coul)
            total_rep += float(e_term_rep)
            term_energies[tm.name] = e_term_tot
            if out_term_forces is not None:
                if f_term_acc is None:
                    f_term_acc = np.zeros((n_atoms, 3), dtype=np.float64)
                if need_forces and _t_idx in _batched_rep_f:
                    f_term_acc += _batched_rep_f[_t_idx]
                out_term_forces[tm.name] = f_term_acc
            for lbl in _touched_lbls_t:
                site_energies[lbl] = site_energies.get(lbl, 0.0) + e_term_tot
            continue
        if tm.eqn is not None:
            _rep_ctx_box: list[EvalContext | None] = [None]
            def _get_rep_ctx() -> EvalContext:
                if _rep_ctx_box[0] is None:
                    _rep_ctx_box[0] = _make_reusable_repulsion_ctx(doc, tm.scope_node or str_node, eval_ctx)
                return _rep_ctx_box[0]
            _eqn_rcut_cache: dict[int, float] | None = getattr(doc, "_grs_eqn_rcut_cache", None)
            if _eqn_rcut_cache is None:
                _eqn_rcut_cache = {}
                try:
                    setattr(doc, "_grs_eqn_rcut_cache", _eqn_rcut_cache)
                except Exception:
                    _eqn_rcut_cache = None
            if tm.r_max is not None and tm.r_max > 0.0:
                r_cut = float(tm.r_max)
            else:
                _rc_k = id(tm.eqn)
                _rc_hit = _eqn_rcut_cache.get(_rc_k) if _eqn_rcut_cache is not None else None
                if _rc_hit is not None:
                    r_cut = _rc_hit
                else:
                    r_cut = max(12.0, _infer_eqn_upper_r_bound(tm.eqn, _get_rep_ctx()))
                    if _eqn_rcut_cache is not None:
                        _eqn_rcut_cache[_rc_k] = r_cut
            n1_lim = int(math.ceil(r_cut * rec_len[0] + 1.0))
            n2_lim = int(math.ceil(r_cut * rec_len[1] + 1.0))
            n3_lim = int(math.ceil(r_cut * rec_len[2] + 1.0))
            pair_wt = 1.0 if eff_mode == "siv" else 0.5
            is_siv_mode = eff_mode == "siv"
            r_cut2 = (r_cut + 1e-12) ** 2

            dom_rep = get_native_domain()
            if dom_rep is not None:
                _rpn_cache: dict[tuple[int, int], Any] | None = getattr(str_node, "_grs_rpn_cache", None)
                if _rpn_cache is None:
                    _rpn_cache = {}
                    try:
                        setattr(str_node, "_grs_rpn_cache", _rpn_cache)
                    except Exception:
                        _rpn_cache = None
                _doc_fns = getattr(doc, "functions", None)
                _rk_grs = (id(tm.eqn), id(_doc_fns))
                if _rpn_cache is not None and _rk_grs in _rpn_cache:
                    rpn_comp = _rpn_cache[_rk_grs]
                else:
                    rpn_comp = compile_repulsion_rpn(tm.eqn, _doc_fns)
                    if _rpn_cache is not None:
                        _rpn_cache[_rk_grs] = rpn_comp
                if rpn_comp is not None:
                    opcodes_i32, lit_consts_f64, ext_names = rpn_comp
                    v_scope = tm.scope_node or str_node
                    ext_vals: list[float] = []
                    ext_ok = True
                    if ext_names:
                        _vol_deps_cache = getattr(doc, "_grs_vol_deps_cache", None)
                        if _vol_deps_cache is None:
                            _vol_deps_cache = {}
                            try:
                                setattr(doc, "_grs_vol_deps_cache", _vol_deps_cache)
                            except Exception:
                                _vol_deps_cache = None
                        rep_ctx_loc = _get_rep_ctx()
                        for nm in ext_names:
                            pd = doc._lookup_param_in_scope(nm, v_scope)
                            if pd is not None and pd.expr is not None:
                                _vdk = (id(pd.expr), id(v_scope))
                                _vd_hit = _vol_deps_cache.get(_vdk) if _vol_deps_cache is not None else None
                                if _vd_hit is not None:
                                    vd, himp = _vd_hit
                                else:
                                    vd, himp = doc.collect_expr_volatile_deps(pd.expr, v_scope)
                                    if _vol_deps_cache is not None:
                                        _vol_deps_cache[_vdk] = (vd, himp)
                                if himp or ("R" in vd) or ("Ri" in vd):
                                    ext_ok = False
                                    break
                            try:
                                vv = rep_ctx_loc.lookup_var(nm, tm.eqn.source_file, tm.eqn.source_line)
                            except Exception:
                                ext_ok = False
                                break
                            if isinstance(vv, bool) or not isinstance(vv, (int, float)) or not math.isfinite(float(vv)):
                                ext_ok = False
                                break
                            ext_vals.append(float(vv))
                    if ext_ok:
                        consts_arr = (
                            np.concatenate((lit_consts_f64, np.asarray(ext_vals, dtype=np.float64)))
                            if ext_vals
                            else lit_consts_f64
                        )
                        e_rep_nat, f_rep_nat, ok_flag = dom_rep.eval_repulsion_pairs_native(
                            _fracs_cb,
                            _carts_cb,
                            _lmat_cb,
                            in_a_c,
                            in_b_c,
                            group_ids_c,
                            int(n1_lim),
                            int(n2_lim),
                            int(n3_lim),
                            float(r_cut2),
                            bool(is_siv_mode),
                            bool(tm.no_self_interaction),
                            int(tm.from_n) if tm.from_n is not None else -1,
                            int(tm.to_n) if tm.to_n is not None else -1,
                            float(pair_wt),
                            bool(need_forces),
                            opcodes_i32,
                            np.ascontiguousarray(consts_arr, dtype=np.float64),
                        )
                        if ok_flag == 1:
                            e_term_rep += float(e_rep_nat)
                            if need_forces:
                                forces += f_rep_nat
                                if f_term_acc is not None:
                                    f_term_acc += f_rep_nat
                            e_term_tot = float(e_term_coul + e_term_rep)
                            total_coul += float(e_term_coul)
                            total_rep += float(e_term_rep)
                            term_energies[tm.name] = e_term_tot
                            if out_term_forces is not None:
                                out_term_forces[tm.name] = f_term_acc if f_term_acc is not None else np.zeros((n_atoms, 3), dtype=np.float64)
                            for lbl in _touched_lbls_t:
                                site_energies[lbl] = site_energies.get(lbl, 0.0) + e_term_tot
                            continue

            rep_ctx = _get_rep_ctx()
            ix_r = np.arange(-n1_lim, n1_lim + 1, dtype=np.float64)
            iy_r = np.arange(-n2_lim, n2_lim + 1, dtype=np.float64)
            iz_r = np.arange(-n3_lim, n3_lim + 1, dtype=np.float64)
            gx, gy, gz = np.meshgrid(ix_r, iy_r, iz_r, indexing="ij")
            shifts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
            shift_carts = shifts @ l_mat.T
            set_a = set(s1_idx)
            set_b = set(s2_idx)
            eqn = tm.eqn

            if _has_numba_grs():
                pair_act = np.zeros((n_atoms, n_atoms), dtype=bool)
                for ii in range(n_atoms):
                    in_a_i = ii in set_a
                    in_b_i = ii in set_b
                    if not (in_a_i or in_b_i):
                        continue
                    for jj in range(n_atoms):
                        if is_siv_mode and ii == jj:
                            continue
                        if tm.no_self_interaction and site_labels[ii] == site_labels[jj]:
                            continue
                        if (in_a_i and (jj in set_b)) or (in_b_i and (jj in set_a)):
                            pair_act[ii, jj] = True
                fracs_c = np.ascontiguousarray(fracs_arr, dtype=np.float64)
                carts_c = np.ascontiguousarray(carts_arr, dtype=np.float64)
                l_mat_c = np.ascontiguousarray(l_mat, dtype=np.float64)
                shifts_c = np.ascontiguousarray(shifts, dtype=np.float64)
                sc_c = np.ascontiguousarray(shift_carts, dtype=np.float64)
                r_cut2 = (r_cut + 1e-12) ** 2
                nbr_counts = _count_rep_nbrs_njit(
                    fracs_c, carts_c, l_mat_c, shifts_c, sc_c, pair_act, is_siv_mode, r_cut2
                )
                nbr_offsets = np.zeros(n_atoms + 1, dtype=np.int64)
                np.cumsum(nbr_counts, out=nbr_offsets[1:])
                tot_nbrs = int(nbr_offsets[-1])
                all_j = np.empty(tot_nbrs, dtype=np.int64)
                all_r = np.empty(tot_nbrs, dtype=np.float64)
                all_dr = np.empty((tot_nbrs, 3), dtype=np.float64)
                if tot_nbrs > 0:
                    _fill_rep_nbrs_njit(
                        fracs_c, carts_c, l_mat_c, shifts_c, sc_c, pair_act, is_siv_mode, r_cut2,
                        nbr_offsets, all_j, all_r, all_dr,
                    )

                used_vec_rep = False
                if tot_nbrs > 0:
                    from crystra.inp.expr import compile_fast_vec_eval
                    _v_comp = compile_fast_vec_eval(eqn, getattr(doc, "functions", None))
                    if _v_comp is not None:
                        _v_fn, _v_ext = _v_comp
                        _v_scope = tm.scope_node or str_node
                        _r_slot: list[int] = []
                        _ri_slot: list[int] = []
                        _base_args: list[Any] = []
                        _ext_ok = True
                        for _idx_e, _nm in enumerate(_v_ext):
                            if _nm == "R":
                                _r_slot.append(_idx_e)
                                _base_args.append(None)
                            elif _nm == "Ri":
                                _ri_slot.append(_idx_e)
                                _base_args.append(None)
                            else:
                                _pd = doc._lookup_param_in_scope(_nm, _v_scope)
                                if _pd is not None and _pd.expr is not None:
                                    _vd, _himp = doc.collect_expr_volatile_deps(_pd.expr, _v_scope)
                                    if _himp or ("R" in _vd) or ("Ri" in _vd):
                                        _ext_ok = False
                                        break
                                try:
                                    _vv = rep_ctx.lookup_var(_nm, eqn.source_file, eqn.source_line)
                                except Exception:
                                    _ext_ok = False
                                    break
                                if isinstance(_vv, bool) or not isinstance(_vv, (int, float)) or not math.isfinite(float(_vv)):
                                    _ext_ok = False
                                    break
                                _base_args.append(float(_vv))
                        if _ext_ok:
                            try:
                                if tm.from_n is not None or tm.to_n is not None:
                                    _i_parts: list[np.ndarray] = []
                                    _j_parts: list[np.ndarray] = []
                                    _r_parts: list[np.ndarray] = []
                                    _dr_parts: list[np.ndarray] = []
                                    _ri_parts: list[np.ndarray] = []
                                    _i0_s = max(0, tm.from_n if tm.from_n is not None else 0)
                                    for i in range(n_atoms):
                                        p0 = int(nbr_offsets[i])
                                        p1 = int(nbr_offsets[i + 1])
                                        if p1 <= p0:
                                            continue
                                        ord_n = np.argsort(all_r[p0:p1], kind="mergesort")
                                        _i1_s = (tm.to_n + 1) if tm.to_n is not None else ord_n.size
                                        sel = ord_n[_i0_s : max(_i0_s, _i1_s)]
                                        if sel.size == 0:
                                            continue
                                        _i_parts.append(np.full(sel.size, i, dtype=np.int64))
                                        _j_parts.append(all_j[p0:p1][sel])
                                        _r_parts.append(all_r[p0:p1][sel])
                                        _dr_parts.append(all_dr[p0:p1][sel])
                                        if _ri_slot:
                                            _ri_parts.append(np.arange(sel.size, dtype=np.float64))
                                    if _r_parts:
                                        _vec_i = np.concatenate(_i_parts)
                                        _vec_j = np.concatenate(_j_parts)
                                        _vec_r = np.concatenate(_r_parts)
                                        _vec_dr = np.vstack(_dr_parts)
                                        _vec_ri = np.concatenate(_ri_parts) if _ri_slot else None
                                    else:
                                        _vec_i = np.empty(0, dtype=np.int64)
                                        _vec_j = np.empty(0, dtype=np.int64)
                                        _vec_r = np.empty(0, dtype=np.float64)
                                        _vec_dr = np.empty((0, 3), dtype=np.float64)
                                        _vec_ri = np.empty(0, dtype=np.float64) if _ri_slot else None
                                else:
                                    _vec_i = np.repeat(np.arange(n_atoms, dtype=np.int64), nbr_counts)
                                    _vec_j = all_j
                                    _vec_r = all_r
                                    _vec_dr = all_dr
                                    _vec_ri = (
                                        (np.arange(tot_nbrs, dtype=np.float64) - np.repeat(nbr_offsets[:-1], nbr_counts))
                                        if _ri_slot
                                        else None
                                    )
                                if _vec_r.size == 0:
                                    used_vec_rep = True
                                else:
                                    _args_e = list(_base_args)
                                    for _s in _r_slot:
                                        _args_e[_s] = _vec_r
                                    if _vec_ri is not None:
                                        for _s in _ri_slot:
                                            _args_e[_s] = _vec_ri
                                    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                                        _v_raw = _v_fn(tuple(_args_e))
                                        _v_arr = np.broadcast_to(np.asarray(_v_raw, dtype=np.float64), _vec_r.shape)
                                    if np.all(np.isfinite(_v_arr)):
                                        _e_add = float(pair_wt * np.sum(_v_arr))
                                        if need_forces:
                                            _msk = _vec_r > 1e-12
                                            if np.any(_msk):
                                                _rf = _vec_r[_msk]
                                                _if = _vec_i[_msk]
                                                _jf = _vec_j[_msk]
                                                _drf = _vec_dr[_msk]
                                                _hf = np.maximum(1e-6, 1e-6 * _rf)
                                                _rlo = np.maximum(1e-12, _rf - _hf)
                                                _rhi = _rf + _hf
                                                _alo = list(_base_args)
                                                _ahi = list(_base_args)
                                                for _s in _r_slot:
                                                    _alo[_s] = _rlo
                                                    _ahi[_s] = _rhi
                                                if _vec_ri is not None:
                                                    _rif = _vec_ri[_msk]
                                                    for _s in _ri_slot:
                                                        _alo[_s] = _rif
                                                        _ahi[_s] = _rif
                                                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                                                    _vlo = np.broadcast_to(np.asarray(_v_fn(tuple(_alo)), dtype=np.float64), _rf.shape)
                                                    _vhi = np.broadcast_to(np.asarray(_v_fn(tuple(_ahi)), dtype=np.float64), _rf.shape)
                                                if np.all(np.isfinite(_vlo)) and np.all(np.isfinite(_vhi)):
                                                    _dv = (_vhi - _vlo) / (_rhi - _rlo)
                                                    _nz = np.abs(_dv) > 0.0
                                                    if np.any(_nz):
                                                        _fv = ((pair_wt * _dv[_nz] / _rf[_nz])[:, None]) * _drf[_nz]
                                                        np.add.at(forces, _if[_nz], _fv)
                                                        np.add.at(forces, _jf[_nz], -_fv)
                                                    e_term_rep += _e_add
                                                    used_vec_rep = True
                                            else:
                                                e_term_rep += _e_add
                                                used_vec_rep = True
                                        else:
                                            e_term_rep += _e_add
                                            used_vec_rep = True
                            except Exception:
                                used_vec_rep = False
                elif tot_nbrs == 0:
                    used_vec_rep = True

                if not used_vec_rep:
                    for i in range(n_atoms):
                        p0 = int(nbr_offsets[i])
                        p1 = int(nbr_offsets[i + 1])
                        if p1 <= p0:
                            continue
                        j_sl = all_j[p0:p1]
                        r_sl = all_r[p0:p1]
                        dr_sl = all_dr[p0:p1]
                        if tm.from_n is not None or tm.to_n is not None:
                            ord_n = np.argsort(r_sl, kind="mergesort")
                            i0 = max(0, tm.from_n if tm.from_n is not None else 0)
                            i1 = (tm.to_n + 1) if tm.to_n is not None else ord_n.size
                            sel = ord_n[i0 : max(i0, i1)]
                            j_sl = j_sl[sel]
                            r_sl = r_sl[sel]
                            dr_sl = dr_sl[sel]
                        for ri in range(r_sl.size):
                            dist = float(r_sl[ri])
                            j = int(j_sl[ri])
                            dr_vec = dr_sl[ri]
                            rep_ctx.reserved["R"] = dist
                            rep_ctx.reserved["Ri"] = float(ri)
                            rep_ctx.break_flag = False
                            v_rep = float(eqn.eval_float(rep_ctx))
                            if rep_ctx.break_flag:
                                break
                            e_term_rep += pair_wt * v_rep
                            if need_forces and dist > 1e-12:
                                h = max(1e-6, 1e-6 * dist)
                                r_lo = max(1e-12, dist - h)
                                r_hi = dist + h
                                rep_ctx.reserved["R"] = r_lo
                                v_lo = float(eqn.eval_float(rep_ctx))
                                rep_ctx.reserved["R"] = r_hi
                                v_hi = float(eqn.eval_float(rep_ctx))
                                dv_dr = (v_hi - v_lo) / (r_hi - r_lo)
                                if abs(dv_dr) > 0.0:
                                    f_vec = (pair_wt * dv_dr / dist) * dr_vec
                                    forces[i] += f_vec
                                    forces[j] -= f_vec
                e_term_tot = float(e_term_coul + e_term_rep)
                total_coul += float(e_term_coul)
                total_rep += float(e_term_rep)
                term_energies[tm.name] = e_term_tot
                touched_labels = {site_labels[idx] for idx in s1_idx} | {site_labels[idx] for idx in s2_idx}
                for lbl in touched_labels:
                    site_energies[lbl] = site_energies.get(lbl, 0.0) + e_term_tot
                continue

            for i in range(n_atoms):
                in_a_i = i in set_a
                in_b_i = i in set_b
                if not (in_a_i or in_b_i):
                    continue
                nbr_list: list[tuple[float, int, np.ndarray]] = []
                for j in range(n_atoms):
                    if is_siv_mode and i == j:
                        continue
                    if tm.no_self_interaction and site_labels[i] == site_labels[j]:
                        continue
                    if not ((in_a_i and (j in set_b)) or (in_b_i and (j in set_a))):
                        continue
                    base_shift_f = np.round(fracs_arr[i] - fracs_arr[j])
                    base_shift_c = base_shift_f @ l_mat.T
                    dr_all = (carts_arr[j] + base_shift_c - carts_arr[i])[None, :] + shift_carts
                    rs = np.linalg.norm(dr_all, axis=1)
                    if i == j:
                        is_home = np.all(np.abs(shifts + base_shift_f[None, :]) < 0.5, axis=1)
                        mask = (~is_home) & (rs <= r_cut + 1e-12)
                    else:
                        mask = rs <= r_cut + 1e-12
                    if not np.any(mask):
                        continue
                    for idx_m in np.flatnonzero(mask):
                        nbr_list.append((float(rs[idx_m]), j, dr_all[idx_m]))

                if not nbr_list:
                    continue
                if tm.from_n is not None or tm.to_n is not None:
                    nbr_list.sort(key=lambda it: it[0])
                    i0 = max(0, tm.from_n if tm.from_n is not None else 0)
                    i1 = (tm.to_n + 1) if tm.to_n is not None else len(nbr_list)
                    nbr_list = nbr_list[i0 : max(i0, i1)]

                for ri, (dist, j, dr_vec) in enumerate(nbr_list):
                    rep_ctx.reserved["R"] = dist
                    rep_ctx.reserved["Ri"] = float(ri)
                    rep_ctx.break_flag = False
                    v_rep = float(eqn.eval_float(rep_ctx))
                    if rep_ctx.break_flag:
                        break
                    e_term_rep += pair_wt * v_rep
                    if need_forces and dist > 1e-12:
                        h = max(1e-6, 1e-6 * dist)
                        r_lo = max(1e-12, dist - h)
                        r_hi = dist + h
                        rep_ctx.reserved["R"] = r_lo
                        v_lo = float(eqn.eval_float(rep_ctx))
                        rep_ctx.reserved["R"] = r_hi
                        v_hi = float(eqn.eval_float(rep_ctx))
                        dv_dr = (v_hi - v_lo) / (r_hi - r_lo)
                        if abs(dv_dr) > 0.0:
                            f_vec = (pair_wt * dv_dr / dist) * dr_vec
                            forces[i] += f_vec
                            forces[j] -= f_vec
                            if f_term_acc is not None:
                                f_term_acc[i] += f_vec
                                f_term_acc[j] -= f_vec

        e_term_tot = float(e_term_coul + e_term_rep)
        total_coul += float(e_term_coul)
        total_rep += float(e_term_rep)
        term_energies[tm.name] = e_term_tot
        if out_term_forces is not None:
            out_term_forces[tm.name] = f_term_acc if f_term_acc is not None else np.zeros((n_atoms, 3), dtype=np.float64)
        touched_labels = {site_labels[idx] for idx in s1_idx} | {site_labels[idx] for idx in s2_idx}
        for lbl in touched_labels:
            site_energies[lbl] = site_energies.get(lbl, 0.0) + e_term_tot

    total_e = float(total_coul + total_rep)
    return total_e, total_coul, total_rep, term_energies, site_energies, forces, atoms, eff_mode


_NON_CACHEABLE_FUNCS = frozenset({"Rand", "Rand_Normal", "Find_Child", "Get_From_String", "Get_Prm_Error", "Error"})
_NON_CACHEABLE_VARS = frozenset({"Iter", "Cycle", "Cycle_Iter", "T"})


def _expr_is_cacheable(
    expr: ExprNode,
    functions: Mapping[str, Any] | None = None,
    _visited: frozenset[str] = frozenset(),
) -> bool:
    from crystra.inp.expr import (
        AssignNode,
        BinaryOpNode,
        BlockExprNode,
        CallNode,
        ConstantNode,
        DefStmt,
        IfBlockStmt,
        LocalFnStmt,
        ReturnStmt,
        ScopedExprNode,
        UnaryOpNode,
        VarNode,
    )

    if isinstance(expr, VarNode):
        return expr.name not in _NON_CACHEABLE_VARS
    if isinstance(expr, CallNode):
        if expr.func in _NON_CACHEABLE_FUNCS:
            return False
        if functions and expr.func in functions and expr.func not in _visited:
            if not _expr_is_cacheable(functions[expr.func].body, functions, _visited | {expr.func}):
                return False
        return all(_expr_is_cacheable(a, functions, _visited) for a in expr.args)
    if isinstance(expr, BinaryOpNode):
        return _expr_is_cacheable(expr.left, functions, _visited) and _expr_is_cacheable(expr.right, functions, _visited)
    if isinstance(expr, UnaryOpNode):
        return _expr_is_cacheable(expr.operand, functions, _visited)
    if isinstance(expr, (ConstantNode, ScopedExprNode)):
        return _expr_is_cacheable(expr.inner, functions, _visited)
    if isinstance(expr, (AssignNode, ReturnStmt)):
        return _expr_is_cacheable(expr.value, functions, _visited)
    if isinstance(expr, DefStmt):
        return all(e is None or _expr_is_cacheable(e, functions, _visited) for _, e in expr.declarations)
    if isinstance(expr, IfBlockStmt):
        return (
            all(
                _expr_is_cacheable(c, functions, _visited)
                and all(_expr_is_cacheable(s, functions, _visited) for s in stmts)
                for c, stmts in expr.branches
            )
            and all(_expr_is_cacheable(s, functions, _visited) for s in expr.else_stmts)
        )
    if isinstance(expr, BlockExprNode):
        sub_fns = dict(functions or {})
        sub_fns.update(expr.local_functions)
        return all(_expr_is_cacheable(s, sub_fns, _visited) for s in expr.stmts)
    if isinstance(expr, LocalFnStmt):
        sub_fns = dict(functions or {})
        sub_fns[expr.fn_def.name] = expr.fn_def
        return _expr_is_cacheable(expr.fn_def.body, sub_fns, _visited)
    return True


def _resolve_phase_site_fracs(
    str_node: StrNode,
    site_fracs: Mapping[str, np.ndarray],
    eval_ctx: EvalContext,
) -> Mapping[str, np.ndarray] | list[tuple[str, np.ndarray]]:
    """Preserve all SiteNodes when duplicate site names (e.g., multiple ``site Al``) collapse in ``site_fracs``."""
    all_site_nodes = [ch for ch in str_node.children if isinstance(ch, SiteNode)]
    if len(all_site_nodes) <= len(site_fracs):
        return site_fracs
    name_counts: dict[str, int] = {}
    for sn in all_site_nodes:
        name_counts[sn.site_name] = name_counts.get(sn.site_name, 0) + 1
    id_vals = getattr(eval_ctx, "_solver_id_values", None)
    seq_fracs: list[tuple[str, np.ndarray]] = []
    for sn in all_site_nodes:
        if name_counts[sn.site_name] == 1 and sn.site_name in site_fracs:
            seq_fracs.append((sn.site_name, np.asarray(site_fracs[sn.site_name], dtype=np.float64)))
        else:
            arr = np.zeros(3, dtype=np.float64)
            for ax_i, ax in enumerate(("x", "y", "z")):
                pd = sn.node_params.get(ax)
                if isinstance(pd, ParamDef):
                    if pd.expr is not None:
                        if eval_ctx.eval_in_scope is not None:
                            arr[ax_i] = float(eval_ctx.eval_in_scope(pd.expr, sn, eval_ctx))
                        else:
                            arr[ax_i] = float(pd.expr.eval_float(eval_ctx))
                    elif isinstance(id_vals, Mapping) and pd.id in id_vals:
                        arr[ax_i] = float(id_vals[pd.id])
                    else:
                        arr[ax_i] = float(pd.initial_value)
            seq_fracs.append((sn.site_name, arr))
    return seq_fracs


def evaluate_phase_grs_interactions(
    doc: InpDocument,
    phase: PhaseStructureRef,
    cell: UnitCell,
    site_fracs: Mapping[str, np.ndarray],
    eval_ctx: EvalContext,
    grs_nodes: Sequence[RestraintNode] | None = None,
    *,
    coulomb_mode: str | None = None,
    allow_non_neutral: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    """Evaluate all ``grs_interaction`` terms for one ``PhaseStructureRef``.

    Returns ``(term_energies, site_energies)`` for ``RestraintSystem``.
    """
    terms = _extract_grs_terms_for_phase(doc, phase.str_node, phase.phase_idx, eval_ctx)
    if grs_nodes is not None:
        allowed_ids = {id(n) for n in grs_nodes}
        terms = [t for t in terms if t.restraint_node is None or id(t.restraint_node) in allowed_ids]
    if not terms:
        return {}, {}

    eff_site_fracs = _resolve_phase_site_fracs(phase.str_node, site_fracs, eval_ctx)

    # Fast cache on PhaseStructureRef / StrNode when coordinates, cell, and live term/equation params match
    cacheable = True
    term_sig: list[Any] = []
    for t in terms:
        eqn_refs_key: tuple[tuple[str, Any], ...] = ()
        if t.eqn is not None:
            if not _expr_is_cacheable(t.eqn, eval_ctx.functions):
                cacheable = False
                break
            ref_names = sorted(t.eqn.referenced_params(eval_ctx.functions))
            if ref_names:
                rep_ctx = _make_reusable_repulsion_ctx(doc, t.scope_node or phase.str_node, eval_ctx)
                ref_pairs: list[tuple[str, Any]] = []
                for pname in ref_names:
                    try:
                        pv = rep_ctx.lookup_var(pname)
                    except ExprEvalError:
                        pv = rep_ctx.get_attr(pname) if rep_ctx.get_attr is not None else None
                    if isinstance(pv, (int, float)) and not isinstance(pv, bool):
                        fv = float(pv)
                        if not math.isfinite(fv):
                            cacheable = False
                            break
                        ref_pairs.append((pname, fv))
                    elif isinstance(pv, str):
                        ref_pairs.append((pname, pv))
                    else:
                        cacheable = False
                        break
                if not cacheable:
                    break
                eqn_refs_key = tuple(ref_pairs)
        term_sig.append(
            (
                t.name,
                id(t.eqn) if t.eqn is not None else None,
                float(t.qi),
                float(t.qj),
                t.r_max,
                t.no_coulomb,
                t.no_self_interaction,
                t.from_n,
                t.to_n,
                t.siv_s1_s2,
                eqn_refs_key,
            )
        )

    cache_dict: dict[str, Any] | None = None
    cache_key: Any = None
    if cacheable:
        cache_dict = getattr(phase.str_node, "_grs_eval_cache", None)
        if cache_dict is None:
            cache_dict = {}
            setattr(phase.str_node, "_grs_eval_cache", cache_dict)
        frac_sig = (
            tuple((lbl, tuple(float(v) for v in fv)) for lbl, fv in eff_site_fracs)
            if isinstance(eff_site_fracs, list)
            else tuple(
                (lbl, tuple(float(v) for v in np.asarray(fv, dtype=np.float64)))
                for lbl, fv in sorted(eff_site_fracs.items())
            )
        )
        cache_key = (
            float(cell.a),
            float(cell.b),
            float(cell.c),
            float(cell.al),
            float(cell.be),
            float(cell.ga),
            frac_sig,
            tuple(term_sig),
            coulomb_mode,
            bool(allow_non_neutral),
        )
        if cache_dict.get("key") == cache_key:
            cached_val = cache_dict["val"]
            return dict(cached_val[0]), dict(cached_val[1])

    _tot, _coul, _rep, term_e, site_e, _f, _at, _cm = compute_grs_energy_and_forces(
        doc,
        phase.str_node,
        cell,
        phase.space_group,
        eff_site_fracs,
        terms,
        eval_ctx,
        coulomb_mode=coulomb_mode,
        need_forces=False,
        allow_non_neutral=allow_non_neutral,
    )
    if cacheable and cache_dict is not None:
        cache_dict["key"] = cache_key
        cache_dict["val"] = (dict(term_e), dict(site_e))
    return term_e, site_e


def evaluate_phase_grs_with_grads(
    doc: InpDocument,
    phase: PhaseStructureRef,
    cell: UnitCell,
    site_fracs: Mapping[str, np.ndarray],
    eval_ctx: EvalContext,
    grs_nodes: Sequence[RestraintNode] | None = None,
    *,
    coulomb_mode: str | None = None,
    allow_non_neutral: bool = False,
    need_grads: bool = True,
) -> tuple[dict[str, float], dict[str, float], dict[str, np.ndarray], list[str]]:
    """Evaluate phase GRS terms plus analytical per-term fractional gradients ``dE/df_asym``."""
    terms = _extract_grs_terms_for_phase(doc, phase.str_node, phase.phase_idx, eval_ctx)
    if grs_nodes is not None:
        allowed_ids = {id(n) for n in grs_nodes}
        terms = [t for t in terms if t.restraint_node is None or id(t.restraint_node) in allowed_ids]
    if not terms:
        return {}, {}, {}, []

    eff_site_fracs = _resolve_phase_site_fracs(phase.str_node, site_fracs, eval_ctx)
    cacheable = True
    term_sig: list[Any] = []
    _eqn_refs_cache = getattr(phase.str_node, "_grs_eqn_refs_cache", None)
    if _eqn_refs_cache is None:
        _eqn_refs_cache = {}
        try:
            setattr(phase.str_node, "_grs_eqn_refs_cache", _eqn_refs_cache)
        except Exception:
            _eqn_refs_cache = None
    _doc_fns_g = getattr(doc, "functions", None)
    for t in terms:
        eqn_refs_key: tuple[tuple[str, Any], ...] = ()
        if t.eqn is not None:
            _erk = (id(t.eqn), id(_doc_fns_g))
            ref_names = _eqn_refs_cache.get(_erk) if _eqn_refs_cache is not None else None
            if ref_names is None:
                ref_names = tuple(sorted(t.eqn.referenced_params(_doc_fns_g)))
                if _eqn_refs_cache is not None:
                    _eqn_refs_cache[_erk] = ref_names
            if ref_names:
                ref_pairs: list[tuple[str, Any]] = []
                sc_t = t.scope_node or phase.str_node
                t_ctx = build_scoped_eval_context(
                    doc,
                    eval_ctx._solver_id_values if hasattr(eval_ctx, "_solver_id_values") else {},
                    scope_node=sc_t,
                    reserved=eval_ctx.reserved,
                    callbacks=eval_ctx.callbacks,
                ) if sc_t is not getattr(eval_ctx, "scope_node", None) else eval_ctx
                for pname in ref_names:
                    if pname in ("R", "Ri"):
                        continue
                    try:
                        pv = t_ctx.lookup_var(pname, t.eqn.source_file, t.eqn.source_line)
                    except Exception:
                        cacheable = False
                        break
                    if isinstance(pv, (int, float)) and not isinstance(pv, bool):
                        fv = float(pv)
                        if not math.isfinite(fv):
                            cacheable = False
                            break
                        ref_pairs.append((pname, fv))
                    elif isinstance(pv, str):
                        ref_pairs.append((pname, pv))
                    else:
                        cacheable = False
                        break
                if not cacheable:
                    break
                eqn_refs_key = tuple(ref_pairs)
        term_sig.append(
            (
                t.name,
                id(t.eqn) if t.eqn is not None else None,
                float(t.qi),
                float(t.qj),
                t.r_max,
                t.no_coulomb,
                t.no_self_interaction,
                t.from_n,
                t.to_n,
                t.siv_s1_s2,
                eqn_refs_key,
            )
        )

    grad_cache_dict: dict[str, Any] | None = None
    grad_cache_key: Any = None
    if cacheable:
        grad_cache_dict = getattr(phase.str_node, "_grs_eval_grad_cache", None)
        if grad_cache_dict is None:
            grad_cache_dict = {}
            setattr(phase.str_node, "_grs_eval_grad_cache", grad_cache_dict)
        frac_sig = (
            tuple((lbl, tuple(float(v) for v in fv)) for lbl, fv in eff_site_fracs)
            if isinstance(eff_site_fracs, list)
            else tuple(
                (lbl, tuple(float(v) for v in np.asarray(fv, dtype=np.float64)))
                for lbl, fv in sorted(eff_site_fracs.items())
            )
        )
        grad_cache_key = (
            float(cell.a),
            float(cell.b),
            float(cell.c),
            float(cell.al),
            float(cell.be),
            float(cell.ga),
            frac_sig,
            tuple(term_sig),
            coulomb_mode,
            bool(allow_non_neutral),
            bool(need_grads),
        )
        if grad_cache_dict.get("key") == grad_cache_key:
            c_te, c_se, c_tgf, c_lbls = grad_cache_dict["val"]
            return dict(c_te), dict(c_se), {k: v.copy() for k, v in c_tgf.items()}, list(c_lbls)
        if not need_grads:
            grad_only_key = grad_cache_key[:-1] + (True,)
            if grad_cache_dict.get("key") == grad_only_key:
                c_te, c_se, _c_tgf, c_lbls = grad_cache_dict["val"]
                return dict(c_te), dict(c_se), {}, list(c_lbls)

    n_eff = len(eff_site_fracs)
    eff_labels = (
        [lbl for lbl, _ in eff_site_fracs]
        if isinstance(eff_site_fracs, list)
        else list(eff_site_fracs.keys())
    )
    term_f_cart: dict[str, np.ndarray] = {} if need_grads else {}
    _grad_meta: dict[str, Any] = {}
    _tot, _coul, _rep, term_e, site_e, _f, atoms, _cm = compute_grs_energy_and_forces(
        doc,
        phase.str_node,
        cell,
        phase.space_group,
        eff_site_fracs,
        terms,
        eval_ctx,
        coulomb_mode=coulomb_mode,
        need_forces=need_grads,
        allow_non_neutral=allow_non_neutral,
        out_term_forces=term_f_cart if need_grads else None,
        _out_grad_meta=_grad_meta,
    )
    term_grad_fracs: dict[str, np.ndarray] = {}
    if need_grads and n_eff > 0:
        l_mat = cell.orthogonalization_matrix
        _asym_idx_arr = _grad_meta["asym_idx"]
        _ep_idx_arr = _grad_meta["ep_idx"]
        _r_ops_g = _grad_meta["r_ops"]
        _rot_per_atom = _r_ops_g[_ep_idx_arr]
        for tname, fc in term_f_cart.items():
            gf = np.zeros((n_eff, 3), dtype=np.float64)
            # Energy gradient dE/df_asym = -sum_atom op.R^T @ l_mat^T @ force_atom
            f_frac_all = -(fc @ l_mat)
            # Vectorized op.R^T @ f_frac_all per atom, accumulated by asym_idx
            g_atoms = np.einsum("aij,ai->aj", _rot_per_atom, f_frac_all)
            np.add.at(gf, _asym_idx_arr, g_atoms)
            term_grad_fracs[tname] = gf
    if cacheable and grad_cache_dict is not None:
        grad_cache_dict["key"] = grad_cache_key
        grad_cache_dict["val"] = (
            dict(term_e),
            dict(site_e),
            {k: v.copy() for k, v in term_grad_fracs.items()},
            list(eff_labels),
        )
    return term_e, site_e, term_grad_fracs, eff_labels


def _build_phase_state_dict(
    doc: InpDocument,
    snode: StrNode,
    id_vals: Mapping[int, float],
) -> dict[str, float]:
    """Build scope-aware name -> value dict for simulator cell/site helpers."""
    ancestors: set[int] = set()
    cur: AstNode | None = snode
    while cur is not None:
        ancestors.add(id(cur))
        cur = cur.parent

    state: dict[str, float] = {}
    for p in doc.params.all_params:
        if p.expr is not None or p.id not in id_vals or p.is_anonymous:
            continue
        if p.is_local:
            sc = p.scope_node or p.owner_node
            if sc is None or id(sc) not in ancestors:
                continue
        state[p.name] = float(id_vals[p.id])

    for ck in ("a", "b", "c", "al", "be", "ga"):
        cp = snode.node_params.get(ck)
        if isinstance(cp, ParamDef) and cp.expr is None and cp.id in id_vals:
            state[cp.name] = float(id_vals[cp.id])
            state[ck] = float(id_vals[cp.id])
    return state


def validate_grs_md_inp(
    doc: InpDocument,
    *,
    allow_non_neutral: bool = False,
    data_reg: DataRegistry | None = None,
) -> None:
    """Validate GRS interactions, SIV limits, MD timestep/scale, and Ewald charge neutrality."""
    id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
    base_ctx = build_scoped_eval_context(doc, id_vals, scope_node=doc.root)

    md_cfg = _extract_md_config(doc, base_ctx)
    has_md_dt = any(_get_attr_or_param(nd, "md_time_step") is not None for nd in doc.root.iter_subtree())
    if (md_cfg.enabled or has_md_dt) and (not math.isfinite(md_cfg.time_step_fs) or md_cfg.time_step_fs <= 0.0):
        raise GrsMdError(f"md_time_step must be positive (> 0), got {md_cfg.time_step_fs!r}.")
    if md_cfg.total_time_fs is not None and (not math.isfinite(md_cfg.total_time_fs) or md_cfg.total_time_fs <= 0.0):
        raise GrsMdError(f"md_time must be positive (> 0), got {md_cfg.total_time_fs!r}.")
    if not math.isfinite(md_cfg.md_scale) or md_cfg.md_scale < 0.0:
        raise GrsMdError(f"md_scale must be non-negative (>= 0), got {md_cfg.md_scale!r}.")
    if md_cfg.enabled and md_cfg.target_temp_k is not None and (
        not math.isfinite(md_cfg.target_temp_k) or md_cfg.target_temp_k < 0.0
    ):
        raise GrsMdError(f"temperature must be non-negative (>= 0), got {md_cfg.target_temp_k!r}.")

    # Validate global and xdd-level r_max & siv_s1_s2
    for scope_nd in (doc.root, *doc.xdds):
        sc_ctx = base_ctx if scope_nd is doc.root else build_scoped_eval_context(doc, id_vals, scope_node=scope_nd)
        sc_rmax = _eval_opt_param(_get_attr_or_param(scope_nd, "grs_interaction_r_max"), doc, scope_nd, sc_ctx)
        if sc_rmax is not None and (not math.isfinite(sc_rmax) or sc_rmax <= 0.0):
            raise GrsMdError(f"grs_interaction_r_max must be positive (> 0), got {sc_rmax!r}.")
        sc_siv = _extract_siv_limits((scope_nd,), doc, sc_ctx)
        if sc_siv is not None and (sc_siv[0] < 0.0 or sc_siv[1] <= sc_siv[0]):
            raise GrsMdError(f"siv_s1_s2 requires 0 <= s1 < s2, got {sc_siv!r}.")

    is_only_penalties = bool(doc.root.attrs.get("only_penalties"))
    has_xdd = bool(doc.xdds) or ("yobs_eqn" in doc.root.attrs) or ("pdf_data" in doc.root.attrs)

    str_nodes = [n for n in doc.root.iter_subtree() if isinstance(n, StrNode) and not n.is_dummy]
    for p_idx, snode in enumerate(str_nodes):
        s_ctx = build_scoped_eval_context(doc, id_vals, scope_node=snode)
        str_rmax = _eval_opt_param(_get_attr_or_param(snode, "grs_interaction_r_max"), doc, snode, s_ctx)
        if str_rmax is not None and (not math.isfinite(str_rmax) or str_rmax <= 0.0):
            raise GrsMdError(f"grs_interaction_r_max must be positive (> 0), got {str_rmax!r}.")
        str_siv = _extract_siv_limits((snode,), doc, s_ctx)
        if str_siv is not None and (str_siv[0] < 0.0 or str_siv[1] <= str_siv[0]):
            raise GrsMdError(f"siv_s1_s2 requires 0 <= s1 < s2, got {str_siv!r}.")

        terms = _extract_grs_terms_for_phase(doc, snode, p_idx, s_ctx)
        if not terms:
            continue

        for tm in terms:
            if tm.r_max is not None and (not math.isfinite(tm.r_max) or tm.r_max <= 0.0):
                raise GrsMdError(f"grs_interaction_r_max must be positive (> 0), got {tm.r_max!r}.")
            if tm.siv_s1_s2 is not None and (tm.siv_s1_s2[0] < 0.0 or tm.siv_s1_s2[1] <= tm.siv_s1_s2[0]):
                raise GrsMdError(f"siv_s1_s2 requires 0 <= s1 < s2, got {tm.siv_s1_s2!r}.")

        site_nodes = [ch for ch in snode.children if isinstance(ch, SiteNode)]
        site_labels = [sn.site_name for sn in site_nodes]
        phase_name = str(snode.phase_name or snode.name or f"phase_{p_idx}")

        for tm in terms:
            if not any(match_site_pattern(lbl, tm.sites_1_pattern) for lbl in site_labels):
                raise GrsMdError(
                    f"grs_interaction {tm.name!r} in phase {phase_name!r}: "
                    f"unknown site wildcard pattern {tm.sites_1_pattern!r} matched no sites."
                )
            if not any(match_site_pattern(lbl, tm.sites_2_pattern) for lbl in site_labels):
                raise GrsMdError(
                    f"grs_interaction {tm.name!r} in phase {phase_name!r}: "
                    f"unknown site wildcard pattern {tm.sites_2_pattern!r} matched no sites."
                )

        # Charge-neutrality check for Ewald summation
        explicit_siv = any(tm.siv_s1_s2 is not None for tm in terms)
        if not explicit_siv and not allow_non_neutral and (is_only_penalties or md_cfg.enabled or not has_xdd):
            sg_sym = str(snode.space_group or snode.attrs.get("space_group") or "P1").strip()
            sg = SpaceGroup.from_symbol(sg_sym)
            phase_state = _build_phase_state_dict(doc, snode, id_vals)
            cell = _build_unit_cell_from_phase(
                snode, doc, sg=sg, state=phase_state, rs_mm=173.0, rp_mm=173.0, lam_a=1.540596
            )
            if cell is None:
                continue
            site_fracs: list[tuple[str, np.ndarray]] = []
            for sn in site_nodes:
                sn_ctx = build_scoped_eval_context(doc, id_vals, scope_node=sn)
                xyz = np.zeros(3, dtype=np.float64)
                for ax_i, ax_k in enumerate(("x", "y", "z")):
                    pd = sn.node_params.get(ax_k)
                    if isinstance(pd, ParamDef):
                        v = _eval_opt_param(pd, doc, sn, sn_ctx)
                        xyz[ax_i] = float(pd.initial_value) if v is None else v
                site_fracs.append((sn.site_name, xyz))
            if any(isinstance(ch, RigidNode) for ch in snode.children):
                _attach_str_translate_params(doc, snode)
                rc_val = PhaseRigidCoordinator.from_str_node(
                    snode, cell=cell, data_reg=data_reg, eval_ctx=s_ctx, doc=doc
                )
                if rc_val.has_rigid_bodies:
                    ov_val = rc_val.start_value_overrides()
                    s_ctx_r = (
                        build_scoped_eval_context(doc, {**id_vals, **ov_val}, scope_node=snode)
                        if ov_val
                        else s_ctx
                    )
                    rpos_val = rc_val.resolve_site_positions(s_ctx_r, cell=cell)
                    site_fracs = [
                        (lbl, np.asarray(rpos_val[lbl], dtype=np.float64) if lbl in rpos_val else xyz)
                        for lbl, xyz in site_fracs
                    ]
            atoms = _expand_phase_atoms(site_fracs, sg, cell, str_node=snode)
            charges, any_nz = _resolve_term_charges(terms, [a.site_label for a in atoms])
            if any_nz:
                q_sum = float(np.sum(charges))
                if abs(q_sum) > 1e-6:
                    raise GrsMdError(
                        f"Non-neutral unit cell charge sum ({q_sum:.6g}) in phase {phase_name!r}; "
                        "Ewald summation requires net charge 0 (or specify no_coulomb / siv_s1_s2)."
                    )


def _species_mass_amu(species: str, data_reg: DataRegistry) -> float:
    if not species:
        return 16.0
    try:
        iso = data_reg.get_isotope(species)
        if iso.standard_atomic_weight is not None and iso.standard_atomic_weight > 0.0:
            return float(iso.standard_atomic_weight)
        if iso.isotopes:
            return float(iso.isotopes[0].mass_number)
    except KeyError:
        pass
    return 16.0


def _attach_str_translate_params(doc: InpDocument, snode: StrNode) -> None:
    """Attach StrNode-owned ``translate ta/tb/tc/tx/ty/tz`` ParamDefs to DirectiveNode ops."""
    t_ops = [
        op
        for ch in snode.children
        if isinstance(ch, RigidNode)
        for op in ch.ops
        if isinstance(op, DirectiveNode)
        and op.keyword == "translate"
        and not any(k in op.attrs for k in ("ta", "tb", "tc", "tx", "ty", "tz"))
    ]
    if t_ops:
        t_pdefs = [
            p
            for p in doc.params.all_params
            if p.owner_node is snode and p.keyword in ("ta", "tb", "tc", "tx", "ty", "tz")
        ]
        for op in t_ops:
            for p in t_pdefs:
                if op.source_line is None or p.source_line is None or p.source_line == op.source_line:
                    op.attrs.setdefault(p.keyword, p)


def _build_phase_refs_for_doc(
    doc: InpDocument,
    id_vals: Mapping[int, float] | None = None,
    *,
    data_reg: DataRegistry | None = None,
) -> tuple[list[PhaseStructureRef], list[tuple[StrNode, SpaceGroup, UnitCell]]]:
    base_ids = dict(id_vals) if id_vals is not None else {
        p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None
    }
    phase_refs: list[PhaseStructureRef] = []
    phase_meta: list[tuple[StrNode, SpaceGroup, UnitCell]] = []
    g_idx = 0
    for node in doc.root.iter_subtree():
        if not isinstance(node, StrNode) or node.is_dummy:
            continue
        sg_sym = str(node.space_group or node.attrs.get("space_group") or "P1").strip()
        sg = SpaceGroup.from_symbol(sg_sym)
        phase_state = _build_phase_state_dict(doc, node, base_ids)
        cell = _build_unit_cell_from_phase(
            node, doc, sg=sg, state=phase_state, rs_mm=173.0, rp_mm=173.0, lam_a=1.540596
        )
        if cell is None:
            cell = UnitCell(10.0, 10.0, 10.0, 90.0, 90.0, 90.0)
        _attach_str_translate_params(doc, node)
        rc = PhaseRigidCoordinator.from_str_node(node, cell=cell, data_reg=data_reg, doc=doc)
        rigid_coord: PhaseRigidCoordinator | None = rc if rc.has_rigid_bodies else None
        site_nodes_list = [ch for ch in node.children if isinstance(ch, SiteNode)]
        site_nodes = {ch.site_name: ch for ch in site_nodes_list}
        cell_defs: dict[str, ParamDef] = {}
        for ck in ("a", "b", "c", "al", "be", "ga"):
            cp = node.node_params.get(ck)
            if isinstance(cp, ParamDef):
                if cp.expr is not None and not isinstance(cp.expr, ScopedExprNode):
                    cell_defs[ck] = replace(cp, expr=ScopedExprNode(cp.expr, node))
                else:
                    cell_defs[ck] = cp

        def _make_provider(
            sn_list: Sequence[SiteNode] = site_nodes_list,
            rigid: PhaseRigidCoordinator | None = rigid_coord,
            base_c: UnitCell = cell,
            c_defs: dict[str, ParamDef] = cell_defs,
            sg_obj: SpaceGroup = sg,
        ) -> Callable[[EvalContext], dict[str, np.ndarray]]:
            def _provide(ctx: EvalContext) -> dict[str, np.ndarray]:
                out_m: dict[str, np.ndarray] = {}
                id_map = getattr(ctx, "_solver_id_values", None)
                for s_ast in sn_list:
                    sname = s_ast.site_name
                    arr = np.zeros(3, dtype=np.float64)
                    for ax_i, ax_k in enumerate(("x", "y", "z")):
                        pd = s_ast.node_params.get(ax_k)
                        if isinstance(pd, ParamDef):
                            if pd.expr is not None:
                                try:
                                    if ctx.eval_in_scope is not None:
                                        arr[ax_i] = float(ctx.eval_in_scope(pd.expr, s_ast, ctx))
                                    else:
                                        arr[ax_i] = float(pd.expr.eval_float(ctx))
                                except ExprEvalError:
                                    arr[ax_i] = float(pd.initial_value)
                            elif isinstance(id_map, Mapping) and pd.id in id_map:
                                arr[ax_i] = float(id_map[pd.id])
                            else:
                                arr[ax_i] = float(pd.initial_value)
                    out_m[sname] = arr
                if rigid is not None:
                    live_c = base_c
                    if c_defs:
                        c_vals: dict[str, float] = {}
                        for ck, cpd in c_defs.items():
                            if cpd.expr is not None:
                                try:
                                    c_vals[ck] = float(cpd.expr.eval_float(ctx))
                                except Exception:
                                    c_vals[ck] = float(cpd.initial_value)
                            elif isinstance(id_map, Mapping) and cpd.id in id_map:
                                c_vals[ck] = float(id_map[cpd.id])
                            else:
                                c_vals[ck] = float(cpd.initial_value)
                        try:
                            live_c = UnitCell.from_space_group(sg_obj, c_vals, use_system_angles=True)
                        except Exception:
                            live_c = base_c
                    rpos = rigid.resolve_site_positions(ctx, cell=live_c)
                    for k_site, v_frac in rpos.items():
                        out_m[k_site] = np.asarray(v_frac, dtype=np.float64)
                return out_m

            return _provide

        phase_refs.append(
            PhaseStructureRef(
                phase_idx=g_idx,
                str_node=node,
                space_group=sg,
                base_cell=cell,
                site_nodes=site_nodes,
                site_multiplicities={sn: 1 for sn in site_nodes},
                eval_site_fracs=_make_provider(),
                cell_param_defs=cell_defs,
                rigid_coordinator=rigid_coord,
            )
        )
        phase_meta.append((node, sg, cell))
        g_idx += 1
    return phase_refs, phase_meta


def _build_structure_results(
    doc: InpDocument,
    phase_meta: Sequence[tuple[StrNode, SpaceGroup, UnitCell]],
    solve_res: SolveResult,
    id_vals: Mapping[int, float],
    *,
    phase_refs: Sequence[PhaseStructureRef] | None = None,
    active_specs: Sequence[ActiveParamSpec] | None = None,
) -> list[StructureResult]:
    structures_out: list[StructureResult] = []
    for p_idx, (snode, sg, base_cell) in enumerate(phase_meta):
        phase_state = _build_phase_state_dict(doc, snode, id_vals)
        cell = _build_unit_cell_from_phase(
            snode, doc, sg=sg, state=phase_state, rs_mm=173.0, rp_mm=173.0, lam_a=1.540596
        ) or base_cell
        raw_sites = list(
            _extract_site_models(
                snode, doc, state=phase_state, cell=cell, rs_mm=173.0, rp_mm=173.0, lam_a=1.540596
            )
        )
        l_mat = cell.orthogonalization_matrix
        site_nodes = [ch for ch in snode.children if isinstance(ch, SiteNode)]
        pref = phase_refs[p_idx] if phase_refs is not None and p_idx < len(phase_refs) else None
        rigid_esds: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
        has_cov = bool(
            solve_res.cov_matrix is not None
            and solve_res.cov_matrix.size > 0
            and active_specs is not None
        )
        if pref is not None and pref.rigid_coordinator is not None:
            eval_ctx_r = build_scoped_eval_context(doc, dict(id_vals), scope_node=snode)
            if has_cov:
                rigid_esds = pref.rigid_coordinator.propagate_all_site_esds(
                    eval_ctx_r,
                    solve_res.cov_matrix,  # type: ignore[arg-type]
                    [sp.name for sp in active_specs],  # type: ignore[union-attr]
                    [sp.param_id for sp in active_specs],  # type: ignore[union-attr]
                    cell=cell,
                    doc=doc,
                    correlated=True,
                )
            else:
                rpos = pref.rigid_coordinator.resolve_site_positions(eval_ctx_r, cell=cell)
                rigid_esds = {
                    k: (np.asarray(v, dtype=np.float64), np.zeros(3, dtype=np.float64))
                    for k, v in rpos.items()
                }
            for sn_r in site_nodes:
                if sn_r.site_name in rigid_esds:
                    xyz_r, esd_r = rigid_esds[sn_r.site_name]
                    for ax_i, ax_k in enumerate(("x", "y", "z")):
                        pd = sn_r.node_params.get(ax_k)
                        if isinstance(pd, ParamDef):
                            esd_val = float(esd_r[ax_i]) if has_cov else None
                            solve_res.params[pd.id] = ParamResult(
                                name=pd.name,
                                value=float(xyz_r[ax_i]),
                                esd=esd_val,
                                refined=pd.is_refined,
                                param_id=pd.id,
                            )

        atoms_list: list[dict[str, Any]] = []
        for s_i, sm in enumerate(raw_sites):
            sn = site_nodes[s_i] if s_i < len(site_nodes) else None
            xyz_vals = list(sm.xyz)
            xyz_esds: list[float | None] = [None, None, None]
            if sn is not None:
                for ax_i, ax_k in enumerate(("x", "y", "z")):
                    pd = sn.node_params.get(ax_k)
                    if isinstance(pd, ParamDef):
                        pr = solve_res.params.get(pd.id)
                        if pr is not None:
                            xyz_vals[ax_i] = float(pr.value)
                            xyz_esds[ax_i] = pr.esd
            if rigid_esds and sm.label in rigid_esds:
                xyz_r, esd_r = rigid_esds[sm.label]
                xyz_vals = [float(xyz_r[0]), float(xyz_r[1]), float(xyz_r[2])]
                xyz_esds = (
                    [float(esd_r[0]), float(esd_r[1]), float(esd_r[2])]
                    if has_cov
                    else [None, None, None]
                )
            cs = constrain_site(sg, (xyz_vals[0], xyz_vals[1], xyz_vals[2]), tol=1e-6)
            x_v = float(cs.xyz_projected[0])
            y_v = float(cs.xyz_projected[1])
            z_v = float(cs.xyz_projected[2])
            cart_xyz = l_mat @ np.array([x_v, y_v, z_v], dtype=np.float64)

            beq_pd = sn.node_params.get("beq") if sn is not None else None
            beq_pr = solve_res.params.get(beq_pd.id) if isinstance(beq_pd, ParamDef) else None
            beq_esd = beq_pr.esd if beq_pr is not None else None
            beq_v = float(sm.beq)
            if beq_pr is not None:
                beq_v = float(beq_pr.value)
            elif isinstance(beq_pd, ParamDef) and beq_pd.id in id_vals and beq_pd.expr is None:
                beq_v = float(id_vals[beq_pd.id])

            occ_entries = sm.occupancies if sm.occupancies else (("X", 1.0),)
            for occ_i, (sp_sym, occ_val) in enumerate(occ_entries):
                occ_v = float(occ_val)
                occ_esd: float | None = None
                if sn is not None and occ_i < len(sn.occupancies):
                    occ_pd = sn.occupancies[occ_i][1]
                    if isinstance(occ_pd, ParamDef):
                        occ_pr = solve_res.params.get(occ_pd.id)
                        if occ_pr is not None:
                            occ_v = float(occ_pr.value)
                            occ_esd = occ_pr.esd
                        elif occ_pd.id in id_vals and occ_pd.expr is None:
                            occ_v = float(id_vals[occ_pd.id])
                row: dict[str, Any] = {
                    "site": sm.label,
                    "label": sm.label,
                    "atom": str(sp_sym),
                    "num_posns": int(cs.multiplicity),
                    "x": x_v,
                    "y": y_v,
                    "z": z_v,
                    "occ": occ_v,
                    "beq": beq_v,
                    "x_esd": xyz_esds[0],
                    "y_esd": xyz_esds[1],
                    "z_esd": xyz_esds[2],
                    "occ_esd": occ_esd,
                    "beq_esd": beq_esd,
                    "has_adps": bool(sm.u6 is not None),
                    "is_magnetic": False,
                    "cartesian": (float(cart_xyz[0]), float(cart_xyz[1]), float(cart_xyz[2])),
                    "x_cart": float(cart_xyz[0]),
                    "y_cart": float(cart_xyz[1]),
                    "z_cart": float(cart_xyz[2]),
                }
                if sm.u6 is not None:
                    for uk, uv in zip(("u11", "u22", "u33", "u12", "u13", "u23"), sm.u6):
                        row[uk] = float(uv)
                        row[f"{uk}_esd"] = None
                atoms_list.append(row)
        structures_out.append(
            StructureResult(
                phase_idx=p_idx,
                phase_name=str(snode.phase_name or snode.name or f"phase_{p_idx}"),
                phase_type="str",
                a=cell.a,
                b=cell.b,
                c=cell.c,
                al=cell.al,
                be=cell.be,
                ga=cell.ga,
                cell_volume=cell.volume,
                sp_grp_char=sg.hm_symbol,
                atoms=atoms_list,
                cell_obj=cell,
                sg_obj=sg,
            )
        )
    return structures_out


class GrsMdEngine:
    """Engine for GRS energy minimization and Velocity-Verlet Molecular Dynamics."""

    def __init__(self, data_reg: DataRegistry | None = None) -> None:
        self.data_reg: DataRegistry = data_reg if data_reg is not None else get_default_registry()

    def evaluate_document(
        self,
        doc: InpDocument,
        *,
        coulomb_mode: str | None = None,
        allow_non_neutral: bool = False,
    ) -> GrsMdResult:
        """Single-point GRS energy & telemetry evaluation on ``doc``."""
        validate_grs_md_inp(doc, allow_non_neutral=allow_non_neutral, data_reg=self.data_reg)
        id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
        phase_refs, phase_meta = _build_phase_refs_for_doc(doc, id_vals, data_reg=self.data_reg)
        for pref in phase_refs:
            if pref.rigid_coordinator is not None:
                ov = pref.rigid_coordinator.start_value_overrides()
                if ov:
                    id_vals.update(ov)
        return self._collect_telemetry(
            doc,
            phase_refs,
            phase_meta,
            id_vals,
            mode="grs",
            converged=True,
            iters_run=0,
            coulomb_mode=coulomb_mode,
            allow_non_neutral=allow_non_neutral,
        )

    def _collect_telemetry(
        self,
        doc: InpDocument,
        phase_refs: Sequence[PhaseStructureRef],
        phase_meta: Sequence[tuple[StrNode, SpaceGroup, UnitCell]],
        id_vals: Mapping[int, float],
        *,
        mode: str,
        converged: bool,
        iters_run: int,
        coulomb_mode: str | None = None,
        allow_non_neutral: bool = False,
    ) -> GrsMdResult:
        tot_e = 0.0
        tot_coul = 0.0
        tot_rep = 0.0
        term_e_all: dict[str, float] = {}
        site_e_all: dict[str, float] = {}
        phase_tel: list[GrsMdPhaseTelemetry] = []
        final_coords: dict[str, tuple[float, float, float]] = {}
        eff_cmode = coulomb_mode or "ewald"
        seen_cmodes: list[str] = []

        for pref, (snode, sg, base_cell) in zip(phase_refs, phase_meta):
            ctx = build_scoped_eval_context(doc, dict(id_vals), scope_node=snode)
            phase_state = _build_phase_state_dict(doc, snode, id_vals)
            cell = _build_unit_cell_from_phase(
                snode, doc, sg=sg, state=phase_state, rs_mm=173.0, rp_mm=173.0, lam_a=1.540596
            ) or base_cell
            fracs = pref.eval_site_fracs(ctx) if pref.eval_site_fracs is not None else {}
            for lbl, fvec in fracs.items():
                final_coords[lbl] = (float(fvec[0]), float(fvec[1]), float(fvec[2]))
            terms = _extract_grs_terms_for_phase(doc, snode, pref.phase_idx, ctx)
            if not terms:
                continue
            eff_fracs = _resolve_phase_site_fracs(snode, fracs, ctx)
            e_t, e_c, e_r, t_map, s_map, _f, _at, cm = compute_grs_energy_and_forces(
                doc,
                snode,
                cell,
                sg,
                eff_fracs,
                terms,
                ctx,
                coulomb_mode=coulomb_mode,
                need_forces=False,
                allow_non_neutral=allow_non_neutral,
            )
            seen_cmodes.append(cm)
            tot_e += e_t
            tot_coul += e_c
            tot_rep += e_r
            term_e_all.update(t_map)
            site_e_all.update(s_map)
            phase_tel.append(
                GrsMdPhaseTelemetry(
                    phase_idx=pref.phase_idx,
                    phase_name=str(snode.phase_name or snode.name or f"phase_{pref.phase_idx}"),
                    coulomb_mode=cm,
                    coulomb_energy=e_c,
                    repulsion_energy=e_r,
                    total_energy=e_t,
                    term_energies=t_map,
                    site_energies=s_map,
                )
            )
        if coulomb_mode is None and seen_cmodes:
            eff_cmode = next((m for m in seen_cmodes if m != "none"), seen_cmodes[-1])

        return GrsMdResult(
            mode=mode,
            converged=converged,
            iters_run=iters_run,
            coulomb_mode=eff_cmode,
            total_energy=tot_e,
            coulomb_energy=tot_coul,
            repulsion_energy=tot_rep,
            energy_history=[tot_e],
            term_energies=term_e_all,
            site_energies=site_e_all,
            phase_telemetry=phase_tel,
            final_coords=final_coords,
        )

    def run_molecular_dynamics(
        self,
        doc: InpDocument,
        *,
        config: SolverConfig | None = None,
        md_config: MolecularDynamicsConfig | None = None,
        on_iteration: Callable[[IterationSnapshot], bool | None] | None = None,
        control_token: Any = None,
        coulomb_mode: str | None = None,
        allow_non_neutral: bool = False,
    ) -> tuple[GrsMdResult, SolveResult, RefinementResult]:
        """Run Velocity-Verlet Molecular Dynamics on ``doc``."""
        validate_grs_md_inp(doc, allow_non_neutral=allow_non_neutral, data_reg=self.data_reg)
        cfg = config if config is not None else SolverConfig.from_inp(doc)
        id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
        base_ctx = build_scoped_eval_context(doc, id_vals, scope_node=doc.root)
        md_cfg = md_config if md_config is not None else _extract_md_config(doc, base_ctx)

        if md_cfg.time_step_fs <= 0.0:
            raise GrsMdError(f"md_time_step must be positive (> 0), got {md_cfg.time_step_fs!r}.")
        if md_cfg.total_time_fs is not None and md_cfg.total_time_fs <= 0.0:
            raise GrsMdError(f"md_time must be positive (> 0), got {md_cfg.total_time_fs!r}.")
        if md_cfg.md_scale < 0.0:
            raise GrsMdError(f"md_scale must be non-negative (>= 0), got {md_cfg.md_scale!r}.")

        phase_refs, phase_meta = _build_phase_refs_for_doc(doc, id_vals, data_reg=self.data_reg)
        if any(pref.rigid_coordinator is not None for pref in phase_refs):
            raise GrsMdError(
                "molecular_dynamics does not support rigid-body definitions; "
                "use energy minimization or Simulated Annealing instead."
            )
        restraint_sys = RestraintSystem.from_ast(doc, phase_refs)
        problem = OptimizationProblem.from_inp(doc, config=cfg)
        restraint_sys.bind_to_problem(problem)

        dt = float(md_cfg.time_step_fs)
        if cfg.iters == 0:
            n_steps = 0
        elif md_cfg.total_time_fs is not None:
            n_steps = max(1, int(round(md_cfg.total_time_fs / dt)))
        else:
            n_steps = max(1, int(cfg.iters))

        # Collect dynamic degrees of freedom per phase (movable asymmetric-unit sites)
        rng = random.Random(md_cfg.seed)
        refined_names = {p.name for p in doc.params.all_params if p.is_refined and p.expr is None}
        phase_states: list[dict[str, Any]] = []
        for pref, (snode, sg, base_cell) in zip(phase_refs, phase_meta):
            ctx = build_scoped_eval_context(doc, id_vals, scope_node=snode)
            phase_state = _build_phase_state_dict(doc, snode, id_vals)
            cell = _build_unit_cell_from_phase(
                snode, doc, sg=sg, state=phase_state, rs_mm=173.0, rp_mm=173.0, lam_a=1.540596
            ) or base_cell
            l_mat = cell.orthogonalization_matrix
            l_inv = np.linalg.inv(l_mat)
            terms = _extract_grs_terms_for_phase(doc, snode, pref.phase_idx, ctx)
            site_nodes = [ch for ch in snode.children if isinstance(ch, SiteNode)]
            site_fracs_list: list[tuple[str, np.ndarray]] = []
            masses: list[float] = []
            site_ax_ref: list[np.ndarray] = []
            site_ax_coupled: list[np.ndarray] = []
            bounds: list[tuple[np.ndarray, np.ndarray]] = []
            any_refined_site = False

            for sn in site_nodes:
                sn_ctx = build_scoped_eval_context(doc, id_vals, scope_node=sn)
                f_xyz = np.zeros(3, dtype=np.float64)
                ax_ref = np.zeros(3, dtype=bool)
                ax_coupled = np.zeros(3, dtype=bool)
                lo_b = np.full(3, -math.inf, dtype=np.float64)
                hi_b = np.full(3, math.inf, dtype=np.float64)
                for ax_i, ax_k in enumerate(("x", "y", "z")):
                    pd = sn.node_params.get(ax_k)
                    if isinstance(pd, ParamDef):
                        v = _eval_opt_param(pd, doc, sn, sn_ctx)
                        f_xyz[ax_i] = float(pd.initial_value) if v is None else v
                        if pd.is_refined and pd.expr is None:
                            ax_ref[ax_i] = True
                            any_refined_site = True
                        elif pd.expr is not None:
                            ref_names = pd.expr.referenced_params(doc.functions)
                            is_coupled = bool(ref_names & refined_names)
                            if not is_coupled and ref_names:
                                for rname in ref_names:
                                    target_pd = doc._lookup_param_in_scope(rname, sn)
                                    if isinstance(target_pd, ParamDef) and (
                                        (target_pd.is_refined and target_pd.expr is None)
                                        or (
                                            target_pd.expr is not None
                                            and (target_pd.expr.referenced_params(doc.functions) & refined_names)
                                        )
                                    ):
                                        is_coupled = True
                                        break
                            if is_coupled:
                                ax_coupled[ax_i] = True
                        min_a = pd.attrs.get("min")
                        max_a = pd.attrs.get("max")
                        if min_a is not None:
                            mv = _eval_opt_param(min_a, doc, sn, sn_ctx)
                            if mv is not None:
                                lo_b[ax_i] = mv
                        if max_a is not None:
                            mv = _eval_opt_param(max_a, doc, sn, sn_ctx)
                            if mv is not None:
                                hi_b[ax_i] = mv
                sp_sym = sn.occupancies[0][0] if sn.occupancies else ""
                masses.append(_species_mass_amu(sp_sym, self.data_reg))
                site_fracs_list.append((sn.site_name, f_xyz))
                site_ax_ref.append(ax_ref)
                site_ax_coupled.append(ax_coupled)
                bounds.append((lo_b, hi_b))

            # Compute Wyckoff tangent basis (Q, B_Q), fixed multiplicities, and initial velocities
            n_sites = len(site_fracs_list)
            vel_cart = np.zeros((n_sites, 3), dtype=np.float64)
            mults = np.ones(n_sites, dtype=np.float64)
            tangent_q_list: list[np.ndarray] = []
            basis_q_list: list[np.ndarray] = []
            f0_list: list[np.ndarray] = []
            q_coords_list: list[np.ndarray] = []
            site_has_bounds: list[bool] = []
            dof_count = 0
            for idx_s in range(n_sites):
                lbl_s, raw_f = site_fracs_list[idx_s]
                lo_b, hi_b = bounds[idx_s]
                has_finite_bounds_s = bool(np.any(np.isfinite(lo_b)) or np.any(np.isfinite(hi_b)))
                site_has_bounds.append(has_finite_bounds_s)
                cs0 = constrain_site(sg, tuple(float(v) for v in raw_f), tol=1e-6)
                f0 = np.asarray(cs0.xyz_projected, dtype=np.float64)
                if has_finite_bounds_s:
                    f0 = f0 + np.round(np.asarray(raw_f, dtype=np.float64) - f0)
                site_fracs_list[idx_s] = (lbl_s, f0)
                mults[idx_s] = float(max(1, int(cs0.multiplicity)))
                f0_list.append(f0.copy())

                ax_ref_s = site_ax_ref[idx_s]
                ax_coupled_s = site_ax_coupled[idx_s]
                if not any_refined_site:
                    ax_fixed = [False, False, False]
                elif not bool(np.any(ax_ref_s)):
                    # Sites with only equation-coupled coordinates (ax_coupled_s without '@') remain fixed when
                    # any_refined_site=True because MD writes back directly to refined SiteNode params (expr is None).
                    ax_fixed = [True, True, True]
                else:
                    ax_fixed = [not (bool(ax_ref_s[i]) or bool(ax_coupled_s[i])) for i in range(3)]

                b_w = np.asarray(cs0.basis_matrix, dtype=np.float64)
                d_w = int(b_w.shape[1]) if b_w.ndim == 2 else 0
                fixed_rows = [i for i in range(3) if ax_fixed[i]]
                if d_w == 0 or len(fixed_rows) == 3:
                    b_eff = np.zeros((3, 0), dtype=np.float64)
                elif not fixed_rows:
                    b_eff = b_w
                else:
                    c_mat = b_w[fixed_rows, :]
                    _, s_c, vt_c = np.linalg.svd(c_mat, full_matrices=True)
                    r_c = int(np.sum(s_c > 1e-10))
                    n_alpha = vt_c[r_c:, :].T
                    b_eff = b_w @ n_alpha
                    if b_eff.shape[1] > 0:
                        b_eff[fixed_rows, :] = 0.0

                k_dof = int(b_eff.shape[1])
                if k_dof > 0:
                    q_mat, r_qr = np.linalg.qr(l_mat @ b_eff, mode="reduced")
                    b_q = np.linalg.solve(r_qr.T, b_eff.T).T
                    zero_rows = np.all(b_eff == 0.0, axis=1)
                    if np.any(zero_rows):
                        b_q[zero_rows, :] = 0.0
                else:
                    q_mat = np.zeros((3, 0), dtype=np.float64)
                    b_q = np.zeros((3, 0), dtype=np.float64)

                tangent_q_list.append(q_mat)
                basis_q_list.append(b_q)
                q_coords_list.append(np.zeros(k_dof, dtype=np.float64))

                if k_dof > 0 and md_cfg.init_velocities and md_cfg.target_temp_k and md_cfg.target_temp_k > 0.0:
                    m_eff = masses[idx_s] * mults[idx_s]
                    sigma_v = math.sqrt(_KB_INTERNAL * _ENERGY_TO_DA_A2_FS2 * md_cfg.target_temp_k / m_eff)
                    z_vel = np.array([rng.gauss(0.0, sigma_v) for _ in range(k_dof)], dtype=np.float64)
                    vel_cart[idx_s] = q_mat @ z_vel
                if k_dof > 0:
                    dof_count += k_dof

            phase_states.append(
                {
                    "pref": pref,
                    "snode": snode,
                    "sg": sg,
                    "cell": cell,
                    "l_mat": l_mat,
                    "l_inv": l_inv,
                    "terms": terms,
                    "site_nodes": site_nodes,
                    "site_fracs": site_fracs_list,
                    "masses": np.asarray(masses, dtype=np.float64),
                    "mults": mults,
                    "tangent_q": tangent_q_list,
                    "basis_q": basis_q_list,
                    "f0_list": f0_list,
                    "q_coords": q_coords_list,
                    "bounds": bounds,
                    "site_has_bounds": site_has_bounds,
                    "vel_cart": vel_cart,
                    "dof_count": dof_count,
                }
            )

        def _eval_forces_and_energy() -> tuple[
            float,
            float,
            float,
            list[np.ndarray],
            dict[str, float],
            dict[str, float],
            str,
            list[GrsMdPhaseTelemetry],
        ]:
            u_tot = 0.0
            c_tot = 0.0
            r_tot = 0.0
            asym_forces_list: list[np.ndarray] = []
            term_e_all: dict[str, float] = {}
            site_e_all: dict[str, float] = {}
            phase_tel_cur: list[GrsMdPhaseTelemetry] = []
            eff_cm = coulomb_mode or "ewald"
            seen_cmodes: list[str] = []

            for pst in phase_states:
                n_s = len(pst["site_fracs"])
                f_asym = np.zeros((n_s, 3), dtype=np.float64)
                if pst["terms"]:
                    ctx_p = build_scoped_eval_context(doc, id_vals, scope_node=pst["snode"])
                    e_t, e_c, e_r, t_m, s_m, f_exp, atoms_exp, cm = compute_grs_energy_and_forces(
                        doc,
                        pst["snode"],
                        pst["cell"],
                        pst["sg"],
                        pst["site_fracs"],
                        pst["terms"],
                        ctx_p,
                        coulomb_mode=coulomb_mode,
                        need_forces=True,
                        allow_non_neutral=allow_non_neutral,
                    )
                    seen_cmodes.append(cm)
                    u_tot += e_t
                    c_tot += e_c
                    r_tot += e_r
                    term_e_all.update(t_m)
                    site_e_all.update(s_m)
                    pref_p: PhaseStructureRef = pst["pref"]
                    snode_p: StrNode = pst["snode"]
                    phase_tel_cur.append(
                        GrsMdPhaseTelemetry(
                            phase_idx=pref_p.phase_idx,
                            phase_name=str(snode_p.phase_name or snode_p.name or f"phase_{pref_p.phase_idx}"),
                            coulomb_mode=cm,
                            coulomb_energy=e_c,
                            repulsion_energy=e_r,
                            total_energy=e_t,
                            term_energies=dict(t_m),
                            site_energies=dict(s_m),
                        )
                    )
                    # Project expanded-atom Cartesian forces back to asymmetric-unit sites
                    for ea, f_vec in zip(atoms_exp, f_exp):
                        # f_frac_asym = R^T L^T F_cart -> f_cart_asym = (L^{-1})^T R^T L^T F_cart
                        # Using direct Cartesian pull along sym-op rotation in fractional frame:
                        f_frac_a = ea.rot.T @ (pst["l_mat"].T @ f_vec)
                        f_asym[ea.asym_idx] += pst["l_inv"].T @ f_frac_a
                    # Average over multiplicity so acceleration matches single-site mass
                    counts = np.zeros(n_s, dtype=np.float64)
                    for ea in atoms_exp:
                        counts[ea.asym_idx] += 1.0
                    counts = np.maximum(counts, 1.0)
                    f_asym = f_asym / counts[:, None]

                # Project forces onto Wyckoff / user-free Cartesian tangent basis
                for idx_s in range(n_s):
                    q_mat = pst["tangent_q"][idx_s]
                    if q_mat.shape[1] == 0:
                        f_asym[idx_s, :] = 0.0
                    elif q_mat.shape[1] < 3:
                        f_asym[idx_s] = q_mat @ (q_mat.T @ f_asym[idx_s])
                asym_forces_list.append(f_asym)
            if coulomb_mode is None and seen_cmodes:
                eff_cm = next((m for m in seen_cmodes if m != "none"), seen_cmodes[-1])
            return u_tot, c_tot, r_tot, asym_forces_list, term_e_all, site_e_all, eff_cm, phase_tel_cur

        def _kinetic_and_temp() -> tuple[float, float]:
            ke = 0.0
            dof = 0
            for pst in phase_states:
                v_arr = pst["vel_cart"]
                m_eff = pst["masses"] * pst["mults"]
                ke += 0.5 * float(np.sum(m_eff[:, None] * (v_arr * v_arr))) / _ENERGY_TO_DA_A2_FS2
                dof += int(pst["dof_count"])
            if dof <= 0:
                return 0.0, 0.0
            temp_k = (2.0 * ke) / (dof * _KB_INTERNAL)
            return float(ke), float(temp_k)

        u_cur, c_cur, r_cur, f_cur, term_e_cur, site_e_cur, eff_cm, phase_tel_cur = _eval_forces_and_energy()
        ke_cur, temp_cur = _kinetic_and_temp()
        energy_hist: list[float] = [u_cur + ke_cur]
        temp_hist: list[float] = [temp_cur]

        cancelled = False
        steps_done = 0
        for step_idx in range(1, n_steps + 1):
            if control_token is not None:
                if getattr(control_token, "is_stopped", False):
                    cancelled = True
                    break
                if on_iteration is None and not control_token.wait_if_paused_and_check_continue():
                    cancelled = True
                    break
                if control_token.consume_break_cycle():
                    break

            # Velocity-Verlet half-step velocity + unwrapped Wyckoff-manifold position update
            for pst, f_arr in zip(phase_states, f_cur):
                m_arr = pst["masses"]
                acc = (_ENERGY_TO_DA_A2_FS2 / m_arr[:, None]) * f_arr
                pst["vel_cart"] += 0.5 * dt * acc
                for idx_s in range(len(pst["site_fracs"])):
                    q_mat = pst["tangent_q"][idx_s]
                    k_dof = q_mat.shape[1]
                    if k_dof == 0:
                        continue
                    lbl, _ = pst["site_fracs"][idx_s]
                    b_q = pst["basis_q"][idx_s]
                    f0_s = pst["f0_list"][idx_s]
                    q_new = pst["q_coords"][idx_s] + dt * (q_mat.T @ pst["vel_cart"][idx_s])
                    f_unwrapped = f0_s + b_q @ q_new

                    has_bounds_s = bool(pst["site_has_bounds"][idx_s])
                    lo_b, hi_b = pst["bounds"][idx_s]
                    if has_bounds_s:
                        if k_dof == 1:
                            b_vec = b_q[:, 0]
                            q_val = float(q_new[0])
                            q_lo = -math.inf
                            q_hi = math.inf
                            for ax_i in range(3):
                                b_ax = float(b_vec[ax_i])
                                if abs(b_ax) <= 1e-14:
                                    continue
                                if math.isfinite(lo_b[ax_i]):
                                    q_bound = (float(lo_b[ax_i]) - float(f0_s[ax_i])) / b_ax
                                    if b_ax > 0.0:
                                        q_lo = max(q_lo, q_bound)
                                    else:
                                        q_hi = min(q_hi, q_bound)
                                if math.isfinite(hi_b[ax_i]):
                                    q_bound = (float(hi_b[ax_i]) - float(f0_s[ax_i])) / b_ax
                                    if b_ax > 0.0:
                                        q_hi = min(q_hi, q_bound)
                                    else:
                                        q_lo = max(q_lo, q_bound)
                            if q_lo <= q_hi:
                                q_val = min(max(q_val, q_lo), q_hi)
                            else:
                                q_val = float(pst["q_coords"][idx_s][0])
                            q_new = np.array([q_val], dtype=np.float64)
                            f_unwrapped = f0_s + b_q @ q_new
                        else:
                            q_new = _project_q_to_box_polytope(
                                q_new,
                                pst["q_coords"][idx_s],
                                f0_s,
                                b_q,
                                lo_b,
                                hi_b,
                            )
                            f_unwrapped = f0_s + b_q @ q_new

                    pst["q_coords"][idx_s] = q_new
                    if has_bounds_s:
                        f_wrapped = f_unwrapped
                    else:
                        f_wrapped = np.mod(f_unwrapped, 1.0)
                        f_wrapped = np.where(f_wrapped >= 1.0, 0.0, f_wrapped)
                    pst["site_fracs"][idx_s] = (lbl, f_wrapped)

            # Recompute forces at new positions
            u_cur, c_cur, r_cur, f_cur, term_e_cur, site_e_cur, eff_cm, phase_tel_cur = _eval_forces_and_energy()

            # Complete velocity update & re-project onto Wyckoff tangent basis
            for pst, f_arr in zip(phase_states, f_cur):
                m_arr = pst["masses"]
                acc = (_ENERGY_TO_DA_A2_FS2 / m_arr[:, None]) * f_arr
                pst["vel_cart"] += 0.5 * dt * acc
                for idx_s in range(len(pst["site_fracs"])):
                    q_mat = pst["tangent_q"][idx_s]
                    if q_mat.shape[1] == 0:
                        pst["vel_cart"][idx_s, :] = 0.0
                    elif q_mat.shape[1] < 3:
                        pst["vel_cart"][idx_s] = q_mat @ (q_mat.T @ pst["vel_cart"][idx_s])

            ke_cur, temp_cur = _kinetic_and_temp()

            # Thermostat or damped MD velocity scaling
            if md_cfg.target_temp_k is not None and md_cfg.target_temp_k > 0.0 and temp_cur > 1e-12:
                tau = max(dt, float(md_cfg.thermostat_tau_fs))
                lam_t = math.sqrt(max(0.25, 1.0 + (dt / tau) * (md_cfg.target_temp_k / temp_cur - 1.0)))
                lam_t = min(lam_t, 1.5)
                for pst in phase_states:
                    pst["vel_cart"] *= lam_t
                ke_cur, temp_cur = _kinetic_and_temp()
            elif abs(md_cfg.md_scale - 1.0) > 1e-12:
                for pst in phase_states:
                    pst["vel_cart"] *= float(md_cfg.md_scale)
                ke_cur, temp_cur = _kinetic_and_temp()

            steps_done = step_idx
            energy_hist.append(u_cur + ke_cur)
            temp_hist.append(temp_cur)

            if on_iteration is not None:
                snap_params: dict[str, float] = {}
                for pst in phase_states:
                    for sn, (_, f_vec) in zip(pst["site_nodes"], pst["site_fracs"]):
                        for ax_i, ax_k in enumerate(("x", "y", "z")):
                            pd = sn.node_params.get(ax_k)
                            if isinstance(pd, ParamDef) and pd.is_refined:
                                snap_params[pd.name] = float(f_vec[ax_i])
                snap = IterationSnapshot(
                    cycle=1,
                    iter=step_idx,
                    chi2=float(u_cur),
                    r_wp=0.0,
                    r_p=0.0,
                    r_exp=0.0,
                    gof=0.0,
                    marquardt_lambda=0.0,
                    step_norm=0.0,
                    accepted=True,
                    temperature=temp_cur,
                    theta=np.array(list(snap_params.values()), dtype=np.float64),
                    params=snap_params,
                )
                if on_iteration(snap) is False:
                    cancelled = True
                    break

        # Sync final MD coordinates back to ParamDefs & SolveResult
        for pst in phase_states:
            for sn, (_, f_vec) in zip(pst["site_nodes"], pst["site_fracs"]):
                for ax_i, ax_k in enumerate(("x", "y", "z")):
                    pd = sn.node_params.get(ax_k)
                    if isinstance(pd, ParamDef) and pd.expr is None:
                        val_f = float(f_vec[ax_i])
                        pd.initial_value = val_f
                        id_vals[pd.id] = val_f

        theta_final = np.array(
            [
                float(id_vals.get(sp.param_id, sp.value)) if sp.param_id is not None else float(sp.value)
                for sp in problem.params
            ],
            dtype=np.float64,
        )
        params_out: dict[int | str, ParamResult] = {}
        for j, sp in enumerate(problem.params):
            val_j = float(theta_final[j])
            pr = ParamResult(
                name=sp.name,
                value=val_j,
                esd=None,
                refined=True,
                param_id=sp.param_id,
            )
            if sp.param_id is not None:
                params_out[sp.param_id] = pr
            if not sp.name.startswith("__anon_") and (sp.param_def is None or not sp.param_def.is_local):
                params_out[sp.name] = pr
        for sp in problem.unrefined_params:
            if sp.param_def is not None and sp.param_def.expr is None:
                v_u = float(id_vals.get(sp.param_def.id, sp.value))
                pr_u = ParamResult(
                    name=sp.name,
                    value=v_u,
                    esd=None,
                    refined=False,
                    param_id=sp.param_def.id,
                )
                params_out[sp.param_def.id] = pr_u
                if not sp.name.startswith("__anon_") and not sp.param_def.is_local:
                    params_out[sp.name] = pr_u

        solve_res = SolveResult(
            theta=theta_final,
            esds={},
            params=params_out,
            limits={},
            chi2=float(u_cur),
            chi2_data=0.0,
            r_wp=0.0,
            r_p=0.0,
            r_exp=0.0,
            gof=0.0,
            converged=not cancelled,
            stop_reason="cancelled" if cancelled else ("iters_zero" if n_steps == 0 else "md_complete"),
            iters_run=steps_done,
            cycles_run=1,
            limit_hits={},
            rwp_history=[0.0],
        )
        restraint_sys.populate_solve_result(solve_res, problem.params, problem.unrefined_params)

        final_coords = {
            lbl: (float(fv[0]), float(fv[1]), float(fv[2]))
            for pst in phase_states
            for lbl, fv in pst["site_fracs"]
        }
        grs_res = GrsMdResult(
            mode="molecular_dynamics",
            converged=not cancelled,
            iters_run=steps_done,
            coulomb_mode=eff_cm,
            total_energy=float(u_cur),
            coulomb_energy=float(c_cur),
            repulsion_energy=float(r_cur),
            kinetic_energy=float(ke_cur),
            temperature_k=float(temp_cur),
            steps_run=steps_done,
            energy_history=energy_hist,
            temperature_history=temp_hist,
            term_energies=term_e_cur,
            site_energies=site_e_cur,
            phase_telemetry=phase_tel_cur,
            final_coords=final_coords,
            md_config=md_cfg,
        )
        structures_out = _build_structure_results(
            doc,
            phase_meta,
            solve_res,
            id_vals,
            phase_refs=phase_refs,
            active_specs=problem.params,
        )
        ref_res = RefinementResult.from_solve_result(
            solve_res,
            mode="grs_md",
            structures=structures_out,
        )
        ref_res.extra_state["grs_md_result"] = grs_res
        return grs_res, solve_res, ref_res

    def run_energy_minimization(
        self,
        doc: InpDocument,
        *,
        config: SolverConfig | None = None,
        on_iteration: Callable[[IterationSnapshot], bool | None] | None = None,
        control_token: Any = None,
        allow_non_neutral: bool = False,
    ) -> tuple[GrsMdResult, SolveResult, RefinementResult]:
        """Run standalone penalty/GRS energy minimization via LM or Simulated Annealing."""
        validate_grs_md_inp(doc, allow_non_neutral=allow_non_neutral, data_reg=self.data_reg)
        cfg = config if config is not None else SolverConfig.from_inp(doc)
        if (
            not doc.xdds
            and not cfg.only_penalties
            and "yobs_eqn" not in doc.root.attrs
            and "pdf_data" not in doc.root.attrs
            and not any(n.node_type == "fit_obj" for n in doc.root.iter_subtree())
        ):
            cfg = replace(cfg, only_penalties=True)
        id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
        phase_refs, phase_meta = _build_phase_refs_for_doc(doc, id_vals, data_reg=self.data_reg)
        restraint_sys = RestraintSystem.from_ast(doc, phase_refs)
        problem = OptimizationProblem.from_inp(doc, config=cfg)
        for pref in phase_refs:
            if pref.rigid_coordinator is not None:
                ov = pref.rigid_coordinator.apply_start_value_overrides(
                    problem.params, problem.unrefined_params
                )
                if ov:
                    id_vals.update(ov)
        restraint_sys.bind_to_problem(problem)

        eff_on_iter = on_iteration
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

            if on_iteration is None:
                def _wrapped_on_iter(snap: IterationSnapshot) -> bool | None:
                    if not control_token.wait_if_paused_and_check_continue():
                        return False
                    return True

                eff_on_iter = _wrapped_on_iter

        if cfg.temperature_schedule or cfg.temperature is not None or cfg.auto_t:
            solve_res = run_simulated_annealing(problem, cfg, on_iteration=eff_on_iter)
        else:
            solve_res = run_lm(problem, cfg, on_iteration=eff_on_iter)

        restraint_sys.populate_solve_result(solve_res, problem.params, problem.unrefined_params)

        final_id_vals = dict(id_vals)
        for j, sp in enumerate(problem.params):
            if sp.param_id is not None and j < solve_res.theta.size:
                final_id_vals[sp.param_id] = float(solve_res.theta[j])

        grs_res = self._collect_telemetry(
            doc,
            phase_refs,
            phase_meta,
            final_id_vals,
            mode="grs",
            converged=bool(solve_res.converged),
            iters_run=int(solve_res.iters_run),
            allow_non_neutral=allow_non_neutral,
        )
        structures_out = _build_structure_results(
            doc,
            phase_meta,
            solve_res,
            final_id_vals,
            phase_refs=phase_refs,
            active_specs=problem.params,
        )
        ref_res = RefinementResult.from_solve_result(
            solve_res,
            mode="grs_md",
            structures=structures_out,
        )
        ref_res.extra_state["grs_md_result"] = grs_res
        return grs_res, solve_res, ref_res

    def run(
        self,
        doc: InpDocument,
        *,
        config: SolverConfig | None = None,
        on_iteration: Callable[[IterationSnapshot], bool | None] | None = None,
        control_token: Any = None,
        allow_non_neutral: bool = False,
    ) -> tuple[GrsMdResult, SolveResult, RefinementResult]:
        """Dispatch to MD or GRS energy minimization based on ``molecular_dynamics``."""
        md_cfg = _extract_md_config(doc)
        if md_cfg.enabled:
            return self.run_molecular_dynamics(
                doc,
                config=config,
                md_config=md_cfg,
                on_iteration=on_iteration,
                control_token=control_token,
                allow_non_neutral=allow_non_neutral,
            )
        return self.run_energy_minimization(
            doc,
            config=config,
            on_iteration=on_iteration,
            control_token=control_token,
            allow_non_neutral=allow_non_neutral,
        )


def handle_grs_md(session_ctx: SessionContext) -> RefinementResult:
    """ModeHandler entry point registered as ``grs_md``."""
    engine = GrsMdEngine(data_reg=session_ctx.data_reg)
    _grs_res, _solve_res, ref_res = engine.run(
        session_ctx.doc,
        config=session_ctx.config,
        on_iteration=session_ctx.on_iteration_snapshot,
        control_token=session_ctx.control_token,
    )
    return ref_res


register_mode("grs_md", handle_grs_md)

__all__ = [
    "GrsInteractionTerm",
    "GrsMdEngine",
    "GrsMdError",
    "GrsMdPhaseTelemetry",
    "GrsMdResult",
    "MolecularDynamicsConfig",
    "compute_grs_energy_and_forces",
    "evaluate_phase_grs_interactions",
    "ewald_coulomb",
    "handle_grs_md",
    "siv_coulomb",
    "validate_grs_md_inp",
]
