"""Stacking Faults (`layer`, `stack`, Markov `generate_stack_sequences`, `SF_smooth`, `del_approx`) — Feature #18."""

from __future__ import annotations

from dataclasses import dataclass, field
import functools
import math
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from crystra.modules._native_bridge import get_native_domain

_numba_prange: Any = range


def _has_numba_sf() -> bool:
    g = globals()
    if "_HAS_NUMBA_SF" in g:
        return bool(g["_HAS_NUMBA_SF"])
    try:
        import numba  # type: ignore[import-untyped]  # noqa: F401
        res = True
    except ImportError:  # pragma: no cover
        res = False
    g["_HAS_NUMBA_SF"] = res
    return res


def __getattr__(name: str) -> Any:
    if name == "_HAS_NUMBA_SF":
        return _has_numba_sf()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"_HAS_NUMBA_SF"})


def _lazy_sf_njit(*njit_args: Any, **njit_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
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


@_lazy_sf_njit(parallel=True, cache=True)
def _compute_sf_corr_njit(
    l_f_u: np.ndarray,
    seq_sz: np.ndarray,
    u_grid: np.ndarray,
    u_count_d: int,
) -> np.ndarray:
    n_lu = l_f_u.shape[0]
    n_seq_d = seq_sz.shape[0]
    n_v_d = seq_sz.shape[1]
    c_re = np.zeros((n_lu, u_count_d, u_count_d), dtype=np.float64)
    c_im = np.zeros((n_lu, u_count_d, u_count_d), dtype=np.float64)
    inv_nseq = 1.0 / float(max(n_seq_d, 1))
    two_pi = 2.0 * math.pi
    for l_idx in _numba_prange(n_lu):
        two_pi_l = two_pi * l_f_u[l_idx]
        s_re = np.empty(u_count_d, dtype=np.float64)
        s_im = np.empty(u_count_d, dtype=np.float64)
        for q in range(n_seq_d):
            for u in range(u_count_d):
                s_re[u] = 0.0
                s_im[u] = 0.0
            for m in range(n_v_d):
                ang = two_pi_l * seq_sz[q, m]
                u = u_grid[q, m]
                s_re[u] += math.cos(ang)
                s_im[u] += math.sin(ang)
            for u in range(u_count_d):
                ru = s_re[u]
                iu = s_im[u]
                for v in range(u_count_d):
                    rv = s_re[v]
                    iv = s_im[v]
                    c_re[l_idx, u, v] += ru * rv + iu * iv
                    c_im[l_idx, u, v] += iu * rv - ru * iv
        for u in range(u_count_d):
            for v in range(u_count_d):
                c_re[l_idx, u, v] *= inv_nseq
                c_im[l_idx, u, v] *= inv_nseq
    return c_re + 1j * c_im

from crystra.crystal.hkl import HklTable, UnitCell
from crystra.crystal.scattering import AtomAnomOverride
from crystra.crystal.structure_factor import SiteModel, compute_structure_factors
from crystra.crystal.symmetry import SpaceGroup
from crystra.data.registry import DataRegistry, get_default_registry
from crystra.inp.ast_nodes import (
    AstNode,
    DirectiveNode,
    InpDocument,
    ParamDef,
    SiteNode,
    StrNode,
)
from crystra.inp.expr import EvalContext, ExprEvalError
from crystra.solver.problem import SolverConfig, build_scoped_eval_context
from crystra.solver.restraints import match_site_pattern
from crystra.solver.runner import SessionContext, register_mode


class StackingFaultError(ValueError):
    """Validation or execution error in Stacking Faults."""


@dataclass(frozen=True)
class TransitionTarget:
    """One outgoing Markov edge (`to ...`) inside a `transition` block."""

    to_transition: str
    prob_param: ParamDef | float
    a_add: ParamDef | float = 0.0
    b_add: ParamDef | float = 0.0
    z_add: ParamDef | float = 0.0
    ta: ParamDef | float | None = None
    tb: ParamDef | float | None = None
    tz: ParamDef | float | None = None
    count_param: ParamDef | None = None


@dataclass(frozen=True)
class LayerTransitionSpec:
    """One Markov state (`transition <id> use_layer <name> height <h>`)."""

    transition_id: str
    use_layer: str
    height_param: ParamDef | float
    targets: tuple[TransitionTarget, ...]
    count_param: ParamDef | None = None


@dataclass(frozen=True)
class ExplicitStackSpec:
    """Explicit `stack <layer_name> sx ... sy ... sz ...` expansion rule."""

    layer_name: str
    sx: ParamDef | float = 0.0
    sy: ParamDef | float = 0.0
    sz: ParamDef | float = 0.0
    generate_these: str | bool | None = None
    generate_name_append: str | None = None


@dataclass(frozen=True)
class SmoothBroadeningSpec:
    """`SF_smooth` (`hkl_I_d2Th_dL`) and phase-level `del_approx` configuration."""

    idl_names: tuple[str, ...]
    del_approx: float | None = None


@dataclass(frozen=True)
class StackingSequenceSpec:
    """Parsed `generate_stack_sequences { ... }` block."""

    n_sequences: ParamDef | int
    n_stacks_per_seq: ParamDef | int
    transitions: tuple[LayerTransitionSpec, ...]
    match_stats: bool = False
    num_unique_vx_vy: int | None = None
    layers_tol: float = 1e-5
    n_avg: int = 1
    save_sequences_path: str | None = None
    save_sequences_as_str_path: str | None = None
    save_sequences_as_strs_path: str | None = None
    load_sequences_path: str | None = None
    seed: int | None = None
    seed_is_explicit: bool = False
    match_matrix: tuple[ParamDef | float, ...] | None = None


@dataclass
class StackingFaultResult:
    """Runtime summary of stacking-fault simulation / sequence generation."""

    phase_idx: int
    generated_c: float
    n_sequences: int
    n_stacks_per_seq: int
    transition_counts: dict[tuple[str, str], int]
    named_counts: dict[str, int]
    unique_vx_vy_count: int
    used_smooth_transfer_matrix: bool
    written_files: list[Path] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _eval_sf_scalar(raw: Any, eval_ctx: EvalContext, default: float = 0.0) -> float:
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, ParamDef):
        if raw.expr is None:
            return float(raw.initial_value)
        scope = raw.owner_node or raw.scope_node
        if eval_ctx.eval_in_scope is not None and scope is not None:
            return float(eval_ctx.eval_in_scope(raw.expr, scope, eval_ctx))
        return float(raw.expr.eval_float(eval_ctx))
    return default


def _param_depends_on_refined(
    raw: Any,
    doc: InpDocument,
    refined_ids: set[int],
    refined_names: set[str],
    _visited: set[int] | None = None,
) -> bool:
    if not isinstance(raw, ParamDef):
        return False
    if raw.id in refined_ids or raw.is_refined:
        return True
    if raw.expr is None:
        return False
    vis = _visited if _visited is not None else set()
    if raw.id in vis:
        return False
    vis.add(raw.id)
    from crystra.inp.ast_nodes import (
        BinaryOpNode,
        CallNode,
        ConstantNode,
        ScopedExprNode,
        UnaryOpNode,
        VarNode,
    )
    from crystra.inp.expr import (
        AssignNode,
        BlockExprNode,
        DefStmt,
        IfBlockStmt,
        LocalFnStmt,
        ReturnStmt,
    )

    def _walk(e: Any) -> bool:
        if e is None:
            return False
        if isinstance(e, VarNode):
            if e.name in refined_names:
                return True
            p = doc._lookup_param_in_scope(e.name, raw.owner_node or raw.scope_node or doc.root)
            if p is not None:
                return _param_depends_on_refined(p, doc, refined_ids, refined_names, vis)
            return False
        if isinstance(e, (UnaryOpNode, ConstantNode, ScopedExprNode)):
            inner = e.operand if isinstance(e, UnaryOpNode) else e.inner
            return _walk(inner)
        if isinstance(e, BinaryOpNode):
            return _walk(e.left) or _walk(e.right)
        if isinstance(e, CallNode):
            return any(_walk(a) for a in e.args)
        if isinstance(e, BlockExprNode):
            return any(_walk(s) for s in e.statements)
        if isinstance(e, (AssignNode, ReturnStmt)):
            return _walk(e.value)
        if isinstance(e, DefStmt):
            return any(_walk(init) for _, init in e.declarations if init is not None)
        if isinstance(e, LocalFnStmt):
            return _walk(e.fn_def.body)
        if isinstance(e, IfBlockStmt):
            return _walk(e.cond) or _walk(e.then_expr) or _walk(e.else_expr)
        return False

    return _walk(raw.expr)


def _solve_stationary_distribution(p_mat: np.ndarray) -> np.ndarray:
    """Compute stationary distribution pi of row-stochastic Markov matrix P (pi P = pi)."""
    k = p_mat.shape[0]
    if k == 1:
        return np.array([1.0], dtype=np.float64)
    # Solve (P^T - I) pi = 0 with sum(pi) = 1
    a = p_mat.T - np.eye(k, dtype=np.float64)
    a[-1, :] = 1.0
    b = np.zeros(k, dtype=np.float64)
    b[-1] = 1.0
    try:
        pi, *_ = np.linalg.lstsq(a, b, rcond=None)
        pi = np.maximum(pi, 0.0)
        s = float(np.sum(pi))
        if s > 1e-12 and np.all(np.isfinite(pi)):
            pi = pi / s
            # Verify residual
            if np.max(np.abs(pi @ p_mat - pi)) < 1e-6:
                return pi
    except np.linalg.LinAlgError:
        pass
    # Power iteration fallback (averaged for periodic chains like 2H)
    pi = np.full(k, 1.0 / k, dtype=np.float64)
    acc = np.zeros(k, dtype=np.float64)
    for step in range(400):
        pi = pi @ p_mat
        if step >= 200:
            acc += pi
    acc = np.maximum(acc, 0.0)
    s = float(np.sum(acc))
    return (acc / s) if s > 0.0 else np.full(k, 1.0 / k, dtype=np.float64)


def _resolve_seed_for_node(phase_node: AstNode, doc: InpDocument) -> tuple[int, bool]:
    for node in (phase_node, phase_node.parent, doc.root):
        if node is None:
            continue
        raw = node.node_params.get("seed", node.attrs.get("seed"))
        if raw is True:
            return 12345, False
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return int(round(float(raw))), True
        if isinstance(raw, ParamDef) and raw.expr is None:
            return int(round(float(raw.initial_value))), True
    return 12345, False


def _effective_mc_seed(
    spec: StackingSequenceSpec,
    eval_ctx: EvalContext,
    seed_override: int | None,
) -> int:
    if seed_override is not None:
        return int(seed_override)
    base = int(spec.seed) if spec.seed is not None else 12345
    if not spec.seed_is_explicit:
        doc = getattr(eval_ctx, "doc", None) or getattr(eval_ctx, "_solver_doc", None)
        run_idx = int(getattr(doc, "_run_idx", 0)) if doc is not None else 0
        if run_idx == 0 and hasattr(eval_ctx, "reserved") and "Run_Number" in eval_ctx.reserved:
            try:
                run_idx = int(float(eval_ctx.reserved["Run_Number"]))
            except (TypeError, ValueError):
                run_idx = 0
        if run_idx > 0:
            return base + run_idx * 1000003
    return base


def _resolve_target_key(raw_target: Any) -> str:
    if isinstance(raw_target, (int, float)) and not isinstance(raw_target, bool):
        fv = float(raw_target)
        return str(int(fv)) if fv.is_integer() else str(fv)
    return str(raw_target).strip()


def _parse_transition_nodes(gss: DirectiveNode) -> list[LayerTransitionSpec]:
    """Parse `transition` sub-blocks (or legacy flat attrs fallback) inside `generate_stack_sequences`."""
    tr_nodes = [ch for ch in gss.children if isinstance(ch, DirectiveNode) and ch.keyword == "transition"]
    specs: list[LayerTransitionSpec] = []
    if tr_nodes:
        for tn in tr_nodes:
            tid = str(tn.name or (tn.args[0] if tn.args else "")).strip()
            use_layer = str(tn.attrs.get("use_layer") or tid).strip()
            h_raw = tn.node_params.get("height", tn.attrs.get("height", 1.0))
            h_param = h_raw if isinstance(h_raw, ParamDef) else float(h_raw) if isinstance(h_raw, (int, float)) else 1.0
            t_count = tn.node_params.get("n")
            if not isinstance(t_count, ParamDef):
                t_count = None

            to_nodes = [ch for ch in tn.children if isinstance(ch, DirectiveNode) and ch.keyword == "to"]
            targets: list[TransitionTarget] = []
            for to_n in to_nodes:
                target_id = str(to_n.name or (to_n.args[0] if to_n.args else "")).strip()
                prob_raw = to_n.node_params.get("to_prob")
                if prob_raw is None and len(to_n.args) >= 2:
                    prob_raw = to_n.args[1]
                prob_p = prob_raw if isinstance(prob_raw, ParamDef) else float(prob_raw or 0.0)
                a_add = to_n.node_params.get("a_add", 0.0)
                b_add = to_n.node_params.get("b_add", 0.0)
                z_add = to_n.node_params.get("z_add", 0.0)
                ta = to_n.node_params.get("ta")
                tb = to_n.node_params.get("tb")
                tz = to_n.node_params.get("tz")
                cnt_p = to_n.node_params.get("n")
                targets.append(
                    TransitionTarget(
                        to_transition=target_id,
                        prob_param=prob_p,
                        a_add=a_add if isinstance(a_add, ParamDef) else float(a_add),
                        b_add=b_add if isinstance(b_add, ParamDef) else float(b_add),
                        z_add=z_add if isinstance(z_add, ParamDef) else float(z_add),
                        ta=ta if isinstance(ta, ParamDef) else None,
                        tb=tb if isinstance(tb, ParamDef) else None,
                        tz=tz if isinstance(tz, ParamDef) else None,
                        count_param=cnt_p if isinstance(cnt_p, ParamDef) else None,
                    )
                )
            specs.append(
                LayerTransitionSpec(
                    transition_id=tid,
                    use_layer=use_layer,
                    height_param=h_param,
                    targets=tuple(targets),
                    count_param=t_count,
                )
            )
        return specs

    # Legacy fallback if transition was stored only in gss.attrs
    if "transition" in gss.attrs:
        tid = str(gss.attrs.get("transition") or "1").strip()
        use_layer = str(gss.attrs.get("use_layer") or tid).strip()
        h_raw = gss.node_params.get("height", 1.0)
        h_param = h_raw if isinstance(h_raw, ParamDef) else 1.0
        raw_tos = gss.attrs.get("transitions_to", []) or []
        targets = []
        for t_tgt, p_tgt in raw_tos:
            targets.append(
                TransitionTarget(
                    to_transition=_resolve_target_key(t_tgt),
                    prob_param=p_tgt if isinstance(p_tgt, ParamDef) else float(p_tgt),
                )
            )
        specs.append(
            LayerTransitionSpec(
                transition_id=tid,
                use_layer=use_layer,
                height_param=h_param,
                targets=tuple(targets),
            )
        )
    return specs


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


@_lazy_sf_njit(cache=True)
def _draw_ensemble_njit(
    init_states: np.ndarray,
    u_steps: np.ndarray,
    edge_deg: np.ndarray,
    edge_cdfs_2d: np.ndarray,
    edge_j_2d: np.ndarray,
    edge_da_2d: np.ndarray,
    edge_db_2d: np.ndarray,
    edge_dz_2d: np.ndarray,
    edge_cid_2d: np.ndarray,
    heights: np.ndarray,
    k: int,
    n_cnames: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    n_seq = init_states.shape[0]
    n_v = u_steps.shape[1] + 1 if n_seq > 0 else 0
    seq_layers = np.empty((n_seq, n_v), dtype=np.int64)
    seq_vx = np.empty((n_seq, n_v), dtype=np.float64)
    seq_vy = np.empty((n_seq, n_v), dtype=np.float64)
    seq_zcum = np.empty((n_seq, n_v), dtype=np.float64)
    seq_tot_c = np.empty(n_seq, dtype=np.float64)
    raw_counts_2d = np.zeros((k, k), dtype=np.int64)
    cname_counts = np.zeros(max(1, n_cnames), dtype=np.int64)

    for q in range(n_seq):
        st = int(init_states[q])
        vx = 0.0
        vy = 0.0
        zc = 0.0
        for m in range(n_v):
            seq_layers[q, m] = st
            seq_vx[q, m] = vx % 1.0
            seq_vy[q, m] = vy % 1.0
            seq_zcum[q, m] = zc
            if m < n_v - 1:
                deg = edge_deg[st]
                u = u_steps[q, m]
                e_idx = 0
                while e_idx < deg - 1 and edge_cdfs_2d[st, e_idx] <= u:
                    e_idx += 1
                nxt = int(edge_j_2d[st, e_idx])
                raw_counts_2d[st, nxt] += 1
                cid = edge_cid_2d[st, e_idx]
                if cid >= 0:
                    cname_counts[cid] += 1
                vx += edge_da_2d[st, e_idx]
                vy += edge_db_2d[st, e_idx]
                zc += heights[st] + edge_dz_2d[st, e_idx]
                st = nxt
            else:
                zc += heights[st]
        seq_tot_c[q] = zc

    return seq_layers, seq_vx, seq_vy, seq_zcum, seq_tot_c, raw_counts_2d, cname_counts


class StackingFaultEngine:
    """Core engine for explicit `layer`/`stack`, Markov chains, `SF_smooth`, and `del_approx`."""

    @staticmethod
    def extract_stacking_spec(phase_node: AstNode, doc: InpDocument) -> StackingSequenceSpec | None:
        gss: DirectiveNode | None = None
        for ch in phase_node.children:
            if isinstance(ch, DirectiveNode) and ch.keyword == "generate_stack_sequences":
                gss = ch
                break
        if gss is None:
            return None

        n_seq_p = gss.node_params.get("number_of_sequences")
        n_stk_p = gss.node_params.get("number_of_stacks_per_sequence")
        n_seq: ParamDef | int = n_seq_p if isinstance(n_seq_p, ParamDef) else int(gss.attrs.get("number_of_sequences", 1))
        n_stk: ParamDef | int = n_stk_p if isinstance(n_stk_p, ParamDef) else int(gss.attrs.get("number_of_stacks_per_sequence", 1))

        transitions = tuple(_parse_transition_nodes(gss))
        match_stats = bool(gss.attrs.get("match_transition_matrix_stats") or "match_transition_matrix_stats" in gss.node_params)
        match_matrix: tuple[ParamDef | float, ...] | None = None
        for ch in gss.children:
            if isinstance(ch, DirectiveNode) and ch.keyword == "match_transition_matrix_stats":
                match_stats = True
                if ch.args or "raw_text" in ch.attrs:
                    entries: list[ParamDef | float] = []
                    for a in ch.args:
                        if isinstance(a, ParamDef):
                            entries.append(a)
                        elif isinstance(a, (int, float)):
                            entries.append(float(a))
                        elif isinstance(a, str):
                            try:
                                entries.append(float(a))
                            except ValueError:
                                pass
                    match_matrix = tuple(entries)
                break

        id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
        ev_gss = build_scoped_eval_context(doc, id_vals, scope_node=gss)

        def _eval_opt_scalar(raw_val: Any) -> float | None:
            if raw_val is None or isinstance(raw_val, bool):
                return None
            try:
                v = _eval_sf_scalar(raw_val, ev_gss, float("nan"))
                return v if math.isfinite(v) else None
            except ExprEvalError:
                return None

        num_u_raw = gss.node_params.get("num_unique_vx_vy", gss.attrs.get("num_unique_vx_vy"))
        num_u_v = _eval_opt_scalar(num_u_raw)
        num_u: int | None = int(round(num_u_v)) if num_u_v is not None else None

        tol_raw = gss.node_params.get("layers_tol", gss.attrs.get("layers_tol"))
        tol_v = _eval_opt_scalar(tol_raw)
        layers_tol = float(tol_v) if tol_v is not None else 1e-5

        navg_raw = gss.node_params.get("n_avg", gss.attrs.get("n_avg"))
        navg_v = _eval_opt_scalar(navg_raw)
        n_avg = int(round(navg_v)) if navg_v is not None else 1

        def _str_opt(k: str) -> str | None:
            v = gss.attrs.get(k)
            return str(v).strip() if isinstance(v, str) and v.strip() else None

        seed_val, seed_exp = _resolve_seed_for_node(phase_node, doc)

        return StackingSequenceSpec(
            n_sequences=n_seq,
            n_stacks_per_seq=n_stk,
            transitions=transitions,
            match_stats=match_stats,
            num_unique_vx_vy=num_u,
            layers_tol=layers_tol,
            n_avg=max(1, n_avg),
            save_sequences_path=_str_opt("save_sequences"),
            save_sequences_as_str_path=_str_opt("save_sequences_as_str"),
            save_sequences_as_strs_path=_str_opt("save_sequences_as_strs"),
            load_sequences_path=_str_opt("load_sequences"),
            seed=seed_val,
            seed_is_explicit=seed_exp,
            match_matrix=match_matrix,
        )

    @staticmethod
    def extract_explicit_stacks(phase_node: AstNode) -> tuple[ExplicitStackSpec, ...]:
        stacks: list[ExplicitStackSpec] = []
        for ch in phase_node.children:
            if isinstance(ch, DirectiveNode) and ch.keyword == "stack":
                lname = str(ch.name or (ch.args[0] if ch.args else "")).strip()
                sx = ch.node_params.get("sx", 0.0)
                sy = ch.node_params.get("sy", 0.0)
                sz = ch.node_params.get("sz", 0.0)
                gt = ch.attrs.get("generate_these")
                ga = ch.attrs.get("generate_name_append")
                stacks.append(
                    ExplicitStackSpec(
                        layer_name=lname,
                        sx=sx if isinstance(sx, ParamDef) else 0.0,
                        sy=sy if isinstance(sy, ParamDef) else 0.0,
                        sz=sz if isinstance(sz, ParamDef) else 0.0,
                        generate_these=gt,
                        generate_name_append=str(ga) if isinstance(ga, str) else None,
                    )
                )
        return tuple(stacks)

    @staticmethod
    def extract_smooth_spec(
        phase_node: AstNode,
        doc: InpDocument,
        eval_ctx: EvalContext,
    ) -> SmoothBroadeningSpec | None:
        idl_names: list[str] = []
        for n in (phase_node, phase_node.parent, doc.root):
            if n is None:
                continue
            for nm in n.attrs.get("hkl_I_d2Th_dL", ()) or ():
                if str(nm) not in idl_names:
                    idl_names.append(str(nm))

        del_raw = phase_node.node_params.get("del_approx", phase_node.attrs.get("del_approx"))
        del_val: float | None = None
        if del_raw is True:
            del_val = 1.0
        elif del_raw is not None and del_raw is not False:
            dv = _eval_sf_scalar(del_raw, eval_ctx, 0.0)
            if math.isfinite(dv) and dv > 0.0:
                del_val = float(dv)

        if not idl_names and del_val is None:
            return None
        return SmoothBroadeningSpec(idl_names=tuple(idl_names), del_approx=del_val)

    @staticmethod
    def expand_explicit_stack_sites(
        phase_node: AstNode,
        base_sites: Sequence[SiteModel],
        doc: InpDocument,
        eval_ctx: EvalContext,
    ) -> tuple[SiteModel, ...]:
        """Expand template `site ... layer <L>` sites across `stack <L>` directives."""
        stacks = StackingFaultEngine.extract_explicit_stacks(phase_node)
        if not stacks:
            return tuple(base_sites)

        site_nodes = [ch for ch in phase_node.children if isinstance(ch, SiteNode)]
        site_layers: list[str | None] = []
        if len(site_nodes) == len(base_sites):
            for sn in site_nodes:
                ly = sn.layer or sn.attrs.get("layer")
                site_layers.append(str(ly).strip() if ly is not None else None)
        else:
            sn_map = {sn.site_name: (sn.layer or sn.attrs.get("layer")) for sn in site_nodes}
            for sm in base_sites:
                ly = sn_map.get(sm.label)
                site_layers.append(str(ly).strip() if ly is not None else None)

        stacked_layer_names = {st.layer_name for st in stacks}
        expanded: list[SiteModel] = []

        # Keep sites that do not belong to any stacked layer
        for sm, ly in zip(base_sites, site_layers):
            if ly is None or ly not in stacked_layer_names:
                expanded.append(sm)

        # Expand each `stack` directive
        for st in stacks:
            sx = _eval_sf_scalar(st.sx, eval_ctx, 0.0)
            sy = _eval_sf_scalar(st.sy, eval_ctx, 0.0)
            sz = _eval_sf_scalar(st.sz, eval_ctx, 0.0)
            append_suffix = st.generate_name_append or ""
            for sm, ly in zip(base_sites, site_layers):
                if ly != st.layer_name:
                    continue
                new_label = f"{sm.label}{append_suffix}" if append_suffix else sm.label
                expanded.append(
                    SiteModel(
                        xyz=(float(sm.xyz[0]) + sx, float(sm.xyz[1]) + sy, float(sm.xyz[2]) + sz),
                        occupancies=sm.occupancies,
                        beq=sm.beq,
                        u6=sm.u6,
                        label=new_label,
                    )
                )
        return tuple(expanded)

    @staticmethod
    def generate_dummy_stack_sites(
        phase_node: AstNode,
        base_sites: Sequence[SiteModel],
        doc: InpDocument,
        eval_ctx: EvalContext,
    ) -> tuple[SiteModel, ...]:
        """Generate `occ=0, beq=0` dummy visualization sites for `stack ... generate_these`."""
        stacks = StackingFaultEngine.extract_explicit_stacks(phase_node)
        if not stacks:
            return ()

        site_nodes = [ch for ch in phase_node.children if isinstance(ch, SiteNode)]
        site_layers: list[str | None] = []
        if len(site_nodes) == len(base_sites):
            for sn in site_nodes:
                ly = sn.layer or sn.attrs.get("layer")
                site_layers.append(str(ly).strip() if ly is not None else None)
        else:
            sn_map = {sn.site_name: (sn.layer or sn.attrs.get("layer")) for sn in site_nodes}
            for sm in base_sites:
                ly = sn_map.get(sm.label)
                site_layers.append(str(ly).strip() if ly is not None else None)

        dummy_sites: list[SiteModel] = []
        for st in stacks:
            if st.generate_these is None or st.generate_these is False:
                continue
            pattern = "*" if st.generate_these is True else str(st.generate_these).strip()
            if not pattern:
                continue
            pat_tokens = [tok for tok in pattern.split() if tok]
            if not pat_tokens:
                continue
            sx = _eval_sf_scalar(st.sx, eval_ctx, 0.0)
            sy = _eval_sf_scalar(st.sy, eval_ctx, 0.0)
            sz = _eval_sf_scalar(st.sz, eval_ctx, 0.0)
            append_suffix = st.generate_name_append or ""
            for sm, ly in zip(base_sites, site_layers):
                if ly != st.layer_name:
                    continue
                if not any(match_site_pattern(sm.label, tok) for tok in pat_tokens):
                    continue
                new_label = f"{sm.label}{append_suffix}" if append_suffix else sm.label
                zero_occs = tuple((sp, 0.0) for sp, _ in sm.occupancies) if sm.occupancies else (("X", 0.0),)
                dummy_sites.append(
                    SiteModel(
                        xyz=(float(sm.xyz[0]) + sx, float(sm.xyz[1]) + sy, float(sm.xyz[2]) + sz),
                        occupancies=zero_occs,
                        beq=0.0,
                        u6=None,
                        label=new_label,
                    )
                )
        return tuple(dummy_sites)

    @staticmethod
    def phase_uses_refined_sf_params(
        spec: StackingSequenceSpec,
        doc: InpDocument,
        active_specs: Sequence[Any],
    ) -> bool:
        refined_ids = {int(sp.param_id) for sp in active_specs if getattr(sp, "param_id", None) is not None}
        refined_names = {str(sp.name) for sp in active_specs if getattr(sp, "name", None)}
        if not refined_ids and not refined_names:
            return False
        for tr in spec.transitions:
            if _param_depends_on_refined(tr.height_param, doc, refined_ids, refined_names):
                return True
            for tgt in tr.targets:
                if _param_depends_on_refined(tgt.prob_param, doc, refined_ids, refined_names):
                    return True
                if _param_depends_on_refined(tgt.a_add, doc, refined_ids, refined_names):
                    return True
                if _param_depends_on_refined(tgt.b_add, doc, refined_ids, refined_names):
                    return True
                if _param_depends_on_refined(tgt.z_add, doc, refined_ids, refined_names):
                    return True
        return False

    @staticmethod
    def _eval_markov_tables(
        spec: StackingSequenceSpec,
        eval_ctx: EvalContext,
    ) -> tuple[
        int,
        int,
        np.ndarray,
        np.ndarray,
        list[list[tuple[int, float, float, float, float, str | None]]],
        dict[str, int],
    ]:
        n_seq = int(round(_eval_sf_scalar(spec.n_sequences, eval_ctx, 1.0)))
        n_v = int(round(_eval_sf_scalar(spec.n_stacks_per_seq, eval_ctx, 1.0)))
        if n_seq <= 0:
            raise StackingFaultError(f"number_of_sequences must be > 0, got {n_seq}.")
        if n_v <= 0:
            raise StackingFaultError(f"number_of_stacks_per_sequence must be > 0, got {n_v}.")
        if not spec.transitions:
            raise StackingFaultError("generate_stack_sequences requires at least one transition.")

        id_to_idx = {tr.transition_id: i for i, tr in enumerate(spec.transitions)}
        k = len(spec.transitions)
        heights = np.empty(k, dtype=np.float64)
        p_mat = np.zeros((k, k), dtype=np.float64)
        edges: list[list[tuple[int, float, float, float, float, str | None]]] = [[] for _ in range(k)]

        for i, tr in enumerate(spec.transitions):
            h_v = _eval_sf_scalar(tr.height_param, eval_ctx, 1.0)
            if not math.isfinite(h_v) or h_v <= 0.0:
                raise StackingFaultError(f"Transition {tr.transition_id!r} height must be > 0, got {h_v!r}.")
            heights[i] = h_v
            if not tr.targets:
                raise StackingFaultError(f"Transition {tr.transition_id!r} has no 'to' targets.")

            raw_probs: list[float] = []
            for tgt in tr.targets:
                if tgt.to_transition not in id_to_idx:
                    raise StackingFaultError(
                        f"Transition {tr.transition_id!r} references unknown target transition {tgt.to_transition!r}."
                    )
                pv = _eval_sf_scalar(tgt.prob_param, eval_ctx, 0.0)
                if not math.isfinite(pv) or pv < 0.0:
                    raise StackingFaultError(
                        f"Transition probability from {tr.transition_id!r} to {tgt.to_transition!r} must be >= 0, got {pv!r}."
                    )
                raw_probs.append(pv)

            row_sum = float(sum(raw_probs))
            if row_sum <= 0.0:
                raise StackingFaultError(
                    f"Transition {tr.transition_id!r} probabilities sum to {row_sum} (must be > 0)."
                )
            for tgt, pv in zip(tr.targets, raw_probs):
                j = id_to_idx[tgt.to_transition]
                p_norm = pv / row_sum
                p_mat[i, j] += p_norm
                da = _eval_sf_scalar(tgt.a_add, eval_ctx, 0.0)
                db = _eval_sf_scalar(tgt.b_add, eval_ctx, 0.0)
                dz = _eval_sf_scalar(tgt.z_add, eval_ctx, 0.0)
                if tgt.ta is not None:
                    da = _eval_sf_scalar(tgt.ta, eval_ctx, da)
                if tgt.tb is not None:
                    db = _eval_sf_scalar(tgt.tb, eval_ctx, db)
                if tgt.tz is not None:
                    dz = _eval_sf_scalar(tgt.tz, eval_ctx, dz)
                cname = tgt.count_param.name if (tgt.count_param is not None and tgt.count_param.name) else None
                edges[i].append((j, p_norm, da, db, dz, cname))

        return n_seq, n_v, heights, p_mat, edges, id_to_idx

    @staticmethod
    def _eval_match_matrix(
        spec: StackingSequenceSpec,
        eval_ctx: EvalContext,
        n_seq: int,
        n_v: int,
        k: int,
    ) -> np.ndarray | None:
        if spec.match_matrix is None:
            return None
        if len(spec.match_matrix) != k * k:
            raise StackingFaultError(
                f"match_transition_matrix_stats expected {k * k} matrix entries for {k} transitions, got {len(spec.match_matrix)}."
            )
        vals = np.array([_eval_sf_scalar(v, eval_ctx, float("nan")) for v in spec.match_matrix], dtype=np.float64)
        if not np.all(np.isfinite(vals)) or np.any(vals < 0.0):
            raise StackingFaultError("match_transition_matrix_stats entries must be finite and >= 0.")
        m_mat = vals.reshape((k, k))
        expected_sum = float(n_seq * max(0, n_v - 1))
        actual_sum = float(np.sum(m_mat))
        if abs(actual_sum - expected_sum) > 1e-6 * max(1.0, expected_sum):
            raise StackingFaultError(
                f"match_transition_matrix_stats: sum of entries ({actual_sum:g}) must equal "
                f"num_sequences*(number_of_stacks_per_sequence-1) ({expected_sum:g})."
            )
        return m_mat

    @staticmethod
    def _load_sequences_file(
        spec: StackingSequenceSpec,
        eval_ctx: EvalContext,
        heights: np.ndarray,
        n_seq_hint: int,
        n_v_hint: int,
        base_dir: Path | None = None,
    ) -> tuple[
        float,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[tuple[str, str], int],
        dict[str, int],
    ]:
        assert spec.load_sequences_path is not None
        in_p = Path(spec.load_sequences_path)
        if not in_p.is_absolute() and base_dir is not None:
            in_p = base_dir / in_p
        if not in_p.is_file():
            raise StackingFaultError(f"load_sequences file does not exist: {in_p}")
        try:
            raw_txt = in_p.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise StackingFaultError(f"Cannot read load_sequences file {in_p}: {exc}") from exc

        cleaned = re.sub(r"/\*.*?\*/", " ", raw_txt, flags=re.S)
        cleaned = re.sub(r"'.*", "", cleaned)

        tr_by_id = {tr.transition_id: i for i, tr in enumerate(spec.transitions)}
        tr_by_layer: dict[str, int] = {}
        for i, tr in enumerate(spec.transitions):
            tr_by_layer.setdefault(tr.use_layer, i)

        def _eval_num_or_expr(tok: str) -> float:
            s = tok.strip()
            if s.startswith("="):
                from crystra.inp.parser import parse_inp

                eq_str = s if s.endswith(";") else (s + ";")
                doc_tmp = parse_inp(f"prm lsv {eq_str}")
                p0 = doc_tmp.params.all_params[0]
                if p0.expr is not None:
                    return float(p0.expr.eval_float(eval_ctx))
                return float(p0.initial_value)
            return float(s)

        blocks = re.findall(r"\{([^{}]*)\}", cleaned)
        if not blocks:
            blocks = [cleaned]

        parsed_blocks: list[list[tuple[int, float, float, float]]] = []
        for blk in blocks:
            toks = re.findall(r"=[^;]*;|\S+", blk)
            if not toks:
                continue
            if len(toks) % 4 != 0:
                raise StackingFaultError(
                    f"Invalid load_sequences block in {in_p}: expected groups of 4 tokens (layer sx sy sz)."
                )
            rows: list[tuple[int, float, float, float]] = []
            for idx_r in range(0, len(toks), 4):
                lname = toks[idx_r].strip().strip('"').strip("'")
                if lname in tr_by_id:
                    t_idx = tr_by_id[lname]
                elif lname in tr_by_layer:
                    t_idx = tr_by_layer[lname]
                else:
                    raise StackingFaultError(
                        f"load_sequences file {in_p} references unknown layer/transition {lname!r}."
                    )
                try:
                    sx_v = _eval_num_or_expr(toks[idx_r + 1])
                    sy_v = _eval_num_or_expr(toks[idx_r + 2])
                    sz_v = _eval_num_or_expr(toks[idx_r + 3])
                except Exception as exc:
                    raise StackingFaultError(
                        f"Invalid numeric/expression entry in load_sequences {in_p}: {exc}"
                    ) from exc
                rows.append((t_idx, sx_v, sy_v, sz_v))
            parsed_blocks.append(rows)

        if not parsed_blocks:
            raise StackingFaultError(f"load_sequences file {in_p} contains no sequence rows.")

        if len(parsed_blocks) == 1:
            flat_rows = parsed_blocks[0]
            if n_seq_hint > 0 and n_v_hint > 0 and len(flat_rows) == n_seq_hint * n_v_hint:
                n_seq_eff, n_v_eff = n_seq_hint, n_v_hint
            elif n_v_hint > 0 and len(flat_rows) % n_v_hint == 0:
                n_seq_eff, n_v_eff = len(flat_rows) // n_v_hint, n_v_hint
            else:
                n_seq_eff, n_v_eff = 1, len(flat_rows)
            seq_grid = [flat_rows[q * n_v_eff : (q + 1) * n_v_eff] for q in range(n_seq_eff)]
        else:
            n_v_eff = len(parsed_blocks[0])
            if any(len(b) != n_v_eff for b in parsed_blocks):
                raise StackingFaultError(
                    f"load_sequences file {in_p} has inconsistent sequence lengths across blocks."
                )
            n_seq_eff = len(parsed_blocks)
            seq_grid = parsed_blocks

        seq_layers = np.empty((n_seq_eff, n_v_eff), dtype=np.int64)
        seq_vx = np.empty((n_seq_eff, n_v_eff), dtype=np.float64)
        seq_vy = np.empty((n_seq_eff, n_v_eff), dtype=np.float64)
        sz_raw = np.empty((n_seq_eff, n_v_eff), dtype=np.float64)
        for q in range(n_seq_eff):
            for m in range(n_v_eff):
                ti, sx_v, sy_v, sz_v = seq_grid[q][m]
                seq_layers[q, m] = ti
                seq_vx[q, m] = sx_v % 1.0
                seq_vy[q, m] = sy_v % 1.0
                sz_raw[q, m] = sz_v

        gen_c = float(np.mean(np.sum(heights[seq_layers], axis=1))) if n_v_eff > 0 else 1.0
        if sz_raw.size > 0 and float(np.max(sz_raw)) >= 1.0:
            seq_sz = sz_raw / max(gen_c, 1e-12)
        else:
            seq_sz = sz_raw

        raw_counts: dict[tuple[int, int], int] = {}
        for q in range(n_seq_eff):
            for m in range(n_v_eff - 1):
                key_ij = (int(seq_layers[q, m]), int(seq_layers[q, m + 1]))
                raw_counts[key_ij] = raw_counts.get(key_ij, 0) + 1

        pair_counts: dict[tuple[str, str], int] = {}
        named_cnt: dict[str, int] = {}
        k = len(spec.transitions)
        for (i, j), cnt in raw_counts.items():
            pair_counts[(spec.transitions[i].transition_id, spec.transitions[j].transition_id)] = cnt
        for i, tr in enumerate(spec.transitions):
            if tr.count_param is not None and tr.count_param.name:
                named_cnt[tr.count_param.name] = sum(raw_counts.get((i, j), 0) for j in range(k))
            for tgt in tr.targets:
                if tgt.count_param is not None and tgt.count_param.name:
                    j_t = tr_by_id.get(tgt.to_transition)
                    c_t = raw_counts.get((i, j_t), 0) if j_t is not None else 0
                    named_cnt[tgt.count_param.name] = named_cnt.get(tgt.count_param.name, 0) + c_t

        return gen_c, seq_layers, seq_vx, seq_vy, seq_sz, pair_counts, named_cnt

    @staticmethod
    def compute_generated_c(
        spec: StackingSequenceSpec,
        eval_ctx: EvalContext,
        *,
        seed_override: int | None = None,
        is_refined_probs: bool = False,
        cache: dict[str, Any] | None = None,
        base_dir: Path | None = None,
    ) -> float:
        """Compute ensemble mean thickness `generated_c` cleanly."""
        if is_refined_probs:
            n_seq, n_v, heights, p_mat, _edges, _ = StackingFaultEngine._eval_markov_tables(spec, eval_ctx)
            pi = _solve_stationary_distribution(p_mat)
            return float(n_v * np.dot(pi, heights))

        if spec.n_avg > 1 and not spec.load_sequences_path:
            base_seed = _effective_mc_seed(spec, eval_ctx, seed_override)
            gen_c_acc = 0.0
            for avg_i in range(spec.n_avg):
                gc_i, *_ = StackingFaultEngine.generate_stack_sequences(
                    spec, eval_ctx, seed_override=base_seed + avg_i * 100003, cache=None, base_dir=base_dir
                )
                gen_c_acc += float(gc_i)
            return gen_c_acc / float(spec.n_avg)

        gen_c, *_ = StackingFaultEngine.generate_stack_sequences(
            spec, eval_ctx, seed_override=seed_override, cache=cache, base_dir=base_dir
        )
        return gen_c

    @staticmethod
    def generate_stack_sequences(
        spec: StackingSequenceSpec,
        eval_ctx: EvalContext,
        *,
        seed_override: int | None = None,
        cache: dict[str, Any] | None = None,
        base_dir: Path | None = None,
    ) -> tuple[
        float,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[tuple[str, str], int],
        dict[str, int],
    ]:
        """Generate stochastic Markov stacking sequences and transition counts."""
        n_seq, n_v, heights, p_mat, edges, _ = StackingFaultEngine._eval_markov_tables(spec, eval_ctx)
        k = len(spec.transitions)
        m_mat = StackingFaultEngine._eval_match_matrix(spec, eval_ctx, n_seq, n_v, k)

        if spec.load_sequences_path:
            load_key = ("load_seq", spec.load_sequences_path, str(base_dir or ""), tuple(float(x) for x in heights))
            if cache is not None and cache.get("seq_key") == load_key:
                return cache["seq_val"]
            res_load = StackingFaultEngine._load_sequences_file(
                spec, eval_ctx, heights, n_seq, n_v, base_dir=base_dir
            )
            if cache is not None:
                cache["seq_key"] = load_key
                cache["seq_val"] = res_load
            return res_load

        seed_val = _effective_mc_seed(spec, eval_ctx, seed_override)

        cache_key = (
            n_seq,
            n_v,
            seed_val,
            bool(spec.match_stats),
            tuple(float(x) for x in m_mat.ravel()) if m_mat is not None else None,
            tuple(float(x) for x in heights),
            tuple(tuple(ed) for ed in edges),
        )
        if cache is not None and cache.get("seq_key") == cache_key:
            return cache["seq_val"]

        k = len(spec.transitions)
        pi = _solve_stationary_distribution(p_mat)
        pi_cdf = np.cumsum(pi)
        pi_cdf[-1] = 1.0

        # Precompute per-state edge CDFs and attributes
        edge_cdfs: list[np.ndarray] = []
        edge_j: list[np.ndarray] = []
        edge_da: list[np.ndarray] = []
        edge_db: list[np.ndarray] = []
        edge_dz: list[np.ndarray] = []
        edge_cname: list[list[str | None]] = []
        cname_to_id: dict[str, int] = {}
        id_to_cname: list[str] = []
        for i in range(k):
            e_list = edges[i]
            probs = np.array([e[1] for e in e_list], dtype=np.float64)
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            edge_cdfs.append(cdf)
            edge_j.append(np.array([e[0] for e in e_list], dtype=np.int64))
            edge_da.append(np.array([e[2] for e in e_list], dtype=np.float64))
            edge_db.append(np.array([e[3] for e in e_list], dtype=np.float64))
            edge_dz.append(np.array([e[4] for e in e_list], dtype=np.float64))
            edge_cname.append([e[5] for e in e_list])
            for e in e_list:
                if e[5] is not None and e[5] not in cname_to_id:
                    cname_to_id[e[5]] = len(id_to_cname)
                    id_to_cname.append(e[5])

        max_deg = max(1, max(len(c) for c in edge_cdfs))
        edge_deg = np.zeros(k, dtype=np.int64)
        edge_cdfs_2d = np.ones((k, max_deg), dtype=np.float64)
        edge_j_2d = np.zeros((k, max_deg), dtype=np.int64)
        edge_da_2d = np.zeros((k, max_deg), dtype=np.float64)
        edge_db_2d = np.zeros((k, max_deg), dtype=np.float64)
        edge_dz_2d = np.zeros((k, max_deg), dtype=np.float64)
        edge_cid_2d = np.full((k, max_deg), -1, dtype=np.int64)
        for i in range(k):
            deg = len(edge_cdfs[i])
            edge_deg[i] = deg
            edge_cdfs_2d[i, :deg] = edge_cdfs[i]
            edge_j_2d[i, :deg] = edge_j[i]
            edge_da_2d[i, :deg] = edge_da[i]
            edge_db_2d[i, :deg] = edge_db[i]
            edge_dz_2d[i, :deg] = edge_dz[i]
            for d_i, cn in enumerate(edge_cname[i]):
                if cn is not None:
                    edge_cid_2d[i, d_i] = cname_to_id[cn]

        heights_arr = np.asarray(heights, dtype=np.float64)
        n_cnames = len(id_to_cname)

        def _draw_ensemble(rng_seed: int, stratified_init: bool) -> tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            dict[tuple[int, int], int],
            dict[str, int],
            float,
        ]:
            rng = np.random.default_rng(rng_seed)
            if stratified_init:
                init_counts = np.floor(pi * n_seq).astype(np.int64)
                rem = n_seq - int(np.sum(init_counts))
                if rem > 0:
                    fracs = pi * n_seq - init_counts
                    order = np.argsort(-fracs)
                    for idx_o in order[:rem]:
                        init_counts[idx_o] += 1
                init_states = np.repeat(np.arange(k, dtype=np.int64), init_counts)
                rng.shuffle(init_states)
            else:
                u0 = rng.random(n_seq)
                init_states = np.searchsorted(pi_cdf, u0, side="right")
                init_states = np.clip(init_states, 0, k - 1)

            u_steps = rng.random((n_seq, max(0, n_v - 1)))
            dom = get_native_domain()
            if dom is not None:
                seq_layers, seq_vx, seq_vy, seq_zcum, seq_tot_c, raw_counts_2d, cname_counts = (
                    dom.draw_ensemble_native(
                        np.ascontiguousarray(init_states, dtype=np.int64),
                        np.ascontiguousarray(u_steps, dtype=np.float64),
                        np.ascontiguousarray(edge_deg, dtype=np.int64),
                        np.ascontiguousarray(edge_cdfs_2d, dtype=np.float64),
                        np.ascontiguousarray(edge_j_2d, dtype=np.int64),
                        np.ascontiguousarray(edge_da_2d, dtype=np.float64),
                        np.ascontiguousarray(edge_db_2d, dtype=np.float64),
                        np.ascontiguousarray(edge_dz_2d, dtype=np.float64),
                        np.ascontiguousarray(edge_cid_2d, dtype=np.int64),
                        np.ascontiguousarray(heights_arr, dtype=np.float64),
                        int(k),
                        int(n_cnames),
                    )
                )
            else:
                draw_fn = (
                    _draw_ensemble_njit
                    if _has_numba_sf()
                    else getattr(_draw_ensemble_njit, "py_func", _draw_ensemble_njit)
                )
                seq_layers, seq_vx, seq_vy, seq_zcum, seq_tot_c, raw_counts_2d, cname_counts = (
                    draw_fn(
                        init_states,
                        u_steps,
                        edge_deg,
                        edge_cdfs_2d,
                        edge_j_2d,
                        edge_da_2d,
                        edge_db_2d,
                        edge_dz_2d,
                        edge_cid_2d,
                        heights_arr,
                        k,
                        n_cnames,
                    )
                )
            raw_counts: dict[tuple[int, int], int] = {}
            for i in range(k):
                for j in range(k):
                    c_ij = int(raw_counts_2d[i, j])
                    if c_ij > 0:
                        raw_counts[(i, j)] = c_ij
            named_cnt: dict[str, int] = {}
            for cid, c_nm in enumerate(id_to_cname):
                c_val = int(cname_counts[cid])
                if c_val > 0:
                    named_cnt[c_nm] = c_val

            total_trans = float(n_seq * max(1, n_v - 1))
            chi2 = 0.0
            for i in range(k):
                for j in range(k):
                    exp_c = float(m_mat[i, j]) if m_mat is not None else (total_trans * pi[i] * p_mat[i, j])
                    obs_c = float(raw_counts_2d[i, j])
                    chi2 += ((obs_c - exp_c) ** 2) / (exp_c + 1.0)
            return seq_layers, seq_vx, seq_vy, seq_zcum, seq_tot_c, raw_counts, named_cnt, chi2

        if spec.match_stats or m_mat is not None:
            best = None
            n_trials = 24 if m_mat is not None else 12
            for tr_i in range(n_trials):
                cand = _draw_ensemble(seed_val + tr_i * 997, stratified_init=True)
                if best is None or cand[-1] < best[-1]:
                    best = cand
            assert best is not None
            seq_layers, seq_vx, seq_vy, seq_zcum, _seq_tot_c, raw_counts, named_cnt, _ = best
        else:
            seq_layers, seq_vx, seq_vy, seq_zcum, _seq_tot_c, raw_counts, named_cnt, _ = _draw_ensemble(
                seed_val, stratified_init=False
            )

        gen_c = float(np.mean(
            seq_zcum[:, -1] + heights[seq_layers[:, -1]]
        )) if n_v > 0 else 1.0
        seq_sz = seq_zcum / max(gen_c, 1e-12)

        pair_counts: dict[tuple[str, str], int] = {}
        for (i, j), cnt in raw_counts.items():
            pair_counts[(spec.transitions[i].transition_id, spec.transitions[j].transition_id)] = cnt

        # Ensure all named counters are initialized (even if 0 occurrences)
        for i, tr in enumerate(spec.transitions):
            if tr.count_param is not None and tr.count_param.name:
                row_tot = sum(raw_counts.get((i, j), 0) for j in range(k))
                named_cnt.setdefault(tr.count_param.name, row_tot)
            for tgt in tr.targets:
                if tgt.count_param is not None and tgt.count_param.name:
                    named_cnt.setdefault(tgt.count_param.name, 0)

        res = (gen_c, seq_layers, seq_vx, seq_vy, seq_sz, pair_counts, named_cnt)
        if cache is not None:
            cache["seq_key"] = cache_key
            cache["seq_val"] = res
        return res

    @staticmethod
    def compute_stacking_f2(
        hkls: HklTable,
        cell: UnitCell,
        sg: SpaceGroup,
        layer_sites: Mapping[str, Sequence[SiteModel]],
        spec: StackingSequenceSpec,
        eval_ctx: EvalContext,
        data_reg: DataRegistry | None = None,
        *,
        phase_idx: int = 0,
        radiation: str = "xray",
        wavelength: float | None = None,
        no_f11: bool = False,
        is_refined_probs: bool = False,
        atom_overrides: Mapping[str, AtomAnomOverride | tuple[float | None, float | None, float | None]] | None = None,
        seed_override: int | None = None,
        cache: dict[str, Any] | None = None,
        base_dir: Path | None = None,
    ) -> tuple[np.ndarray, StackingFaultResult]:
        """Compute vectorized averaged $|F(\\mathbf{h})|^2$ for stochastic or smooth Markov stacking."""
        reg = data_reg if data_reg is not None else get_default_registry()
        n_seq, n_v, heights, p_mat, edges, _ = StackingFaultEngine._eval_markov_tables(spec, eval_ctx)
        k = len(spec.transitions)
        n_hkl = len(hkls)

        # Validate that every transition's use_layer exists
        for tr in spec.transitions:
            if tr.use_layer not in layer_sites or not layer_sites[tr.use_layer]:
                raise StackingFaultError(
                    f"Transition {tr.transition_id!r} references undefined or empty layer {tr.use_layer!r}."
                )

        # Precompute per-unique-layer structure factors F_layer(h) with bounded memoization
        unique_layers = sorted({tr.use_layer for tr in spec.transitions})
        f_plus_by_layer: dict[str, np.ndarray] = {}
        f_minus_by_layer: dict[str, np.ndarray] = {}
        has_imag_anom = False
        ly_sf_cache = getattr(StackingFaultEngine, "_layer_sf_cache", None)
        if ly_sf_cache is None:
            ly_sf_cache = {}
            StackingFaultEngine._layer_sf_cache = ly_sf_cache  # type: ignore[attr-defined]
        ov_key = (
            tuple(
                (
                    k_ov,
                    (v_ov.f1, v_ov.f11, v_ov.a, v_ov.b, v_ov.c)
                    if hasattr(v_ov, "f1")
                    else tuple(v_ov)
                    if isinstance(v_ov, (list, tuple))
                    else v_ov,
                )
                for k_ov, v_ov in sorted(atom_overrides.items())
            )
            if atom_overrides
            else None
        )
        cell_key = (
            float(cell.a),
            float(cell.b),
            float(cell.c),
            float(cell.al),
            float(cell.be),
            float(cell.ga),
        )

        _hkl_sig_cache = getattr(StackingFaultEngine, "_sf_hkl_sig_cache", None)
        if _hkl_sig_cache is None:
            _hkl_sig_cache = {}
            setattr(StackingFaultEngine, "_sf_hkl_sig_cache", _hkl_sig_cache)
        _hkl_id_k = (id(hkls.h), id(hkls.k), id(hkls.l), bool(hkls.merge_friedel))
        _hkl_sig_ent = _hkl_sig_cache.get(_hkl_id_k)
        _hkl_content_sig = None
        if (
            _hkl_sig_ent is not None
            and _hkl_sig_ent[0]() is hkls.h
            and _hkl_sig_ent[1]() is hkls.k
            and _hkl_sig_ent[2]() is hkls.l
        ):
            _hkl_content_sig = _hkl_sig_ent[3]
        if _hkl_content_sig is None:
            import hashlib as _hl_sf
            import weakref as _wr_sf
            _hh = _hl_sf.blake2b(digest_size=16)
            _hh.update(memoryview(np.ascontiguousarray(hkls.h)))
            _hh.update(memoryview(np.ascontiguousarray(hkls.k)))
            _hh.update(memoryview(np.ascontiguousarray(hkls.l)))
            _hkl_content_sig = (int(len(hkls)), _hh.digest(), bool(hkls.merge_friedel))
            try:
                if len(_hkl_sig_cache) > 128:
                    _hkl_sig_cache.clear()
                _hkl_sig_cache[_hkl_id_k] = (
                    _wr_sf.ref(hkls.h),
                    _wr_sf.ref(hkls.k),
                    _wr_sf.ref(hkls.l),
                    _hkl_content_sig,
                )
            except TypeError:
                pass
        for ly in unique_layers:
            ly_sites = layer_sites[ly]
            ly_key = (
                _hkl_content_sig,
                int(len(hkls)),
                tuple(
                    (
                        s.label,
                        s.xyz,
                        s.occupancies,
                        s.beq,
                        s.u6,
                    )
                    for s in ly_sites
                ),
                cell_key,
                id(sg),
                radiation,
                float(wavelength) if wavelength is not None else None,
                bool(no_f11),
                ov_key,
            )
            cached_ly = ly_sf_cache.get(ly_key)
            if cached_ly is None:
                sf_ly = compute_structure_factors(
                    hkls,
                    ly_sites,
                    cell,
                    sg,
                    radiation=radiation,
                    wavelength=wavelength,
                    data_reg=reg,
                    no_f11=no_f11,
                    atom_overrides=atom_overrides,
                )
                fp_arr = sf_ly.F_real + 1j * sf_ly.F_imag
                fm_arr = (sf_ly.A01 + sf_ly.B11) + 1j * (sf_ly.A11 - sf_ly.B01)
                ly_anom = bool(not no_f11 and (np.any(sf_ly.A11 != 0.0) or np.any(sf_ly.B11 != 0.0)))
                cached_ly = (fp_arr, fm_arr, ly_anom)
                if len(ly_sf_cache) >= 128:
                    ly_sf_cache.pop(next(iter(ly_sf_cache)))
                ly_sf_cache[ly_key] = cached_ly
            fp_arr, fm_arr, ly_anom = cached_ly
            f_plus_by_layer[ly] = fp_arr
            f_minus_by_layer[ly] = fm_arr
            if ly_anom:
                has_imag_anom = True

        h_arr = np.asarray(hkls.h, dtype=np.float64)
        k_arr = np.asarray(hkls.k, dtype=np.float64)
        l_arr = np.asarray(hkls.l, dtype=np.int64)
        need_friedel_avg = bool(hkls.merge_friedel and has_imag_anom)
        _sf_f2_ckey: tuple[Any, ...] | None = None
        if (
            cache is not None
            and not spec.load_sequences_path
            and not spec.match_stats
        ):
            _p_mat_sig = np.ascontiguousarray(p_mat, dtype=np.float64).tobytes() if is_refined_probs else None
            _mc_seed_k = None if is_refined_probs else int(_effective_mc_seed(spec, eval_ctx, seed_override))
            _sf_f2_ckey = (
                int(phase_idx),
                _hkl_content_sig,
                int(n_hkl),
                int(n_seq),
                int(n_v),
                int(spec.n_avg),
                bool(need_friedel_avg),
                bool(is_refined_probs),
                _p_mat_sig,
                _mc_seed_k,
                tuple(float(hv) for hv in heights),
                tuple(
                    tuple((int(j), float(pn), float(da), float(db), float(dz), cn) for j, pn, da, db, dz, cn in erow)
                    for erow in edges
                ),
                tuple((ly, id(f_plus_by_layer[ly]), id(f_minus_by_layer[ly])) for ly in unique_layers),
            )
            _sf_f2_lru = cache.get("_sf_f2_lru")
            if _sf_f2_lru is not None:
                _sf_f2_hit = _sf_f2_lru.get(_sf_f2_ckey)
                if _sf_f2_hit is not None:
                    _sf_f2_lru.move_to_end(_sf_f2_ckey)
                    return _sf_f2_hit[0].copy(), _sf_f2_hit[1]

        if is_refined_probs:
            # Smooth O(log Nv) transfer-matrix expectation
            pi = _solve_stationary_distribution(p_mat)
            gen_c = float(n_v * np.dot(pi, heights))

            f_states_p = np.ascontiguousarray(
                np.stack([f_plus_by_layer[tr.use_layer] for tr in spec.transitions], axis=1),
                dtype=np.complex128,
            )  # (N_hkl, K)
            l_f = np.ascontiguousarray(l_arr, dtype=np.float64)
            dom = get_native_domain()
            if dom is not None:
                f_states_m = (
                    np.ascontiguousarray(
                        np.stack([f_minus_by_layer[tr.use_layer] for tr in spec.transitions], axis=1),
                        dtype=np.complex128,
                    )
                    if need_friedel_avg
                    else None
                )
                edge_offsets = np.zeros(k + 1, dtype=np.int32)
                e_dst_l: list[int] = []
                e_p_l: list[float] = []
                e_da_l: list[float] = []
                e_db_l: list[float] = []
                e_dz_l: list[float] = []
                for i in range(k):
                    for j, p_norm, da, db, dz, _cn in edges[i]:
                        e_dst_l.append(int(j))
                        e_p_l.append(float(p_norm))
                        e_da_l.append(float(da))
                        e_db_l.append(float(db))
                        e_dz_l.append(float(dz))
                    edge_offsets[i + 1] = len(e_dst_l)
                if hasattr(dom, "compute_stacking_smat_native") and hasattr(dom, "contract_stacking_f2_native"):
                    from collections import OrderedDict as _SfOrdDict

                    smat_params_key = (
                        int(n_hkl),
                        int(n_v),
                        round(float(gen_c), 12),
                        tuple(round(float(hv), 12) for hv in heights),
                        tuple(e_dst_l),
                        tuple(round(v, 14) for v in e_p_l),
                        tuple(round(v, 14) for v in e_da_l),
                        tuple(round(v, 14) for v in e_db_l),
                        tuple(round(v, 14) for v in e_dz_l),
                    )
                    smat_key = (id(hkls),) + smat_params_key
                    s_mat_cached = cache.get("smat_val") if (cache is not None and cache.get("smat_key") == smat_key) else None
                    if s_mat_cached is None:
                        smat_lru = getattr(StackingFaultEngine, "_smat_lru", None)
                        if smat_lru is None:
                            smat_lru = _SfOrdDict()
                            setattr(StackingFaultEngine, "_smat_lru", smat_lru)
                        _lru_hit = smat_lru.get(smat_params_key)
                        if _lru_hit is not None:
                            _ch_h, _ch_k, _ch_l, _ch_smat = _lru_hit
                            if np.array_equal(_ch_h, h_arr) and np.array_equal(_ch_k, k_arr) and np.array_equal(_ch_l, l_f):
                                s_mat_cached = _ch_smat
                                smat_lru.move_to_end(smat_params_key)
                    if s_mat_cached is None:
                        s_mat_cached = dom.compute_stacking_smat_native(
                            np.ascontiguousarray(h_arr, dtype=np.float64),
                            np.ascontiguousarray(k_arr, dtype=np.float64),
                            l_f,
                            np.ascontiguousarray(heights, dtype=np.float64),
                            float(gen_c),
                            int(n_v),
                            edge_offsets,
                            np.asarray(e_dst_l, dtype=np.int32),
                            np.asarray(e_p_l, dtype=np.float64),
                            np.asarray(e_da_l, dtype=np.float64),
                            np.asarray(e_db_l, dtype=np.float64),
                            np.asarray(e_dz_l, dtype=np.float64),
                        )
                        if cache is not None:
                            cache["smat_key"] = smat_key
                            cache["smat_val"] = s_mat_cached
                        smat_lru = getattr(StackingFaultEngine, "_smat_lru", None)
                        if smat_lru is None:
                            smat_lru = _SfOrdDict()
                            setattr(StackingFaultEngine, "_smat_lru", smat_lru)
                        smat_lru[smat_params_key] = (
                            np.array(h_arr, copy=True),
                            np.array(k_arr, copy=True),
                            np.array(l_f, copy=True),
                            s_mat_cached,
                        )
                        if len(smat_lru) > 4:
                            smat_lru.popitem(last=False)
                    f2 = dom.contract_stacking_f2_native(
                        s_mat_cached,
                        f_states_p,
                        f_states_m,
                        np.ascontiguousarray(pi, dtype=np.float64),
                        int(n_v),
                    )
                else:
                    f2 = dom.compute_stacking_f2_native(
                        np.ascontiguousarray(h_arr, dtype=np.float64),
                        np.ascontiguousarray(k_arr, dtype=np.float64),
                        l_f,
                        f_states_p,
                        f_states_m,
                        np.ascontiguousarray(pi, dtype=np.float64),
                        np.ascontiguousarray(heights, dtype=np.float64),
                        float(gen_c),
                        int(n_v),
                        edge_offsets,
                        np.asarray(e_dst_l, dtype=np.int32),
                        np.asarray(e_p_l, dtype=np.float64),
                        np.asarray(e_da_l, dtype=np.float64),
                        np.asarray(e_db_l, dtype=np.float64),
                        np.asarray(e_dz_l, dtype=np.float64),
                    )
            else:
                t_mat = np.zeros((n_hkl, k, k), dtype=np.complex128)
                for i in range(k):
                    dz_base = heights[i] / max(gen_c, 1e-12)
                    for j, p_norm, da, db, dz, _cn in edges[i]:
                        ph = (2.0 * math.pi) * (h_arr * da + k_arr * db + l_f * (dz_base + dz / max(gen_c, 1e-12)))
                        t_mat[:, i, j] += p_norm * np.exp(1j * ph)

                def _eval_tm_f2(f_st: np.ndarray, t_m: np.ndarray) -> np.ndarray:
                    eye = np.broadcast_to(np.eye(k, dtype=np.complex128), (n_hkl, k, k)).copy()
                    p_cur = eye.copy()
                    a_cur = np.zeros_like(t_m)
                    b_cur = np.zeros_like(t_m)
                    cur_n = 0
                    for bit in bin(n_v)[2:]:
                        if cur_n > 0:
                            b_cur = b_cur + float(cur_n) * a_cur + np.einsum("nij,njk->nik", p_cur, b_cur)
                            a_cur = a_cur + np.einsum("nij,njk->nik", p_cur, a_cur)
                            p_cur = np.einsum("nij,njk->nik", p_cur, p_cur)
                            cur_n *= 2
                        if bit == "1":
                            b_cur = b_cur + a_cur + p_cur
                            a_cur = a_cur + p_cur
                            p_cur = np.einsum("nij,njk->nik", p_cur, t_m)
                            cur_n += 1
                    s_mat = b_cur - float(n_v) * eye
                    diag_term = float(n_v) * np.sum(pi[None, :] * (np.abs(f_st) ** 2), axis=1)
                    weighted_f = pi[None, :] * np.conj(f_st)  # (N_hkl, K)
                    off_term = 2.0 * np.real(np.einsum("ni,nij,nj->n", weighted_f, s_mat, f_st))
                    raw_f2 = diag_term + off_term
                    rel_floor = max(1e-11, 1e-13 * float(max(n_v, 1)))
                    noise_floor = rel_floor * np.maximum(diag_term, 0.0)
                    return np.where(raw_f2 > noise_floor, raw_f2, 0.0)

                f2 = _eval_tm_f2(f_states_p, t_mat)
                if need_friedel_avg:
                    f_states_m = np.stack([f_minus_by_layer[tr.use_layer] for tr in spec.transitions], axis=1)
                    f2_m = _eval_tm_f2(f_states_m, np.conj(t_mat))
                    f2 = 0.5 * (f2 + f2_m)

            total_trans = float(n_seq * max(1, n_v - 1))
            pair_counts: dict[tuple[str, str], int] = {}
            named_cnt: dict[str, int] = {}
            for i, tr in enumerate(spec.transitions):
                row_cnt = 0
                for j, p_norm, _da, _db, _dz, cname in edges[i]:
                    cnt_i = int(round(total_trans * pi[i] * p_norm))
                    row_cnt += cnt_i
                    key = (tr.transition_id, spec.transitions[j].transition_id)
                    pair_counts[key] = pair_counts.get(key, 0) + cnt_i
                    if cname is not None:
                        named_cnt[cname] = named_cnt.get(cname, 0) + cnt_i
                if tr.count_param is not None and tr.count_param.name:
                    named_cnt[tr.count_param.name] = named_cnt.get(tr.count_param.name, 0) + row_cnt

            sf_res = StackingFaultResult(
                phase_idx=phase_idx,
                generated_c=gen_c,
                n_sequences=n_seq,
                n_stacks_per_seq=n_v,
                transition_counts=pair_counts,
                named_counts=named_cnt,
                unique_vx_vy_count=k,
                used_smooth_transfer_matrix=True,
            )
            if _sf_f2_ckey is not None and cache is not None:
                from collections import OrderedDict as _OrdF2
                _sf_f2_lru = cache.get("_sf_f2_lru")
                if _sf_f2_lru is None:
                    _sf_f2_lru = _OrdF2()
                    cache["_sf_f2_lru"] = _sf_f2_lru
                _sf_f2_lru[_sf_f2_ckey] = (f2.copy(), sf_res)
                if len(_sf_f2_lru) > 6:
                    _sf_f2_lru.popitem(last=False)
            return f2, sf_res

        # Fixed-probability stochastic Markov + sequence-correlation matrix C_{uv}(l)
        f_tr_p = np.stack([f_plus_by_layer[tr.use_layer] for tr in spec.transitions], axis=1)  # (N_hkl, K)
        f_tr_m = (
            np.stack([f_minus_by_layer[tr.use_layer] for tr in spec.transitions], axis=1)
            if need_friedel_avg
            else None
        )
        _lu_lru = cache.get("_l_unique_lru") if cache is not None else None
        _lu_hit = _lu_lru.get(_hkl_content_sig) if _lu_lru is not None else None
        if _lu_hit is not None:
            _lu_lru.move_to_end(_hkl_content_sig)
            l_unique, l_inv, _l_uniq_key = _lu_hit
        else:
            l_unique, l_inv = np.unique(l_arr, return_inverse=True)
            _l_uniq_key = l_unique.tobytes()
            if cache is not None:
                from collections import OrderedDict as _OrdLu
                if _lu_lru is None:
                    _lu_lru = _OrdLu()
                    cache["_l_unique_lru"] = _lu_lru
                _lu_lru[_hkl_content_sig] = (l_unique, l_inv, _l_uniq_key)
                if len(_lu_lru) > 6:
                    _lu_lru.popitem(last=False)
        tol = min(0.5, max(1e-7, float(spec.layers_tol)))
        mod_n = max(2, int(round(1.0 / tol)))
        m_mat_mc = StackingFaultEngine._eval_match_matrix(spec, eval_ctx, n_seq, n_v, k)
        _heights_tup = tuple(float(x) for x in heights)
        _edges_tup = tuple(tuple(ed) for ed in edges)
        _all_dz_zero_shared = all(abs(float(e[4])) <= 1e-14 for row in edges for e in row)
        _heights_arr = np.asarray(heights, dtype=np.float64)
        _h0_shared = float(_heights_arr[0]) if _heights_arr.size > 0 else 0.0
        if _all_dz_zero_shared and abs(_h0_shared) > 1e-12:
            if all(abs(float(x) - _h0_shared) <= 1e-14 * max(1.0, abs(_h0_shared)) for x in _heights_arr):
                _h_rel_shared: tuple[float, ...] | None = (1.0,) * int(_heights_arr.size)
            else:
                _h_rel_shared = tuple(round(float(x) / _h0_shared, 12) for x in _heights_arr)
        else:
            _h_rel_shared = None

        def _eval_mc_single(
            draw_seed: int | None,
            draw_cache: dict[str, Any] | None,
        ) -> tuple[
            np.ndarray,
            float,
            int,
            int,
            dict[tuple[str, str], int],
            dict[str, int],
            int,
        ]:
            dom = get_native_domain()
            seed_val = _effective_mc_seed(spec, eval_ctx, draw_seed)
            seq_key_cand = (
                n_seq,
                n_v,
                seed_val,
                bool(spec.match_stats),
                None,
                _heights_tup,
                _edges_tup,
            )
            used_fused_native = False
            _mc_corr_lru = getattr(StackingFaultEngine, "_mc_corr_lru", None)
            if _mc_corr_lru is None:
                from collections import OrderedDict as _McOrdDict
                _mc_corr_lru = _McOrdDict()
                setattr(StackingFaultEngine, "_mc_corr_lru", _mc_corr_lru)
            _mc_full_key = (seq_key_cand, _l_uniq_key, tol, mod_n)
            _mc_no_h_lru = getattr(StackingFaultEngine, "_mc_no_h_lru", None)
            if _mc_no_h_lru is None:
                from collections import OrderedDict as _McNoHDict
                _mc_no_h_lru = _McNoHDict()
                setattr(StackingFaultEngine, "_mc_no_h_lru", _mc_no_h_lru)
            if _h_rel_shared is not None:
                _seq_key_no_h = (n_seq, n_v, seed_val, bool(spec.match_stats), None, _h_rel_shared, _edges_tup)
                _mc_no_h_key = (_seq_key_no_h, _l_uniq_key, tol, mod_n)
            else:
                _mc_no_h_key = None
            _mc_seq_lru = getattr(StackingFaultEngine, "_mc_seq_lru", None)
            if _mc_seq_lru is None:
                from collections import OrderedDict as _McSeqDict
                _mc_seq_lru = _McSeqDict()
                setattr(StackingFaultEngine, "_mc_seq_lru", _mc_seq_lru)
            _mc_seq_no_h_lru = getattr(StackingFaultEngine, "_mc_seq_no_h_lru", None)
            if _mc_seq_no_h_lru is None:
                from collections import OrderedDict as _McSeqNoHDict
                _mc_seq_no_h_lru = _McSeqNoHDict()
                setattr(StackingFaultEngine, "_mc_seq_no_h_lru", _mc_seq_no_h_lru)
            _mc_seq_draw_lru = getattr(StackingFaultEngine, "_mc_seq_draw_lru", None)
            if _mc_seq_draw_lru is None:
                from collections import OrderedDict as _McSeqDrawDict
                _mc_seq_draw_lru = _McSeqDrawDict()
                setattr(StackingFaultEngine, "_mc_seq_draw_lru", _mc_seq_draw_lru)
            _seq_u_key = (seq_key_cand, tol, mod_n)
            _seq_u_no_h_key = (_seq_key_no_h, tol, mod_n) if _mc_no_h_key is not None else None
            _seq_draw_key = (
                (n_seq, n_v, seed_val, _edges_tup, tol, mod_n)
                if (_all_dz_zero_shared and not spec.load_sequences_path and not spec.match_stats and m_mat_mc is None)
                else None
            )
            _dc_has_all = (
                draw_cache is not None
                and draw_cache.get("seq_key") == seq_key_cand
                and draw_cache.get("u_key") == _seq_u_key
                and draw_cache.get("corr_key") == (seq_key_cand, _l_uniq_key)
            )
            def _resolve_inc_cmat(_seq_entry: list[Any], _no_h: bool) -> np.ndarray:
                _prev_l = _seq_entry[14]
                _prev_c = _seq_entry[15]
                _l_req = np.ascontiguousarray(l_unique, dtype=np.int64)
                _n_lu = _l_req.size
                _ins = np.searchsorted(_prev_l, _l_req)
                _hit_mask = _ins < _prev_l.size
                if np.any(_hit_mask):
                    _hit_mask[_hit_mask] &= (_prev_l[_ins[_hit_mask]] == _l_req[_hit_mask])
                _miss_mask = ~_hit_mask
                if not np.any(_miss_mask):
                    return np.ascontiguousarray(_prev_c[_ins], dtype=np.complex128)
                _u_cnt_e = int(_seq_entry[9])
                _u_grid_e = _seq_entry[10]
                _s_sz_e = _seq_entry[4]
                if _u_grid_e is None:
                    _s_ly_e = _seq_entry[1]
                    _s_vx_e = _seq_entry[2]
                    _s_vy_e = _seq_entry[3]
                    _qx = np.mod(np.round(_s_vx_e / tol).astype(np.int64), mod_n)
                    _qy = np.mod(np.round(_s_vy_e / tol).astype(np.int64), mod_n)
                    _st_t = np.stack((_s_ly_e.ravel(), _qx.ravel(), _qy.ravel()), axis=1)
                    _ur, _is = np.unique(_st_t, axis=0, return_inverse=True)
                    _u_cnt_e = int(_ur.shape[0])
                    _u_grid_e = _is.reshape(int(_seq_entry[7]), int(_seq_entry[8]))
                    _seq_entry[9] = _u_cnt_e
                    _seq_entry[10] = _u_grid_e
                    _seq_entry[11] = _ur[:, 0].astype(np.int64)
                    _seq_entry[12] = _ur[:, 1].astype(np.float64) * tol
                    _seq_entry[13] = _ur[:, 2].astype(np.float64) * tol
                _n_v_e = int(_seq_entry[8])
                _uni_sz = np.arange(_n_v_e, dtype=np.float64) / float(max(_n_v_e, 1))
                _is_uni = bool(_n_v_e > 0 and np.allclose(_s_sz_e, _uni_sz[None, :], atol=1e-11))
                _miss_l = np.ascontiguousarray(_l_req[_miss_mask], dtype=np.int64)
                _miss_c = dom.compute_sf_corr_native(
                    _miss_l,
                    np.ascontiguousarray(_s_sz_e, dtype=np.float64),
                    np.ascontiguousarray(_u_grid_e, dtype=np.int64),
                    int(_u_cnt_e),
                    bool(_is_uni),
                )
                _out_c = np.empty((_n_lu, _u_cnt_e, _u_cnt_e), dtype=np.complex128)
                if np.any(_hit_mask):
                    _out_c[_hit_mask] = _prev_c[_ins[_hit_mask]]
                _out_c[_miss_mask] = _miss_c
                _all_l = np.concatenate((_prev_l, _miss_l))
                _all_c = np.concatenate((_prev_c, _miss_c), axis=0)
                _ord_all = np.argsort(_all_l, kind="mergesort")
                _seq_entry[14] = np.ascontiguousarray(_all_l[_ord_all], dtype=np.int64)
                _seq_entry[15] = np.ascontiguousarray(_all_c[_ord_all], dtype=np.complex128)
                return _out_c

            if not _dc_has_all and _mc_full_key in _mc_corr_lru:
                _mc_hit = _mc_corr_lru[_mc_full_key]
                _mc_corr_lru.move_to_end(_mc_full_key)
                (
                    gen_c_d,
                    seq_layers,
                    seq_vx,
                    seq_vy,
                    seq_sz,
                    pair_counts_d,
                    named_cnt_d,
                    n_seq_d,
                    n_v_d,
                    u_count_d,
                    u_layer_idx,
                    u_vx,
                    u_vy,
                    c_mat,
                ) = _mc_hit
                if draw_cache is not None:
                    draw_cache["seq_key"] = seq_key_cand
                    draw_cache["seq_val"] = (gen_c_d, seq_layers, seq_vx, seq_vy, seq_sz, pair_counts_d, named_cnt_d)
                    draw_cache["u_key"] = _seq_u_key
                    draw_cache["u_val"] = (u_count_d, None, u_layer_idx, u_vx, u_vy)
                    draw_cache["corr_key"] = (seq_key_cand, _mc_full_key[1])
                    draw_cache["corr_mat"] = c_mat
                    draw_cache["corr_l_map_key"] = _seq_u_key
                    draw_cache["corr_l_arr"] = np.ascontiguousarray(l_unique, dtype=np.int64)
                    draw_cache["corr_c_arr"] = c_mat
                used_fused_native = True
            elif _mc_no_h_key is not None and not _dc_has_all and _mc_no_h_key in _mc_no_h_lru:
                _nh_hit = _mc_no_h_lru[_mc_no_h_key]
                _mc_no_h_lru.move_to_end(_mc_no_h_key)
                (
                    _layer_cnts,
                    seq_layers,
                    seq_vx,
                    seq_vy,
                    seq_sz,
                    pair_counts_d,
                    named_cnt_d,
                    n_seq_d,
                    n_v_d,
                    u_count_d,
                    u_layer_idx,
                    u_vx,
                    u_vy,
                    c_mat,
                ) = _nh_hit
                gen_c_d = float(np.dot(_layer_cnts, _heights_arr)) / float(max(1, n_seq))
                if draw_cache is not None:
                    draw_cache["seq_key"] = seq_key_cand
                    draw_cache["seq_val"] = (gen_c_d, seq_layers, seq_vx, seq_vy, seq_sz, pair_counts_d, named_cnt_d)
                    draw_cache["u_key"] = _seq_u_key
                    draw_cache["u_val"] = (u_count_d, None, u_layer_idx, u_vx, u_vy)
                    draw_cache["corr_key"] = (seq_key_cand, _mc_full_key[1])
                    draw_cache["corr_mat"] = c_mat
                    draw_cache["corr_l_map_key"] = _seq_u_key
                    draw_cache["corr_l_arr"] = np.ascontiguousarray(l_unique, dtype=np.int64)
                    draw_cache["corr_c_arr"] = c_mat
                used_fused_native = True
            elif dom is not None and not _dc_has_all and _seq_u_key in _mc_seq_lru:
                _se = _mc_seq_lru[_seq_u_key]
                _mc_seq_lru.move_to_end(_seq_u_key)
                c_mat = _resolve_inc_cmat(_se, False)
                (
                    gen_c_d,
                    seq_layers,
                    seq_vx,
                    seq_vy,
                    seq_sz,
                    pair_counts_d,
                    named_cnt_d,
                    n_seq_d,
                    n_v_d,
                    u_count_d,
                    _ug_se,
                    u_layer_idx,
                    u_vx,
                    u_vy,
                    _l_se,
                    _c_se,
                ) = _se
                if draw_cache is not None:
                    draw_cache["seq_key"] = seq_key_cand
                    draw_cache["seq_val"] = (gen_c_d, seq_layers, seq_vx, seq_vy, seq_sz, pair_counts_d, named_cnt_d)
                    draw_cache["u_key"] = _seq_u_key
                    draw_cache["u_val"] = (u_count_d, _ug_se, u_layer_idx, u_vx, u_vy)
                    draw_cache["corr_key"] = (seq_key_cand, _mc_full_key[1])
                    draw_cache["corr_mat"] = c_mat
                    draw_cache["corr_l_map_key"] = _seq_u_key
                    draw_cache["corr_l_arr"] = _l_se
                    draw_cache["corr_c_arr"] = _c_se
                used_fused_native = True
            elif dom is not None and _seq_u_no_h_key is not None and not _dc_has_all and _seq_u_no_h_key in _mc_seq_no_h_lru:
                _se = _mc_seq_no_h_lru[_seq_u_no_h_key]
                _mc_seq_no_h_lru.move_to_end(_seq_u_no_h_key)
                c_mat = _resolve_inc_cmat(_se, True)
                (
                    _layer_cnts,
                    seq_layers,
                    seq_vx,
                    seq_vy,
                    seq_sz,
                    pair_counts_d,
                    named_cnt_d,
                    n_seq_d,
                    n_v_d,
                    u_count_d,
                    _ug_se,
                    u_layer_idx,
                    u_vx,
                    u_vy,
                    _l_se,
                    _c_se,
                ) = _se
                gen_c_d = float(np.dot(_layer_cnts, _heights_arr)) / float(max(1, n_seq))
                if draw_cache is not None:
                    draw_cache["seq_key"] = seq_key_cand
                    draw_cache["seq_val"] = (gen_c_d, seq_layers, seq_vx, seq_vy, seq_sz, pair_counts_d, named_cnt_d)
                    draw_cache["u_key"] = _seq_u_key
                    draw_cache["u_val"] = (u_count_d, _ug_se, u_layer_idx, u_vx, u_vy)
                    draw_cache["corr_key"] = (seq_key_cand, _mc_full_key[1])
                    draw_cache["corr_mat"] = c_mat
                    draw_cache["corr_l_map_key"] = _seq_u_key
                    draw_cache["corr_l_arr"] = _l_se
                    draw_cache["corr_c_arr"] = _c_se
                used_fused_native = True
            elif (
                dom is not None
                and not _dc_has_all
                and draw_cache is not None
                and draw_cache.get("seq_key") == seq_key_cand
                and draw_cache.get("corr_l_map_key") == _seq_u_key
                and "seq_val" in draw_cache
                and "u_val" in draw_cache
                and "corr_l_arr" in draw_cache
                and "corr_c_arr" in draw_cache
            ):
                gen_c_d, seq_layers, seq_vx, seq_vy, seq_sz, pair_counts_d, named_cnt_d = draw_cache["seq_val"]
                n_seq_d, n_v_d = seq_layers.shape
                u_count_d, _ug_dc, u_layer_idx, u_vx, u_vy = draw_cache["u_val"]
                _dc_entry = [
                    gen_c_d,
                    seq_layers,
                    seq_vx,
                    seq_vy,
                    seq_sz,
                    pair_counts_d,
                    named_cnt_d,
                    n_seq_d,
                    n_v_d,
                    u_count_d,
                    _ug_dc,
                    u_layer_idx,
                    u_vx,
                    u_vy,
                    draw_cache["corr_l_arr"],
                    draw_cache["corr_c_arr"],
                ]
                c_mat = _resolve_inc_cmat(_dc_entry, False)
                u_count_d = int(_dc_entry[9])
                _ug_dc = _dc_entry[10]
                u_layer_idx = _dc_entry[11]
                u_vx = _dc_entry[12]
                u_vy = _dc_entry[13]
                draw_cache["u_key"] = _seq_u_key
                draw_cache["u_val"] = (u_count_d, _ug_dc, u_layer_idx, u_vx, u_vy)
                draw_cache["corr_key"] = (seq_key_cand, _mc_full_key[1])
                draw_cache["corr_mat"] = c_mat
                draw_cache["corr_l_arr"] = _dc_entry[14]
                draw_cache["corr_c_arr"] = _dc_entry[15]
                used_fused_native = True
            elif (
                dom is not None
                and _seq_draw_key is not None
                and not _dc_has_all
                and _seq_draw_key in _mc_seq_draw_lru
            ):
                _de = _mc_seq_draw_lru[_seq_draw_key]
                _mc_seq_draw_lru.move_to_end(_seq_draw_key)
                (
                    _layer_cnts,
                    seq_layers,
                    seq_vx,
                    seq_vy,
                    pair_counts_d,
                    named_cnt_d,
                    n_seq_d,
                    n_v_d,
                    u_count_d,
                    _ug_draw,
                    u_layer_idx,
                    u_vx,
                    u_vy,
                ) = _de
                if _ug_draw is None:
                    _qx_d = np.mod(np.round(seq_vx / tol).astype(np.int64), mod_n)
                    _qy_d = np.mod(np.round(seq_vy / tol).astype(np.int64), mod_n)
                    _st_d = np.stack((seq_layers.ravel(), _qx_d.ravel(), _qy_d.ravel()), axis=1)
                    _ur_d, _is_d = np.unique(_st_d, axis=0, return_inverse=True)
                    u_count_d = int(_ur_d.shape[0])
                    _ug_draw = _is_d.reshape(int(n_seq_d), int(n_v_d))
                    u_layer_idx = _ur_d[:, 0].astype(np.int64)
                    u_vx = _ur_d[:, 1].astype(np.float64) * tol
                    u_vy = _ur_d[:, 2].astype(np.float64) * tol
                    _de[8] = u_count_d
                    _de[9] = _ug_draw
                    _de[10] = u_layer_idx
                    _de[11] = u_vx
                    _de[12] = u_vy
                gen_c_d = float(np.dot(_layer_cnts, _heights_arr)) / float(max(1, n_seq))
                seq_zcum = np.zeros((int(n_seq_d), int(n_v_d)), dtype=np.float64)
                if int(n_v_d) > 1:
                    np.cumsum(_heights_arr[seq_layers[:, :-1]], axis=1, out=seq_zcum[:, 1:])
                seq_sz = seq_zcum / max(gen_c_d, 1e-12)
                _uni_sz_d = np.arange(int(n_v_d), dtype=np.float64) / float(max(int(n_v_d), 1))
                _is_uni_d = bool(int(n_v_d) > 0 and np.allclose(seq_sz, _uni_sz_d[None, :], atol=1e-11))
                _l_arr_d = np.ascontiguousarray(l_unique, dtype=np.int64)
                c_mat = dom.compute_sf_corr_native(
                    _l_arr_d,
                    np.ascontiguousarray(seq_sz, dtype=np.float64),
                    np.ascontiguousarray(_ug_draw, dtype=np.int64),
                    int(u_count_d),
                    bool(_is_uni_d),
                )
                _ord_d = np.argsort(_l_arr_d, kind="mergesort")
                _l_sorted_d = np.ascontiguousarray(_l_arr_d[_ord_d], dtype=np.int64)
                _c_sorted_d = np.ascontiguousarray(c_mat[_ord_d], dtype=np.complex128)
                if draw_cache is not None:
                    draw_cache["seq_key"] = seq_key_cand
                    draw_cache["seq_val"] = (gen_c_d, seq_layers, seq_vx, seq_vy, seq_sz, pair_counts_d, named_cnt_d)
                    draw_cache["u_key"] = _seq_u_key
                    draw_cache["u_val"] = (u_count_d, _ug_draw, u_layer_idx, u_vx, u_vy)
                    draw_cache["corr_key"] = (seq_key_cand, _mc_full_key[1])
                    draw_cache["corr_mat"] = c_mat
                    draw_cache["corr_l_map_key"] = _seq_u_key
                    draw_cache["corr_l_arr"] = _l_sorted_d
                    draw_cache["corr_c_arr"] = _c_sorted_d
                _mc_seq_lru[_seq_u_key] = [
                    gen_c_d,
                    seq_layers,
                    seq_vx,
                    seq_vy,
                    seq_sz,
                    pair_counts_d,
                    named_cnt_d,
                    n_seq_d,
                    n_v_d,
                    u_count_d,
                    _ug_draw,
                    u_layer_idx,
                    u_vx,
                    u_vy,
                    _l_sorted_d,
                    _c_sorted_d,
                ]
                if len(_mc_seq_lru) > 8:
                    _mc_seq_lru.popitem(last=False)
                if _seq_u_no_h_key is not None:
                    _mc_seq_no_h_lru[_seq_u_no_h_key] = [
                        _layer_cnts,
                        seq_layers,
                        seq_vx,
                        seq_vy,
                        seq_sz,
                        pair_counts_d,
                        named_cnt_d,
                        n_seq_d,
                        n_v_d,
                        u_count_d,
                        _ug_draw,
                        u_layer_idx,
                        u_vx,
                        u_vy,
                        _l_sorted_d,
                        _c_sorted_d,
                    ]
                    if len(_mc_seq_no_h_lru) > 8:
                        _mc_seq_no_h_lru.popitem(last=False)
                used_fused_native = True
            elif (
                dom is not None
                and not spec.load_sequences_path
                and not spec.match_stats
                and m_mat_mc is None
                and not _dc_has_all
            ):
                _mc_edge_cache = getattr(StackingFaultEngine, "_mc_edge_cache", None)
                if _mc_edge_cache is None:
                    _mc_edge_cache = {}
                    setattr(StackingFaultEngine, "_mc_edge_cache", _mc_edge_cache)
                _ec_hit = _mc_edge_cache.get(_edges_tup)
                if _ec_hit is None:
                    pi_mc = _solve_stationary_distribution(p_mat)
                    pi_cdf_mc = np.cumsum(pi_mc)
                    pi_cdf_mc[-1] = 1.0
                    cname_to_id: dict[str, int] = {}
                    id_to_cname: list[str] = []
                    max_deg = max(1, max(len(edges[i]) for i in range(k)))
                    edge_deg = np.zeros(k, dtype=np.int64)
                    edge_cdfs_2d = np.ones((k, max_deg), dtype=np.float64)
                    edge_j_2d = np.zeros((k, max_deg), dtype=np.int64)
                    edge_da_2d = np.zeros((k, max_deg), dtype=np.float64)
                    edge_db_2d = np.zeros((k, max_deg), dtype=np.float64)
                    edge_dz_2d = np.zeros((k, max_deg), dtype=np.float64)
                    edge_cid_2d = np.full((k, max_deg), -1, dtype=np.int64)
                    for i in range(k):
                        e_list = edges[i]
                        deg = len(e_list)
                        edge_deg[i] = deg
                        cdf = np.cumsum(np.array([e[1] for e in e_list], dtype=np.float64))
                        cdf[-1] = 1.0
                        edge_cdfs_2d[i, :deg] = cdf
                        edge_j_2d[i, :deg] = [e[0] for e in e_list]
                        edge_da_2d[i, :deg] = [e[2] for e in e_list]
                        edge_db_2d[i, :deg] = [e[3] for e in e_list]
                        edge_dz_2d[i, :deg] = [e[4] for e in e_list]
                        for d_i, e in enumerate(e_list):
                            if e[5] is not None:
                                if e[5] not in cname_to_id:
                                    cname_to_id[e[5]] = len(id_to_cname)
                                    id_to_cname.append(e[5])
                                edge_cid_2d[i, d_i] = cname_to_id[e[5]]
                    if len(_mc_edge_cache) > 64:
                        _mc_edge_cache.clear()
                    _ec_hit = (pi_cdf_mc, id_to_cname, edge_deg, edge_cdfs_2d, edge_j_2d, edge_da_2d, edge_db_2d, edge_dz_2d, edge_cid_2d)
                    _mc_edge_cache[_edges_tup] = _ec_hit
                pi_cdf_mc, id_to_cname, edge_deg, edge_cdfs_2d, edge_j_2d, edge_da_2d, edge_db_2d, edge_dz_2d, edge_cid_2d = _ec_hit

                _mc_rng_cache = getattr(StackingFaultEngine, "_mc_rng_cache", None)
                if _mc_rng_cache is None:
                    _mc_rng_cache = {}
                    setattr(StackingFaultEngine, "_mc_rng_cache", _mc_rng_cache)
                _rng_ck = (n_seq, n_v, seed_val)
                _rng_hit = _mc_rng_cache.get(_rng_ck)
                if _rng_hit is None:
                    rng_mc = np.random.default_rng(seed_val)
                    u0 = rng_mc.random(n_seq)
                    u_steps = rng_mc.random((n_seq, max(0, n_v - 1)))
                    if len(_mc_rng_cache) > 32:
                        _mc_rng_cache.clear()
                    _rng_hit = (u0, u_steps)
                    _mc_rng_cache[_rng_ck] = _rng_hit
                u0, u_steps = _rng_hit
                init_states = np.clip(np.searchsorted(pi_cdf_mc, u0, side="right"), 0, k - 1)
                (
                    gen_c_d,
                    seq_layers,
                    seq_vx,
                    seq_vy,
                    seq_sz,
                    raw_counts_2d,
                    cname_counts,
                    u_layer_idx,
                    u_vx,
                    u_vy,
                    c_mat,
                ) = dom.draw_ensemble_and_sf_corr_native(
                    np.ascontiguousarray(init_states, dtype=np.int64),
                    np.ascontiguousarray(u_steps, dtype=np.float64),
                    edge_deg,
                    edge_cdfs_2d,
                    edge_j_2d,
                    edge_da_2d,
                    edge_db_2d,
                    edge_dz_2d,
                    edge_cid_2d,
                    np.asarray(heights, dtype=np.float64),
                    int(k),
                    len(id_to_cname),
                    float(tol),
                    int(mod_n),
                    np.ascontiguousarray(l_unique, dtype=np.int64),
                )
                n_seq_d, n_v_d = seq_layers.shape
                u_count_d = int(u_layer_idx.shape[0])
                pair_counts_d: dict[tuple[str, str], int] = {}
                for i in range(k):
                    for j in range(k):
                        c_ij = int(raw_counts_2d[i, j])
                        if c_ij > 0:
                            pair_counts_d[(spec.transitions[i].transition_id, spec.transitions[j].transition_id)] = c_ij
                named_cnt_d: dict[str, int] = {}
                for cid, c_nm in enumerate(id_to_cname):
                    c_val = int(cname_counts[cid])
                    if c_val > 0:
                        named_cnt_d[c_nm] = c_val
                for i, tr in enumerate(spec.transitions):
                    if tr.count_param is not None and tr.count_param.name:
                        row_tot = sum(int(raw_counts_2d[i, j]) for j in range(k))
                        named_cnt_d.setdefault(tr.count_param.name, row_tot)
                    for tgt in tr.targets:
                        if tgt.count_param is not None and tgt.count_param.name:
                            named_cnt_d.setdefault(tgt.count_param.name, 0)
                _l_arr_init = np.ascontiguousarray(l_unique, dtype=np.int64)
                _ord_init = np.argsort(_l_arr_init, kind="mergesort")
                _l_sorted_init = np.ascontiguousarray(_l_arr_init[_ord_init], dtype=np.int64)
                _c_sorted_init = np.ascontiguousarray(c_mat[_ord_init], dtype=np.complex128)
                if draw_cache is not None:
                    draw_cache["seq_key"] = seq_key_cand
                    draw_cache["seq_val"] = (gen_c_d, seq_layers, seq_vx, seq_vy, seq_sz, pair_counts_d, named_cnt_d)
                    draw_cache["u_key"] = _seq_u_key
                    draw_cache["u_val"] = (u_count_d, None, u_layer_idx, u_vx, u_vy)
                    draw_cache["corr_key"] = (seq_key_cand, _mc_full_key[1])
                    draw_cache["corr_mat"] = c_mat
                    draw_cache["corr_l_map_key"] = _seq_u_key
                    draw_cache["corr_l_arr"] = _l_sorted_init
                    draw_cache["corr_c_arr"] = _c_sorted_init
                _mc_seq_lru[_seq_u_key] = [
                    gen_c_d,
                    seq_layers,
                    seq_vx,
                    seq_vy,
                    seq_sz,
                    pair_counts_d,
                    named_cnt_d,
                    n_seq_d,
                    n_v_d,
                    u_count_d,
                    None,
                    u_layer_idx,
                    u_vx,
                    u_vy,
                    _l_sorted_init,
                    _c_sorted_init,
                ]
                if len(_mc_seq_lru) > 8:
                    _mc_seq_lru.popitem(last=False)
                _layer_cnts_cache: np.ndarray | None = None
                if _seq_u_no_h_key is not None or _seq_draw_key is not None:
                    _layer_cnts_cache = np.bincount(seq_layers.ravel(), minlength=max(1, int(_heights_arr.size))).astype(np.int64)
                if _seq_draw_key is not None and _layer_cnts_cache is not None:
                    _mc_seq_draw_lru[_seq_draw_key] = [
                        _layer_cnts_cache,
                        seq_layers,
                        seq_vx,
                        seq_vy,
                        pair_counts_d,
                        named_cnt_d,
                        n_seq_d,
                        n_v_d,
                        u_count_d,
                        None,
                        u_layer_idx,
                        u_vx,
                        u_vy,
                    ]
                    if len(_mc_seq_draw_lru) > 8:
                        _mc_seq_draw_lru.popitem(last=False)
                if _seq_u_no_h_key is not None:
                    _mc_seq_no_h_lru[_seq_u_no_h_key] = [
                        _layer_cnts_cache,
                        seq_layers,
                        seq_vx,
                        seq_vy,
                        seq_sz,
                        pair_counts_d,
                        named_cnt_d,
                        n_seq_d,
                        n_v_d,
                        u_count_d,
                        None,
                        u_layer_idx,
                        u_vx,
                        u_vy,
                        _l_sorted_init,
                        _c_sorted_init,
                    ]
                    if len(_mc_seq_no_h_lru) > 8:
                        _mc_seq_no_h_lru.popitem(last=False)
                if not is_refined_probs:
                    _mc_corr_lru[_mc_full_key] = (
                        gen_c_d,
                        seq_layers,
                        seq_vx,
                        seq_vy,
                        seq_sz,
                        pair_counts_d,
                        named_cnt_d,
                        n_seq_d,
                        n_v_d,
                        u_count_d,
                        u_layer_idx,
                        u_vx,
                        u_vy,
                        c_mat,
                    )
                    if len(_mc_corr_lru) > 8:
                        _mc_corr_lru.popitem(last=False)
                    if _mc_no_h_key is not None:
                        _layer_cnts = (
                            _layer_cnts_cache
                            if _layer_cnts_cache is not None
                            else np.bincount(seq_layers.ravel(), minlength=max(1, int(_heights_arr.size))).astype(np.int64)
                        )
                        _mc_no_h_lru[_mc_no_h_key] = (
                            _layer_cnts,
                            seq_layers,
                            seq_vx,
                            seq_vy,
                            seq_sz,
                            pair_counts_d,
                            named_cnt_d,
                            n_seq_d,
                            n_v_d,
                            u_count_d,
                            u_layer_idx,
                            u_vx,
                            u_vy,
                            c_mat,
                        )
                        if len(_mc_no_h_lru) > 8:
                            _mc_no_h_lru.popitem(last=False)
                used_fused_native = True

            if not used_fused_native:
                gen_c_d, seq_layers, seq_vx, seq_vy, seq_sz, pair_counts_d, named_cnt_d = (
                    StackingFaultEngine.generate_stack_sequences(
                        spec, eval_ctx, seed_override=draw_seed, cache=draw_cache, base_dir=base_dir
                    )
                )
                n_seq_d, n_v_d = seq_layers.shape

                _u_key_cand = (draw_cache.get("seq_key") if draw_cache is not None else None, tol, mod_n)
                _l_map_key = (seq_key_cand, tol, mod_n)
                c_key = (draw_cache.get("seq_key") if draw_cache is not None else None, tuple(int(v) for v in l_unique))
                if (
                    draw_cache is not None
                    and draw_cache.get("u_key") == _u_key_cand
                    and draw_cache.get("corr_key") == c_key
                ):
                    u_count_d, u_grid, u_layer_idx, u_vx, u_vy = draw_cache["u_val"]
                    c_mat = draw_cache["corr_mat"]
                else:
                    if draw_cache is not None and draw_cache.get("u_key") == _u_key_cand:
                        u_count_d, u_grid, u_layer_idx, u_vx, u_vy = draw_cache["u_val"]
                    else:
                        # Quantize (layer_idx, vx, vy) states into U unique states
                        qx = np.mod(np.round(seq_vx / tol).astype(np.int64), mod_n)
                        qy = np.mod(np.round(seq_vy / tol).astype(np.int64), mod_n)
                        state_tuples = np.stack((seq_layers.ravel(), qx.ravel(), qy.ravel()), axis=1)
                        uniq_rows, inv_states = np.unique(state_tuples, axis=0, return_inverse=True)
                        u_count_d = int(uniq_rows.shape[0])
                        u_grid = inv_states.reshape(n_seq_d, n_v_d)

                        u_layer_idx = uniq_rows[:, 0].astype(np.int64)
                        u_vx = uniq_rows[:, 1].astype(np.float64) * tol
                        u_vy = uniq_rows[:, 2].astype(np.float64) * tol
                        if draw_cache is not None:
                            draw_cache["u_key"] = _u_key_cand
                            draw_cache["u_val"] = (u_count_d, u_grid, u_layer_idx, u_vx, u_vy)

                    if draw_cache is not None and draw_cache.get("corr_key") == c_key:
                        c_mat = draw_cache["corr_mat"]
                    else:
                        # Check if sz is uniform m / N_v (enables exact O(Nv log Nv) FFT fast-path)
                        uniform_sz = np.arange(n_v_d, dtype=np.float64) / float(max(n_v_d, 1))
                        is_uniform_sz = bool(n_v_d > 0 and np.allclose(seq_sz, uniform_sz[None, :], atol=1e-11))
                        n_lu = l_unique.size
                        _c_from_inc = False
                        if (
                            dom is not None
                            and draw_cache is not None
                            and draw_cache.get("corr_l_map_key") == _l_map_key
                            and "corr_l_arr" in draw_cache
                            and "corr_c_arr" in draw_cache
                        ):
                            _prev_l = draw_cache["corr_l_arr"]
                            _prev_c = draw_cache["corr_c_arr"]
                            _l_req = np.ascontiguousarray(l_unique, dtype=np.int64)
                            _ins = np.searchsorted(_prev_l, _l_req)
                            _hit_mask = (_ins < _prev_l.size)
                            if np.any(_hit_mask):
                                _hit_mask[_hit_mask] &= (_prev_l[_ins[_hit_mask]] == _l_req[_hit_mask])
                            _miss_mask = ~_hit_mask
                            if not np.any(_miss_mask):
                                c_mat = np.ascontiguousarray(_prev_c[_ins], dtype=np.complex128)
                                _c_from_inc = True
                            elif np.count_nonzero(_miss_mask) < n_lu:
                                if u_grid is None:
                                    qx = np.mod(np.round(seq_vx / tol).astype(np.int64), mod_n)
                                    qy = np.mod(np.round(seq_vy / tol).astype(np.int64), mod_n)
                                    state_tuples = np.stack((seq_layers.ravel(), qx.ravel(), qy.ravel()), axis=1)
                                    _ur, _is = np.unique(state_tuples, axis=0, return_inverse=True)
                                    u_count_d = int(_ur.shape[0])
                                    u_grid = _is.reshape(n_seq_d, n_v_d)
                                    u_layer_idx = _ur[:, 0].astype(np.int64)
                                    u_vx = _ur[:, 1].astype(np.float64) * tol
                                    u_vy = _ur[:, 2].astype(np.float64) * tol
                                    draw_cache["u_val"] = (u_count_d, u_grid, u_layer_idx, u_vx, u_vy)
                                _miss_l = np.ascontiguousarray(_l_req[_miss_mask], dtype=np.int64)
                                _miss_c = dom.compute_sf_corr_native(
                                    _miss_l,
                                    np.ascontiguousarray(seq_sz, dtype=np.float64),
                                    np.ascontiguousarray(u_grid, dtype=np.int64),
                                    int(u_count_d),
                                    bool(is_uniform_sz),
                                )
                                c_mat = np.empty((n_lu, u_count_d, u_count_d), dtype=np.complex128)
                                c_mat[_hit_mask] = _prev_c[_ins[_hit_mask]]
                                c_mat[_miss_mask] = _miss_c
                                _all_l = np.concatenate((_prev_l, _miss_l))
                                _all_c = np.concatenate((_prev_c, _miss_c), axis=0)
                                _ord_all = np.argsort(_all_l, kind="mergesort")
                                draw_cache["corr_l_arr"] = np.ascontiguousarray(_all_l[_ord_all], dtype=np.int64)
                                draw_cache["corr_c_arr"] = np.ascontiguousarray(_all_c[_ord_all], dtype=np.complex128)
                                _c_from_inc = True
                        if _c_from_inc:
                            pass
                        elif dom is not None:
                            if u_grid is None:
                                qx = np.mod(np.round(seq_vx / tol).astype(np.int64), mod_n)
                                qy = np.mod(np.round(seq_vy / tol).astype(np.int64), mod_n)
                                state_tuples = np.stack((seq_layers.ravel(), qx.ravel(), qy.ravel()), axis=1)
                                _ur, _is = np.unique(state_tuples, axis=0, return_inverse=True)
                                u_count_d = int(_ur.shape[0])
                                u_grid = _is.reshape(n_seq_d, n_v_d)
                                u_layer_idx = _ur[:, 0].astype(np.int64)
                                u_vx = _ur[:, 1].astype(np.float64) * tol
                                u_vy = _ur[:, 2].astype(np.float64) * tol
                                if draw_cache is not None:
                                    draw_cache["u_val"] = (u_count_d, u_grid, u_layer_idx, u_vx, u_vy)
                            c_mat = dom.compute_sf_corr_native(
                                np.ascontiguousarray(l_unique, dtype=np.int64),
                                np.ascontiguousarray(seq_sz, dtype=np.float64),
                                np.ascontiguousarray(u_grid, dtype=np.int64),
                                int(u_count_d),
                                bool(is_uniform_sz),
                            )
                            if draw_cache is not None:
                                draw_cache["corr_l_map_key"] = _l_map_key
                                draw_cache["corr_l_arr"] = np.ascontiguousarray(l_unique, dtype=np.int64)
                                draw_cache["corr_c_arr"] = c_mat
                        elif is_uniform_sz:
                            if u_grid is None:
                                qx = np.mod(np.round(seq_vx / tol).astype(np.int64), mod_n)
                                qy = np.mod(np.round(seq_vy / tol).astype(np.int64), mod_n)
                                state_tuples = np.stack((seq_layers.ravel(), qx.ravel(), qy.ravel()), axis=1)
                                _ur, _is = np.unique(state_tuples, axis=0, return_inverse=True)
                                u_count_d = int(_ur.shape[0])
                                u_grid = _is.reshape(n_seq_d, n_v_d)
                                u_layer_idx = _ur[:, 0].astype(np.int64)
                                u_vx = _ur[:, 1].astype(np.float64) * tol
                                u_vy = _ur[:, 2].astype(np.float64) * tol
                                if draw_cache is not None:
                                    draw_cache["u_val"] = (u_count_d, u_grid, u_layer_idx, u_vx, u_vy)
                            # One-hot (N_seq, U, N_v) -> FFT along m -> S_{q, u}(l % N_v)
                            one_hot = np.zeros((n_seq_d, u_count_d, n_v_d), dtype=np.float64)
                            q_idx = np.repeat(np.arange(n_seq_d, dtype=np.int64), n_v_d)
                            m_idx = np.tile(np.arange(n_v_d, dtype=np.int64), n_seq_d)
                            one_hot[q_idx, u_grid.ravel(), m_idx] = 1.0
                            s_fft = np.fft.fft(one_hot, axis=2)  # (N_seq, U, N_v), signs exp(-2pi i k m / N_v)
                            # Note exp(+2pi i l m / N_v) = conj(s_fft[:, :, l % N_v]) (or index (-l) % N_v)
                            l_mods = np.mod(-l_unique, n_v_d)
                            uniq_mods, mod_inv = np.unique(l_mods, return_inverse=True)
                            s_sel = s_fft[:, :, uniq_mods]  # (N_seq, U, N_umod)
                            c_mod = np.einsum("qum,qvm->muv", s_sel, np.conj(s_sel)) / float(max(n_seq_d, 1))
                            c_mat = c_mod[mod_inv]
                        else:
                            # General unequal-height path
                            if u_grid is None:
                                qx = np.mod(np.round(seq_vx / tol).astype(np.int64), mod_n)
                                qy = np.mod(np.round(seq_vy / tol).astype(np.int64), mod_n)
                                state_tuples = np.stack((seq_layers.ravel(), qx.ravel(), qy.ravel()), axis=1)
                                _ur, _is = np.unique(state_tuples, axis=0, return_inverse=True)
                                u_grid = _is.reshape(n_seq_d, n_v_d)
                            l_f_u = np.ascontiguousarray(l_unique, dtype=np.float64)
                            if _has_numba_sf() and n_lu > 0:
                                c_mat = _compute_sf_corr_njit(
                                    l_f_u,
                                    np.ascontiguousarray(seq_sz, dtype=np.float64),
                                    np.ascontiguousarray(u_grid, dtype=np.int64),
                                    int(u_count_d),
                                )
                            else:
                                c_mat = np.zeros((n_lu, u_count_d, u_count_d), dtype=np.complex128)
                                chunk_sz = max(1, min(512, 8_000_000 // max(1, n_v_d * u_count_d)))
                                one_hot_q = np.zeros((n_v_d, u_count_d), dtype=np.float64)
                                m_range = np.arange(n_v_d, dtype=np.int64)
                                for l0 in range(0, n_lu, chunk_sz):
                                    l1 = min(n_lu, l0 + chunk_sz)
                                    l_ch = l_f_u[l0:l1]  # (B_l,)
                                    acc_c = np.zeros((l1 - l0, u_count_d, u_count_d), dtype=np.complex128)
                                    for q in range(n_seq_d):
                                        one_hot_q.fill(0.0)
                                        one_hot_q[m_range, u_grid[q]] = 1.0
                                        exp_q = np.exp((2.0j * math.pi) * (l_ch[:, None] * seq_sz[q : q + 1, :]))  # (B_l, N_v)
                                        s_q = exp_q @ one_hot_q  # (B_l, U)
                                        acc_c += s_q[:, :, None] * np.conj(s_q[:, None, :])
                                    c_mat[l0:l1] = acc_c / float(max(n_seq_d, 1))

                        if draw_cache is not None:
                            draw_cache["corr_key"] = c_key
                            draw_cache["corr_mat"] = c_mat

            if dom is not None:
                f2_d = dom.contract_sf_mc_f2_native(
                    np.ascontiguousarray(h_arr, dtype=np.float64),
                    np.ascontiguousarray(k_arr, dtype=np.float64),
                    np.ascontiguousarray(l_inv, dtype=np.int64),
                    np.ascontiguousarray(f_tr_p, dtype=np.complex128),
                    np.ascontiguousarray(f_tr_m, dtype=np.complex128) if (need_friedel_avg and f_tr_m is not None) else None,
                    np.ascontiguousarray(u_layer_idx, dtype=np.int64),
                    np.ascontiguousarray(u_vx, dtype=np.float64),
                    np.ascontiguousarray(u_vy, dtype=np.float64),
                    np.ascontiguousarray(c_mat, dtype=np.complex128),
                    int(n_v_d),
                )
            else:
                # Evaluate G_u(h) = F_{layer(u)}(h) * exp(2pi i (h vx_u + k vy_u))
                lat_ph = np.exp((2.0j * math.pi) * (h_arr[:, None] * u_vx[None, :] + k_arr[:, None] * u_vy[None, :]))  # (N_hkl, U)
                g_p = f_tr_p[:, u_layer_idx] * lat_ph  # (N_hkl, U)
                c_per_hkl = c_mat[l_inv]  # (N_hkl, U, U)
                rel_floor_mc = max(1e-11, 1e-13 * float(max(n_v_d, 1)))
                diag_est_p = float(n_v_d) * np.mean(np.abs(g_p) ** 2, axis=1)
                raw_mc_p = np.real(np.einsum("nu,nuv,nv->n", g_p, c_per_hkl, np.conj(g_p)))
                f2_d = np.where(raw_mc_p > rel_floor_mc * diag_est_p, raw_mc_p, 0.0)

                if need_friedel_avg and f_tr_m is not None:
                    g_m = f_tr_m[:, u_layer_idx] * np.conj(lat_ph)
                    diag_est_m = float(n_v_d) * np.mean(np.abs(g_m) ** 2, axis=1)
                    raw_mc_m = np.real(np.einsum("nu,nuv,nv->n", g_m, np.conj(c_per_hkl), np.conj(g_m)))
                    f2_m = np.where(raw_mc_m > rel_floor_mc * diag_est_m, raw_mc_m, 0.0)
                    f2_d = 0.5 * (f2_d + f2_m)

            return f2_d, gen_c_d, n_seq_d, n_v_d, pair_counts_d, named_cnt_d, u_count_d

        if spec.n_avg > 1 and not spec.load_sequences_path:
            base_seed = _effective_mc_seed(spec, eval_ctx, seed_override)
            f2_acc = np.zeros(n_hkl, dtype=np.float64)
            gen_c_acc = 0.0
            pair_tot: dict[tuple[str, str], int] = {}
            named_tot: dict[str, int] = {}
            u_count = 0
            n_seq_eff = n_seq
            n_v_eff = n_v
            for avg_i in range(spec.n_avg):
                f2_i, gc_i, ns_i, nv_i, pc_i, nc_i, uc_i = _eval_mc_single(base_seed + avg_i * 100003, None)
                f2_acc += f2_i
                gen_c_acc += float(gc_i)
                n_seq_eff = ns_i
                n_v_eff = nv_i
                u_count = max(u_count, uc_i)
                for pk, pv in pc_i.items():
                    pair_tot[pk] = pair_tot.get(pk, 0) + int(pv)
                for nk, nv in nc_i.items():
                    named_tot[nk] = named_tot.get(nk, 0) + int(nv)
            f2 = f2_acc / float(spec.n_avg)
            gen_c = gen_c_acc / float(spec.n_avg)
            pair_counts = {pk: int(round(pv / float(spec.n_avg))) for pk, pv in pair_tot.items()}
            named_cnt = {nk: int(round(nv / float(spec.n_avg))) for nk, nv in named_tot.items()}
            n_seq, n_v = n_seq_eff, n_v_eff
        else:
            f2, gen_c, n_seq, n_v, pair_counts, named_cnt, u_count = _eval_mc_single(seed_override, cache)

        sf_res = StackingFaultResult(
            phase_idx=phase_idx,
            generated_c=gen_c,
            n_sequences=n_seq,
            n_stacks_per_seq=n_v,
            transition_counts=pair_counts,
            named_counts=named_cnt,
            unique_vx_vy_count=u_count,
            used_smooth_transfer_matrix=False,
        )
        if _sf_f2_ckey is not None and cache is not None:
            from collections import OrderedDict as _OrdF2
            _sf_f2_lru = cache.get("_sf_f2_lru")
            if _sf_f2_lru is None:
                _sf_f2_lru = _OrdF2()
                cache["_sf_f2_lru"] = _sf_f2_lru
            _sf_f2_lru[_sf_f2_ckey] = (f2.copy(), sf_res)
            if len(_sf_f2_lru) > 6:
                _sf_f2_lru.popitem(last=False)
        return f2, sf_res

    @staticmethod
    def compute_hkl_I_d2Th_dL(
        hkls: HklTable,
        cell: UnitCell,
        lam_a: float,
        i_no_scale_pks: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact TOPAS V6 `hkl_I_d2Th_dL` (`idl` and `Get(hkl_I_d2Th_dL, offset)`)."""
        n = len(hkls)
        if n == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

        h_arr = np.asarray(hkls.h, dtype=np.int64)
        k_arr = np.asarray(hkls.k, dtype=np.int64)
        l_arr = np.asarray(hkls.l, dtype=np.int64)
        i_arr = np.asarray(i_no_scale_pks, dtype=np.float64)

        _idl_cache = getattr(StackingFaultEngine, "_idl_cache", None)
        if _idl_cache is None:
            from collections import OrderedDict as _OrdDict
            _idl_cache = _OrdDict()
            setattr(StackingFaultEngine, "_idl_cache", _idl_cache)
        _idl_key = (
            id(hkls),
            n,
            float(cell.a),
            float(cell.b),
            float(cell.c),
            float(cell.al),
            float(cell.be),
            float(cell.ga),
            float(lam_a),
        )
        _idl_hit = _idl_cache.get(_idl_key)
        if _idl_hit is not None and np.array_equal(_idl_hit[0], i_arr):
            _idl_cache.move_to_end(_idl_key)
            return _idl_hit[1].copy(), _idl_hit[2].copy()

        _nb_id_cache = getattr(StackingFaultEngine, "_idl_neighbor_id_cache", None)
        if _nb_id_cache is None:
            _nb_id_cache = {}
            setattr(StackingFaultEngine, "_idl_neighbor_id_cache", _nb_id_cache)
        _nb_id_k = (id(hkls.h), id(hkls.k), id(hkls.l), bool(hkls.merge_friedel))
        _nb_id_entry = _nb_id_cache.get(_nb_id_k)
        _nb_hit = None
        if _nb_id_entry is not None and _nb_id_entry[0]() is hkls.h and _nb_id_entry[1]() is hkls.k and _nb_id_entry[2]() is hkls.l:
            _nb_hit = _nb_id_entry[3]
        if _nb_hit is None:
            _nb_cache = getattr(StackingFaultEngine, "_idl_neighbor_cache", None)
            if _nb_cache is None:
                from collections import OrderedDict as _OrdDictNb
                _nb_cache = _OrdDictNb()
                setattr(StackingFaultEngine, "_idl_neighbor_cache", _nb_cache)
            _nb_key = (
                n,
                bool(hkls.merge_friedel),
                h_arr.tobytes(),
                k_arr.tobytes(),
                l_arr.tobytes(),
            )
            _nb_hit = _nb_cache.get(_nb_key)
            if _nb_hit is not None:
                _nb_cache.move_to_end(_nb_key)
                import weakref as _wr_nb
                try:
                    if len(_nb_id_cache) > 64:
                        _nb_id_cache.clear()
                    _nb_id_cache[_nb_id_k] = (_wr_nb.ref(hkls.h), _wr_nb.ref(hkls.k), _wr_nb.ref(hkls.l), _nb_hit)
                except TypeError:
                    pass
        if _nb_hit is not None:
            _hit_m_c, _idx_m_c, _hit_p_c, _idx_p_c = _nb_hit
            i_minus = np.zeros(n, dtype=np.float64)
            i_plus = np.zeros(n, dtype=np.float64)
            if _hit_m_c is not None:
                i_minus[_hit_m_c] = i_arr[_idx_m_c]
            if _hit_p_c is not None:
                i_plus[_hit_p_c] = i_arr[_idx_p_c]
            used_vec_lookup = True
        else:
            max_abs_hkl = int(
                max(int(np.max(np.abs(h_arr))), int(np.max(np.abs(k_arr))), int(np.max(np.abs(l_arr))))
            )
            used_vec_lookup = False
            if max_abs_hkl <= 2000:
                off_k = max_abs_hkl + 3
                s1 = 2 * off_k + 6
                s2 = s1 * s1
                keys_pos = (h_arr + off_k) * s2 + (k_arr + off_k) * s1 + (l_arr + off_k)
                order = np.argsort(keys_pos, kind="mergesort")
                s_keys = keys_pos[order]
                if not np.any(s_keys[1:] == s_keys[:-1]):
                    q_minus = (h_arr + off_k) * s2 + (k_arr + off_k) * s1 + ((l_arr - 1) + off_k)
                    pos_m = np.searchsorted(s_keys, q_minus)
                    pos_m_c = np.minimum(pos_m, n - 1)
                    hit_m = (pos_m < n) & (s_keys[pos_m_c] == q_minus)
                    idx_m = order[pos_m_c]

                    q_plus = (h_arr + off_k) * s2 + (k_arr + off_k) * s1 + ((l_arr + 1) + off_k)
                    pos_p = np.searchsorted(s_keys, q_plus)
                    pos_p_c = np.minimum(pos_p, n - 1)
                    hit_p = (pos_p < n) & (s_keys[pos_p_c] == q_plus)
                    idx_p = order[pos_p_c]

                    if hkls.merge_friedel:
                        if not np.all(hit_m):
                            q_mn = (-h_arr + off_k) * s2 + (-k_arr + off_k) * s1 + (-(l_arr - 1) + off_k)
                            pmn = np.searchsorted(s_keys, q_mn)
                            pmn_c = np.minimum(pmn, n - 1)
                            hmn = (~hit_m) & (pmn < n) & (s_keys[pmn_c] == q_mn)
                            if np.any(hmn):
                                idx_m[hmn] = order[pmn_c[hmn]]
                                hit_m |= hmn
                        if not np.all(hit_p):
                            q_pn = (-h_arr + off_k) * s2 + (-k_arr + off_k) * s1 + (-(l_arr + 1) + off_k)
                            ppn = np.searchsorted(s_keys, q_pn)
                            ppn_c = np.minimum(ppn, n - 1)
                            hpn = (~hit_p) & (ppn < n) & (s_keys[ppn_c] == q_pn)
                            if np.any(hpn):
                                idx_p[hpn] = order[ppn_c[hpn]]
                                hit_p |= hpn
                    _hm_nz = np.flatnonzero(hit_m) if not np.all(hit_m) else None
                    _hp_nz = np.flatnonzero(hit_p) if not np.all(hit_p) else None
                    _hm_save = slice(None) if _hm_nz is None else _hm_nz
                    _hp_save = slice(None) if _hp_nz is None else _hp_nz
                    _im_save = idx_m[_hm_save]
                    _ip_save = idx_p[_hp_save]
                    _nb_val = (_hm_save, _im_save, _hp_save, _ip_save)
                    _nb_cache[_nb_key] = _nb_val
                    if len(_nb_cache) > 64:
                        _nb_cache.popitem(last=False)
                    import weakref as _wr_nb
                    try:
                        if len(_nb_id_cache) > 64:
                            _nb_id_cache.clear()
                        _nb_id_cache[_nb_id_k] = (_wr_nb.ref(hkls.h), _wr_nb.ref(hkls.k), _wr_nb.ref(hkls.l), _nb_val)
                    except TypeError:
                        pass
                    i_minus = np.zeros(n, dtype=np.float64)
                    i_plus = np.zeros(n, dtype=np.float64)
                    i_minus[_hm_save] = i_arr[_im_save]
                    i_plus[_hp_save] = i_arr[_ip_save]
                    used_vec_lookup = True

        if not used_vec_lookup:
            # Build (h, k, l) -> i_no_scale_pks lookup (respecting Friedel pairs when merged)
            i_map: dict[tuple[int, int, int], float] = {}
            for idx in range(n):
                key = (int(h_arr[idx]), int(k_arr[idx]), int(l_arr[idx]))
                i_map[key] = float(i_arr[idx])
            if hkls.merge_friedel:
                for idx in range(n):
                    neg_key = (-int(h_arr[idx]), -int(k_arr[idx]), -int(l_arr[idx]))
                    if neg_key not in i_map:
                        i_map[neg_key] = float(i_arr[idx])
            i_minus = np.array(
                [i_map.get((int(h_arr[idx]), int(k_arr[idx]), int(l_arr[idx]) - 1), 0.0) for idx in range(n)],
                dtype=np.float64,
            )
            i_plus = np.array(
                [i_map.get((int(h_arr[idx]), int(k_arr[idx]), int(l_arr[idx]) + 1), 0.0) for idx in range(n)],
                dtype=np.float64,
            )

        _gs_cache = getattr(StackingFaultEngine, "_idl_gstar_cache", None)
        if _gs_cache is None:
            _gs_cache = {}
            setattr(StackingFaultEngine, "_idl_gstar_cache", _gs_cache)
        _gs_key = (float(cell.a), float(cell.b), float(cell.c), float(cell.al), float(cell.be), float(cell.ga))
        _gs_vals = _gs_cache.get(_gs_key)
        if _gs_vals is None:
            g_star = np.linalg.inv(np.asarray(cell.metric_tensor, dtype=np.float64))
            _gs_vals = (
                float(g_star[0, 0]),
                float(g_star[1, 1]),
                float(g_star[2, 2]),
                2.0 * float(g_star[0, 1]),
                2.0 * float(g_star[0, 2]),
                2.0 * float(g_star[1, 2]),
            )
            if len(_gs_cache) > 64:
                _gs_cache.clear()
            _gs_cache[_gs_key] = _gs_vals
        g00, g11, g22, g01, g02, g12 = _gs_vals
        dom_idl = get_native_domain()
        if dom_idl is not None and hasattr(dom_idl, "compute_hkl_I_d2Th_dL_native"):
            idl, offset = dom_idl.compute_hkl_I_d2Th_dL_native(
                h_arr if (h_arr.dtype == np.int64 and h_arr.flags.c_contiguous) else np.ascontiguousarray(h_arr, dtype=np.int64),
                k_arr if (k_arr.dtype == np.int64 and k_arr.flags.c_contiguous) else np.ascontiguousarray(k_arr, dtype=np.int64),
                l_arr if (l_arr.dtype == np.int64 and l_arr.flags.c_contiguous) else np.ascontiguousarray(l_arr, dtype=np.int64),
                i_arr if (i_arr.dtype == np.float64 and i_arr.flags.c_contiguous) else np.ascontiguousarray(i_arr, dtype=np.float64),
                i_minus,
                i_plus,
                g00, g11, g22, g01, g02, g12, float(lam_a),
            )
            _idl_cache[_idl_key] = (i_arr.copy(), idl.copy(), offset.copy())
            if len(_idl_cache) > 8:
                _idl_cache.popitem(last=False)
            return idl, offset
        half_lam = 0.5 * float(lam_a)

        def _q_to_two_theta(q: np.ndarray) -> np.ndarray:
            sin_th = half_lam * np.sqrt(np.maximum(q, 0.0))
            np.clip(sin_th, -1.0, 1.0, out=sin_th)
            return 2.0 * np.degrees(np.arcsin(sin_th))

        hf = h_arr.astype(np.float64)
        kf = k_arr.astype(np.float64)
        lf = l_arr.astype(np.float64)
        q0 = g00 * hf * hf + g11 * kf * kf + g22 * lf * lf + g01 * hf * kf + g02 * hf * lf + g12 * kf * lf
        ql = 0.5 * g02 * hf + 0.5 * g12 * kf + g22 * lf
        q22_quarter = 0.25 * g22
        x0 = _q_to_two_theta(q0)
        x_minus = _q_to_two_theta(q0 - ql + q22_quarter)
        x_plus = _q_to_two_theta(q0 + ql + q22_quarter)

        i_max = float(np.max(i_arr)) if i_arr.size > 0 else 0.0
        i_floor = 1e-12 * i_max
        if i_floor > 0.0:
            i_arr_eff = np.where(i_arr > i_floor, i_arr, 0.0)
            i_minus_eff = np.where(i_minus > i_floor, i_minus, 0.0)
            i_plus_eff = np.where(i_plus > i_floor, i_plus, 0.0)
        else:
            i_arr_eff = i_arr
            i_minus_eff = i_minus
            i_plus_eff = i_plus

        denom = i_minus_eff + i_arr_eff + i_plus_eff
        span = np.maximum(np.maximum(x_minus, x0), x_plus) - np.minimum(np.minimum(x_minus, x0), x_plus)
        with np.errstate(divide="ignore", invalid="ignore"):
            idl = np.where(denom > 0.0, ((i_minus_eff + i_plus_eff) / denom) * span, 0.0)
            offset = np.where(
                denom > 0.0,
                2.0 * (i_minus_eff * (x_minus - x0) + i_plus_eff * (x_plus - x0)) / denom,
                0.0,
            )
        _idl_cache[_idl_key] = (i_arr.copy(), idl.copy(), offset.copy())
        if len(_idl_cache) > 8:
            _idl_cache.popitem(last=False)
        return idl, offset

    @staticmethod
    def _compute_del_approx_cached(
        h_arr: np.ndarray | None,
        k_arr: np.ndarray | None,
        th2_arr: np.ndarray,
        del_approx: float,
        peak_calc_step: float,
    ) -> tuple[np.ndarray, list[tuple[int, int, int, float]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = th2_arr.shape[0]
        thresh = float(del_approx) * float(peak_calc_step)
        if n < 3 or thresh <= 0.0:
            empty_i = np.empty(0, dtype=np.intp)
            empty_f = np.empty(0, dtype=np.float64)
            return np.ones(n, dtype=bool), [], empty_i, empty_i, empty_i, empty_f

        _da_cache = getattr(StackingFaultEngine, "_del_approx_map_cache", None)
        if _da_cache is None:
            from collections import OrderedDict as _OrdDa
            _da_cache = _OrdDa()
            setattr(StackingFaultEngine, "_del_approx_map_cache", _da_cache)
        _da_key = (
            n,
            float(del_approx),
            float(peak_calc_step),
            th2_arr.tobytes(),
            h_arr.tobytes() if h_arr is not None else b"",
            k_arr.tobytes() if k_arr is not None else b"",
        )
        _da_hit = _da_cache.get(_da_key)
        if _da_hit is not None:
            _da_cache.move_to_end(_da_key)
            return _da_hit

        kept = np.ones(n, dtype=bool)
        transfers: list[tuple[int, int, int, float]] = []

        # Group indices by (h, k) rod if HKL indices are available; else single global group
        groups: dict[tuple[int, int] | None, list[int]] = {}
        if h_arr is not None and k_arr is not None:
            for idx in range(n):
                if not math.isfinite(float(th2_arr[idx])):
                    kept[idx] = False
                    continue
                groups.setdefault((int(h_arr[idx]), int(k_arr[idx])), []).append(idx)
        else:
            groups[None] = [idx for idx in range(n) if math.isfinite(float(th2_arr[idx]))]

        for idxs in groups.values():
            if len(idxs) < 3:
                continue
            idxs.sort(key=lambda ii: float(th2_arr[ii]))
            pos = 0
            m = len(idxs)
            while pos < m:
                i1 = idxs[pos]
                x1 = float(th2_arr[i1])
                end = pos
                while end + 1 < m and (float(th2_arr[idxs[end + 1]]) - x1) <= thresh:
                    end += 1
                if end - pos >= 2:
                    i2 = idxs[end]
                    x2 = float(th2_arr[i2])
                    dx = x2 - x1
                    for mid in range(pos + 1, end):
                        im = idxs[mid]
                        kept[im] = False
                        if dx > 1e-15:
                            w1 = 0.5 * (math.cos(math.pi * (float(th2_arr[im]) - x1) / dx) + 1.0)
                        else:
                            w1 = 0.5
                        transfers.append((im, i1, i2, w1))
                    pos = end + 1
                else:
                    pos += 1
        if transfers:
            src_arr = np.asarray([t[0] for t in transfers], dtype=np.intp)
            dst1_arr = np.asarray([t[1] for t in transfers], dtype=np.intp)
            dst2_arr = np.asarray([t[2] for t in transfers], dtype=np.intp)
            w1_arr = np.asarray([t[3] for t in transfers], dtype=np.float64)
        else:
            src_arr = np.empty(0, dtype=np.intp)
            dst1_arr = np.empty(0, dtype=np.intp)
            dst2_arr = np.empty(0, dtype=np.intp)
            w1_arr = np.empty(0, dtype=np.float64)
        res = (kept, transfers, src_arr, dst1_arr, dst2_arr, w1_arr)
        _da_cache[_da_key] = res
        if len(_da_cache) > 16:
            _da_cache.popitem(last=False)
        return res

    @staticmethod
    def compute_del_approx_map(
        h_arr: np.ndarray | None,
        k_arr: np.ndarray | None,
        th2_arr: np.ndarray,
        del_approx: float,
        peak_calc_step: float,
    ) -> tuple[np.ndarray, list[tuple[int, int, int, float]]]:
        """Compute raised-cosine endpoint redistribution mapping for `del_approx > 0`.

        Returns ``(kept_mask, transfers)`` where ``transfers`` is a list of
        ``(src_idx, dst_1_idx, dst_2_idx, w1)`` transferring ``w1 * I[src]`` to
        ``dst_1`` and ``(1 - w1) * I[src]`` to ``dst_2``.
        """
        kept, transfers, _, _, _, _ = StackingFaultEngine._compute_del_approx_cached(
            h_arr, k_arr, th2_arr, del_approx, peak_calc_step
        )
        return kept.copy(), list(transfers)

    @staticmethod
    def compute_del_approx_map_arrays(
        h_arr: np.ndarray | None,
        k_arr: np.ndarray | None,
        th2_arr: np.ndarray,
        del_approx: float,
        peak_calc_step: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        kept, _, src_arr, dst1_arr, dst2_arr, w1_arr = StackingFaultEngine._compute_del_approx_cached(
            h_arr, k_arr, th2_arr, del_approx, peak_calc_step
        )
        return kept, src_arr, dst1_arr, dst2_arr, w1_arr

    @staticmethod
    def apply_del_approx(
        refl_records: list[tuple[int | None, int | None, int | None, int, float | None, float, float, float]],
        del_approx: float,
        peak_calc_step: float,
        *,
        extra_meta: Sequence[Any] | None = None,
    ) -> tuple[list[tuple[int | None, int | None, int | None, int, float | None, float, float, float]], list[Any] | None]:
        """Apply raised-cosine `del_approx` redistribution to `refl_records`."""
        n = len(refl_records)
        if n < 3 or del_approx <= 0.0 or peak_calc_step <= 0.0:
            return refl_records, list(extra_meta) if extra_meta is not None else None

        has_hk = all(r[0] is not None and r[1] is not None for r in refl_records)
        h_arr = np.array([int(r[0]) for r in refl_records], dtype=np.int64) if has_hk else None
        k_arr = np.array([int(r[1]) for r in refl_records], dtype=np.int64) if has_hk else None
        th2_arr = np.array([float(r[5]) for r in refl_records], dtype=np.float64)

        kept, transfers = StackingFaultEngine.compute_del_approx_map(
            h_arr, k_arr, th2_arr, del_approx, peak_calc_step
        )
        if not transfers:
            return refl_records, list(extra_meta) if extra_meta is not None else None

        base_i_arr = np.array([float(r[7]) for r in refl_records], dtype=np.float64)
        for src, dst1, dst2, w1 in transfers:
            val = base_i_arr[src]
            base_i_arr[dst1] += w1 * val
            base_i_arr[dst2] += (1.0 - w1) * val
            base_i_arr[src] = 0.0

        out_records = []
        out_meta: list[Any] | None = [] if extra_meta is not None else None
        for idx, r in enumerate(refl_records):
            if not kept[idx]:
                continue
            out_records.append((r[0], r[1], r[2], r[3], r[4], r[5], r[6], float(base_i_arr[idx])))
            if out_meta is not None and extra_meta is not None:
                out_meta.append(extra_meta[idx])
        return out_records, out_meta

    @staticmethod
    def write_saved_sequences(
        spec: StackingSequenceSpec,
        cell: UnitCell,
        layer_sites: Mapping[str, Sequence[SiteModel]],
        seq_layers: np.ndarray,
        seq_vx: np.ndarray,
        seq_vy: np.ndarray,
        seq_sz: np.ndarray,
        gen_c: float,
        *,
        base_dir: Path | None = None,
    ) -> list[Path]:
        """Write `save_sequences`, `save_sequences_as_str`, and/or `save_sequences_as_strs` files."""
        written: list[Path] = []
        n_seq, n_v = seq_layers.shape

        def _resolve_out(raw_path: str) -> Path:
            p = Path(raw_path)
            if not p.is_absolute() and base_dir is not None:
                p = base_dir / p
            if not p.parent.is_dir():
                raise StackingFaultError(f"Output directory does not exist: {p.parent}")
            return p

        if spec.save_sequences_path:
            out_p = _resolve_out(spec.save_sequences_path)
            layer_names_lut = [tr.use_layer for tr in spec.transitions]
            _sb_cache = getattr(StackingFaultEngine, "_saved_seq_body_cache", None)
            if _sb_cache is None:
                _sb_cache = {}
                setattr(StackingFaultEngine, "_saved_seq_body_cache", _sb_cache)
            _sb_key = (id(seq_layers), id(seq_vx), id(seq_vy), id(seq_sz), tuple(layer_names_lut))
            _sb_hit = _sb_cache.get(_sb_key)
            if _sb_hit is not None and _sb_hit[0] is seq_layers and _sb_hit[1] is seq_vx:
                out_txt = _sb_hit[2]
            else:
                dom_wr = get_native_domain()
                if dom_wr is not None and hasattr(dom_wr, "format_saved_sequences_native"):
                    out_txt = dom_wr.format_saved_sequences_native(
                        np.ascontiguousarray(seq_layers, dtype=np.int64),
                        np.ascontiguousarray(seq_vx, dtype=np.float64),
                        np.ascontiguousarray(seq_vy, dtype=np.float64),
                        np.ascontiguousarray(seq_sz, dtype=np.float64),
                        layer_names_lut,
                    )
                else:
                    flat_l = seq_layers.ravel().tolist()
                    flat_vx = seq_vx.ravel().tolist()
                    flat_vy = seq_vy.ravel().tolist()
                    flat_sz = seq_sz.ravel().tolist()
                    body = "".join([
                        f"   {layer_names_lut[li]} {vx:.8f} {vy:.8f} {sz:.8f}\n"
                        for li, vx, vy, sz in zip(flat_l, flat_vx, flat_vy, flat_sz)
                    ])
                    out_txt = "load stack sx sy sz {\n" + body + "}\n"
                if len(_sb_cache) > 4:
                    _sb_cache.clear()
                _sb_cache[_sb_key] = (seq_layers, seq_vx, out_txt)
            try:
                out_p.write_text(out_txt, encoding="utf-8")
            except OSError as exc:
                raise StackingFaultError(f"Failed writing save_sequences {out_p}: {exc}") from exc
            written.append(out_p)

        def _format_str_block(q_idx: int) -> str:
            parts = [
                "str\n",
                "   space_group P1\n",
                f"   a {cell.a:.6f}\n",
                f"   b {cell.b:.6f}\n",
                f"   c {gen_c:.6f}\n",
                f"   al {cell.al:.6f}\n",
                f"   be {cell.be:.6f}\n",
                f"   ga {cell.ga:.6f}\n",
            ]
            for m in range(n_v):
                tr = spec.transitions[int(seq_layers[q_idx, m])]
                vx = float(seq_vx[q_idx, m])
                vy = float(seq_vy[q_idx, m])
                sz = float(seq_sz[q_idx, m])
                for s_i, sm in enumerate(layer_sites.get(tr.use_layer, ())):
                    x_s = (float(sm.xyz[0]) + vx) % 1.0
                    y_s = (float(sm.xyz[1]) + vy) % 1.0
                    z_s = (float(sm.xyz[2]) + sz) % 1.0
                    sname = f"{sm.label}_{q_idx}_{m}_{s_i}" if sm.label else f"A_{q_idx}_{m}_{s_i}"
                    occ_str = " ".join(f"occ {sp} {ov:.6g}" for sp, ov in sm.occupancies) or "occ C 1"
                    parts.append(
                        f"   site {sname} x {x_s:.8f} y {y_s:.8f} z {z_s:.8f} {occ_str} beq {sm.beq:.6g}\n"
                    )
            return "".join(parts)

        if spec.save_sequences_as_str_path:
            out_p = _resolve_out(spec.save_sequences_as_str_path)
            try:
                out_p.write_text(_format_str_block(0), encoding="utf-8")
            except OSError as exc:
                raise StackingFaultError(f"Failed writing save_sequences_as_str {out_p}: {exc}") from exc
            written.append(out_p)

        if spec.save_sequences_as_strs_path:
            out_p = _resolve_out(spec.save_sequences_as_strs_path)
            try:
                out_p.write_text("".join(_format_str_block(q) for q in range(n_seq)), encoding="utf-8")
            except OSError as exc:
                raise StackingFaultError(f"Failed writing save_sequences_as_strs {out_p}: {exc}") from exc
            written.append(out_p)

        return written


# ---------------------------------------------------------------------------
# Validation & Initial Override Helpers
# ---------------------------------------------------------------------------


def validate_stacking_faults_inp(doc: InpDocument, *, base_dir: Path | None = None) -> None:
    """Validate `generate_stack_sequences`, layer definitions, probabilities, and export paths."""
    id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
    for n in doc.root.iter_subtree():
        if not isinstance(n, StrNode) or n.is_dummy:
            continue
        spec = StackingFaultEngine.extract_stacking_spec(n, doc)
        if spec is None:
            continue

        site_nodes = [ch for ch in n.children if isinstance(ch, SiteNode)]
        defined_layers = {
            str(sn.layer or sn.attrs.get("layer")).strip()
            for sn in site_nodes
            if (sn.layer or sn.attrs.get("layer"))
        }

        ev_ctx = build_scoped_eval_context(doc, id_vals, scope_node=n)
        n_seq_v, n_v_v, _heights, _p_mat, _edges, _id_to_idx = StackingFaultEngine._eval_markov_tables(spec, ev_ctx)
        StackingFaultEngine._eval_match_matrix(spec, ev_ctx, n_seq_v, n_v_v, len(spec.transitions))

        if spec.load_sequences_path:
            in_p = Path(spec.load_sequences_path)
            if not in_p.is_absolute() and base_dir is not None:
                in_p = base_dir / in_p
            if not in_p.is_file():
                raise StackingFaultError(f"load_sequences file does not exist: {in_p}")

        for tr in spec.transitions:
            if tr.use_layer not in defined_layers:
                raise StackingFaultError(
                    f"Transition {tr.transition_id!r} references undefined layer {tr.use_layer!r}."
                )

        for raw_p in (spec.save_sequences_path, spec.save_sequences_as_str_path, spec.save_sequences_as_strs_path):
            if raw_p:
                out_p = Path(raw_p)
                if not out_p.is_absolute() and base_dir is not None:
                    out_p = base_dir / out_p
                if not out_p.parent.is_dir():
                    raise StackingFaultError(
                        f"save_sequences target directory does not exist: {out_p.parent}"
                    )


def build_initial_sf_overrides(
    doc: InpDocument,
    target_xdds: Sequence[AstNode],
    *,
    base_dir: Path | None = None,
) -> tuple[dict[int, dict[str, float]], dict[str, float]]:
    """Pre-compute `generated_c` and initial `n1..nK` counts before `safe_build_xdd_context`."""
    phase_ov: dict[int, dict[str, float]] = {}
    named_ov: dict[str, float] = {}
    id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}

    for xn in target_xdds:
        for ch in xn.iter_subtree():
            if not isinstance(ch, StrNode) or ch.is_dummy:
                continue
            spec = StackingFaultEngine.extract_stacking_spec(ch, doc)
            if spec is None:
                continue
            ev_ctx = build_scoped_eval_context(doc, id_vals, scope_node=ch)
            try:
                gen_c, _sl, _vx, _vy, _sz, _pc, n_cnt = StackingFaultEngine.generate_stack_sequences(
                    spec, ev_ctx, base_dir=base_dir
                )
                if spec.n_avg > 1 and not spec.load_sequences_path:
                    gen_c = StackingFaultEngine.compute_generated_c(spec, ev_ctx, base_dir=base_dir)
            except StackingFaultError:
                raise
            except ExprEvalError:
                continue
            phase_ov[id(ch)] = {"generated_c": float(gen_c)}
            for k_nm, cnt_v in n_cnt.items():
                named_ov[k_nm] = float(cnt_v)
    return phase_ov, named_ov


# ---------------------------------------------------------------------------
# Mode Registration
# ---------------------------------------------------------------------------


def handle_stacking_faults(session_ctx: SessionContext) -> Any:
    """ModeHandler entry point registered as `stacking_faults`."""
    from crystra.solver.rietveld import solve_rietveld

    _solve_res, ref_res = solve_rietveld(
        session_ctx.doc,
        base_dir=session_ctx.base_dir,
        config=session_ctx.config,
        zoomed_range=session_ctx.zoomed_range,
        on_iteration=session_ctx.on_iteration_snapshot,
        data_reg=session_ctx.data_reg,
        control_token=session_ctx.control_token,
        model_cache=session_ctx.extra.get("_rietveld_model_cache"),
    )
    return ref_res


register_mode("stacking_faults", handle_stacking_faults)

__all__ = [
    "ExplicitStackSpec",
    "LayerTransitionSpec",
    "SmoothBroadeningSpec",
    "StackingFaultEngine",
    "StackingFaultError",
    "StackingFaultResult",
    "StackingSequenceSpec",
    "TransitionTarget",
    "build_initial_sf_overrides",
    "handle_stacking_faults",
    "validate_stacking_faults_inp",
]
