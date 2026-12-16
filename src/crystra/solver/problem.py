"""Optimization problem formulation, configuration, and result structures for Crystra."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import functools
import math
from pathlib import Path
import random
import re
from typing import Any, Callable, Sequence

import numpy as np

from crystra.inp.ast_nodes import (
    AstNode,
    DIsNode,
    DirectiveNode,
    FitObjNode,
    HklIsNode,
    InpDocument,
    ParamDef,
    RestraintNode,
    SiteNode,
    StrNode,
    XddNode,
    XddScrNode,
    XoIsNode,
    get_default_bounds,
)
from crystra.inp.expr import (
    compile_fast_scalar_eval,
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
    RESERVED_PARAM_NAMES,
    ReturnStmt,
    ScopedExprNode,
    UnaryOpNode,
    VarNode,
)


class SolverError(Exception):
    """Base exception for all Crystra solver errors."""


class SolverConfigError(SolverError):
    """Raised when solver configuration, bounds, or directives are invalid."""


class SolverCancelled(Exception):
    """Raised cooperatively when an external cancellation token stops an evaluation."""


@dataclass
class TemperatureStep:
    """Single temperature regime or schedule block for Simulated Annealing."""

    temp: float | None = None
    temp_expr: ExprNode | None = None
    schedule: list[float] = field(default_factory=list)
    schedule_exprs: list[ExprNode | None] = field(default_factory=list)
    move_regardless: bool = False
    save_best_after_rand: bool = False
    use_best_values: bool = False
    on_best_rewind: bool = False

    def expand_temperatures(self, default_temp: float = 1.0) -> list[float]:
        """Return concrete per-cycle temperatures represented by this step."""
        base_t = self.temp if self.temp is not None else default_temp
        if self.schedule:
            if self.temp is not None and all(abs(float(v) - 1.0) < 1e-12 for v in self.schedule):
                return [float(base_t)] * len(self.schedule)
            return [float(v) for v in self.schedule]
        return [float(base_t)]


_FIT_STAT_ATTR_KEYS: frozenset[str] = frozenset(
    {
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

_LIVE_RESERVED_GET_KEYS: frozenset[str] = _FIT_STAT_ATTR_KEYS | frozenset(
    {
        "Iter",
        "Cycle",
        "Cycle_Iter",
        "T",
        "Val",
        "Change",
        "X",
        "X1",
        "X2",
        "Yobs",
        "Peak_Calculation_Step",
    }
)


def _expr_uses_fit_stats(expr: ExprNode) -> bool:
    """Return True if `expr` references fit-time statistics like r_wp/r_exp/gof."""
    if isinstance(expr, VarNode):
        return expr.name in _FIT_STAT_ATTR_KEYS
    if isinstance(expr, CallNode):
        if expr.func == "Get" and expr.args:
            a0 = expr.args[0]
            if isinstance(a0, VarNode) and a0.name in _FIT_STAT_ATTR_KEYS:
                return True
        return any(_expr_uses_fit_stats(a) for a in expr.args)
    if isinstance(expr, BinaryOpNode):
        return _expr_uses_fit_stats(expr.left) or _expr_uses_fit_stats(expr.right)
    if isinstance(expr, UnaryOpNode):
        return _expr_uses_fit_stats(expr.operand)
    if isinstance(expr, ConstantNode):
        return _expr_uses_fit_stats(expr.inner)
    if isinstance(expr, ScopedExprNode):
        return _expr_uses_fit_stats(expr.inner)
    if isinstance(expr, BlockExprNode):
        return True
    return False


@functools.lru_cache(maxsize=256)
def _resolve_phase_space_group(sg_sym: str, mag_sym: str) -> Any:
    if sg_sym:
        try:
            from crystra.crystal.symmetry import SpaceGroup

            return SpaceGroup.from_symbol(sg_sym)
        except Exception:
            return None
    if mag_sym:
        try:
            from crystra.crystal.symmetry import ShubnikovGroup, SpaceGroup, SymOp

            mag_sg = ShubnikovGroup.from_symbol(mag_sym)
            sym_ops = [SymOp(R=op.R, t=op.t, t_twelfths=op.t_twelfths) for op in mag_sg.ops]
            return SpaceGroup.from_sym_ops(sym_ops, hm_symbol=mag_sg.symbol)
        except Exception:
            return None
    return None


def resolve_phase_lattice_default(
    doc: InpDocument,
    phase_node: AstNode | None,
    key: str,
    eval_param_fn: Callable[[ParamDef], float] | None = None,
) -> float | None:
    """Resolve space-group-aware lattice defaults (b/c ties and system angles) for Get(a/b/c/al/be/ga)."""
    if phase_node is None or key not in ("a", "b", "c", "al", "be", "ga"):
        return None
    sg_sym = str(getattr(phase_node, "space_group", None) or phase_node.attrs.get("space_group") or "").strip()
    mag_sym = str(getattr(phase_node, "mag_space_group", None) or phase_node.attrs.get("mag_space_group") or "").strip()
    sg = _resolve_phase_space_group(sg_sym, mag_sym)

    def _default_eval(p: ParamDef) -> float:
        return float(p.initial_value)

    eval_fn = eval_param_fn or _default_eval

    def _get_cell_val(k: str) -> float | None:
        p = phase_node.node_params.get(k)
        if isinstance(p, ParamDef):
            return float(eval_fn(p))
        if k in phase_node.attrs and isinstance(phase_node.attrs[k], (int, float)) and not isinstance(phase_node.attrs[k], bool):
            return float(phase_node.attrs[k])
        for gp in doc.params.all_params:
            if gp.owner_node is phase_node and gp.keyword == k:
                return float(eval_fn(gp))
        return None

    if sg is not None:
        lc = sg.lattice_constraints()
        if key in lc.tied_lengths:
            cur_k = key
            for _ in range(3):
                if cur_k not in lc.tied_lengths:
                    break
                nxt_k = lc.tied_lengths[cur_k]
                if nxt_k == key:
                    break
                base_len = _get_cell_val(nxt_k)
                if base_len is not None:
                    return base_len
                cur_k = nxt_k
            return None
        if key in lc.fixed_angles:
            return float(lc.fixed_angles[key])
        if key in lc.tied_angles:
            base_ang = _get_cell_val(lc.tied_angles[key])
            if base_ang is not None:
                return base_ang
            return float(lc.default_omitted_angles.get(key, 90.0))
        if key in ("al", "be", "ga"):
            return float(lc.default_omitted_angles.get(key, 90.0))
        return None

    if key in ("al", "be", "ga"):
        return 90.0
    return None


def build_scoped_eval_context(
    doc: InpDocument,
    id_values: dict[int, float],
    *,
    name_overrides: dict[str, Any] | None = None,
    scope_node: AstNode | None = None,
    reserved: dict[str, float] | None = None,
    rng: random.Random | None = None,
    callbacks: dict[str, Any] | None = None,
    param_esds: dict[str, float] | None = None,
    id_esds: dict[int, float] | None = None,
    evaluating_guard: set[int] | None = None,
    eval_cache: dict[int, float] | None = None,
    shared_eval_cache: bool = False,
    constants_cache: dict[int, float] | None = None,
    _scope_ctx_cache: dict[int, EvalContext] | None = None,
) -> EvalContext:
    """Build an EvalContext resolving parameters by `ParamDef.id` in lexical scope.

    Equation parameters (`pdef.expr is not None`) are NOT stored in `id_values`
    so they are always evaluated recursively from live `id_values` regardless of
    declaration order, and `local` parameters with colliding names resolve by
    lexical scope + `pdef.id` without overwriting global or sibling locals.
    """
    cur_scope = scope_node
    guard = evaluating_guard if evaluating_guard is not None else set()
    is_shared_cache = bool(shared_eval_cache or name_overrides or (eval_cache is None))
    cache = eval_cache if eval_cache is not None else {}
    scope_ctx_cache = _scope_ctx_cache if _scope_ctx_cache is not None else {}
    ctx_holder: list[EvalContext] = []

    def _cache_active() -> bool:
        if cache is None:
            return False
        if ctx_holder:
            c0 = ctx_holder[0]
            if c0.locals_stack:
                return False
            res = c0.reserved
            if "Val" in res or "Change" in res:
                return False
        return True

    def _resolve_pdef_val(pdef: ParamDef, lookup_scope: AstNode | None) -> float:
        pid = pdef.id
        if pid in id_values:
            return float(id_values[pid])
        if pdef.expr is None:
            return float(pdef.initial_value)
        c0 = ctx_holder[0] if ctx_holder else None
        cache_env = cache is not None and (
            c0 is None or (not c0.locals_stack and "Val" not in c0.reserved and "Change" not in c0.reserved)
        )
        use_cache = cache_env and (
            doc.is_pdef_theta_pure(pdef) if is_shared_cache else doc.is_pdef_deterministic(pdef)
        )
        if use_cache and pid in cache:
            return cache[pid]
        if pid in guard:
            raise ExprEvalError(
                f"Cyclic reference for parameter '{pdef.name}'",
                pdef.source_file,
                pdef.source_line,
            )
        guard.add(pid)
        try:
            _p_scope = pdef.owner_node or pdef.scope_node or lookup_scope
            _p_sid = id(_p_scope) if _p_scope is not None else 0
            sub_ctx = scope_ctx_cache.get(_p_sid)
            if sub_ctx is None:
                sub_ctx = build_scoped_eval_context(
                    doc,
                    id_values,
                    name_overrides=name_overrides,
                    scope_node=_p_scope,
                    param_esds=param_esds,
                    id_esds=id_esds,
                    evaluating_guard=guard,
                    eval_cache=cache if cache_env else None,
                    shared_eval_cache=is_shared_cache,
                    _scope_ctx_cache=scope_ctx_cache,
                )
            if c0 is not None:
                if sub_ctx.reserved is not c0.reserved:
                    sub_ctx.reserved = c0.reserved
                if sub_ctx.callbacks is not c0.callbacks:
                    sub_ctx.callbacks = c0.callbacks
                sub_ctx.share_rng_from(c0)
                if c0.functions:
                    sub_ctx.functions = dict(c0.functions)
                elif sub_ctx.functions:
                    sub_ctx.functions = {}
                if sub_ctx.locals_stack is not c0.locals_stack:
                    sub_ctx.locals_stack = c0.locals_stack
                if sub_ctx.constants_cache is not c0.constants_cache:
                    sub_ctx.constants_cache = c0.constants_cache
                if sub_ctx._zero_fn_cache is not c0._zero_fn_cache:
                    sub_ctx._zero_fn_cache = c0._zero_fn_cache
            val = float(pdef.expr.eval_float(sub_ctx))
            if use_cache:
                cache[pid] = val
            return val
        finally:
            guard.discard(pid)

    _pdef_lookup_cache: dict[str, ParamDef | None] = {}

    def _resolve_param(name: str) -> float:
        if name in _pdef_lookup_cache:
            pdef = _pdef_lookup_cache[name]
        else:
            pdef = doc._lookup_param_in_scope(name, cur_scope)
            _pdef_lookup_cache[name] = pdef
        if pdef is None:
            if name_overrides is not None and name in name_overrides:
                sval = name_overrides[name]
                return float(sval) if isinstance(sval, (int, float)) else sval  # type: ignore[return-value]
            raise ExprEvalError(f"Undefined parameter or variable {name!r}", doc.source_name)
        return _resolve_pdef_val(pdef, cur_scope)

    def _resolve_error(name: str) -> float:
        if name in _pdef_lookup_cache:
            pdef = _pdef_lookup_cache[name]
        else:
            pdef = doc._lookup_param_in_scope(name, cur_scope)
            _pdef_lookup_cache[name] = pdef
        if pdef is not None:
            if id_esds is not None and pdef.id in id_esds:
                return float(id_esds[pdef.id])
            if pdef.esd is not None:
                return float(pdef.esd)
        if param_esds is not None and name in param_esds:
            return float(param_esds[name])
        return 0.0

    def _prm_there(name: str) -> bool:
        if doc._lookup_param_in_scope(name, cur_scope) is not None:
            return True
        return name_overrides is not None and name in name_overrides

    def _is_bang_fixed(name: str) -> bool:
        pdef = doc._lookup_param_in_scope(name, cur_scope)
        return pdef is not None and pdef.is_fixed and pdef.is_bang_fixed

    def _obj_there(name: str) -> bool:
        return doc.obj_there(name, cur_scope)

    def _get_attr(*args: Any) -> Any:
        if not args:
            return 0.0
        if len(args) >= 3 and args[0] == "__find_child__":
            return doc.get_attr(*args, scope_node=cur_scope)

        first = args[0]
        if len(args) == 1:
            key = str(first)
            if name_overrides is not None and key in name_overrides:
                return name_overrides[key]
            if ctx_holder and key in _LIVE_RESERVED_GET_KEYS and key in ctx_holder[0].reserved:
                return float(ctx_holder[0].reserved[key])
            pdef_scoped = doc._lookup_param_in_scope(key, cur_scope)
            found = doc._find_attr_on_scope(key, cur_scope)
            if pdef_scoped is not None and (pdef_scoped.is_local or found is None or found is pdef_scoped):
                return _resolve_pdef_val(pdef_scoped, cur_scope)
            if isinstance(found, ParamDef):
                return _resolve_pdef_val(found, cur_scope)
            if found is not None:
                return found
            if ctx_holder and key in ctx_holder[0].reserved:
                return float(ctx_holder[0].reserved[key])
            if key in ("a", "b", "c", "al", "be", "ga"):
                sc = cur_scope
                while sc is not None:
                    if isinstance(sc, (StrNode, HklIsNode, DIsNode, XoIsNode)):
                        val_def = resolve_phase_lattice_default(
                            doc,
                            sc,
                            key,
                            eval_param_fn=lambda p, _sc=sc: _resolve_pdef_val(p, _sc),
                        )
                        if val_def is not None:
                            return val_def
                        break
                    sc = sc.parent
            if key == "site_recs":
                sc = cur_scope
                while sc is not None:
                    if isinstance(sc, StrNode):
                        return sc
                    sc = sc.parent
            return 0.0

        cur_obj: Any = first
        if isinstance(cur_obj, str):
            cur_obj = _get_attr(cur_obj)
        for field_name in args[1:]:
            if isinstance(cur_obj, dict):
                cur_obj = cur_obj.get(field_name, 0.0)
            elif isinstance(cur_obj, SiteNode):
                if field_name in cur_obj.node_params:
                    cur_obj = _resolve_pdef_val(cur_obj.node_params[field_name], cur_obj)
                elif field_name in cur_obj.adps:
                    cur_obj = _resolve_pdef_val(cur_obj.adps[field_name], cur_obj)
                elif field_name == "site":
                    cur_obj = cur_obj.site_name
                else:
                    cur_obj = cur_obj.attrs.get(field_name, 0.0)
            elif isinstance(cur_obj, AstNode):
                if field_name in cur_obj.node_params:
                    cur_obj = _resolve_pdef_val(cur_obj.node_params[field_name], cur_obj)
                else:
                    cur_obj = cur_obj.attrs.get(field_name, 0.0)
            else:
                return 0.0
        return cur_obj

    def _eval_in_scope(expr: ExprNode, target_scope: Any, caller_ctx: EvalContext) -> Any:
        cache_env = _cache_active()
        _t_sid = id(target_scope) if target_scope is not None else 0
        sub_ctx = scope_ctx_cache.get(_t_sid)
        if sub_ctx is None:
            sub_ctx = build_scoped_eval_context(
                doc,
                id_values,
                name_overrides=name_overrides,
                scope_node=target_scope,
                param_esds=param_esds,
                id_esds=id_esds,
                evaluating_guard=guard,
                eval_cache=cache if cache_env else None,
                shared_eval_cache=is_shared_cache,
                _scope_ctx_cache=scope_ctx_cache,
            )
        sub_ctx.functions = dict(caller_ctx.functions)
        sub_ctx.locals_stack = caller_ctx.locals_stack
        sub_ctx.constants_cache = caller_ctx.constants_cache
        sub_ctx._zero_fn_cache = caller_ctx._zero_fn_cache
        sub_ctx.reserved = caller_ctx.reserved
        sub_ctx.callbacks = caller_ctx.callbacks
        sub_ctx.share_rng_from(caller_ctx)
        return expr.eval(sub_ctx)

    ctx = EvalContext(
        param_esds=dict(param_esds) if param_esds else {},
        resolve_param=_resolve_param,
        resolve_error=_resolve_error,
        get_attr=_get_attr,
        prm_there=_prm_there,
        obj_there=_obj_there,
        eval_in_scope=_eval_in_scope,
        is_bang_fixed=_is_bang_fixed,
        functions=dict(doc.functions),
    )
    if reserved:
        ctx.reserved.update(reserved)
    if rng is not None:
        ctx.rng = rng
    if constants_cache is not None:
        ctx.constants_cache = constants_cache
    if callbacks:
        ctx.callbacks.update(callbacks)
    ctx_holder.append(ctx)
    scope_ctx_cache[id(cur_scope) if cur_scope is not None else 0] = ctx
    setattr(ctx, "doc", doc)
    setattr(ctx, "_solver_doc", doc)
    setattr(ctx, "_solver_id_values", id_values)
    setattr(ctx, "_solver_name_overrides", name_overrides)
    setattr(ctx, "_solver_id_esds", id_esds)
    setattr(ctx, "_solver_scope_node", cur_scope)
    return ctx


def _eval_param_scalar(
    val: Any,
    doc: InpDocument,
    scope_node: AstNode | None = None,
) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, ParamDef):
        if val.expr is not None:
            ctx = doc.make_eval_context(scope_node=val.owner_node or val.scope_node or scope_node)
            try:
                return val.expr.eval_float(ctx)
            except ExprEvalError as exc:
                raise SolverConfigError(f"Failed to evaluate parameter {val.name!r}: {exc}") from exc
        return float(val.initial_value)
    if isinstance(val, ExprNode):
        ctx = doc.make_eval_context(scope_node=scope_node)
        try:
            return val.eval_float(ctx)
        except ExprEvalError as exc:
            raise SolverConfigError(f"Failed to evaluate expression: {exc}") from exc
    return None


@dataclass
class SolverConfig:
    """Configuration extracted from AST directives or constructed directly."""

    iters: int = 100
    num_cycles: int | None = None
    num_runs: int | None = None
    marquardt_constant: float = 0.001
    chi2_convergence_criteria: float = 1e-4
    do_errors: bool = False
    do_errors_include_restraints: bool = False
    do_errors_include_penalties: bool = False
    use_lu: bool = False
    use_lu_for_errors: bool = False
    approximate_a: bool = False
    a_matrix_memory_mb: float | None = None
    a_matrix_element_tol: float = 0.0
    a_matrix_report_on: bool = False
    percent_zeros_before_sparse_a: float = 50.0
    no_normal_equations: bool = False
    conserve_memory: bool = False
    line_min: bool = False
    use_extrapolation: bool = False
    continue_after_convergence: bool = False
    save_best_chi2: bool = False
    randomize_on_errors: bool = False
    recal_weighting_on_iter: bool = False
    only_penalties: bool = False
    on_best_rewind: bool = False
    no_limit_warnings: bool = False
    pen_weight: float | None = None
    penalties_weighting_k1: float = 1.0
    penalties_weighting_k1_expr: ExprNode | None = None
    bootstrap_errors: int | None = None
    fraction_of_yobs_to_resample: float = 0.37
    determine_values_from_samples: bool = False
    resample_from_current_ycalc: bool = False
    temperature: float | None = None
    auto_t: bool = False
    temperature_schedule: list[TemperatureStep] = field(default_factory=list)
    rand_xyz: float | None = None
    seed: int | None = None
    del_approx: float | None = None
    quick_refine: float | None = None
    quick_refine_remove: float | None = None
    c_matrix_normalized: bool = False
    c_matrix: bool = False
    a_matrix: bool = False
    a_matrix_normalized: bool = False
    out_a_matrix_path: str | None = None
    a_matrix_prm_filter: str | None = None
    system_a_matrix: Any = None
    max_lambda: float = 1e12
    min_lambda: float = 1e-12
    svd_rcond: float = 1e-12
    verbose: int = 0
    base_dir: Path | None = None
    iters_explicit: bool = True
    interactive_continue: bool = False
    skip_pen_hess_act: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.iters < 0:
            raise SolverConfigError(f"iters must be >= 0, got {self.iters}")
        if self.num_cycles is not None and self.num_cycles < 0:
            raise SolverConfigError(f"num_cycles must be >= 0, got {self.num_cycles}")
        if self.num_runs is not None and self.num_runs < 0:
            raise SolverConfigError(f"num_runs must be >= 0, got {self.num_runs}")
        if not math.isfinite(self.marquardt_constant) or self.marquardt_constant < 0.0:
            raise SolverConfigError(
                f"marquardt_constant must be >= 0 and finite, got {self.marquardt_constant}"
            )
        if not math.isfinite(self.chi2_convergence_criteria) or self.chi2_convergence_criteria <= 0.0:
            raise SolverConfigError(
                f"chi2_convergence_criteria must be > 0, got {self.chi2_convergence_criteria}"
            )
        if self.bootstrap_errors is not None and self.bootstrap_errors < 1:
            raise SolverConfigError(
                f"bootstrap_errors must be >= 1, got {self.bootstrap_errors}"
            )
        if not math.isfinite(self.fraction_of_yobs_to_resample) or not (
            0.0 < self.fraction_of_yobs_to_resample <= 1.0
        ):
            raise SolverConfigError(
                "fraction_of_yobs_to_resample must be in (0, 1], "
                f"got {self.fraction_of_yobs_to_resample}"
            )
        if self.a_matrix_memory_mb is not None and self.a_matrix_memory_mb <= 0.0:
            raise SolverConfigError(
                f"a_matrix_memory_mb must be > 0, got {self.a_matrix_memory_mb}"
            )
        if self.a_matrix_element_tol < 0.0:
            raise SolverConfigError(
                f"a_matrix_element_tol must be >= 0, got {self.a_matrix_element_tol}"
            )
        if not (0.0 <= self.percent_zeros_before_sparse_a <= 100.0):
            raise SolverConfigError(
                "percent_zeros_before_sparse_a must be in [0, 100], "
                f"got {self.percent_zeros_before_sparse_a}"
            )
        if self.only_penalties and not self.no_normal_equations:
            self.approximate_a = True

    # Compatibility property aliases matching uppercase/mixed-case keyword names
    @property
    def approximate_A(self) -> bool:
        return self.approximate_a

    @property
    def use_LU(self) -> bool:
        return self.use_lu

    @property
    def use_LU_for_errors(self) -> bool:
        return self.use_lu_for_errors

    @property
    def percent_zeros_before_sparse_A(self) -> float:
        return self.percent_zeros_before_sparse_a

    @property
    def auto_T(self) -> bool:
        return self.auto_t

    @property
    def no_LIMIT_warnings(self) -> bool:
        return self.no_limit_warnings

    @property
    def C_matrix_normalized(self) -> bool:
        return self.c_matrix_normalized

    @classmethod
    def from_inp(cls, doc: InpDocument) -> SolverConfig:
        """Build SolverConfig by inspecting TopNode, DirectiveNode children, and XddNodes."""
        root = doc.root
        rattrs = root.attrs
        rparams = root.node_params

        def _get_scalar(key: str, default: float | None = None) -> float | None:
            raw = rparams.get(key, rattrs.get(key))
            if raw is None:
                return default
            val = _eval_param_scalar(raw, doc, root)
            return default if val is None else val

        def _has_flag(key: str) -> bool:
            if bool(rattrs.get(key)):
                return True
            for xdd in doc.xdds:
                if bool(xdd.attrs.get(key)):
                    return True
            return False

        iters_raw = _get_scalar("iters", None)
        if iters_raw is None:
            for node in root.iter_subtree():
                if node is root:
                    continue
                if node.node_type in (
                    "xdd",
                    "xdd_scr",
                    "str",
                    "hkl_Is",
                    "d_Is",
                    "xo_Is",
                    "fit_obj",
                    "indexing",
                    "charge_flipping",
                ):
                    raw_n = node.node_params.get("iters", node.attrs.get("iters"))
                    if raw_n is not None:
                        val_n = _eval_param_scalar(raw_n, doc, node)
                        if val_n is not None:
                            iters_raw = val_n
                            break
        if iters_raw is not None:
            iters = int(round(iters_raw))
        else:
            has_lebail_node = any(
                isinstance(n, (HklIsNode, DIsNode))
                and ("lebail" in n.node_params or "lebail" in n.attrs)
                for n in root.iter_subtree()
            )
            has_chi2_crit = (
                "chi2_convergence_criteria" in rparams
                or "chi2_convergence_criteria" in rattrs
            )
            iters = 500 if (has_lebail_node and has_chi2_crit) else 100

        num_cycles_raw = _get_scalar("num_cycles", None)
        num_cycles = int(round(num_cycles_raw)) if num_cycles_raw is not None else None
        num_runs_raw = _get_scalar("num_runs", None)
        num_runs = int(round(num_runs_raw)) if num_runs_raw is not None else None

        mc_val = _get_scalar("marquardt_constant", 0.001)
        assert mc_val is not None
        chi2_conv = _get_scalar("chi2_convergence_criteria", 1e-4)
        assert chi2_conv is not None

        pct_zeros = _get_scalar("percent_zeros_before_sparse_A", 50.0)
        assert pct_zeros is not None

        pen_w = _get_scalar("pen_weight", None)
        if pen_w is None:
            for sub_n in root.iter_subtree():
                if sub_n is root:
                    continue
                if "pen_weight" in sub_n.node_params or "pen_weight" in sub_n.attrs:
                    raw_pw = sub_n.node_params.get("pen_weight", sub_n.attrs.get("pen_weight"))
                    pen_w = _eval_param_scalar(raw_pw, doc, sub_n)
                    if pen_w is not None:
                        break
        pen_k1_raw = rparams.get("penalties_weighting_K1", rattrs.get("penalties_weighting_K1"))
        pen_k1_scope: AstNode = root
        if pen_k1_raw is None:
            for sub_n in root.iter_subtree():
                if sub_n is root:
                    continue
                if "penalties_weighting_K1" in sub_n.node_params or "penalties_weighting_K1" in sub_n.attrs:
                    pen_k1_raw = sub_n.node_params.get("penalties_weighting_K1", sub_n.attrs.get("penalties_weighting_K1"))
                    pen_k1_scope = sub_n
                    break
        pen_k1_expr = (
            pen_k1_raw.expr
            if isinstance(pen_k1_raw, ParamDef)
            else (pen_k1_raw if isinstance(pen_k1_raw, ExprNode) else None)
        )
        if pen_k1_expr is not None and _expr_uses_fit_stats(pen_k1_expr):
            # Dynamic expression referencing fit-time r_wp / r_exp / gof:
            # defer evaluation until iteration stats are available, defaulting scalar K1 to 1.0.
            pen_k1 = 1.0
        elif pen_k1_raw is not None:
            try:
                pen_k1 = _eval_param_scalar(pen_k1_raw, doc, pen_k1_scope)
            except SolverConfigError:
                if pen_k1_expr is not None:
                    pen_k1 = 1.0
                else:
                    raise
            if pen_k1 is None:
                pen_k1 = 1.0
        else:
            pen_k1 = 1.0

        # Seed handling (`seed` flag or `seed <val>`)
        seed: int | None = None
        seed_raw = rparams.get("seed", rattrs.get("seed"))
        seed_scope: AstNode = root
        if seed_raw is None:
            for sub_n in root.iter_subtree():
                if sub_n is root:
                    continue
                if "seed" in sub_n.node_params or "seed" in sub_n.attrs:
                    seed_raw = sub_n.node_params.get("seed", sub_n.attrs.get("seed"))
                    seed_scope = sub_n
                    break
        if seed_raw is True:
            seed = 12345
        elif seed_raw is not None and seed_raw is not False:
            sv = _eval_param_scalar(seed_raw, doc, seed_scope)
            seed = int(round(sv)) if sv is not None else 12345

        del_approx = _get_scalar("del_approx", None)
        rand_xyz = _get_scalar("rand_xyz", None)
        quick_refine = _get_scalar("quick_refine", None)
        quick_refine_remove = _get_scalar("quick_refine_remove", None)
        verbose_raw = _get_scalar("verbose", 0.0)
        verbose = int(round(verbose_raw)) if verbose_raw is not None else 0

        # DirectiveNode children on TopNode: approximate_A, bootstrap_errors, out_A_matrix, temperature
        approximate_a = bool(rattrs.get("approximate_A"))
        a_mem_mb = _get_scalar("A_matrix_memory_allowed_in_Mbytes", None)
        a_elem_tol = _get_scalar("A_matrix_elements_tollerance", 0.0) or 0.0
        a_report_on = bool(rattrs.get("A_matrix_report_on"))

        bootstrap_errors: int | None = None
        boot_frac = _get_scalar("fraction_of_yobs_to_resample", 0.37) or 0.37
        boot_determine = bool(rattrs.get("determine_values_from_samples"))
        boot_resample_ycalc = bool(rattrs.get("resample_from_current_ycalc"))

        out_a_matrix_path: str | None = None
        a_matrix_prm_filter: str | None = (
            str(rattrs["A_matrix_prm_filter"]) if "A_matrix_prm_filter" in rattrs else None
        )

        temp_steps: list[TemperatureStep] = []
        top_temp_list = rattrs.get("temperature")

        for child in root.children:
            if not isinstance(child, DirectiveNode):
                continue
            kw = child.keyword
            cattrs = child.attrs
            cparams = child.node_params

            if kw == "approximate_A":
                approximate_a = True
                if "A_matrix_memory_allowed_in_Mbytes" in cparams or "A_matrix_memory_allowed_in_Mbytes" in cattrs:
                    v = _eval_param_scalar(
                        cparams.get("A_matrix_memory_allowed_in_Mbytes", cattrs.get("A_matrix_memory_allowed_in_Mbytes")),
                        doc,
                        child,
                    )
                    if v is not None:
                        a_mem_mb = v
                if "A_matrix_elements_tollerance" in cparams or "A_matrix_elements_tollerance" in cattrs:
                    v = _eval_param_scalar(
                        cparams.get("A_matrix_elements_tollerance", cattrs.get("A_matrix_elements_tollerance")),
                        doc,
                        child,
                    )
                    if v is not None:
                        a_elem_tol = v
                if bool(cattrs.get("A_matrix_report_on")):
                    a_report_on = True

            elif kw == "bootstrap_errors":
                if child.args:
                    n_boot = _eval_param_scalar(child.args[0], doc, child)
                    bootstrap_errors = int(round(n_boot)) if n_boot is not None else 200
                else:
                    bootstrap_errors = 200
                if "fraction_of_yobs_to_resample" in cparams or "fraction_of_yobs_to_resample" in cattrs:
                    v = _eval_param_scalar(
                        cparams.get("fraction_of_yobs_to_resample", cattrs.get("fraction_of_yobs_to_resample")),
                        doc,
                        child,
                    )
                    if v is not None:
                        boot_frac = v
                if bool(cattrs.get("determine_values_from_samples")):
                    boot_determine = True
                if bool(cattrs.get("resample_from_current_ycalc")):
                    boot_resample_ycalc = True

            elif kw == "temperature":
                t_arg = child.args[0] if child.args else None
                t_val = _eval_param_scalar(t_arg, doc, child) if t_arg is not None else None
                t_expr = t_arg.expr if isinstance(t_arg, ParamDef) else None
                sched_items = cattrs.get("temperature") or []
                sched_vals: list[float] = []
                sched_exprs: list[ExprNode | None] = []
                for item in sched_items:
                    sv = _eval_param_scalar(item, doc, child)
                    if sv is not None:
                        sched_vals.append(sv)
                        sched_exprs.append(item.expr if isinstance(item, ParamDef) else None)
                step = TemperatureStep(
                    temp=t_val,
                    temp_expr=t_expr,
                    schedule=sched_vals,
                    schedule_exprs=sched_exprs,
                    move_regardless=bool(
                        cattrs.get("move_to_the_next_temperature_regardless_of_the_change_in_rwp")
                    ),
                    save_best_after_rand=bool(cattrs.get("save_values_as_best_after_randomization")),
                    use_best_values=bool(cattrs.get("use_best_values")),
                    on_best_rewind=bool(cattrs.get("on_best_rewind") or rattrs.get("on_best_rewind")),
                )
                temp_steps.append(step)

        for node in root.iter_subtree():
            if isinstance(node, DirectiveNode) and node.keyword == "out_A_matrix":
                if node.args:
                    out_a_matrix_path = str(node.args[0])
                elif node.name:
                    out_a_matrix_path = str(node.name)
                if "A_matrix_prm_filter" in node.attrs:
                    a_matrix_prm_filter = str(node.attrs["A_matrix_prm_filter"])
                elif node.parent is not None and "A_matrix_prm_filter" in node.parent.attrs:
                    a_matrix_prm_filter = str(node.parent.attrs["A_matrix_prm_filter"])
            elif "A_matrix_prm_filter" in node.attrs and a_matrix_prm_filter is None:
                a_matrix_prm_filter = str(node.attrs["A_matrix_prm_filter"])

        # Handle load temperature items attached directly to TopNode.attrs["temperature"]
        if isinstance(top_temp_list, list) and top_temp_list:
            top_sched_vals: list[float] = []
            top_sched_exprs: list[ExprNode | None] = []
            for item in top_temp_list:
                sv = _eval_param_scalar(item, doc, root)
                if sv is not None:
                    top_sched_vals.append(sv)
                    top_sched_exprs.append(item.expr if isinstance(item, ParamDef) else None)
            if top_sched_vals:
                # Attach remaining load temperature items if no DirectiveNode consumed them,
                # or distribute into steps that have on_best_rewind & no direct schedule.
                unscheduled_rewind_steps = [
                    st
                    for st in temp_steps
                    if not st.schedule and st.temp is not None and not st.use_best_values and not st.save_best_after_rand
                ]
                if unscheduled_rewind_steps and len(top_sched_vals) >= len(unscheduled_rewind_steps):
                    chunk = max(1, len(top_sched_vals) // len(unscheduled_rewind_steps))
                    idx = 0
                    for s_i, st in enumerate(unscheduled_rewind_steps):
                        end = len(top_sched_vals) if s_i == len(unscheduled_rewind_steps) - 1 else idx + chunk
                        st.schedule = top_sched_vals[idx:end]
                        st.schedule_exprs = top_sched_exprs[idx:end]
                        idx = end
                elif temp_steps:
                    temp_steps.append(
                        TemperatureStep(
                            temp=None,
                            schedule=top_sched_vals,
                            schedule_exprs=top_sched_exprs,
                            on_best_rewind=bool(rattrs.get("on_best_rewind")),
                        )
                    )
                else:
                    temp_steps.append(
                        TemperatureStep(
                            temp=top_sched_vals[0],
                            schedule=top_sched_vals,
                            schedule_exprs=top_sched_exprs,
                            on_best_rewind=bool(rattrs.get("on_best_rewind")),
                        )
                    )

        first_temp = temp_steps[0].temp if temp_steps and temp_steps[0].temp is not None else None
        auto_t = bool(
            _has_flag("randomize_on_errors")
            and _has_flag("continue_after_convergence")
            and len(temp_steps) >= 2
        )
        iters_explicit = iters_raw is not None

        # Check xdds (and direct fit_obj children, e.g. Exclude + Robust_Refinement) for recal_weighting_on_iter
        recal_w = _has_flag("recal_weighting_on_iter") or any(
            bool(ch.attrs.get("recal_weighting_on_iter"))
            for xdd in doc.xdds
            for ch in xdd.children
        )

        src_name = getattr(doc, "source_name", "")
        inferred_base_dir: Path | None = None
        if src_name and not str(src_name).startswith("<"):
            p_src = Path(str(src_name))
            if p_src.parent != Path(".") or p_src.is_absolute():
                inferred_base_dir = p_src.parent

        return cls(
            iters=iters,
            num_cycles=num_cycles,
            num_runs=num_runs,
            marquardt_constant=mc_val,
            chi2_convergence_criteria=chi2_conv,
            do_errors=_has_flag("do_errors"),
            do_errors_include_restraints=_has_flag("do_errors_include_restraints"),
            do_errors_include_penalties=_has_flag("do_errors_include_penalties"),
            use_lu=_has_flag("use_LU"),
            use_lu_for_errors=_has_flag("use_LU_for_errors"),
            approximate_a=approximate_a,
            a_matrix_memory_mb=a_mem_mb,
            a_matrix_element_tol=a_elem_tol,
            a_matrix_report_on=a_report_on,
            percent_zeros_before_sparse_a=pct_zeros,
            no_normal_equations=_has_flag("no_normal_equations"),
            conserve_memory=_has_flag("conserve_memory"),
            line_min=_has_flag("line_min"),
            use_extrapolation=_has_flag("use_extrapolation"),
            continue_after_convergence=_has_flag("continue_after_convergence"),
            save_best_chi2=_has_flag("save_best_chi2"),
            randomize_on_errors=_has_flag("randomize_on_errors"),
            recal_weighting_on_iter=recal_w,
            only_penalties=_has_flag("only_penalties"),
            on_best_rewind=_has_flag("on_best_rewind"),
            no_limit_warnings=_has_flag("no_LIMIT_warnings"),
            pen_weight=pen_w,
            penalties_weighting_k1=pen_k1,
            penalties_weighting_k1_expr=pen_k1_expr,
            bootstrap_errors=bootstrap_errors,
            fraction_of_yobs_to_resample=boot_frac,
            determine_values_from_samples=boot_determine,
            resample_from_current_ycalc=boot_resample_ycalc,
            temperature=first_temp,
            auto_t=auto_t,
            temperature_schedule=temp_steps,
            rand_xyz=rand_xyz,
            seed=seed,
            del_approx=del_approx,
            quick_refine=quick_refine,
            quick_refine_remove=quick_refine_remove,
            c_matrix_normalized=_has_flag("C_matrix_normalized"),
            c_matrix=_has_flag("C_matrix"),
            a_matrix=_has_flag("A_matrix"),
            a_matrix_normalized=_has_flag("A_matrix_normalized"),
            out_a_matrix_path=out_a_matrix_path,
            a_matrix_prm_filter=a_matrix_prm_filter,
            system_a_matrix=rattrs.get("system_A_matrix"),
            verbose=verbose,
            base_dir=inferred_base_dir,
            iters_explicit=iters_explicit,
        )


@dataclass
class ActiveParamSpec:
    """Descriptor for an active refined (or virtual/auxiliary) parameter in an OptimizationProblem."""

    name: str
    value: float
    min_val: float = -math.inf
    max_val: float = math.inf
    del_step: float = 1e-6
    update_expr: ExprNode | None = None
    stop_when_expr: ExprNode | None = None
    val_on_continue_expr: ExprNode | None = None
    is_refined: bool = True
    eval_ctx: EvalContext | None = None
    param_id: int | None = None
    keyword: str = "prm"
    initial_value: float | None = None
    min_expr: ExprNode | None = None
    max_expr: ExprNode | None = None
    del_expr: ExprNode | None = None
    rand_xyz_expr: ExprNode | None = None
    param_def: ParamDef | None = None
    scope_node: AstNode | None = None
    limit_hit: tuple[str, float] | None = None
    aliased_keywords: tuple[str, ...] = ()
    scale_collapse_sign: int = 0
    lattice_step_links: tuple[tuple[float, float], ...] = ()
    is_width_driver: bool = False
    min_is_default: bool = False
    max_is_default: bool = False

    def __post_init__(self) -> None:
        self.value = float(self.value)
        if self.initial_value is None:
            self.initial_value = self.value
        else:
            self.initial_value = float(self.initial_value)
        self.min_val = float(self.min_val)
        self.max_val = float(self.max_val)
        if not math.isfinite(self.value):
            raise SolverConfigError(f"Parameter {self.name!r} has non-finite initial value {self.value}")
        if self.min_val > self.max_val:
            raise SolverConfigError(
                f"Conflicting box bounds for parameter {self.name!r}: min ({self.min_val}) > max ({self.max_val})"
            )
        if self.del_step <= 0.0 or not math.isfinite(self.del_step):
            self.del_step = 1e-6


@dataclass
class ParamResult:
    """Solved value, ESD, and limit status for a single parameter (compatible with out_writer)."""

    name: str
    value: float
    esd: float | None = None
    limit_tag: str | None = None
    limit_kind: str | None = None
    limit_val: float | None = None
    refined: bool = True
    param_id: int | None = None


@dataclass(frozen=True)
class LivePatternFrame:
    """Lightweight 1D pattern frame emitted on accepted iterations during live animation."""

    xdd_idx: int
    x: np.ndarray
    y_obs: np.ndarray
    y_calc: np.ndarray
    y_diff: np.ndarray


@dataclass
class IterationSnapshot:
    """Per-iteration state snapshot passed to observers and stored in SolveResult.history."""

    cycle: int
    iter: int
    chi2: float
    r_wp: float
    r_p: float
    r_exp: float
    gof: float
    marquardt_lambda: float
    step_norm: float
    accepted: bool
    temperature: float | None = None
    theta: np.ndarray | None = None
    params: dict[str, float] = field(default_factory=dict)
    patterns_snapshot: list[LivePatternFrame] | None = field(default=None, repr=False)


@dataclass
class SolveResult:
    """Complete solver output compatible with out_writer._ResultView and M4.3+ consumers."""

    theta: np.ndarray
    esds: dict[int | str, float] = field(default_factory=dict)
    cov_matrix: np.ndarray | None = None
    c_matrix: np.ndarray | None = None
    corr_matrix_normalized: np.ndarray | None = None
    corr_labels: list[str] = field(default_factory=list)
    a_matrix: np.ndarray | None = None
    a_matrix_normalized: np.ndarray | None = None
    params: dict[int | str, ParamResult] = field(default_factory=dict)
    limits: dict[int | str, tuple[str, float]] = field(default_factory=dict)
    chi2: float = 0.0
    chi2_data: float = 0.0
    r_wp: float = 0.0
    r_p: float = 0.0
    r_exp: float = 0.0
    gof: float = 0.0
    r_wp_dash: float | None = None
    r_p_dash: float | None = None
    r_exp_dash: float | None = None
    weighted_dw: float = 0.0
    converged: bool = False
    stop_reason: str = ""
    iters_run: int = 0
    cycles_run: int = 1
    limit_hits: dict[int | str, tuple[str, float]] = field(default_factory=dict)
    history: list[IterationSnapshot] = field(default_factory=list)
    prm_history: list[dict[str, Any]] = field(default_factory=list)
    rwp_history: list[float] = field(default_factory=list)
    a_matrix_report: dict[str, Any] | None = None
    extra_state: dict[str, Any] = field(default_factory=dict)
    callbacks: dict[str, Any] = field(default_factory=dict)

    @property
    def corr_matrix(self) -> np.ndarray | None:
        return self.corr_matrix_normalized

    @property
    def C_matrix_normalized(self) -> np.ndarray | None:
        return self.corr_matrix_normalized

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


@dataclass
class FitStats:
    """Fit quality metrics computed from residuals, weights, and y_obs."""

    chi2_data: float
    chi2_total: float
    r_wp: float
    r_p: float
    r_exp: float
    gof: float
    weighted_dw: float
    r_wp_dash: float | None = None
    r_p_dash: float | None = None
    r_exp_dash: float | None = None
    dof: int = 1


def _precompute_fit_stats_static(
    y_obs: np.ndarray | None,
    weights: np.ndarray,
    bkg: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, int, float, float, float | None, float | None]:
    w = np.asarray(weights, dtype=np.float64)
    m = int(w.size)
    w_safe = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    sqrt_w_safe = np.sqrt(w_safe)
    denom_w = 0.0
    denom_p = 0.0
    denom_wd: float | None = None
    denom_pd: float | None = None
    if y_obs is not None and len(y_obs) == m:
        y = np.asarray(y_obs, dtype=np.float64)
        denom_w = float(np.dot(w_safe, y * y))
        denom_p = float(np.sum(np.abs(y)))
        if bkg is not None and len(bkg) == m:
            y_sub = y - np.asarray(bkg, dtype=np.float64)
            denom_wd = float(np.dot(w_safe, y_sub * y_sub))
            denom_pd = float(np.sum(np.abs(y_sub)))
    return (w_safe, sqrt_w_safe, m, denom_w, denom_p, denom_wd, denom_pd)


def compute_fit_stats(
    y_obs: np.ndarray | None,
    residuals: np.ndarray,
    weights: np.ndarray,
    n_active: int,
    *,
    bkg: np.ndarray | None = None,
    penalty_chi2: float = 0.0,
    restraint_chi2: float = 0.0,
    only_penalties: bool = False,
    precomp: tuple[np.ndarray, np.ndarray, int, float, float, float | None, float | None] | None = None,
) -> FitStats:
    """Compute TOPAS V6 R-factors, GoF, chi2, and weighted Durbin-Watson statistics."""
    r = np.asarray(residuals, dtype=np.float64)
    m = int(r.size)

    if only_penalties or m == 0:
        total = float(penalty_chi2 + restraint_chi2)
        if not math.isfinite(total):
            total = 0.0
        return FitStats(
            chi2_data=0.0,
            chi2_total=total,
            r_wp=total,
            r_p=0.0,
            r_exp=0.0,
            gof=0.0,
            weighted_dw=0.0,
            dof=1,
        )

    dof = max(1, m - max(0, int(n_active)))
    if precomp is not None and precomp[2] == m:
        w_safe, sqrt_w_safe, _, denom_w, denom_p, denom_wd, denom_pd = precomp
        wr = sqrt_w_safe * r
        chi2_data = float(np.dot(wr, wr))
        chi2_total = chi2_data + float(penalty_chi2) + float(restraint_chi2)
        r_abs_sum = float(np.sum(np.abs(r)))
        if y_obs is not None and len(y_obs) == m:
            r_wp = 100.0 * math.sqrt(chi2_data / denom_w) if denom_w > 0.0 else 0.0
            r_p = 100.0 * r_abs_sum / denom_p if denom_p > 0.0 else 0.0
            r_exp = 100.0 * math.sqrt(dof / denom_w) if denom_w > 0.0 else 0.0
        else:
            r_wp = 0.0
            r_p = 0.0
            r_exp = 0.0
        gof = math.sqrt(chi2_data / dof) if chi2_data >= 0.0 else 0.0
        if m >= 2 and chi2_data > 0.0:
            dwr = wr[1:] - wr[:-1]
            weighted_dw = float(np.dot(dwr, dwr) / chi2_data)
        else:
            weighted_dw = 0.0
        if denom_wd is not None and denom_pd is not None:
            r_wp_dash: float | None = 100.0 * math.sqrt(chi2_data / denom_wd) if denom_wd > 0.0 else 0.0
            r_p_dash: float | None = 100.0 * r_abs_sum / denom_pd if denom_pd > 0.0 else 0.0
            r_exp_dash: float | None = 100.0 * math.sqrt(dof / denom_wd) if denom_wd > 0.0 else 0.0
        else:
            r_wp_dash = None
            r_p_dash = None
            r_exp_dash = None
        return FitStats(
            chi2_data=chi2_data,
            chi2_total=chi2_total,
            r_wp=r_wp,
            r_p=r_p,
            r_exp=r_exp,
            gof=gof,
            weighted_dw=weighted_dw,
            r_wp_dash=r_wp_dash,
            r_p_dash=r_p_dash,
            r_exp_dash=r_exp_dash,
            dof=dof,
        )

    w = np.asarray(weights, dtype=np.float64)
    w_safe = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    chi2_data = float(np.sum(w_safe * (r * r)))
    chi2_total = chi2_data + float(penalty_chi2) + float(restraint_chi2)

    r_abs_sum_fb: float | None = None
    if y_obs is not None and len(y_obs) == m:
        y = np.asarray(y_obs, dtype=np.float64)
        denom_w = float(np.sum(w_safe * (y * y)))
        denom_p = float(np.sum(np.abs(y)))
        r_abs_sum_fb = float(np.sum(np.abs(r)))
        r_wp = 100.0 * math.sqrt(chi2_data / denom_w) if denom_w > 0.0 else 0.0
        r_p = 100.0 * r_abs_sum_fb / denom_p if denom_p > 0.0 else 0.0
        r_exp = 100.0 * math.sqrt(dof / denom_w) if denom_w > 0.0 else 0.0
    else:
        r_wp = 0.0
        r_p = 0.0
        r_exp = 0.0

    gof = math.sqrt(chi2_data / dof) if chi2_data >= 0.0 else 0.0

    if m >= 2 and chi2_data > 0.0:
        wr = np.sqrt(w_safe) * r
        weighted_dw = float(np.sum(np.diff(wr) ** 2) / chi2_data)
    else:
        weighted_dw = 0.0

    r_wp_dash = None
    r_p_dash = None
    r_exp_dash = None
    if bkg is not None and y_obs is not None and len(bkg) == m and len(y_obs) == m:
        y_sub = np.asarray(y_obs, dtype=np.float64) - np.asarray(bkg, dtype=np.float64)
        denom_wd = float(np.sum(w_safe * (y_sub * y_sub)))
        denom_pd = float(np.sum(np.abs(y_sub)))
        if r_abs_sum_fb is None:
            r_abs_sum_fb = float(np.sum(np.abs(r)))
        r_wp_dash = 100.0 * math.sqrt(chi2_data / denom_wd) if denom_wd > 0.0 else 0.0
        r_p_dash = 100.0 * r_abs_sum_fb / denom_pd if denom_pd > 0.0 else 0.0
        r_exp_dash = 100.0 * math.sqrt(dof / denom_wd) if denom_wd > 0.0 else 0.0

    return FitStats(
        chi2_data=chi2_data,
        chi2_total=chi2_total,
        r_wp=r_wp,
        r_p=r_p,
        r_exp=r_exp,
        gof=gof,
        weighted_dw=weighted_dw,
        r_wp_dash=r_wp_dash,
        r_p_dash=r_p_dash,
        r_exp_dash=r_exp_dash,
        dof=dof,
    )


def _format_limit_tag_str(kind: str, bound: float) -> str:
    bval = 0.0 if bound == 0.0 else float(bound)
    if bval.is_integer() and abs(bval) < 1e12:
        bstr = str(int(bval))
    else:
        bstr = f"{bval:.9g}"
    return f"_LIMIT_{kind}_{bstr}"


class OptimizationProblem:
    """Unified parameter, residual, restraint/penalty, and AST trigger container."""

    def __init__(
        self,
        params: Sequence[ActiveParamSpec],
        eval_residuals: Callable[[np.ndarray], np.ndarray],
        eval_weights: Callable[[], np.ndarray],
        *,
        eval_yobs: Callable[[], np.ndarray] | None = None,
        eval_bkg: Callable[[], np.ndarray] | None = None,
        eval_weights_for_theta: Callable[[np.ndarray], np.ndarray] | None = None,
        eval_penalties: Callable[[np.ndarray], np.ndarray] | None = None,
        eval_penalty_scalars: Callable[[np.ndarray], np.ndarray] | None = None,
        eval_restraints: Callable[[np.ndarray], np.ndarray] | None = None,
        eval_jacobian: Callable[[np.ndarray], np.ndarray] | None = None,
        eval_normal_eqs: Callable[..., tuple[np.ndarray | None, np.ndarray, np.ndarray]] | None = None,
        eval_chi2_override: Callable[[np.ndarray], float] | None = None,
        doc: InpDocument | None = None,
        config: SolverConfig | None = None,
        unrefined_params: Sequence[ActiveParamSpec] | None = None,
        x_range: tuple[float, float] | None = None,
        yobs_dx_callback: Callable[[float], float] | None = None,
        xdd_eval_envs: dict[
            int,
            tuple[tuple[float, float] | None, Callable[[float], float] | None, float | None],
        ]
        | None = None,
        callbacks: Mapping[str, Any] | None = None,
        default_reserved: Mapping[str, float] | None = None,
        eval_restraints_and_jac: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray] | None] | None = None,
        eval_penalty_terms_and_derivs: Callable[[np.ndarray], tuple[float, np.ndarray, np.ndarray] | None] | None = None,
        eval_penalty_hessian_act: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray | None] | None = None,
        pattern_plot_meta: Sequence[tuple[int, int, int, np.ndarray]] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self.params: list[ActiveParamSpec] = list(params)
        self.unrefined_params: list[ActiveParamSpec] = list(unrefined_params or [])
        self.eval_residuals = eval_residuals
        self.eval_weights = eval_weights
        self.eval_yobs = eval_yobs
        self.eval_bkg = eval_bkg
        self.eval_weights_for_theta = eval_weights_for_theta
        self.eval_penalties = eval_penalties
        self.eval_penalty_scalars = eval_penalty_scalars
        self.eval_restraints = eval_restraints
        self.eval_restraints_and_jac = eval_restraints_and_jac
        self.eval_penalty_terms_and_derivs = eval_penalty_terms_and_derivs
        self.eval_penalty_hessian_act = eval_penalty_hessian_act
        self.eval_jacobian = eval_jacobian
        self.eval_normal_eqs = eval_normal_eqs
        self.eval_chi2_override = eval_chi2_override
        self.doc = doc
        self.config = config if config is not None else (SolverConfig.from_inp(doc) if doc is not None else SolverConfig())
        self.x_range = x_range
        self._yobs_dx_cb = yobs_dx_callback
        self.xdd_eval_envs: dict[
            int,
            tuple[tuple[float, float] | None, Callable[[float], float] | None, float | None],
        ] = dict(xdd_eval_envs) if xdd_eval_envs else {}
        self.callbacks: dict[str, Any] = dict(callbacks) if callbacks else {}
        self.default_reserved: dict[str, float] = dict(default_reserved) if default_reserved else {}
        self._live_solver_reserved: dict[str, float] = {}
        self.qpa_env_provider: Callable[
            [np.ndarray, AstNode | None],
            tuple[dict[str, float], dict[str, float]],
        ] | None = None
        self.qpa_full_env_provider: Callable[
            [np.ndarray, AstNode | None],
            tuple[dict[str, float], dict[str, float], dict[int, float], dict[str, Any]],
        ] | None = None
        self.last_break_cycle_requested: bool = False
        self.prefer_bfgs_pen_hess: bool = False
        self._site_coord_targets_cache_key: tuple[int, tuple[int, ...]] | None = None
        self._site_coord_targets_cache: list[tuple[tuple[SiteNode, StrNode | None, int, float, bool], ...]] = []
        self._sg_by_str_cache: dict[int, Any] = {}
        self.pattern_plot_meta: tuple[tuple[int, int, int, np.ndarray], ...] = tuple(
            pattern_plot_meta or ()
        )
        self.should_stop: Callable[[], bool] | None = should_stop

        # Validate unique/finite parameter specs
        for spec in self.params:
            if spec.min_val > spec.max_val:
                raise SolverConfigError(
                    f"Conflicting box bounds for {spec.name!r}: min {spec.min_val} > max {spec.max_val}"
                )

    @property
    def n_params(self) -> int:
        return len(self.params)

    def initial_theta(self) -> np.ndarray:
        return np.array([float(p.value) for p in self.params], dtype=np.float64)

    def param_names(self) -> list[str]:
        return [p.name for p in self.params]

    def corr_labels(self) -> list[str]:
        labels: list[str] = []
        for p in self.params:
            pdef = p.param_def
            if pdef is not None:
                if pdef.is_local:
                    labels.append(f"{pdef.name}_{pdef.id}")
                elif pdef.is_auto:
                    labels.append(f"{pdef.keyword}{pdef.id}_")
                else:
                    labels.append(pdef.name)
            else:
                labels.append(p.name)
        return labels

    def build_id_dict(self, theta: np.ndarray) -> tuple[dict[int, float], dict[str, Any]]:
        """Build `param_id -> value` map (excluding equation params) and virtual `name -> value` map."""
        th_arr = np.asarray(theta, dtype=np.float64)
        th_key = th_arr.tobytes()
        cached = getattr(self, "_last_id_dict_cache", None)
        if cached is not None and cached[0] == th_key:
            return dict(cached[1]), dict(cached[2])
        _unr_cache = getattr(self, "_unrefined_id_dict_cache", None)
        _n_unr = len(self.unrefined_params)
        if _unr_cache is None or _unr_cache[0] != _n_unr:
            _u_ids: dict[int, float] = {}
            _u_nms: dict[str, Any] = {}
            for p in self.unrefined_params:
                if p.param_def is not None and p.param_def.expr is not None:
                    continue
                val = float(p.value)
                if p.param_id is not None:
                    _u_ids[int(p.param_id)] = val
                elif p.name and not p.name.startswith("__anon_"):
                    _u_nms[p.name] = val
            _act_pairs: list[tuple[int, int | None, str | None]] = []
            for j, p in enumerate(self.params):
                if p.param_id is not None:
                    _act_pairs.append((j, int(p.param_id), None))
                elif p.name and not p.name.startswith("__anon_"):
                    _act_pairs.append((j, None, p.name))
            _unr_cache = (_n_unr, _u_ids, _u_nms, tuple(_act_pairs))
            setattr(self, "_unrefined_id_dict_cache", _unr_cache)
        id_values = dict(_unr_cache[1])
        name_overrides = dict(_unr_cache[2])
        th_list = th_arr.tolist()
        for j, pid, pnm in _unr_cache[3]:
            if pid is not None:
                id_values[pid] = th_list[j]
            else:
                name_overrides[pnm] = th_list[j]
        setattr(self, "_last_id_dict_cache", (th_key, id_values, name_overrides))
        return dict(id_values), dict(name_overrides)

    def build_state_dict(self, theta: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Build name->value mapping for non-equation, non-local CAS parameters at theta."""
        state: dict[str, Any] = {}
        for p in self.unrefined_params:
            if p.param_def is not None and (p.param_def.expr is not None or p.param_def.is_local):
                continue
            if p.name and not p.name.startswith("__anon_"):
                state[p.name] = float(p.value)
        for j, p in enumerate(self.params):
            val = float(theta[j])
            pdef = p.param_def
            if pdef is not None:
                if not pdef.is_anonymous and not pdef.is_local:
                    state[pdef.name] = val
            elif p.name:
                state[p.name] = val
        if extra:
            state.update(extra)
        return state

    def resolve_scope_eval_env(
        self,
        scope_node: AstNode | None,
    ) -> tuple[tuple[float, float] | None, Callable[[float], float] | None, float | None]:
        """Resolve `(x_range, yobs_dx_cb, lam_a)` for the nearest enclosing XDD of `scope_node`."""
        cur = scope_node
        while cur is not None:
            if getattr(cur, "node_type", None) in ("xdd", "xdd_scr") and id(cur) in self.xdd_eval_envs:
                return self.xdd_eval_envs[id(cur)]
            cur = getattr(cur, "parent", None)
        if self.doc is not None and id(self.doc.root) in self.xdd_eval_envs:
            return self.xdd_eval_envs[id(self.doc.root)]
        return (self.x_range, self._yobs_dx_cb, None)

    def _make_ctx(
        self,
        theta: np.ndarray,
        scope_node: AstNode | None = None,
        reserved: dict[str, float] | None = None,
        rng: random.Random | None = None,
        val_override: float | None = None,
        change_override: float | None = None,
    ) -> EvalContext:
        qpa_names: dict[str, float] = {}
        qpa_res: dict[str, float] = {}
        qpa_id_vals: dict[int, float] = {}
        qpa_cbs: dict[str, Any] = {}
        _qpa_full_tup: tuple[dict[str, float], dict[str, float], dict[int, float], dict[str, Any]] | None = None
        if self.qpa_full_env_provider is not None:
            qpa_names, qpa_res, qpa_id_vals, qpa_cbs = self.qpa_full_env_provider(theta, scope_node)
            _qpa_full_tup = (qpa_names, qpa_res, qpa_id_vals, qpa_cbs)
        elif self.qpa_env_provider is not None:
            qpa_names, qpa_res = self.qpa_env_provider(theta, scope_node)
        eff_reserved = dict(self.default_reserved)
        if self._live_solver_reserved:
            eff_reserved.update(self._live_solver_reserved)
        if reserved:
            eff_reserved.update(reserved)
        eff_reserved.setdefault("Cycle_Iter", 0.0)
        eff_reserved.setdefault("Cycle", 0.0)
        eff_reserved.setdefault("Iter", 0.0)
        eff_reserved.setdefault("T", 0.0)
        if qpa_res:
            for k, v in qpa_res.items():
                eff_reserved.setdefault(k, v)
        eff_cbs = dict(self.callbacks)
        if qpa_cbs:
            eff_cbs.update(qpa_cbs)
        if self.doc is not None:
            id_values, name_overrides = self.build_id_dict(theta)
            if qpa_names:
                name_overrides.update(qpa_names)
            if qpa_id_vals:
                id_values.update(qpa_id_vals)
            ctx = build_scoped_eval_context(
                self.doc,
                id_values,
                name_overrides=name_overrides or None,
                scope_node=scope_node,
                reserved=eff_reserved or None,
                rng=rng,
                callbacks=eff_cbs or None,
            )
            if qpa_id_vals:
                setattr(ctx, "_solver_qpa_id_values", qpa_id_vals)
            if _qpa_full_tup is not None:
                setattr(ctx, "_solver_qpa_full", _qpa_full_tup)
        else:
            state = self.build_state_dict(theta)
            if qpa_names:
                state.update(qpa_names)
            ctx = EvalContext(params=state)
            ctx.get_attr = lambda *args: ctx.reserved.get(str(args[0]), ctx.params.get(str(args[0]), 0.0)) if args else 0.0
            if eff_reserved:
                ctx.reserved.update(eff_reserved)
            if eff_cbs:
                ctx.callbacks.update(eff_cbs)
            if rng is not None:
                ctx.rng = rng
        eff_x_range, eff_yobs_dx_cb, eff_lam_a = self.resolve_scope_eval_env(scope_node)
        if eff_x_range is not None:
            ctx.reserved.setdefault("X1", float(eff_x_range[0]))
            ctx.reserved.setdefault("X2", float(eff_x_range[1]))
        if eff_lam_a is not None:
            ctx.reserved.setdefault("Lam", float(eff_lam_a))
        ctx.reserved.setdefault("Peak_Calculation_Step", 0.01)
        if val_override is not None:
            ctx.reserved["Val"] = float(val_override)
        if change_override is not None:
            ctx.reserved["Change"] = float(change_override)
        if eff_yobs_dx_cb is not None:
            ctx.callbacks.setdefault("Yobs_dx_at", eff_yobs_dx_cb)
        setattr(ctx, "_solver_param_names", [sp.name for sp in self.params])
        setattr(ctx, "_solver_param_ids", [sp.param_id for sp in self.params])
        return ctx

    def refresh_dynamic_bounds(
        self,
        theta: np.ndarray,
        reserved: dict[str, float] | None = None,
    ) -> None:
        """Re-evaluate dynamic min/max/del expressions (e.g., Val-dependent Table 2-1 bounds)."""
        if reserved:
            for rk in ("Iter", "Cycle", "Cycle_Iter", "T"):
                if rk in reserved:
                    self._live_solver_reserved[rk] = float(reserved[rk])
        _dyn_meta = getattr(self, "_dyn_bound_meta", None)
        if _dyn_meta is None or _dyn_meta[0] is not self.params or getattr(self, "_dyn_needs_rebuild", False):
            _dyn_pairs = tuple(
                (j, spec)
                for j, spec in enumerate(self.params)
                if not getattr(spec, "_static_bounds_done", False)
                and (spec.min_expr is not None or spec.max_expr is not None or spec.del_expr is not None)
            )
            _dyn_meta = (self.params, _dyn_pairs)
            try:
                setattr(self, "_dyn_bound_meta", _dyn_meta)
                setattr(self, "_dyn_needs_rebuild", False)
                setattr(self, "_dyn_val_state", None)
            except Exception:
                pass
        _dyn_pairs = _dyn_meta[1]
        if not _dyn_pairs:
            return
        self._bounds_epoch = int(getattr(self, "_bounds_epoch", 0)) + 1  # type: ignore[attr-defined]
        _vs_plan = getattr(self, "_val_shift_fast_plan", None)
        if _vs_plan is not None and _vs_plan[0] is _dyn_pairs:
            if _vs_plan[1] is not False:
                for _j_v, _sp_v, _omin_v, _omax_v in _vs_plan[1]:
                    _th_v = float(theta[_j_v])
                    if _omin_v is not None:
                        _sp_v.min_val = _th_v + _omin_v
                    if _omax_v is not None:
                        _sp_v.max_val = _th_v + _omax_v
                return
        else:
            _can_vs = True
            _vs_rows: list[tuple[int, ActiveParamSpec, float | None, float | None]] = []
            for _j_v, _sp_v in _dyn_pairs:
                _fbc_v = getattr(_sp_v, "_fast_bound_cache", None)
                if _fbc_v is None:
                    _can_vs = False
                    break
                _pmn_v, _pmx_v, _pdl_v, _pc_v = _fbc_v
                if _pc_v or not (_pdl_v[0] and _pdl_v[1] is None):
                    _can_vs = False
                    break
                if _pmn_v[0] and _pmn_v[1] is None:
                    _omin_v: float | None = None
                elif _pmn_v[0] and getattr(_pmn_v[1], "_val_shift_off", None) is not None:
                    _omin_v = float(_pmn_v[1]._val_shift_off)
                else:
                    _can_vs = False
                    break
                if _pmx_v[0] and _pmx_v[1] is None:
                    _omax_v: float | None = None
                elif _pmx_v[0] and getattr(_pmx_v[1], "_val_shift_off", None) is not None:
                    _omax_v = float(_pmx_v[1]._val_shift_off)
                else:
                    _can_vs = False
                    break
                if _omin_v is not None and _omax_v is not None and _omin_v > _omax_v:
                    _can_vs = False
                    break
                _vs_rows.append((_j_v, _sp_v, _omin_v, _omax_v))
            if _can_vs and _vs_rows:
                _vs_plan = (_dyn_pairs, tuple(_vs_rows))
                try:
                    setattr(self, "_val_shift_fast_plan", _vs_plan)
                except Exception:
                    pass
                for _j_v, _sp_v, _omin_v, _omax_v in _vs_plan[1]:
                    _th_v = float(theta[_j_v])
                    if _omin_v is not None:
                        _sp_v.min_val = _th_v + _omin_v
                    if _omax_v is not None:
                        _sp_v.max_val = _th_v + _omax_v
                return
            elif all(getattr(sp_x, "_fast_bound_cache", None) is not None for _, sp_x in _dyn_pairs):
                try:
                    setattr(self, "_val_shift_fast_plan", (_dyn_pairs, False))
                except Exception:
                    pass
        _val_state = getattr(self, "_dyn_val_state", None)
        if _val_state is not None and _val_state[0] is _dyn_pairs:
            _, _v_idx_arr, _v_last_arr, _v_pairs, _o_pairs = _val_state
            _cur_v_arr = theta[_v_idx_arr]
            _changed_pos = np.flatnonzero(_cur_v_arr != _v_last_arr)
            if _changed_pos.size == 0 and not _o_pairs:
                return
            _iter_pairs: Any = [_v_pairs[_ci] for _ci in _changed_pos]
            if _o_pairs:
                _iter_pairs.extend(_o_pairs)
            _fast_val_update = True
        else:
            _iter_pairs = _dyn_pairs
            _fast_val_update = False
        doc_fns = self.doc.functions if self.doc is not None else {}
        ctx_by_scope: dict[int, EvalContext] = {}
        _can_cache_bctx = (
            self.doc is not None
            and self.qpa_full_env_provider is None
            and self.qpa_env_provider is None
            and not getattr(self.doc, "_active_attr_overrides", None)
        )
        _bctx_synced = False
        _fb_maps_pair: tuple[Any, Any] | None = None
        for j, spec in _iter_pairs:
            if getattr(spec, "_static_bounds_done", False):
                setattr(self, "_dyn_needs_rebuild", True)
                continue
            val = float(theta[j])

            if (
                spec.min_val == getattr(spec, "_last_fast_b_min", None)
                and spec.max_val == getattr(spec, "_last_fast_b_max", None)
                and val == getattr(spec, "_last_fast_b_val", None)
                and getattr(spec, "_last_fast_b_del", None) == spec.del_step
            ):
                continue

            fb_cache = getattr(spec, "_fast_bound_cache", None)
            if fb_cache is None:
                def _prep_fast_bound(ex: ExprNode | None):
                    if ex is None:
                        return (True, None, ())
                    if self.doc is not None and self.doc.expr_has_volatile_constant(ex, spec.scope_node):
                        return (False, None, ())
                    comp = compile_fast_scalar_eval(ex, doc_fns)
                    if comp is not None:
                        fn_b, ext_b = comp
                        if set(ext_b).issubset({"Val", "Pi", "Deg", "Rad"}):
                            return (True, fn_b, ext_b)
                    if (
                        self.doc is not None
                        and not getattr(self.doc, "_active_attr_overrides", None)
                        and isinstance(ex, BinaryOpNode)
                        and ex.op in ("+", "-")
                        and isinstance(ex.left, VarNode)
                        and ex.left.name == "Val"
                    ):
                        if isinstance(ex.right, LiteralNode) and isinstance(ex.right.value, (int, float)):
                            _rv_lit = float(ex.right.value)
                            if math.isfinite(_rv_lit):
                                _sh_lit = _rv_lit if ex.op == "+" else -_rv_lit
                                _fn_lit = lambda args_b, _s=_sh_lit: args_b[0] + _s
                                setattr(_fn_lit, "_val_shift_off", _sh_lit)
                                return (True, _fn_lit, ("Val",))
                        try:
                            from crystra.inp._vm_bridge import VmActiveIndexMap, compile_expr_to_vm, get_native_vm
                            _vm_fb = get_native_vm()
                            if _vm_fb is not None:
                                nonlocal _fb_maps_pair
                                if _fb_maps_pair is None:
                                    _aid_fb_d = {int(sp_f.param_def.id): idx_f for idx_f, sp_f in enumerate(self.params) if sp_f.param_def is not None}
                                    _anm_fb_d = {sp_f.name: idx_f for idx_f, sp_f in enumerate(self.params) if sp_f.name and not sp_f.name.startswith("__anon_")}
                                    _fb_maps_pair = (
                                        VmActiveIndexMap(_aid_fb_d, is_int_key=True),
                                        VmActiveIndexMap(_anm_fb_d, is_int_key=False),
                                    )
                                _cr_fb = compile_expr_to_vm(
                                    ex.right,
                                    self.doc,
                                    scope_node=spec.scope_node,
                                    mode="scalar",
                                    scalar_res_keys=frozenset({"Pi", "Deg", "Rad"}),
                                    active_id_to_idx=_fb_maps_pair[0],
                                    active_name_to_idx=_fb_maps_pair[1],
                                    allow_callbacks=False,
                                )
                                if _cr_fb is not None and not _cr_fb.has_constant and not _cr_fb.res_scalar_specs:
                                    _all_static_r = all(
                                        ai_r < 0
                                        and sl_r < len(_cr_fb.base_pdefs)
                                        and _cr_fb.base_pdefs[sl_r] is not None
                                        and not _cr_fb.base_pdefs[sl_r].is_refined
                                        and _cr_fb.base_pdefs[sl_r].expr is None
                                        for sl_r, (_p, _n, _a, _iv, ai_r) in enumerate(_cr_fb.base_prm_specs)
                                    )
                                    if _all_static_r:
                                        _bp_r = np.array([float(_cr_fb.base_pdefs[sl_r].initial_value) for sl_r in range(len(_cr_fb.base_prm_specs))], dtype=np.float64)
                                        _ok_r, _rv_r = _vm_fb.eval_scalar(_cr_fb.program, _bp_r, np.empty(0, dtype=np.float64), [])
                                        if _ok_r and math.isfinite(_rv_r):
                                            _sh_v = float(_rv_r) if ex.op == "+" else -float(_rv_r)
                                            _fn_v = lambda args_b, _s=_sh_v: args_b[0] + _s
                                            setattr(_fn_v, "_val_shift_off", _sh_v)
                                            return (True, _fn_v, ("Val",))
                        except Exception:
                            pass
                        # Fallback for Val +/- pure-static Get(...) expressions (e.g. Val - 1 / Get(a))
                        try:
                            _act_nms_fb = getattr(self, "_fb_act_names", None)
                            if _act_nms_fb is None:
                                _act_nms_fb = frozenset(sp_f.name for sp_f in self.params if sp_f.name)
                                _act_pids_fb = frozenset(int(sp_f.param_id) for sp_f in self.params if sp_f.param_id is not None)
                                _unref_dyn_fb = frozenset(
                                    int(u_f.param_id)
                                    for u_f in self.unrefined_params
                                    if u_f.param_id is not None and (
                                        u_f.val_on_continue_expr is not None or u_f.update_expr is not None or u_f.rand_xyz_expr is not None
                                    )
                                )
                                setattr(self, "_fb_act_names", _act_nms_fb)
                                setattr(self, "_fb_act_pids", _act_pids_fb)
                                setattr(self, "_fb_unref_dyn_pids", _unref_dyn_fb)
                            else:
                                _act_pids_fb = getattr(self, "_fb_act_pids")
                                _unref_dyn_fb = getattr(self, "_fb_unref_dyn_pids")

                            def _expr_pure_static_sc(node_e: ExprNode, sc_e: AstNode | None) -> bool:
                                if self.doc.expr_has_volatile_constant(node_e, sc_e):
                                    return False
                                _seen_pd: set[int] = set()
                                _q_pd: list[tuple[ExprNode, AstNode | None]] = [(node_e, sc_e)]
                                while _q_pd:
                                    cur_ex, cur_sc = _q_pd.pop()
                                    refs_c = _collect_all_expr_refs(cur_ex, doc_fns) if "_collect_all_expr_refs" in globals() else cur_ex.referenced_params(doc_fns)
                                    for rn_c in refs_c:
                                        if rn_c in ("Val", "Change", "Iter", "Cycle", "Cycle_Iter", "T", "r_wp", "gof", "Rand", "Lor", "Yobs", "Yobs_dx_at", "Bkg_at"):
                                            return False
                                        if rn_c in _act_nms_fb:
                                            return False
                                        pd_c = self.doc._lookup_param_in_scope(rn_c, cur_sc)
                                        if pd_c is None:
                                            if rn_c in ("Pi", "Deg", "Rad"):
                                                continue
                                            return False
                                        pid_c = int(pd_c.id)
                                        if pid_c in _act_pids_fb or pid_c in _unref_dyn_pids_fb or pd_c.is_refined:
                                            return False
                                        if pd_c.val_on_continue_expr is not None or pd_c.update_expr is not None or pd_c.rand_xyz_expr is not None:
                                            return False
                                        if pd_c.expr is not None and pid_c not in _seen_pd:
                                            _seen_pd.add(pid_c)
                                            _q_pd.append((pd_c.expr, pd_c.owner_node or pd_c.scope_node or cur_sc))
                                return True

                            if _expr_pure_static_sc(ex.right, spec.scope_node):
                                _id_st_b, _nm_st_b = self.build_id_dict(theta)
                                _ctx_st_b = build_scoped_eval_context(
                                    self.doc,
                                    _id_st_b,
                                    scope_node=spec.scope_node,
                                    name_overrides=_nm_st_b,
                                )
                                _rv_st = float(ex.right.eval_float(_ctx_st_b))
                                if math.isfinite(_rv_st):
                                    _sh_st = _rv_st if ex.op == "+" else -_rv_st
                                    _fn_st = lambda args_b, _s=_sh_st: args_b[0] + _s
                                    setattr(_fn_st, "_val_shift_off", _sh_st)
                                    return (True, _fn_st, ("Val",))
                        except Exception:
                            pass
                    return (False, None, ())

                def _is_pure_const(ex: Any) -> bool:
                    if ex is None or isinstance(ex, LiteralNode):
                        return True
                    if isinstance(ex, UnaryOpNode):
                        return _is_pure_const(ex.operand)
                    if isinstance(ex, BinaryOpNode):
                        return _is_pure_const(ex.left) and _is_pure_const(ex.right)
                    if isinstance(ex, CallNode):
                        fn_l = str(ex.func).lower()
                        if fn_l in ("rand", "get", "lor", "yobs", "yobs_dx_at", "bkg_at", "val", "change", "prm_there", "obj_there"):
                            return False
                        if doc_fns and ex.func in doc_fns:
                            return False
                        return all(_is_pure_const(a) for a in ex.args)
                    return False

                fb_cache = (
                    _prep_fast_bound(spec.min_expr),
                    _prep_fast_bound(spec.max_expr),
                    _prep_fast_bound(spec.del_expr),
                    _is_pure_const(spec.min_expr) and _is_pure_const(spec.max_expr) and _is_pure_const(spec.del_expr),
                )
                setattr(spec, "_fast_bound_cache", fb_cache)

            p_min_b, p_max_b, p_del_b, all_pure_const = fb_cache
            if (
                not all_pure_const
                and p_min_b[0]
                and p_max_b[0]
                and p_del_b[0]
                and val == getattr(spec, "_last_fast_b_val", None)
                and getattr(spec, "_last_fast_b_min", None) == spec.min_val
                and getattr(spec, "_last_fast_b_max", None) == spec.max_val
            ):
                continue

            def _eval_fast_b(prep_b: tuple[bool, Any, tuple[str, ...]]) -> tuple[bool, float]:
                ok_b, fn_b, ext_b = prep_b
                if not ok_b:
                    return False, 0.0
                if fn_b is None:
                    return True, 0.0
                if len(ext_b) == 1 and ext_b[0] == "Val":
                    args_b = [val]
                else:
                    args_b = [
                        val if nm_b == "Val" else (math.pi if nm_b == "Pi" else (math.pi / 180.0 if nm_b == "Deg" else 180.0 / math.pi))
                        for nm_b in ext_b
                    ]
                try:
                    rv = float(fn_b(args_b))
                    if math.isfinite(rv):
                        return True, rv
                except Exception:
                    return False, 0.0
                return False, 0.0

            ok_min, v_min = _eval_fast_b(p_min_b)
            ok_max, v_max = _eval_fast_b(p_max_b)
            ok_del, v_del = _eval_fast_b(p_del_b)
            if ok_min and ok_max and ok_del:
                if spec.min_expr is not None:
                    spec.min_val = v_min
                if spec.max_expr is not None:
                    spec.max_val = v_max
                if spec.min_val > spec.max_val:
                    raise SolverConfigError(
                        f"Conflicting box bounds for parameter {spec.name!r}: min ({spec.min_val}) > max ({spec.max_val})"
                    )
                if spec.del_expr is not None:
                    dval = abs(v_del)
                    if math.isfinite(dval) and dval > 0.0:
                        spec.del_step = dval
                if all_pure_const:
                    setattr(spec, "_static_bounds_done", True)
                    setattr(self, "_dyn_needs_rebuild", True)
                else:
                    setattr(spec, "_last_fast_b_val", val)
                    setattr(spec, "_last_fast_b_min", spec.min_val)
                    setattr(spec, "_last_fast_b_max", spec.max_val)
                    setattr(spec, "_last_fast_b_del", spec.del_step)
                continue

            # Fast VM evaluation for non-constant dynamic bounds referencing other params
            if self.doc is not None and not getattr(self.doc, "_active_attr_overrides", None):
                vm_b_pack = getattr(self, "_bound_vm_pack", None)
                if vm_b_pack is None:
                    from crystra.inp._vm_bridge import (
                        VmActiveIndexMap,
                        VmCacheDict,
                        compile_expr_to_vm,
                        get_native_vm,
                        register_vm_cache_dict,
                    )

                    vm_mod_b = get_native_vm()
                    if vm_mod_b is not None:
                        act_id_b = {
                            int(sp.param_def.id): idx_b
                            for idx_b, sp in enumerate(self.params)
                            if sp.param_def is not None
                        }
                        act_nm_b = {
                            sp.name: idx_b
                            for idx_b, sp in enumerate(self.params)
                            if sp.name and not sp.name.startswith("__anon_")
                        }
                        b_vm_cache = VmCacheDict()
                        register_vm_cache_dict(b_vm_cache)
                        vm_b_pack = (
                            vm_mod_b,
                            compile_expr_to_vm,
                            VmActiveIndexMap(act_id_b, is_int_key=True),
                            VmActiveIndexMap(act_nm_b, is_int_key=False),
                            b_vm_cache,
                        )
                    else:
                        vm_b_pack = False
                    setattr(self, "_bound_vm_pack", vm_b_pack)

                if vm_b_pack and vm_b_pack is not False:
                    vm_mod_b, compile_b_fn, act_id_map_b, act_nm_map_b, b_vm_cache = vm_b_pack
                    b_res_keys = frozenset({"Val", "Pi", "Deg", "Rad"})
                    b_comps = b_vm_cache.get(id(spec))
                    if b_comps is None:
                        def _comp_bound_ex(ex_b: ExprNode | None):
                            if ex_b is None:
                                return None
                            if self.doc is not None and self.doc.expr_has_volatile_constant(ex_b, spec.scope_node):
                                return False
                            c_b = compile_b_fn(
                                ex_b,
                                self.doc,
                                scope_node=spec.scope_node,
                                mode="scalar",
                                scalar_res_keys=b_res_keys,
                                active_id_to_idx=act_id_map_b,
                                active_name_to_idx=act_nm_map_b,
                                allow_callbacks=False,
                            )
                            return c_b if (c_b is not None and not c_b.has_constant) else False

                        b_comps = (
                            _comp_bound_ex(spec.min_expr),
                            _comp_bound_ex(spec.max_expr),
                            _comp_bound_ex(spec.del_expr),
                        )
                        b_vm_cache[id(spec)] = b_comps

                    c_min, c_max, c_del = b_comps
                    if c_min is not False and c_max is not False and c_del is not False:
                        def _eval_vm_bound(comp_b: Any) -> tuple[bool, float]:
                            if comp_b is None:
                                return True, 0.0
                            bufs_b = getattr(comp_b, "_bound_eval_bufs", None)
                            if bufs_b is None:
                                nb_b = len(comp_b.base_prm_specs)
                                bp_b = np.empty(nb_b, dtype=np.float64)
                                act_slots: list[tuple[int, int]] = []
                                const_slots: list[tuple[int, Any, float]] = []
                                for sl_b, (pid_b, pnm_b, alw_b, iv_b, ai_b) in enumerate(comp_b.base_prm_specs):
                                    if ai_b >= 0:
                                        act_slots.append((sl_b, ai_b))
                                    else:
                                        pd_b = comp_b.base_pdefs[sl_b] if sl_b < len(comp_b.base_pdefs) else None
                                        const_slots.append((sl_b, pd_b, iv_b))
                                        bp_b[sl_b] = float(pd_b.initial_value) if pd_b is not None else iv_b
                                val_slots: list[int] = []
                                rs_b = np.empty(len(comp_b.res_scalar_specs), dtype=np.float64)
                                for ri_b, (_kd_r, kr) in enumerate(comp_b.res_scalar_specs):
                                    if kr == "Val":
                                        val_slots.append(ri_b)
                                        rs_b[ri_b] = 0.0
                                    elif kr == "Pi":
                                        rs_b[ri_b] = math.pi
                                    elif kr == "Deg":
                                        rs_b[ri_b] = math.pi / 180.0
                                    else:
                                        rs_b[ri_b] = 180.0 / math.pi
                                bufs_b = (bp_b, rs_b, tuple(act_slots), tuple(const_slots), tuple(val_slots))
                                try:
                                    setattr(comp_b, "_bound_eval_bufs", bufs_b)
                                except Exception:
                                    pass
                            bp_b, rs_b, act_slots, const_slots, val_slots = bufs_b
                            _vm_last_b = getattr(comp_b, "_bound_last_eval", None)
                            _cur_act_b = tuple(float(theta[ai_b]) for _, ai_b in act_slots)
                            _cur_val_b = val if val_slots else None
                            if _vm_last_b is not None and _vm_last_b[0] == _cur_act_b and _vm_last_b[1] == _cur_val_b and not const_slots:
                                return _vm_last_b[2], _vm_last_b[3]
                            for sl_b, ai_b in act_slots:
                                bp_b[sl_b] = float(theta[ai_b])
                            for sl_b, pd_b, iv_b in const_slots:
                                bp_b[sl_b] = float(pd_b.initial_value) if pd_b is not None else iv_b
                            for ri_b in val_slots:
                                rs_b[ri_b] = val
                            ok_v, rv_b = vm_mod_b.eval_scalar(comp_b.program, bp_b, rs_b, [])
                            res_b = ((bool(ok_v) and math.isfinite(rv_b)), float(rv_b))
                            if not const_slots:
                                try:
                                    setattr(comp_b, "_bound_last_eval", (_cur_act_b, _cur_val_b, res_b[0], res_b[1]))
                                except Exception:
                                    pass
                            return res_b

                        ok_vm_min, vm_v_min = _eval_vm_bound(c_min) if c_min is not None else (True, 0.0)
                        ok_vm_max, vm_v_max = _eval_vm_bound(c_max) if c_max is not None else (True, 0.0)
                        ok_vm_del, vm_v_del = _eval_vm_bound(c_del) if c_del is not None else (True, 0.0)
                        if ok_vm_min and ok_vm_max and ok_vm_del:
                            if c_min is not None:
                                spec.min_val = vm_v_min
                            if c_max is not None:
                                spec.max_val = vm_v_max
                            if spec.min_val > spec.max_val:
                                raise SolverConfigError(
                                    f"Conflicting box bounds for parameter {spec.name!r}: min ({spec.min_val}) > max ({spec.max_val})"
                                )
                            if c_del is not None:
                                dv_b = abs(vm_v_del)
                                if math.isfinite(dv_b) and dv_b > 0.0:
                                    spec.del_step = dv_b
                            if all_pure_const:
                                setattr(spec, "_static_bounds_done", True)
                            elif all(
                                c_b is None
                                or (
                                    not getattr(c_b, "_bound_eval_bufs", (None, None, ()))[2]
                                    and not getattr(c_b, "_bound_eval_bufs", (None, None, (), ()))[3]
                                )
                                for c_b in (c_min, c_max, c_del)
                            ):
                                setattr(spec, "_last_fast_b_val", val)
                                setattr(spec, "_last_fast_b_min", spec.min_val)
                                setattr(spec, "_last_fast_b_max", spec.max_val)
                                setattr(spec, "_last_fast_b_del", spec.del_step)
                            continue

            _sc_k = id(spec.scope_node) if spec.scope_node is not None else 0
            if _can_cache_bctx and self.doc is not None:
                _b_env = getattr(self, "_bound_ctx_env", None)
                if _b_env is None:
                    _b_env = ({}, {}, {}, {}, {})
                    setattr(self, "_bound_ctx_env", _b_env)
                _b_id_vals, _b_nm_ov, _b_ev_cache, _b_const_cache, _b_scope_ctxs = _b_env
                if not _bctx_synced:
                    _id_now, _nm_now = self.build_id_dict(theta)
                    _b_id_vals.clear()
                    _b_id_vals.update(_id_now)
                    _b_nm_ov.clear()
                    _b_nm_ov.update(_nm_now)
                    _b_ev_cache.clear()
                    _bctx_synced = True
                ctx = _b_scope_ctxs.get(_sc_k)
                if ctx is None:
                    eff_res_b = dict(self.default_reserved)
                    if self._live_solver_reserved:
                        eff_res_b.update(self._live_solver_reserved)
                    if reserved:
                        eff_res_b.update(reserved)
                    eff_res_b.setdefault("Cycle_Iter", 0.0)
                    eff_res_b.setdefault("Cycle", 0.0)
                    eff_res_b.setdefault("Iter", 0.0)
                    eff_res_b.setdefault("T", 0.0)
                    ctx = build_scoped_eval_context(
                        self.doc,
                        _b_id_vals,
                        name_overrides=_b_nm_ov or None,
                        scope_node=spec.scope_node,
                        reserved=eff_res_b or None,
                        callbacks=dict(self.callbacks) or None,
                        eval_cache=_b_ev_cache,
                        constants_cache=_b_const_cache,
                        _scope_ctx_cache=_b_scope_ctxs,
                    )
                    eff_xr_b, eff_ydx_b, eff_lam_b = self.resolve_scope_eval_env(spec.scope_node)
                    if eff_xr_b is not None:
                        ctx.reserved.setdefault("X1", float(eff_xr_b[0]))
                        ctx.reserved.setdefault("X2", float(eff_xr_b[1]))
                    if eff_lam_b is not None:
                        ctx.reserved.setdefault("Lam", float(eff_lam_b))
                    ctx.reserved.setdefault("Peak_Calculation_Step", 0.01)
                    if eff_ydx_b is not None:
                        ctx.callbacks.setdefault("Yobs_dx_at", eff_ydx_b)
                    setattr(ctx, "_solver_param_names", [sp.name for sp in self.params])
                    setattr(ctx, "_solver_param_ids", [sp.param_id for sp in self.params])
                    _b_scope_ctxs[_sc_k] = ctx
                else:
                    if self._live_solver_reserved:
                        ctx.reserved.update(self._live_solver_reserved)
                    if reserved:
                        ctx.reserved.update(reserved)
                ctx.reserved["Val"] = float(val)
            else:
                ctx = ctx_by_scope.get(_sc_k)
                if ctx is None:
                    ctx = self._make_ctx(theta, scope_node=spec.scope_node, reserved=reserved, val_override=val)
                    ctx_by_scope[_sc_k] = ctx
                else:
                    ctx.reserved["Val"] = float(val)
            pdef = spec.param_def
            explicit_min = pdef.attrs.get("min") if pdef is not None else None
            explicit_max = pdef.attrs.get("max") if pdef is not None else None

            if spec.min_expr is not None:
                try:
                    spec.min_val = float(spec.min_expr.eval_float(ctx))
                except ExprEvalError as exc:
                    if explicit_min is not None:
                        raise SolverConfigError(
                            f"Failed to evaluate min bound for {spec.name!r}: {exc}"
                        ) from exc
            if spec.max_expr is not None:
                try:
                    spec.max_val = float(spec.max_expr.eval_float(ctx))
                except ExprEvalError as exc:
                    if explicit_max is not None:
                        raise SolverConfigError(
                            f"Failed to evaluate max bound for {spec.name!r}: {exc}"
                        ) from exc
            if spec.min_val > spec.max_val:
                raise SolverConfigError(
                    f"Conflicting box bounds for parameter {spec.name!r}: min ({spec.min_val}) > max ({spec.max_val})"
                )
            if spec.del_expr is not None:
                try:
                    dval = abs(float(spec.del_expr.eval_float(ctx)))
                    if math.isfinite(dval) and dval > 0.0:
                        spec.del_step = dval
                except ExprEvalError:
                    pass
            if all_pure_const:
                setattr(spec, "_static_bounds_done", True)
                setattr(self, "_dyn_needs_rebuild", True)

        if _fast_val_update:
            if _changed_pos.size > 0:
                _v_last_arr[_changed_pos] = _cur_v_arr[_changed_pos]
        elif not getattr(self, "_dyn_needs_rebuild", False):
            _vp_list: list[tuple[int, Any]] = []
            _op_list: list[tuple[int, Any]] = []
            for _jp, _sp_p in _dyn_pairs:
                _fbc = getattr(_sp_p, "_fast_bound_cache", None)
                if (
                    _fbc is not None
                    and not _fbc[3]
                    and _fbc[0][0]
                    and _fbc[1][0]
                    and _fbc[2][0]
                    and getattr(_sp_p, "_last_fast_b_val", None) is not None
                ):
                    _vp_list.append((_jp, _sp_p))
                else:
                    _op_list.append((_jp, _sp_p))
            _v_idx_new = np.array([_jp for _jp, _ in _vp_list], dtype=np.intp)
            _v_last_new = np.array([float(theta[_jp]) for _jp, _ in _vp_list], dtype=np.float64)
            try:
                setattr(
                    self,
                    "_dyn_val_state",
                    (_dyn_pairs, _v_idx_new, _v_last_new, tuple(_vp_list), tuple(_op_list)),
                )
            except Exception:
                pass

    _CLAMP_STEP_GUARD_KWS: frozenset[str] = frozenset({
        "x", "y", "z",
        "ta", "tb", "tc", "tx", "ty", "tz",
        "qa", "qb", "qc", "qx", "qy", "qz",
        "ua", "ub", "uc",
        "rotate", "z_matrix", "z_matrix_angle",
        "beq", "u11", "u22", "u33", "u12", "u13", "u23",
    })

    def clamp_theta(
        self,
        theta: np.ndarray,
        *,
        record_hits: bool = True,
        skip_default_step_guards: bool = False,
        rand_xyz_only: bool = False,
        cfg_rand_xyz: float | None = None,
        wrap_xyz_mod_one: bool = True,
    ) -> tuple[np.ndarray, dict[int, tuple[str, float]]]:
        """Clamp parameter vector to box bounds and optionally record _LIMIT_MIN/_LIMIT_MAX hits."""
        out = np.asarray(theta, dtype=np.float64).copy()
        hits: dict[int, tuple[str, float]] = {}
        _b_epoch = int(getattr(self, "_bounds_epoch", 0))
        _ct_key = (
            bool(skip_default_step_guards),
            bool(rand_xyz_only),
            cfg_rand_xyz is not None,
            bool(wrap_xyz_mod_one),
            _b_epoch,
            id(self.params),
        )
        _ct_cache = getattr(self, "_clamp_theta_plan_cache", None)
        _ct_entry = _ct_cache.get(_ct_key) if _ct_cache is not None else None
        if _ct_entry is None:
            _step_guard_kws = self._CLAMP_STEP_GUARD_KWS
            _entries: list[tuple[int, Any, bool, bool, bool]] = []
            _can_cache_plan = True
            _n_p_ct = len(self.params)
            _lo_arr = np.full(_n_p_ct, -np.inf, dtype=np.float64)
            _hi_arr = np.full(_n_p_ct, np.inf, dtype=np.float64)
            _lo_hit_arr = np.full(_n_p_ct, -np.inf, dtype=np.float64)
            _hi_hit_arr = np.full(_n_p_ct, np.inf, dtype=np.float64)
            _wrap_idx_l: list[int] = []
            for j, spec in enumerate(self.params):
                if spec.keyword == "z_matrix":
                    _can_cache_plan = False
                lo = spec.min_val
                hi = spec.max_val
                is_step_guard_kw = spec.keyword in _step_guard_kws and not (
                    spec.keyword == "z_matrix"
                    and math.isfinite(lo)
                    and lo >= 0.0
                    and not (
                        spec.min_is_default
                        and spec.max_is_default
                        and math.isfinite(hi)
                        and abs((hi - lo) - 180.0) < 1e-6
                    )
                )
                allow_skip = skip_default_step_guards and (
                    (not rand_xyz_only and is_step_guard_kw)
                    or spec.rand_xyz_expr is not None
                    or (cfg_rand_xyz is not None and spec.keyword in ("x", "y", "z"))
                )
                do_wrap = bool(
                    allow_skip
                    and wrap_xyz_mod_one
                    and spec.keyword in ("x", "y", "z")
                    and spec.min_is_default
                    and spec.max_is_default
                )
                may_lo = not (allow_skip and spec.min_is_default)
                may_hi = not (allow_skip and spec.max_is_default)
                _entries.append((j, spec, do_wrap, may_lo, may_hi))
                if do_wrap:
                    _wrap_idx_l.append(j)
                if may_lo and math.isfinite(lo):
                    _lo_arr[j] = lo
                    _lo_hit_arr[j] = lo + max(1e-12, 1e-6 * max(1.0, abs(lo)))
                if may_hi and math.isfinite(hi):
                    _hi_arr[j] = hi
                    _hi_hit_arr[j] = hi - max(1e-12, 1e-6 * max(1.0, abs(hi)))
            _ct_plan = tuple(_entries)
            _wrap_arr = np.asarray(_wrap_idx_l, dtype=np.intp)
            _ct_entry = (_ct_plan, _lo_arr, _hi_arr, _lo_hit_arr, _hi_hit_arr, _wrap_arr)
            if _can_cache_plan:
                if _ct_cache is None:
                    _ct_cache = {}
                    self._clamp_theta_plan_cache = _ct_cache  # type: ignore[attr-defined]
                if len(_ct_cache) > 32:
                    _ct_cache.clear()
                _ct_cache[_ct_key] = _ct_entry
        else:
            _ct_plan, _lo_arr, _hi_arr, _lo_hit_arr, _hi_hit_arr, _wrap_arr = _ct_entry

        if not getattr(self, "_has_zmat_ct", False) and _ct_entry is not None:
            if _wrap_arr.size > 0:
                _wvals = out[_wrap_arr]
                _wf_m = np.isfinite(_wvals)
                if bool(np.all(_wf_m)):
                    out[_wrap_arr] = np.mod(_wvals, 1.0)
                else:
                    _wi_f = _wrap_arr[_wf_m]
                    out[_wi_f] = np.mod(out[_wi_f], 1.0)
            if record_hits:
                _lo_mask = out <= _lo_hit_arr
                _hi_mask = out >= _hi_hit_arr
                np.clip(out, _lo_arr, _hi_arr, out=out)
                _prev_hits = getattr(self, "_prev_ct_hit_specs", None)
                if _prev_hits:
                    for _ps_ct in _prev_hits:
                        _ps_ct.limit_hit = None
                    _prev_hits.clear()
                if bool(np.any(_lo_mask)) or bool(np.any(_hi_mask)):
                    if _prev_hits is None:
                        _prev_hits = []
                        self._prev_ct_hit_specs = _prev_hits  # type: ignore[attr-defined]
                    for _j_lh in np.flatnonzero(_lo_mask):
                        _j_i = int(_j_lh)
                        _sp_lh = self.params[_j_i]
                        _hit_lh = ("MIN", float(_lo_arr[_j_i]))
                        _sp_lh.limit_hit = _hit_lh
                        hits[_j_i] = _hit_lh
                        _prev_hits.append(_sp_lh)
                    for _j_hh in np.flatnonzero(_hi_mask):
                        _j_i = int(_j_hh)
                        _sp_hh = self.params[_j_i]
                        _hit_hh = ("MAX", float(_hi_arr[_j_i]))
                        _sp_hh.limit_hit = _hit_hh
                        hits[_j_i] = _hit_hh
                        _prev_hits.append(_sp_hh)
            else:
                np.clip(out, _lo_arr, _hi_arr, out=out)
            return out, hits

        for j, spec, do_wrap, may_lo, may_hi in _ct_plan:
            lo = spec.min_val
            hi = spec.max_val
            val = float(out[j])
            hit: tuple[str, float] | None = None
            if do_wrap and math.isfinite(val):
                val = val % 1.0
            if may_lo and math.isfinite(lo):
                tol_lo = max(1e-12, 1e-6 * max(1.0, abs(lo)))
                if val <= lo:
                    val = lo
                    hit = ("MIN", lo)
                elif val <= lo + tol_lo:
                    hit = ("MIN", lo)
            if may_hi and math.isfinite(hi):
                tol_hi = max(1e-12, 1e-6 * max(1.0, abs(hi)))
                if val >= hi:
                    val = hi
                    hit = ("MAX", hi)
                elif val >= hi - tol_hi:
                    hit = ("MAX", hi)
            out[j] = val
            if record_hits:
                spec.limit_hit = hit
                if hit is not None:
                    hits[j] = hit
        return out, hits

    def apply_updates_and_check_stop(
        self,
        theta: np.ndarray,
        prev_theta: np.ndarray,
        reserved: dict[str, float] | None = None,
        rng: random.Random | None = None,
    ) -> tuple[np.ndarray, bool, str | None]:
        """Execute `update` and `stop_when` expressions across refined and unrefined parameters."""
        out = np.asarray(theta, dtype=np.float64).copy()
        stop_requested = False
        break_cycle_requested = False
        stop_reason: str | None = None

        for j, spec in enumerate(self.params):
            raw_new = float(out[j])
            old_val = float(prev_theta[j])
            delta = raw_new - old_val
            if spec.update_expr is not None:
                ctx = self._make_ctx(
                    out,
                    scope_node=spec.scope_node,
                    reserved=reserved,
                    rng=rng,
                    val_override=old_val,
                    change_override=delta,
                )
                updated_val = float(spec.update_expr.eval_float(ctx))
                if math.isfinite(updated_val):
                    out[j] = updated_val
                    raw_new = updated_val
                    delta = raw_new - old_val
                if ctx.break_flag:
                    stop_requested = True
                    stop_reason = "break_flag"
                elif ctx.break_cycle_flag:
                    break_cycle_requested = True
                    stop_reason = stop_reason or "break_flag"

            if spec.stop_when_expr is not None:
                ctx = self._make_ctx(
                    out,
                    scope_node=spec.scope_node,
                    reserved=reserved,
                    rng=rng,
                    val_override=raw_new,
                    change_override=delta,
                )
                sval = float(spec.stop_when_expr.eval_float(ctx))
                if ctx.break_flag:
                    stop_requested = True
                    stop_reason = f"stop_when({spec.name})"
                elif ctx.break_cycle_flag:
                    break_cycle_requested = True
                    stop_reason = stop_reason or f"stop_when({spec.name})"
                elif abs(sval) > 1e-15:
                    stop_requested = True
                    stop_reason = f"stop_when({spec.name})"

        # Check stop_when on unrefined params too
        for spec in self.unrefined_params:
            if spec.stop_when_expr is not None:
                ctx = self._make_ctx(
                    out,
                    scope_node=spec.scope_node,
                    reserved=reserved,
                    rng=rng,
                    val_override=float(spec.value),
                    change_override=0.0,
                )
                sval = float(spec.stop_when_expr.eval_float(ctx))
                if ctx.break_flag:
                    stop_requested = True
                    stop_reason = f"stop_when({spec.name})"
                elif ctx.break_cycle_flag:
                    break_cycle_requested = True
                    stop_reason = stop_reason or f"stop_when({spec.name})"
                elif abs(sval) > 1e-15:
                    stop_requested = True
                    stop_reason = f"stop_when({spec.name})"

        # Check document-level break_cycle_if_true if present
        if self.doc is not None and "break_cycle_if_true" in self.doc.root.node_params:
            bc_p = self.doc.root.node_params["break_cycle_if_true"]
            if bc_p.expr is not None:
                ctx = self._make_ctx(out, scope_node=self.doc.root, reserved=reserved, rng=rng)
                if abs(float(bc_p.expr.eval_float(ctx))) > 1e-15:
                    break_cycle_requested = True
                    stop_reason = stop_reason or "break_cycle_if_true"

        self.last_break_cycle_requested = break_cycle_requested
        return out, stop_requested, stop_reason

    def apply_val_on_continue(
        self,
        theta: np.ndarray,
        reserved: dict[str, float] | None = None,
        rng: random.Random | None = None,
        rand_xyz: float | None = None,
    ) -> np.ndarray:
        """Evaluate `val_on_continue` / `rand_xyz` expressions on refined and unrefined parameters."""
        out = np.asarray(theta, dtype=np.float64).copy()
        r_rng = rng if rng is not None else random.Random()
        for spec in self.unrefined_params:
            if spec.val_on_continue_expr is not None:
                ctx = self._make_ctx(
                    out,
                    scope_node=spec.scope_node,
                    reserved=reserved,
                    rng=r_rng,
                    val_override=float(spec.value),
                    change_override=0.0,
                )
                spec.value = float(spec.val_on_continue_expr.eval_float(ctx))

        for j, spec in enumerate(self.params):
            if spec.val_on_continue_expr is not None:
                ctx = self._make_ctx(
                    out,
                    scope_node=spec.scope_node,
                    reserved=reserved,
                    rng=r_rng,
                    val_override=float(out[j]),
                    change_override=0.0,
                )
                new_v = float(spec.val_on_continue_expr.eval_float(ctx))
                if math.isfinite(new_v):
                    out[j] = new_v
            elif spec.rand_xyz_expr is not None or (
                rand_xyz is not None and spec.keyword in ("x", "y", "z")
            ):
                ctx = self._make_ctx(
                    out,
                    scope_node=spec.scope_node,
                    reserved=reserved,
                    rng=r_rng,
                    val_override=float(out[j]),
                    change_override=0.0,
                )
                amp = (
                    float(spec.rand_xyz_expr.eval_float(ctx))
                    if spec.rand_xyz_expr is not None
                    else float(rand_xyz)  # type: ignore[arg-type]
                )
                if math.isfinite(amp) and amp != 0.0:
                    new_v = float(out[j]) + r_rng.uniform(-1.0, 1.0) * abs(amp)
                    if math.isfinite(new_v):
                        out[j] = new_v
        out, _ = self.clamp_theta(out, record_hits=False, skip_default_step_guards=True)
        return out

    def compute_jacobian(self, theta: np.ndarray, r0: np.ndarray | None = None) -> np.ndarray:
        """Compute unweighted residual Jacobian d(r)/d(theta) of shape (M, P).

        Note: if r(theta) = y_obs - y_calc(theta), then d(r)/d(theta) = -d(y_calc)/d(theta).
        Normal-equation products J^T W J and J^T W r are sign-invariant / consistent as long
        as J = d(r)/d(theta) is used in (J^T W J) delta = -J^T W r.
        """
        th = np.asarray(theta, dtype=np.float64)
        p = self.n_params
        if self.eval_jacobian is not None:
            jac = np.asarray(self.eval_jacobian(th), dtype=np.float64)
            if jac.ndim == 1:
                jac = jac[:, None]
            return jac

        base_r = np.asarray(self.eval_residuals(th) if r0 is None else r0, dtype=np.float64)
        m = int(base_r.size)
        if m == 0 or p == 0:
            return np.zeros((m, p), dtype=np.float64)

        jac = np.zeros((m, p), dtype=np.float64)
        site_targets_all = self._get_site_coord_targets()
        id_vals_for_sites: dict[int, float] | None = None
        name_ov_for_sites: dict[str, Any] | None = None

        def _eval_site_xyz(sn_node: SiteNode) -> tuple[float, float, float]:
            nonlocal id_vals_for_sites, name_ov_for_sites
            if id_vals_for_sites is None:
                id_vals_for_sites, name_ov_for_sites = self.build_id_dict(th)
            ctx_s = (
                build_scoped_eval_context(
                    self.doc,
                    id_vals_for_sites,
                    name_overrides=name_ov_for_sites,
                    scope_node=sn_node,
                )
                if self.doc is not None
                else None
            )
            coords: list[float] = []
            for ax_k in ("x", "y", "z"):
                pd_k = sn_node.node_params.get(ax_k)
                val_k = 0.0
                if isinstance(pd_k, ParamDef):
                    if pd_k.expr is not None and ctx_s is not None:
                        try:
                            val_k = float(pd_k.expr.eval_float(ctx_s))
                        except Exception:
                            val_k = float(pd_k.initial_value)
                    elif pd_k.id in id_vals_for_sites:
                        val_k = float(id_vals_for_sites[pd_k.id])
                    else:
                        val_k = float(pd_k.initial_value)
                coords.append(val_k)
            return (coords[0], coords[1], coords[2])

        for j, spec in enumerate(self.params):
            h = spec.del_step
            if self.config.del_approx is not None and self.config.del_approx > 0.0:
                h = float(self.config.del_approx) * max(1.0, abs(float(th[j])))
            else:
                h = max(h, 1e-8 * max(1.0, abs(float(th[j]))))

            th_j = float(th[j])
            site_targets = site_targets_all[j] if j < len(site_targets_all) else ()
            is_special_coord = spec.keyword in ("x", "y", "z") and _is_special_coord_val(th_j)
            if not is_special_coord and site_targets:
                for sn_node, _str_node, ax_i, _coeff, is_da in site_targets:
                    if not is_da:
                        continue
                    xyz0 = _eval_site_xyz(sn_node)
                    if _is_special_coord_val(float(xyz0[ax_i])):
                        is_special_coord = True
                        break
            can_central = (
                is_special_coord
                and (not math.isfinite(spec.min_val) or th_j - h >= spec.min_val)
                and (not math.isfinite(spec.max_val) or th_j + h <= spec.max_val)
            )
            if can_central and site_targets:
                from crystra.crystal.wyckoff import constrain_site

                for sn_node, str_node, ax_i, coeff, _is_da in site_targets:
                    if str_node is None:
                        continue
                    sg_chk = self._resolve_str_space_group(str_node)
                    if sg_chk is None or len(sg_chk.ops) <= 1:
                        continue
                    xyz0 = _eval_site_xyz(sn_node)
                    tol_chk = self._resolve_str_site_tol(str_node)
                    step_ax = float(coeff) * h if coeff != 0.0 else h
                    xyz_p = [float(xyz0[0]), float(xyz0[1]), float(xyz0[2])]
                    xyz_n = [float(xyz0[0]), float(xyz0[1]), float(xyz0[2])]
                    xyz_p[ax_i] += step_ax
                    xyz_n[ax_i] -= step_ax
                    m0 = constrain_site(sg_chk, (float(xyz0[0]), float(xyz0[1]), float(xyz0[2])), tol=tol_chk).multiplicity
                    mp = constrain_site(sg_chk, (xyz_p[0], xyz_p[1], xyz_p[2]), tol=tol_chk).multiplicity
                    mn = constrain_site(sg_chk, (xyz_n[0], xyz_n[1], xyz_n[2]), tol=tol_chk).multiplicity
                    if mp != m0 or mn != m0:
                        can_central = False
                        break

            if can_central:
                th_pos = th.copy()
                th_neg = th.copy()
                th_pos[j] += h
                th_neg[j] -= h
                r_pos = np.asarray(self.eval_residuals(th_pos), dtype=np.float64)
                r_neg = np.asarray(self.eval_residuals(th_neg), dtype=np.float64)
                jac[:, j] = (r_pos - r_neg) / (2.0 * h)
                continue

            # Respect box bounds by stepping inward if forward step hits max_val
            step = h
            if math.isfinite(spec.max_val) and th[j] + step > spec.max_val:
                if not math.isfinite(spec.min_val) or th[j] - h >= spec.min_val:
                    step = -h
                else:
                    avail_hi = spec.max_val - th[j]
                    avail_lo = th[j] - spec.min_val
                    step = avail_hi if avail_hi >= avail_lo else -avail_lo
                    if abs(step) < 1e-14:
                        continue

            th_pert = th.copy()
            th_pert[j] += step
            r_pert = np.asarray(self.eval_residuals(th_pert), dtype=np.float64)
            col_j = (r_pert - base_r) / step
            if (
                spec.keyword == "lpsd_equitorial_sample_length_mm"
                and col_j.size > 0
                and float(np.max(np.abs(col_j))) == 0.0
            ):
                th_j_base = float(th[j])
                for mult_w in (0.25, 0.75, 1.5, 3.0):
                    step_w = float(mult_w) * max(1.0, abs(th_j_base))
                    if math.isfinite(spec.max_val) and th_j_base + step_w > spec.max_val:
                        if not math.isfinite(spec.min_val) or th_j_base - step_w >= spec.min_val:
                            step_w = -step_w
                        else:
                            avail_hi_w = spec.max_val - th_j_base
                            avail_lo_w = th_j_base - spec.min_val
                            step_w = avail_hi_w if avail_hi_w >= avail_lo_w else -avail_lo_w
                    if abs(step_w) <= abs(step):
                        continue
                    th_w = th.copy()
                    th_w[j] += step_w
                    r_w = np.asarray(self.eval_residuals(th_w), dtype=np.float64)
                    col_w = (r_w - base_r) / step_w
                    if float(np.max(np.abs(col_w))) > 0.0:
                        col_j = col_w
                        break
            jac[:, j] = col_j

        return jac

    def _get_site_coord_targets(
        self,
    ) -> list[tuple[tuple[SiteNode, StrNode | None, int, float, bool], ...]]:
        cache_key = (id(self.doc), tuple(id(sp) for sp in self.params))
        if self._site_coord_targets_cache_key != cache_key:
            self._site_coord_targets_cache = _collect_site_coord_targets_for_doc(
                self.doc, self.params
            )
            self._site_coord_targets_cache_key = cache_key
        return self._site_coord_targets_cache

    def _resolve_str_space_group(self, str_node: StrNode) -> Any:
        sid = id(str_node)
        if sid in self._sg_by_str_cache:
            return self._sg_by_str_cache[sid]
        sg_obj: Any = None
        mag_str = str(
            getattr(str_node, "mag_space_group", None)
            or str_node.attrs.get("mag_space_group")
            or ""
        ).strip()
        sg_str = str(
            getattr(str_node, "space_group", None)
            or str_node.attrs.get("space_group")
            or ""
        ).strip()
        try:
            if mag_str:
                from crystra.crystal.symmetry import ShubnikovGroup
                from crystra.modules.magnetic import spatial_space_group_from_shubnikov

                sg_obj = spatial_space_group_from_shubnikov(
                    ShubnikovGroup.from_symbol(mag_str)
                )
            elif sg_str:
                from crystra.crystal.symmetry import SpaceGroup

                sg_obj = SpaceGroup.from_symbol(sg_str)
        except Exception:
            sg_obj = None
        self._sg_by_str_cache[sid] = sg_obj
        return sg_obj

    def _resolve_str_site_tol(self, str_node: StrNode) -> float:
        raw = str_node.node_params.get("site_tol", str_node.attrs.get("site_tol"))
        if raw is not None and self.doc is not None:
            val = _eval_param_scalar(raw, self.doc, str_node)
            if val is not None and math.isfinite(val) and val > 0.0:
                return min(float(val), 1e-6)
        elif isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0.0:
            return min(float(raw), 1e-6)
        return 1e-6

    def compute_restraint_residuals_and_jac(
        self,
        theta: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate restraint residuals R(theta) and Jacobian dR/dtheta."""
        th = np.asarray(theta, dtype=np.float64)
        p = self.n_params
        if self.eval_restraints_and_jac is not None:
            native_res = self.eval_restraints_and_jac(th)
            if native_res is not None:
                return native_res
        if self.eval_restraints is None:
            return np.zeros(0, dtype=np.float64), np.zeros((0, p), dtype=np.float64)
        r_vec = np.asarray(self.eval_restraints(th), dtype=np.float64)
        n_r = int(r_vec.size)
        if n_r == 0 or p == 0:
            return r_vec, np.zeros((n_r, p), dtype=np.float64)
        jac = np.zeros((n_r, p), dtype=np.float64)
        dep_cols_r = getattr(self, "restraint_dep_cols", None)
        if dep_cols_r is None:
            dep_cols_fn = getattr(self, "_restraint_dep_cols_fn", None)
            if callable(dep_cols_fn):
                dep_cols_r = dep_cols_fn()
                if dep_cols_r is not None:
                    self.restraint_dep_cols = dep_cols_r
                self._restraint_dep_cols_fn = None
        col_iter_r = (
            ((j, self.params[j]) for j in dep_cols_r)
            if dep_cols_r is not None
            else enumerate(self.params)
        )
        for j, spec in col_iter_r:
            th_j = float(th[j])
            eff_min = spec.min_val
            if (spec.keyword == "scale" or "scale" in spec.aliased_keywords) and th_j >= 0.0:
                if not math.isfinite(eff_min) or eff_min < 0.0:
                    eff_min = 0.0
            h = max(spec.del_step, 1e-7 * max(1.0, abs(th_j)))
            if spec.keyword == "scale" or "scale" in spec.aliased_keywords:
                h = min(h, max(1e-12, 1e-3 * abs(th_j)))

            avail_lo = (th_j - eff_min) if math.isfinite(eff_min) else math.inf
            avail_hi = (spec.max_val - th_j) if math.isfinite(spec.max_val) else math.inf
            if h <= avail_lo and h <= avail_hi:
                th_p = th.copy()
                th_m = th.copy()
                th_p[j] = th_j + h
                th_m[j] = th_j - h
                rp = np.asarray(self.eval_restraints(th_p), dtype=np.float64)
                rm = np.asarray(self.eval_restraints(th_m), dtype=np.float64)
                jac[:, j] = (rp - rm) / (2.0 * h)
            elif avail_lo >= 1e-12 and avail_hi >= 1e-12:
                h_sym = min(h, 0.5 * avail_lo, 0.5 * avail_hi)
                th_p = th.copy()
                th_m = th.copy()
                th_p[j] = th_j + h_sym
                th_m[j] = th_j - h_sym
                rp = np.asarray(self.eval_restraints(th_p), dtype=np.float64)
                rm = np.asarray(self.eval_restraints(th_m), dtype=np.float64)
                jac[:, j] = (rp - rm) / (2.0 * h_sym)
            elif avail_hi >= 1e-12:
                step = min(h, 0.5 * avail_hi)
                th_p = th.copy()
                th_p[j] = th_j + step
                rp = np.asarray(self.eval_restraints(th_p), dtype=np.float64)
                jac[:, j] = (rp - r_vec) / step
            elif avail_lo >= 1e-12:
                step = min(h, 0.5 * avail_lo)
                th_m = th.copy()
                th_m[j] = th_j - step
                rm = np.asarray(self.eval_restraints(th_m), dtype=np.float64)
                jac[:, j] = (r_vec - rm) / step
        return r_vec, jac

    def compute_penalty_terms(
        self,
        theta: np.ndarray,
        *,
        need_hess: bool = True,
        need_grs_hess: bool = True,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Evaluate scalar penalties P(theta), gradient dP/dtheta, and diagonal Hessian d2P/dtheta2."""
        th = np.asarray(theta, dtype=np.float64)
        p = self.n_params
        total_p = 0.0
        grad_p = np.zeros(p, dtype=np.float64)
        hess_diag = np.zeros(p, dtype=np.float64)

        used_native_pen = False
        if self.eval_penalty_terms_and_derivs is not None:
            if getattr(self.eval_penalty_terms_and_derivs, "_accepts_need_grs_hess", False):
                native_pen = self.eval_penalty_terms_and_derivs(
                    th, need_hess=need_hess, need_grs_hess=need_grs_hess
                )
            elif getattr(self.eval_penalty_terms_and_derivs, "_accepts_need_hess", False):
                native_pen = self.eval_penalty_terms_and_derivs(th, need_hess=need_hess)
            else:
                native_pen = self.eval_penalty_terms_and_derivs(th)
            if native_pen is not None:
                p0_n, grad_n, hess_n = native_pen
                total_p += float(p0_n)
                grad_p += grad_n
                hess_diag += hess_n
                used_native_pen = True

        if not used_native_pen and self.eval_penalty_scalars is not None:
            p_vals = np.asarray(self.eval_penalty_scalars(th), dtype=np.float64)
            p0 = float(np.sum(p_vals))
            total_p += p0
            if p > 0:
                if need_hess:
                    for j, spec in enumerate(self.params):
                        h = max(1e-5 * max(1.0, abs(float(th[j]))), spec.del_step)
                        th_p = th.copy()
                        th_m = th.copy()
                        th_p[j] += h
                        th_m[j] -= h
                        pp = float(np.sum(self.eval_penalty_scalars(th_p)))
                        pm = float(np.sum(self.eval_penalty_scalars(th_m)))
                        grad_p[j] += (pp - pm) / (2.0 * h)
                        hess_diag[j] += max(0.0, (pp - 2.0 * p0 + pm) / (h * h))
                else:
                    for j, spec in enumerate(self.params):
                        h = max(1e-5 * max(1.0, abs(float(th[j]))), spec.del_step)
                        th_p = th.copy()
                        th_p[j] += h
                        pp = float(np.sum(self.eval_penalty_scalars(th_p)))
                        grad_p[j] += (pp - p0) / h

        if self.eval_penalties is not None:
            # SCOPE.md penalty residual vector R_p(theta) -> sum(R_p^2)
            r_vec = np.asarray(self.eval_penalties(th), dtype=np.float64)
            if r_vec.size > 0:
                total_p += float(np.sum(r_vec * r_vec))
                if p > 0:
                    if need_hess:
                        for j, spec in enumerate(self.params):
                            h = max(1e-6 * max(1.0, abs(float(th[j]))), spec.del_step)
                            th_p = th.copy()
                            th_m = th.copy()
                            th_p[j] += h
                            th_m[j] -= h
                            rp = np.asarray(self.eval_penalties(th_p), dtype=np.float64)
                            rm = np.asarray(self.eval_penalties(th_m), dtype=np.float64)
                            dr = (rp - rm) / (2.0 * h)
                            grad_p[j] += 2.0 * float(np.dot(r_vec, dr))
                            hess_diag[j] += 2.0 * float(np.dot(dr, dr))
                    else:
                        for j, spec in enumerate(self.params):
                            h = max(1e-6 * max(1.0, abs(float(th[j]))), spec.del_step)
                            th_p = th.copy()
                            th_p[j] += h
                            rp = np.asarray(self.eval_penalties(th_p), dtype=np.float64)
                            dr = (rp - r_vec) / h
                            grad_p[j] += 2.0 * float(np.dot(r_vec, dr))

        return total_p, grad_p, hess_diag

    def compute_penalty_hessian_act(
        self,
        theta: np.ndarray,
        act_pen: np.ndarray,
        steps_act: np.ndarray,
    ) -> np.ndarray:
        """Compute finite-difference Hessian block over active penalty indices `act_pen`."""
        th = np.asarray(theta, dtype=np.float64)
        k_act = int(act_pen.size)
        if k_act == 0:
            return np.zeros((0, 0), dtype=np.float64)
        if self.eval_penalty_hessian_act is not None and self.eval_penalties is None:
            native_h = self.eval_penalty_hessian_act(th, act_pen, steps_act)
            if native_h is not None:
                return native_h
        _, gp_0_act, _ = self.compute_penalty_terms(th, need_hess=False)
        h_act = np.zeros((k_act, k_act), dtype=np.float64)
        for ii, j_h in enumerate(act_pen):
            step_h = float(steps_act[ii])
            th_p = th.copy()
            th_p[j_h] += step_h
            _, gp_p, _ = self.compute_penalty_terms(th_p, need_hess=False)
            h_act[:, ii] = 0.5 * (gp_p[act_pen] - gp_0_act[act_pen]) / step_h
        return 0.5 * (h_act + h_act.T)

    @classmethod
    def from_inp(
        cls,
        doc: InpDocument,
        eval_residuals: Callable[[np.ndarray], np.ndarray] | None = None,
        eval_weights: Callable[[], np.ndarray] | None = None,
        *,
        eval_yobs: Callable[[], np.ndarray] | None = None,
        eval_bkg: Callable[[], np.ndarray] | None = None,
        eval_weights_for_theta: Callable[[np.ndarray], np.ndarray] | None = None,
        eval_penalties: Callable[[np.ndarray], np.ndarray] | None = None,
        eval_penalty_scalars: Callable[[np.ndarray], np.ndarray] | None = None,
        eval_restraints: Callable[[np.ndarray], np.ndarray] | None = None,
        eval_jacobian: Callable[[np.ndarray], np.ndarray] | None = None,
        eval_normal_eqs: Callable[..., tuple[np.ndarray | None, np.ndarray, np.ndarray]] | None = None,
        eval_chi2_override: Callable[[np.ndarray], float] | None = None,
        extra_params: Sequence[ActiveParamSpec] | None = None,
        x_grid: np.ndarray | None = None,
        y_obs_data: np.ndarray | None = None,
        weights_data: np.ndarray | None = None,
        config: SolverConfig | None = None,
    ) -> OptimizationProblem:
        """Build an OptimizationProblem from an InpDocument and residual callbacks.

        Note on standalone ``fit_obj`` fallback: when ``eval_residuals`` is omitted
        and the document contains a ``FitObjNode`` (without ``only_penalties``),
        ``from_inp`` evaluates ``fit_nodes[0].eqn`` directly (``y_obs - fit_obj(X)``)
        without automatically adding any ``XddNode`` ``bkg`` polynomial terms.
        Full ``bkg + fit_obj`` and Rietveld/Pawley pattern evaluations are
        supplied via ``eval_residuals`` and ``eval_bkg`` by M4.3/M4.4 engines.
        """
        cfg = config if config is not None else SolverConfig.from_inp(doc)
        x_range: tuple[float, float] | None = None
        yobs_dx_cb: Callable[[float], float] | None = None
        if x_grid is not None and len(x_grid) > 0:
            x_sorted = np.sort(np.asarray(x_grid, dtype=np.float64))
            x_range = (float(x_sorted[0]), float(x_sorted[-1]))
            if x_sorted.size >= 2:
                diffs = np.diff(x_sorted)
                dx_pts = np.empty_like(x_sorted)
                dx_pts[:-1] = diffs
                dx_pts[-1] = diffs[-1]
                yobs_dx_cb = lambda xq, _xg=x_sorted, _dx=dx_pts: float(np.interp(float(xq), _xg, _dx))

        # Evaluate AST parameter specs (refined and unrefined)
        active_specs: list[ActiveParamSpec] = []
        unrefined_specs: list[ActiveParamSpec] = []

        # Safely pre-evaluate static AST ParamDefs, skipping runtime-only equations
        # (e.g. X, A_star, I_no_scale_pks, Yobs_dx_at).
        _runtime_vars = frozenset({
            "X", "A_star", "B_star", "C_star", "Lpa", "Lpb", "Lpc", "Lam",
            "H", "K", "L", "M", "Mi", "Th", "Xo", "D_spacing",
            "A01", "A11", "B01", "B11", "Iobs_no_scale_pks", "Iobs_no_scale_pks_err",
            "I_no_scale_pks", "I_after_scale_pks", "Yobs", "Ycalc", "SigmaYobs",
            "R", "Ri", "AI_R_CM", "Fcalc", "Fobs", "Mobs", "Laue_Lam",
            "WPPM_L", "WPPM_Ln_k", "WPPM_dL", "FT_K", "FT_Break",
        })
        pre_id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
        pre_visiting: set[int] = set()
        pre_done: set[int] = set()
        pre_eval_cache: dict[int, float] = {}

        def _safe_pre_eval(pdef: ParamDef) -> None:
            if pdef.id in pre_done or pdef.is_anonymous or pdef.expr is None:
                pre_done.add(pdef.id)
                return
            if pdef.id in pre_visiting:
                return
            used = pdef.expr.referenced_vars(doc.functions)
            if used & _runtime_vars:
                pre_done.add(pdef.id)
                return
            pre_visiting.add(pdef.id)
            try:
                sc = pdef.owner_node or pdef.scope_node or doc.root
                pctx = build_scoped_eval_context(
                    doc,
                    pre_id_vals,
                    scope_node=sc,
                    reserved=(
                        {"X1": x_range[0], "X2": x_range[1]}
                        if x_range is not None
                        else None
                    ),
                    callbacks={"Yobs_dx_at": yobs_dx_cb} if yobs_dx_cb is not None else None,
                    eval_cache=pre_eval_cache,
                    shared_eval_cache=True,
                )
                val = float(pdef.expr.eval_float(pctx))
                if math.isfinite(val):
                    pdef.initial_value = val
                    pre_id_vals[pdef.id] = val
            except (ExprEvalError, TypeError, ZeroDivisionError, ValueError):
                pass
            finally:
                pre_visiting.discard(pdef.id)
                pre_done.add(pdef.id)

        for pdef in doc.params.all_params:
            if pdef.expr is not None:
                _safe_pre_eval(pdef)

        _COMPUTED_READONLY_QPA_KWS = frozenset(
            {
                "weight_percent",
                "corrected_weight_percent",
                "weight_percent_amorphous",
                "cell_mass",
                "cell_volume",
                "phase_MAC",
                "Phase_MAC",
                "mixture_MAC",
                "r_bragg",
                "Phase_LAC_1_on_cm",
                "Phase_Density_g_on_cm3",
                "Mixture_LAC_1_on_cm",
                "mixture_density_g_on_cm3",
                "numerical_area",
                "crystalline_area",
                "amorphous_area",
                "degree_of_crystallinity",
                "spiked_phase_measured_weight_percent",
            }
        )

        for pdef in doc.params.all_params:
            if pdef.keyword in ("default_I_attributes", "omit_hkls"):
                continue
            scope = pdef.owner_node or pdef.scope_node or doc.root
            ctx = doc.make_eval_context(scope_node=scope, state=None)
            ctx.reserved["Val"] = float(pdef.initial_value)
            ctx.reserved.setdefault("Peak_Calculation_Step", 0.01)
            if x_range is not None:
                ctx.reserved.setdefault("X1", x_range[0])
                ctx.reserved.setdefault("X2", x_range[1])
            if yobs_dx_cb is not None:
                ctx.callbacks.setdefault("Yobs_dx_at", yobs_dx_cb)

            min_attr = pdef.attrs.get("min")
            max_attr = pdef.attrs.get("max")
            del_attr = pdef.attrs.get("del")
            upd_attr = pdef.attrs.get("update")
            stop_attr = pdef.attrs.get("stop_when")
            voc_attr = pdef.attrs.get("val_on_continue")
            rand_attr = pdef.attrs.get("rand_xyz")
            if (
                rand_attr is None
                and pdef.keyword in ("x", "y", "z")
                and isinstance(pdef.owner_node, SiteNode)
            ):
                cand_rand = pdef.owner_node.node_params.get("rand_xyz") or pdef.owner_node.attrs.get("rand_xyz")
                if isinstance(cand_rand, ParamDef):
                    rand_attr = cand_rand

            # Apply Table 2-1 default bounds ONLY for refined independent parameters
            dmin, dmax = (None, None)
            if pdef.is_refined and pdef.expr is None:
                dmin, dmax = pdef.default_min, pdef.default_max
                if dmin is None and dmax is None:
                    dmin, dmax = get_default_bounds(pdef.keyword)

            min_expr = min_attr.expr if min_attr is not None else dmin
            max_expr = max_attr.expr if max_attr is not None else dmax
            del_expr = del_attr.expr if del_attr is not None else None

            min_val = -math.inf
            if min_expr is not None:
                try:
                    min_val = float(min_expr.eval_float(ctx))
                except ExprEvalError as exc:
                    if min_attr is not None:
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
                    if max_attr is not None:
                        raise SolverConfigError(
                            f"Failed to evaluate max bound for {pdef.name!r}: {exc}"
                        ) from exc
                    max_val = math.inf
                    max_expr = None

            if min_val > max_val:
                raise SolverConfigError(
                    f"Conflicting box bounds for parameter {pdef.name!r}: min ({min_val}) > max ({max_val})"
                )

            del_step = 1e-6 * max(1.0, abs(float(pdef.initial_value)))
            if del_expr is not None:
                try:
                    dv = abs(float(del_expr.eval_float(ctx)))
                    if math.isfinite(dv) and dv > 0.0:
                        del_step = dv
                except ExprEvalError as exc:
                    raise SolverConfigError(
                        f"Failed to evaluate del step for {pdef.name!r}: {exc}"
                    ) from exc
            elif pdef.keyword == "lpsd_equitorial_sample_length_mm":
                del_step = max(del_step, 0.05)

            _is_ref_eff = bool(pdef.is_refined) and not (
                pdef.expr is None and pdef.keyword in _COMPUTED_READONLY_QPA_KWS
            )
            spec = ActiveParamSpec(
                name=pdef.name,
                value=float(pdef.initial_value),
                min_val=min_val,
                max_val=max_val,
                del_step=del_step,
                update_expr=upd_attr.expr if upd_attr is not None else None,
                stop_when_expr=stop_attr.expr if stop_attr is not None else None,
                val_on_continue_expr=voc_attr.expr if voc_attr is not None else None,
                is_refined=_is_ref_eff,
                eval_ctx=ctx,
                param_id=pdef.id,
                keyword=pdef.keyword,
                initial_value=float(pdef.initial_value),
                min_expr=min_expr,
                max_expr=max_expr,
                del_expr=del_expr,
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
            )
            if _is_ref_eff:
                active_specs.append(spec)
            else:
                unrefined_specs.append(spec)

        if extra_params:
            active_specs.extend(extra_params)
        annotate_aliased_param_specs(doc, active_specs)

        # Extract AST RestraintNodes (`penalty` and `restraint`) if callbacks not supplied
        restraint_nodes = [
            n for n in doc.all_nodes("restraint") if isinstance(n, RestraintNode) and n.eqn is not None
        ]
        ast_penalties = [r for r in restraint_nodes if r.kind == "penalty"]
        ast_restraints = [r for r in restraint_nodes if r.kind == "restraint"]

        prob_holder: list[OptimizationProblem] = []
        _UNSET_SENTINEL = object()
        from crystra.inp._vm_bridge import VmCacheDict as _VmCacheDict, register_vm_cache_dict as _reg_vm_cache

        _ast_vm_bundle_cache: dict[tuple[Any, ...], Any] = _VmCacheDict()
        _reg_vm_cache(_ast_vm_bundle_cache)
        _unref_val_by_pid: dict[int, float] = {
            int(sp.param_id): float(sp.value)
            for sp in unrefined_specs
            if sp.param_id is not None and (sp.param_def is None or sp.param_def.expr is None)
        }

        def _has_qpa_provider() -> bool:
            if not prob_holder:
                return False
            p0 = prob_holder[0]
            return p0.qpa_env_provider is not None or p0.qpa_full_env_provider is not None

        _AST_VM_SCALAR_RES_KEYS = frozenset({
            "r_wp",
            "r_p",
            "r_exp",
            "gof",
            "r_wp_dash",
            "r_p_dash",
            "r_exp_dash",
            "weighted_Durbin_Watson",
            "Val",
            "Change",
            "Peak_Calculation_Step",
            "X1",
            "X2",
            "Lam",
            "Cycle_Iter",
            "Cycle",
            "Iter",
            "T",
        })

        def _pack_ast_vm_inputs(bundle: Any, th: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]] | None:
            th_arr = np.asarray(th, dtype=np.float64)
            if th_arr.shape != (bundle.n_active,):
                return None
            base_prms = np.empty(len(bundle.base_prm_specs), dtype=np.float64)
            for slot, (pid, _nm, _allow, init_v, _ai) in enumerate(bundle.base_prm_specs):
                base_prms[slot] = _unref_val_by_pid.get(pid, init_v)
            act_slots = bundle.active_to_base_slot
            if act_slots.size > 0:
                valid = act_slots >= 0
                if np.all(valid):
                    base_prms[act_slots] = th_arr
                elif np.any(valid):
                    base_prms[act_slots[valid]] = th_arr[valid]
            p0 = prob_holder[0] if prob_holder else None
            scope_res_maps: list[dict[str, float]] = []
            for sc in bundle.unique_scopes:
                rm: dict[str, float] = dict(p0.default_reserved) if p0 is not None else {}
                if p0 is not None and p0._live_solver_reserved:
                    rm.update(p0._live_solver_reserved)
                rm.setdefault("Peak_Calculation_Step", 0.01)
                rm.setdefault("Cycle_Iter", 0.0)
                rm.setdefault("Cycle", 0.0)
                rm.setdefault("Iter", 0.0)
                rm.setdefault("T", 0.0)
                if p0 is not None:
                    xr, _ycb, lam_v = p0.resolve_scope_eval_env(sc)
                else:
                    xr, lam_v = x_range, None
                if xr is not None:
                    rm.setdefault("X1", float(xr[0]))
                    rm.setdefault("X2", float(xr[1]))
                if lam_v is not None:
                    rm.setdefault("Lam", float(lam_v))
                scope_res_maps.append(rm)
            rs_list: list[np.ndarray] = []
            for t_idx, specs_t in enumerate(bundle.res_scalar_specs_per_term):
                if not specs_t:
                    rs_list.append(np.empty(0, dtype=np.float64))
                else:
                    sc = bundle.unique_scopes[bundle.scope_idx_per_term[t_idx]]
                    rm = scope_res_maps[bundle.scope_idx_per_term[t_idx]]
                    vals_t: list[float] = []
                    for _knd, k in specs_t:
                        if k in rm:
                            vals_t.append(float(rm[k]))
                        else:
                            found = doc._find_attr_on_scope(k, sc)
                            if isinstance(found, (int, float)) and not isinstance(found, bool):
                                vals_t.append(float(found))
                            elif found is not None:
                                return None
                            else:
                                vals_t.append(0.0)
                    rs_list.append(np.asarray(vals_t, dtype=np.float64))
            return base_prms, rs_list

        def _make_ast_ctx(
            th: np.ndarray,
            scope_node: AstNode | None = None,
        ) -> EvalContext:
            if prob_holder:
                return prob_holder[0]._make_ctx(th, scope_node=scope_node)
            id_values: dict[int, float] = {}
            name_overrides: dict[str, Any] = {}
            for sp in unrefined_specs:
                if sp.param_def is not None and sp.param_def.expr is not None:
                    continue
                val = float(sp.value)
                if sp.param_id is not None:
                    id_values[int(sp.param_id)] = val
                elif sp.name and not sp.name.startswith("__anon_"):
                    name_overrides[sp.name] = val
            for j, sp in enumerate(active_specs):
                val = float(th[j])
                if sp.param_id is not None:
                    id_values[int(sp.param_id)] = val
                elif sp.name and not sp.name.startswith("__anon_"):
                    name_overrides[sp.name] = val
            res_map: dict[str, float] = {
                "Peak_Calculation_Step": 0.01,
                "Cycle": 0.0,
                "Cycle_Iter": 0.0,
                "Iter": 0.0,
                "T": 0.0,
            }
            if x_range is not None:
                res_map["X1"] = float(x_range[0])
                res_map["X2"] = float(x_range[1])
            cb_map: dict[str, Any] | None = (
                {"Yobs_dx_at": yobs_dx_cb} if yobs_dx_cb is not None else None
            )
            return build_scoped_eval_context(
                doc,
                id_values,
                name_overrides=name_overrides or None,
                scope_node=scope_node,
                reserved=res_map,
                callbacks=cb_map,
            )

        def _eval_ast_list(nodes: Sequence[Any], th: np.ndarray) -> np.ndarray:
            if nodes and not _has_qpa_provider():
                from crystra.inp._vm_bridge import compile_problem_terms_bundle, get_native_vm

                vm_mod = get_native_vm()
                if vm_mod is not None:
                    b_key = (id(nodes), len(nodes), "ast_list")
                    bundle = _ast_vm_bundle_cache.get(b_key, _UNSET_SENTINEL)
                    if bundle is _UNSET_SENTINEL:
                        res_keys_set = _AST_VM_SCALAR_RES_KEYS | (
                            frozenset(prob_holder[0].default_reserved.keys())
                            if prob_holder and prob_holder[0].default_reserved
                            else frozenset()
                        )
                        bundle = compile_problem_terms_bundle(
                            [(rn.eqn, rn.parent or doc.root, 0) for rn in nodes],
                            doc,
                            active_specs,
                            scalar_res_keys=res_keys_set,
                        )
                        _ast_vm_bundle_cache[b_key] = bundle
                    if bundle is not None:
                        packed = _pack_ast_vm_inputs(bundle, th)
                        if packed is not None:
                            base_prms, rs_list = packed
                            out_arr = np.empty(len(nodes), dtype=np.float64)
                            if vm_mod.eval_terms_batch(bundle.programs, base_prms, rs_list, out_arr):
                                return out_arr
            ctx_by_scope: dict[int, Any] = {}
            ext_by_scope: dict[int, dict[str, float | None]] = {}
            vals: list[float] = []
            doc_fns = doc.functions
            for rn in nodes:
                sc = rn.parent or doc.root
                sc_id = id(sc)
                ctx = ctx_by_scope.get(sc_id)
                if ctx is None:
                    ctx = _make_ast_ctx(th, scope_node=sc)
                    ctx_by_scope[sc_id] = ctx
                    ext_by_scope[sc_id] = {}
                eqn = rn.eqn
                val: float | None = None
                compiled = compile_fast_scalar_eval(eqn, doc_fns)
                if compiled is not None:
                    c_fn, ext_names = compiled
                    v_map = ext_by_scope[sc_id]
                    ext_vals: list[float] = []
                    ok_ext = True
                    for nm in ext_names:
                        if nm in v_map:
                            cv = v_map[nm]
                            if cv is None:
                                ok_ext = False
                                break
                            ext_vals.append(cv)
                        else:
                            try:
                                rv = ctx.lookup_var(nm, eqn.source_file, eqn.source_line)
                            except ExprEvalError:
                                v_map[nm] = None
                                ok_ext = False
                                break
                            if isinstance(rv, bool) or not isinstance(rv, (int, float)):
                                v_map[nm] = None
                                ok_ext = False
                                break
                            fv = float(rv)
                            v_map[nm] = fv
                            ext_vals.append(fv)
                    if ok_ext:
                        try:
                            cand_v = float(c_fn(tuple(ext_vals)))
                            if math.isfinite(cand_v):
                                val = cand_v
                        except (ZeroDivisionError, ValueError, OverflowError, TypeError):
                            val = None
                if val is None:
                    val = float(eqn.eval_float(ctx))
                vals.append(val)
            return np.asarray(vals, dtype=np.float64)

        eval_restraints_and_jac_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray] | None] | None = None
        if eval_restraints is None and ast_restraints:
            eval_restraints = lambda th: _eval_ast_list(ast_restraints, th)  # noqa: E731

            def _ast_rest_and_jac(th: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
                if _has_qpa_provider():
                    return None
                from crystra.inp._vm_bridge import compile_problem_terms_bundle, get_native_vm

                vm_mod = get_native_vm()
                if vm_mod is None:
                    return None
                b_key = ("ast_rest", len(ast_restraints))
                bundle = _ast_vm_bundle_cache.get(b_key, _UNSET_SENTINEL)
                if bundle is _UNSET_SENTINEL:
                    res_keys_set = _AST_VM_SCALAR_RES_KEYS | (
                        frozenset(prob_holder[0].default_reserved.keys())
                        if prob_holder and prob_holder[0].default_reserved
                        else frozenset()
                    )
                    bundle = compile_problem_terms_bundle(
                        [(rn.eqn, rn.parent or doc.root, 1) for rn in ast_restraints],
                        doc,
                        active_specs,
                        scalar_res_keys=res_keys_set,
                    )
                    _ast_vm_bundle_cache[b_key] = bundle
                if bundle is None:
                    return None
                th_arr = np.asarray(th, dtype=np.float64)
                p_cnt = len(active_specs)
                packed_r = _pack_ast_vm_inputs(bundle, th_arr)
                if packed_r is None:
                    return None
                base_prms, rs_list = packed_r
                rest_h = np.empty(p_cnt, dtype=np.float64)
                rest_min = np.empty(p_cnt, dtype=np.float64)
                rest_max = np.empty(p_cnt, dtype=np.float64)
                pen_h = np.ones(p_cnt, dtype=np.float64)
                for j, sp in enumerate(active_specs):
                    th_j = float(th_arr[j])
                    emin = sp.min_val
                    if (sp.keyword == "scale" or "scale" in sp.aliased_keywords) and th_j >= 0.0:
                        if not math.isfinite(emin) or emin < 0.0:
                            emin = 0.0
                    h = max(sp.del_step, 1e-7 * max(1.0, abs(th_j)))
                    if sp.keyword == "scale" or "scale" in sp.aliased_keywords:
                        h = min(h, max(1e-12, 1e-3 * abs(th_j)))
                    rest_h[j] = h
                    rest_min[j] = emin
                    rest_max[j] = sp.max_val
                n_r = bundle.n_rest
                pen_vals_out = np.empty(0, dtype=np.float64)
                rest_vals_out = np.empty(n_r, dtype=np.float64)
                rest_jac_flat = np.empty(n_r * p_cnt, dtype=np.float64)
                grad_p_out = np.empty(0, dtype=np.float64)
                hess_out = np.empty(0, dtype=np.float64)
                ok = vm_mod.eval_terms_dual_batch(
                    bundle.programs, base_prms, bundle.active_to_base_slot, rs_list,
                    bundle.term_kinds, th_arr, rest_h, rest_min, rest_max, pen_h,
                    True, False,
                    pen_vals_out, rest_vals_out, rest_jac_flat, grad_p_out, hess_out,
                )
                if not ok:
                    return None
                return rest_vals_out, rest_jac_flat.reshape(n_r, p_cnt)

            eval_restraints_and_jac_fn = _ast_rest_and_jac

        eval_penalty_terms_and_derivs_fn: Callable[[np.ndarray], tuple[float, np.ndarray, np.ndarray] | None] | None = None
        if eval_penalty_scalars is None and ast_penalties:
            eval_penalty_scalars = lambda th: _eval_ast_list(ast_penalties, th)  # noqa: E731

            def _ast_pen_and_derivs(th: np.ndarray) -> tuple[float, np.ndarray, np.ndarray] | None:
                if _has_qpa_provider():
                    return None
                from crystra.inp._vm_bridge import compile_problem_terms_bundle, get_native_vm

                vm_mod = get_native_vm()
                if vm_mod is None:
                    return None
                b_key = ("ast_pen", len(ast_penalties))
                bundle = _ast_vm_bundle_cache.get(b_key, _UNSET_SENTINEL)
                if bundle is _UNSET_SENTINEL:
                    res_keys_set = _AST_VM_SCALAR_RES_KEYS | (
                        frozenset(prob_holder[0].default_reserved.keys())
                        if prob_holder and prob_holder[0].default_reserved
                        else frozenset()
                    )
                    bundle = compile_problem_terms_bundle(
                        [(rn.eqn, rn.parent or doc.root, 0) for rn in ast_penalties],
                        doc,
                        active_specs,
                        scalar_res_keys=res_keys_set,
                    )
                    _ast_vm_bundle_cache[b_key] = bundle
                if bundle is None:
                    return None
                th_arr = np.asarray(th, dtype=np.float64)
                p_cnt = len(active_specs)
                packed_p = _pack_ast_vm_inputs(bundle, th_arr)
                if packed_p is None:
                    return None
                base_prms, rs_list = packed_p
                pen_h = np.empty(p_cnt, dtype=np.float64)
                for j, sp in enumerate(active_specs):
                    pen_h[j] = max(1e-5 * max(1.0, abs(float(th_arr[j]))), sp.del_step)
                zeros_p = np.zeros(p_cnt, dtype=np.float64)
                n_p = bundle.n_pen
                pen_vals_out = np.empty(n_p, dtype=np.float64)
                rest_vals_out = np.empty(0, dtype=np.float64)
                rest_jac_flat = np.empty(0, dtype=np.float64)
                grad_p_out = np.empty(p_cnt, dtype=np.float64)
                hess_out = np.empty(p_cnt, dtype=np.float64)
                ok = vm_mod.eval_terms_dual_batch(
                    bundle.programs, base_prms, bundle.active_to_base_slot, rs_list,
                    bundle.term_kinds, th_arr, zeros_p, zeros_p, zeros_p, pen_h,
                    False, True,
                    pen_vals_out, rest_vals_out, rest_jac_flat, grad_p_out, hess_out,
                )
                if not ok:
                    return None
                return float(np.sum(pen_vals_out)), grad_p_out, hess_out

            eval_penalty_terms_and_derivs_fn = _ast_pen_and_derivs

        # Optional standalone `chi2 = expr;` objective fallback when no fit_obj / eval_residuals given
        fit_nodes = [n for n in doc.all_nodes("fit_obj") if isinstance(n, FitObjNode) and n.eqn is not None]
        if eval_chi2_override is None and eval_residuals is None and not cfg.only_penalties and not fit_nodes:
            chi2_p = doc.root.node_params.get("chi2")
            if chi2_p is not None and chi2_p.expr is not None:
                def _eval_ast_chi2(th: np.ndarray) -> float:
                    ctx = _make_ast_ctx(th, scope_node=chi2_p.owner_node or chi2_p.scope_node or doc.root)
                    return float(chi2_p.expr.eval_float(ctx))  # type: ignore[union-attr]
                eval_chi2_override = _eval_ast_chi2

        if (
            not cfg.only_penalties
            and eval_chi2_override is None
            and eval_residuals is None
            and x_grid is None
            and y_obs_data is None
            and not fit_nodes
            and "yobs_eqn" not in doc.root.attrs
            and "pdf_data" not in doc.root.attrs
            and not any(isinstance(n, (XddNode, XddScrNode)) for n in doc.root.iter_subtree())
        ):
            cfg = replace(cfg, only_penalties=True)

        # Default residuals/weights for only_penalties or standalone FitObjNode
        if eval_residuals is None:
            if cfg.only_penalties or not fit_nodes:
                def _empty_res(_th: np.ndarray) -> np.ndarray:
                    return np.zeros(0, dtype=np.float64)
                eval_residuals = _empty_res
                if eval_weights is None:
                    def _empty_w() -> np.ndarray:
                        return np.zeros(0, dtype=np.float64)
                    eval_weights = _empty_w
            else:
                if x_grid is None or y_obs_data is None:
                    raise SolverConfigError("x_grid and y_obs_data are required for standalone fit_obj OptimizationProblem")
                x_arr = np.asarray(x_grid, dtype=np.float64)
                y_arr = np.asarray(y_obs_data, dtype=np.float64)
                w_arr = (
                    np.asarray(weights_data, dtype=np.float64)
                    if weights_data is not None
                    else np.where(y_arr > 0.0, 1.0 / np.maximum(y_arr, 1e-12), 1.0)
                )
                fnode = fit_nodes[0]

                def _fit_obj_res(th: np.ndarray) -> np.ndarray:
                    if not _has_qpa_provider():
                        from crystra.inp.expr import eval_expr_vectorized

                        id_vals_f = dict(_unref_val_by_pid)
                        for j_f, sp_f in enumerate(active_specs):
                            if sp_f.param_id is not None:
                                id_vals_f[int(sp_f.param_id)] = float(th[j_f])
                            elif sp_f.name and not sp_f.name.startswith("__anon_"):
                                id_vals_f[sp_f.name] = float(th[j_f])
                        res_f: dict[str, float] = {
                            "Peak_Calculation_Step": 0.01,
                            "Cycle": 0.0,
                            "Cycle_Iter": 0.0,
                            "Iter": 0.0,
                            "T": 0.0,
                        }
                        if x_range is not None:
                            res_f["X1"] = float(x_range[0])
                            res_f["X2"] = float(x_range[1])
                        cb_f = {"Yobs_dx_at": yobs_dx_cb} if yobs_dx_cb is not None else None
                        vec_yc = eval_expr_vectorized(
                            fnode.eqn,
                            doc,
                            scope_node=fnode,
                            state=id_vals_f,
                            array_vars={"X": x_arr, "Yobs": y_arr},
                            scalar_reserved=res_f,
                            callbacks=cb_f,
                        )
                        if vec_yc is not None:
                            return y_arr - np.asarray(vec_yc, dtype=np.float64)
                    ctx = _make_ast_ctx(th, scope_node=fnode)
                    y_calc = np.empty_like(x_arr)
                    for idx, xv in enumerate(x_arr):
                        ctx.reserved["X"] = float(xv)
                        ctx.reserved["Yobs"] = float(y_arr[idx])
                        y_calc[idx] = float(fnode.eqn.eval_float(ctx))  # type: ignore[union-attr]
                    return y_arr - y_calc

                eval_residuals = _fit_obj_res
                if eval_weights is None:
                    eval_weights = lambda: w_arr  # noqa: E731
                if eval_yobs is None:
                    eval_yobs = lambda: y_arr  # noqa: E731

        if eval_weights is None:
            def _default_weights() -> np.ndarray:
                if y_obs_data is not None:
                    y_arr = np.asarray(y_obs_data, dtype=np.float64)
                    return np.where(y_arr > 0.0, 1.0 / np.maximum(y_arr, 1e-12), 1.0)
                r0 = np.asarray(eval_residuals(np.array([p.value for p in active_specs], dtype=np.float64)))
                return np.ones(r0.size, dtype=np.float64)
            eval_weights = _default_weights

        if eval_yobs is None and y_obs_data is not None:
            y_arr_ref = np.asarray(y_obs_data, dtype=np.float64)
            eval_yobs = lambda: y_arr_ref  # noqa: E731

        src_name = getattr(doc, "source_name", "")
        inferred_base_dir: Path | None = None
        if src_name and not str(src_name).startswith("<"):
            p_src = Path(str(src_name))
            if p_src.parent != Path(".") or p_src.is_absolute():
                inferred_base_dir = p_src.parent

        pattern_meta: tuple[tuple[int, int, int, np.ndarray], ...] = ()
        if not cfg.only_penalties and x_grid is not None and y_obs_data is not None:
            xg = np.asarray(x_grid, dtype=np.float64)
            yg = np.asarray(y_obs_data, dtype=np.float64)
            if xg.size > 0 and xg.size == yg.size:
                pattern_meta = ((0, 0, int(xg.size), xg),)

        prob = cls(
            params=active_specs,
            eval_residuals=eval_residuals,
            eval_weights=eval_weights,
            eval_yobs=eval_yobs,
            eval_bkg=eval_bkg,
            eval_weights_for_theta=eval_weights_for_theta,
            eval_penalties=eval_penalties,
            eval_penalty_scalars=eval_penalty_scalars,
            eval_restraints=eval_restraints,
            eval_jacobian=eval_jacobian,
            eval_chi2_override=eval_chi2_override,
            doc=doc,
            config=cfg,
            unrefined_params=unrefined_specs,
            x_range=x_range,
            yobs_dx_callback=yobs_dx_cb,
            eval_restraints_and_jac=eval_restraints_and_jac_fn,
            eval_penalty_terms_and_derivs=eval_penalty_terms_and_derivs_fn,
            pattern_plot_meta=pattern_meta,
        )
        prob_holder.append(prob)
        return prob


_DEFERRED_CALLBACK_FUNCS: frozenset[str] = frozenset(
    {
        "Get",
        "Get_From_String",
        "Find_Child",
        "Error",
        "Get_Prm_Error",
        "Get_Element_Weight",
        "Yobs_dx_at",
        "Yobs_dx_at_2",
        "Yobs_at",
        "Yobs_Sigma_at",
        "Ycalc_at",
        "Bkg_at",
        "Value_at_X",
        "Sites_Geometry_Distance",
        "Sites_Geometry_Angle",
        "Sites_Geometry_Dihedral_Angle",
        "AI_No_Self_Inter_Calc",
        "AI_Radius",
        "AI_Weight",
        "AI_R",
        "AI_Angle",
        "AI_Cos_Angle",
        "AI_Flatten",
        "QUOT",
    }
)
_ERROR_CALLBACK_FUNCS: frozenset[str] = frozenset({"Error", "Get_Prm_Error"})
_UNDEF_VAR_RE = re.compile(r"^Undefined parameter or variable ['\"]([^'\"]+)['\"]$")


def _expr_uses_funcs(
    doc: InpDocument,
    expr: ExprNode | None,
    scope_node: AstNode | None,
    func_names: frozenset[str],
) -> bool:
    """Return True if ``expr`` transitively calls any function in ``func_names``."""
    seen_exprs: set[tuple[int, int]] = set()
    active_pds: set[int] = set()
    active_fns: set[str] = set()

    def _walk(node: ExprNode | None, sc: AstNode | None, local_fns: dict[str, Any] | None = None) -> bool:
        if node is None:
            return False
        key = (id(node), id(sc) if sc is not None else 0)
        if key in seen_exprs:
            return False
        seen_exprs.add(key)

        if isinstance(node, LiteralNode):
            return False
        if isinstance(node, CallNode):
            if node.func in func_names:
                return True
            if any(_walk(a, sc, local_fns) for a in node.args):
                return True
            fn_def = (local_fns.get(node.func) if local_fns else None) or doc.functions.get(node.func)
            if fn_def is not None and node.func not in active_fns:
                active_fns.add(node.func)
                try:
                    if _walk(fn_def.body, sc, local_fns):
                        return True
                finally:
                    active_fns.discard(node.func)
            return False
        if isinstance(node, UnaryOpNode):
            return _walk(node.operand, sc, local_fns)
        if isinstance(node, BinaryOpNode):
            return _walk(node.left, sc, local_fns) or _walk(node.right, sc, local_fns)
        if isinstance(node, ConstantNode):
            return _walk(node.inner, sc, local_fns)
        if isinstance(node, ScopedExprNode):
            return _walk(node.inner, node.scope_node or sc, local_fns)
        if isinstance(node, (ReturnStmt, AssignNode)):
            return _walk(node.value, sc, local_fns)
        if isinstance(node, DefStmt):
            return any(_walk(init, sc, local_fns) for _nm, init in node.declarations if init is not None)
        if isinstance(node, LocalFnStmt):
            merged = dict(local_fns or {})
            merged[node.fn_def.name] = node.fn_def
            return _walk(node.fn_def.body, sc, merged)
        if isinstance(node, IfBlockStmt):
            for cond, stmts in node.branches:
                if _walk(cond, sc, local_fns) or any(_walk(s, sc, local_fns) for s in stmts):
                    return True
            return any(_walk(s, sc, local_fns) for s in node.else_stmts)
        if isinstance(node, BlockExprNode):
            merged = dict(local_fns or {})
            merged.update(node.local_functions)
            return any(_walk(s, sc, merged) for s in node.stmts)
        if isinstance(node, VarNode):
            pdef = doc._lookup_param_in_scope(node.name, sc)
            if pdef is not None and pdef.expr is not None and pdef.id not in active_pds:
                active_pds.add(pdef.id)
                try:
                    if _walk(pdef.expr, pdef.owner_node or pdef.scope_node or sc, local_fns):
                        return True
                finally:
                    active_pds.discard(pdef.id)
        return False

    return _walk(expr, scope_node)


def _collect_runtime_ast_names(doc: InpDocument) -> set[str]:
    names: set[str] = set()
    for node in doc.root.iter_subtree():
        if isinstance(node, RestraintNode) and node.name:
            names.add(node.name)
        elif (
            isinstance(node, DirectiveNode)
            and node.keyword in ("march_dollase", "spherical_harmonics_hkl", "hkl_I_d2Th_dL", "phase_penalties")
            and node.name
        ):
            names.add(node.name)
        elif isinstance(node, DirectiveNode) and node.keyword in ("transition", "to"):
            n_pdef = node.node_params.get("n")
            if isinstance(n_pdef, ParamDef) and n_pdef.name:
                names.add(n_pdef.name)
        raw_idl = node.attrs.get("hkl_I_d2Th_dL")
        if isinstance(raw_idl, (list, tuple, set)):
            for item in raw_idl:
                if item:
                    names.add(str(item))
    return names


def _expr_uses_names(
    doc: InpDocument,
    expr: ExprNode | None,
    scope_node: AstNode | None,
    names: frozenset[str] | set[str],
) -> bool:
    """Return True if ``expr`` transitively references any unbound variable in ``names``."""
    seen_exprs: set[tuple[int, int]] = set()
    active_pds: set[int] = set()
    active_fns: set[str] = set()

    def _walk(
        node: ExprNode | None,
        sc: AstNode | None,
        bound: frozenset[str] = frozenset(),
        local_fns: dict[str, Any] | None = None,
    ) -> bool:
        if node is None:
            return False
        key = (id(node), id(sc) if sc is not None else 0)
        if key in seen_exprs:
            return False
        seen_exprs.add(key)

        if isinstance(node, LiteralNode):
            return False
        if isinstance(node, VarNode):
            if node.name in bound:
                return False
            if node.name in names:
                return True
            pdef = doc._lookup_param_in_scope(node.name, sc)
            if pdef is not None and pdef.expr is not None and pdef.id not in active_pds:
                active_pds.add(pdef.id)
                try:
                    if _walk(
                        pdef.expr,
                        pdef.owner_node or pdef.scope_node or sc,
                        frozenset(),
                        local_fns,
                    ):
                        return True
                finally:
                    active_pds.discard(pdef.id)
            return False
        if isinstance(node, CallNode):
            if any(_walk(a, sc, bound, local_fns) for a in node.args):
                return True
            fn_def = (local_fns.get(node.func) if local_fns else None) or doc.functions.get(node.func)
            if fn_def is not None and node.func not in active_fns:
                active_fns.add(node.func)
                try:
                    if _walk(fn_def.body, sc, frozenset(fn_def.params), local_fns):
                        return True
                finally:
                    active_fns.discard(node.func)
            return False
        if isinstance(node, UnaryOpNode):
            return _walk(node.operand, sc, bound, local_fns)
        if isinstance(node, BinaryOpNode):
            return _walk(node.left, sc, bound, local_fns) or _walk(node.right, sc, bound, local_fns)
        if isinstance(node, ConstantNode):
            return _walk(node.inner, sc, bound, local_fns)
        if isinstance(node, ScopedExprNode):
            return _walk(node.inner, node.scope_node or sc, bound, local_fns)
        if isinstance(node, (ReturnStmt, AssignNode)):
            return _walk(node.value, sc, bound, local_fns)
        if isinstance(node, DefStmt):
            return any(_walk(init, sc, bound, local_fns) for _nm, init in node.declarations if init is not None)
        if isinstance(node, LocalFnStmt):
            merged = dict(local_fns or {})
            merged[node.fn_def.name] = node.fn_def
            return _walk(node.fn_def.body, sc, bound | frozenset(node.fn_def.params), merged)
        if isinstance(node, IfBlockStmt):
            for cond, stmts in node.branches:
                if _walk(cond, sc, bound, local_fns):
                    return True
                cur_b = set(bound)
                for s in stmts:
                    if _walk(s, sc, frozenset(cur_b), local_fns):
                        return True
                    if isinstance(s, DefStmt):
                        cur_b.update(nm for nm, _ in s.declarations)
            cur_b = set(bound)
            for s in node.else_stmts:
                if _walk(s, sc, frozenset(cur_b), local_fns):
                    return True
                if isinstance(s, DefStmt):
                    cur_b.update(nm for nm, _ in s.declarations)
            return False
        if isinstance(node, BlockExprNode):
            merged = dict(local_fns or {})
            merged.update(node.local_functions)
            cur_b = set(bound)
            for s in node.stmts:
                if _walk(s, sc, frozenset(cur_b), merged):
                    return True
                if isinstance(s, DefStmt):
                    cur_b.update(nm for nm, _ in s.declarations)
            return False
        return False

    return _walk(expr, scope_node)


def validate_param_equations(
    doc: InpDocument,
    eval_ctx_factory: Callable[[ParamDef], EvalContext],
    *,
    allow_deferred_callbacks: bool,
    has_covariance: bool = True,
    should_stop: Callable[[], bool] | None = None,
) -> None:
    """Validate ``prm`` / ``local`` / ``existing_prm`` equations for domain/recursion/finite errors."""
    runtime_ast_names = _collect_runtime_ast_names(doc)
    runtime_names = set(RESERVED_PARAM_NAMES) | runtime_ast_names
    if allow_deferred_callbacks:
        for p_rt in doc.params.all_params:
            if (
                p_rt.name
                and not p_rt.is_anonymous
                and not p_rt.is_auto
                and p_rt.keyword in InpDocument._LIVE_QPA_ATTR_KEYWORDS
            ):
                runtime_names.add(p_rt.name)
    for pdef in doc.params.all_params:
        if should_stop is not None and should_stop():
            raise SolverCancelled("Validation cancelled by stop request.")
        if pdef.keyword not in ("prm", "local", "existing_prm") or pdef.expr is None:
            continue
        scope = pdef.owner_node or pdef.scope_node or doc.root
        ctx = eval_ctx_factory(pdef)
        try:
            val = pdef.expr.eval(ctx)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                if not math.isfinite(float(val)):
                    raise ExprEvalError(
                        f"Parameter {pdef.name!r} evaluated to non-finite value {val!r}",
                        pdef.source_file,
                        pdef.source_line,
                    )
        except ExprEvalError as exc:
            m = _UNDEF_VAR_RE.match(exc.message)
            if m and m.group(1) in runtime_names:
                continue
            if _expr_uses_names(doc, pdef.expr, scope, runtime_names):
                continue
            if allow_deferred_callbacks and _expr_uses_funcs(
                doc, pdef.expr, scope, _DEFERRED_CALLBACK_FUNCS
            ):
                continue
            if (
                not allow_deferred_callbacks
                and not has_covariance
                and _expr_uses_funcs(doc, pdef.expr, scope, _ERROR_CALLBACK_FUNCS)
            ):
                continue
            raise


_ALIASED_TARGET_KEYWORDS: frozenset[str] = frozenset(
    {
        "scale",
        "primary_soller_angle",
        "secondary_soller_angle",
        "march_dollase",
        "a",
        "b",
        "c",
        "al",
        "be",
        "ga",
        "occ",
    }
)
_SCALE_COLLAPSE_KEYWORDS: frozenset[str] = frozenset(
    {
        "scale",
        "primary_soller_angle",
        "secondary_soller_angle",
        "march_dollase",
    }
)
_LATTICE_STEP_KEYWORDS: frozenset[str] = frozenset({"a", "b", "c"})
_ELIGIBLE_ALIAS_SOURCE_KEYWORDS: frozenset[str] = frozenset({"prm", "local", "existing_prm"})
_FORBIDDEN_ALIAS_VAR_KEYS: frozenset[str] = (
    RESERVED_PARAM_NAMES
    | _LIVE_RESERVED_GET_KEYS
    | InpDocument._LIVE_QPA_ATTR_KEYWORDS
    | frozenset({"sum_smvs", "sum_smvs_minus_this", "generated_c"})
)


def _extract_affine_in_active(
    doc: InpDocument,
    expr: ExprNode | None,
    scope_node: AstNode | None,
    active_by_id: dict[int, ActiveParamSpec],
    *,
    pdef_memo: dict[int, tuple[float, dict[int, float]] | None] | None = None,
) -> tuple[float, dict[int, float]] | None:
    """Decompose ``expr`` into an affine form ``c0 + sum_i c_i * theta_i`` in active params, or None."""
    if expr is None:
        return None
    visiting_pds: set[int] = set()
    memo = pdef_memo if pdef_memo is not None else {}

    def _is_forbidden_key(key: str) -> bool:
        return key in _FORBIDDEN_ALIAS_VAR_KEYS or key.startswith("sum_smvs")

    def _eval_pdef(pdef: ParamDef, fallback_sc: AstNode | None) -> tuple[float, dict[int, float]] | None:
        if _is_forbidden_key(pdef.name) or pdef.keyword in doc._LIVE_QPA_ATTR_KEYWORDS:
            return None
        if pdef.id in active_by_id:
            return (0.0, {pdef.id: 1.0})
        if pdef.expr is None:
            if pdef.is_refined:
                return None
            iv = float(pdef.initial_value)
            return (iv, {}) if math.isfinite(iv) else None
        if pdef.id in visiting_pds:
            return None
        if pdef.id in memo:
            return memo[pdef.id]
        visiting_pds.add(pdef.id)
        try:
            res = _walk(pdef.expr, pdef.owner_node or pdef.scope_node or fallback_sc)
        finally:
            visiting_pds.discard(pdef.id)
        memo[pdef.id] = res
        return res

    def _walk(node: ExprNode | None, sc: AstNode | None) -> tuple[float, dict[int, float]] | None:
        if node is None:
            return None
        if isinstance(node, LiteralNode):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                fv = float(node.value)
                return (fv, {}) if math.isfinite(fv) else None
            return None
        if isinstance(node, VarNode):
            nm = node.name
            if _is_forbidden_key(nm):
                return None
            pdef = doc._lookup_param_in_scope(nm, sc)
            if pdef is not None:
                return _eval_pdef(pdef, sc)
            if nm == "Pi":
                return (math.pi, {})
            if nm == "Deg":
                return (math.pi / 180.0, {})
            if nm == "Rad":
                return (180.0 / math.pi, {})
            return None
        if isinstance(node, ConstantNode):
            res = _walk(node.inner, sc)
            if res is None or res[1]:
                return None
            return res
        if isinstance(node, ScopedExprNode):
            return _walk(node.inner, node.scope_node or sc)
        if isinstance(node, UnaryOpNode):
            if node.op == "+":
                return _walk(node.operand, sc)
            if node.op == "-":
                res = _walk(node.operand, sc)
                if res is None:
                    return None
                c0, terms = res
                return (-c0, {pid: -coeff for pid, coeff in terms.items()})
            return None
        if isinstance(node, BinaryOpNode):
            l_res = _walk(node.left, sc)
            r_res = _walk(node.right, sc)
            if l_res is None or r_res is None:
                return None
            c0_l, t_l = l_res
            c0_r, t_r = r_res
            if node.op in ("+", "-"):
                sign = 1.0 if node.op == "+" else -1.0
                c0 = c0_l + sign * c0_r
                if not math.isfinite(c0):
                    return None
                merged = dict(t_l)
                for pid, coeff in t_r.items():
                    nv = merged.get(pid, 0.0) + sign * coeff
                    if not math.isfinite(nv):
                        return None
                    if nv == 0.0:
                        merged.pop(pid, None)
                    else:
                        merged[pid] = nv
                return (c0, merged)
            if node.op == "*":
                if not t_l:
                    c0 = c0_l * c0_r
                    if not math.isfinite(c0):
                        return None
                    out_t: dict[int, float] = {}
                    for pid, coeff in t_r.items():
                        nv = c0_l * coeff
                        if not math.isfinite(nv):
                            return None
                        if nv != 0.0:
                            out_t[pid] = nv
                    return (c0, out_t)
                if not t_r:
                    c0 = c0_l * c0_r
                    if not math.isfinite(c0):
                        return None
                    out_t = {}
                    for pid, coeff in t_l.items():
                        nv = coeff * c0_r
                        if not math.isfinite(nv):
                            return None
                        if nv != 0.0:
                            out_t[pid] = nv
                    return (c0, out_t)
                return None
            if node.op == "/":
                if not t_r and c0_r != 0.0 and math.isfinite(c0_r):
                    c0 = c0_l / c0_r
                    if not math.isfinite(c0):
                        return None
                    out_t = {}
                    for pid, coeff in t_l.items():
                        nv = coeff / c0_r
                        if not math.isfinite(nv):
                            return None
                        if nv != 0.0:
                            out_t[pid] = nv
                    return (c0, out_t)
                return None
            return None
        if isinstance(node, CallNode) and node.func == "Get" and len(node.args) == 1:
            a0 = node.args[0]
            if isinstance(a0, LiteralNode) and isinstance(a0.value, str):
                key = a0.value
            elif isinstance(a0, VarNode):
                key = a0.name
            else:
                return None
            if _is_forbidden_key(key):
                return None
            pdef_scoped = doc._lookup_param_in_scope(key, sc)
            found = doc._find_attr_on_scope(key, sc)
            if pdef_scoped is not None and (pdef_scoped.is_local or found is None or found is pdef_scoped):
                return _eval_pdef(pdef_scoped, sc)
            if isinstance(found, ParamDef):
                return _eval_pdef(found, sc)
            if isinstance(found, (int, float)) and not isinstance(found, bool):
                fv = float(found)
                return (fv, {}) if math.isfinite(fv) else None
            if key == "Pi":
                return (math.pi, {})
            if key == "Deg":
                return (math.pi / 180.0, {})
            if key == "Rad":
                return (180.0 / math.pi, {})
            return None
        return None

    return _walk(expr, scope_node)


def annotate_aliased_param_specs(
    doc: InpDocument,
    active_specs: Sequence[ActiveParamSpec],
) -> None:
    """Populate AST-affine alias metadata on ``active_specs`` without mutating ``min_val``/``max_val``."""
    for spec in active_specs:
        spec.aliased_keywords = ()
        spec.scale_collapse_sign = 0
        spec.lattice_step_links = ()

    active_by_id: dict[int, ActiveParamSpec] = {
        int(spec.param_id): spec
        for spec in active_specs
        if spec.param_id is not None
    }
    if not active_by_id:
        return

    kws_by_id: dict[int, list[str]] = {}
    links_by_id: dict[int, list[tuple[float, float]]] = {}
    sign_by_id: dict[int, int] = {}
    pdef_memo: dict[int, tuple[float, dict[int, float]] | None] = {}

    for tpd in doc.params.all_params:
        if not tpd.is_equation or tpd.expr is None:
            continue
        if tpd.keyword not in _ALIASED_TARGET_KEYWORDS:
            continue
        sc = tpd.owner_node or tpd.scope_node or doc.root
        affine = _extract_affine_in_active(
            doc, tpd.expr, sc, active_by_id, pdef_memo=pdef_memo
        )
        if affine is None:
            continue
        c0, terms = affine
        if len(terms) != 1 or not math.isfinite(c0):
            continue
        src_pid, c1 = next(iter(terms.items()))
        if c1 == 0.0 or not math.isfinite(c1):
            continue
        src_spec = active_by_id.get(src_pid)
        if src_spec is None or src_spec.keyword not in _ELIGIBLE_ALIAS_SOURCE_KEYWORDS:
            continue

        kw_list = kws_by_id.setdefault(src_pid, [])
        if tpd.keyword not in kw_list:
            kw_list.append(tpd.keyword)

        if tpd.keyword in _SCALE_COLLAPSE_KEYWORDS and c0 == 0.0:
            s = 1 if c1 > 0.0 else -1
            if src_pid not in sign_by_id:
                sign_by_id[src_pid] = s
            elif sign_by_id[src_pid] != s:
                sign_by_id[src_pid] = 0

        if tpd.keyword in _LATTICE_STEP_KEYWORDS:
            link = (float(c0), float(c1))
            link_list = links_by_id.setdefault(src_pid, [])
            if link not in link_list:
                link_list.append(link)

    for pid, spec in active_by_id.items():
        if pid in kws_by_id:
            spec.aliased_keywords = tuple(kws_by_id[pid])
        if pid in sign_by_id:
            spec.scale_collapse_sign = sign_by_id[pid]
        if pid in links_by_id:
            spec.lattice_step_links = tuple(links_by_id[pid])
        spec.is_width_driver = False

    # Mark parameters driving lor_fwhm / gauss_fwhm / positive-bounded exp_conv_const
    width_ids: set[int] = set()
    for tpd in doc.params.all_params:
        if tpd.keyword in ("lor_fwhm", "gauss_fwhm"):
            if tpd.id in active_by_id:
                width_ids.add(tpd.id)
            if tpd.expr is not None:
                sc_w = tpd.owner_node or tpd.scope_node or doc.root
                width_ids.update(_collect_expr_active_param_ids(doc, tpd.expr, sc_w, active_by_id))
        elif tpd.keyword == "exp_conv_const":
            ec_ids: set[int] = set()
            if tpd.id in active_by_id:
                ec_ids.add(tpd.id)
            if tpd.expr is not None:
                sc_w = tpd.owner_node or tpd.scope_node or doc.root
                ec_ids.update(_collect_expr_active_param_ids(doc, tpd.expr, sc_w, active_by_id))
            for eid in ec_ids:
                sp_ec = active_by_id.get(eid)
                if (
                    sp_ec is not None
                    and math.isfinite(sp_ec.min_val)
                    and sp_ec.min_val >= 0.0
                    and sp_ec.initial_value > 0.0
                ):
                    width_ids.add(eid)
    for wid in width_ids:
        sp_w = active_by_id.get(wid)
        if sp_w is not None:
            sp_w.is_width_driver = True


def _is_special_coord_val(v: float) -> bool:
    return (
        abs(v) < 1e-6
        or abs(abs(v) - 0.5) < 1e-6
        or abs(abs(v) - 0.25) < 1e-6
    )


def _enclosing_str_node(node: AstNode | None) -> StrNode | None:
    cur = node.parent if node is not None else None
    while cur is not None:
        if isinstance(cur, StrNode):
            return cur
        cur = cur.parent
    return None


def _collect_expr_active_param_ids(
    doc: InpDocument,
    expr: ExprNode | None,
    scope_node: AstNode | None,
    active_by_id: dict[int, ActiveParamSpec],
    *,
    pdef_dep_memo: dict[int, set[int]] | None = None,
    _active_pds: set[int] | None = None,
    _cycle_flag: list[bool] | None = None,
) -> set[int]:
    """Collect active ParamDef IDs referenced directly or transitively by ``expr``."""
    out: set[int] = set()
    if expr is None:
        return out
    seen_exprs: set[tuple[int, int]] = set()
    active_pds: set[int] = _active_pds if _active_pds is not None else set()
    active_fns: set[str] = set()

    def _lookup_and_record(name: str, sc: AstNode | None, local_fns: dict[str, Any] | None) -> None:
        pdef = doc._lookup_param_in_scope(name, sc)
        if pdef is None:
            return
        if pdef.id in active_by_id:
            out.add(pdef.id)
        if pdef.expr is not None:
            if pdef.id in active_pds:
                if _cycle_flag is not None:
                    _cycle_flag[0] = True
                return
            if pdef_dep_memo is not None and pdef.id in pdef_dep_memo:
                out.update(pdef_dep_memo[pdef.id])
                return
            active_pds.add(pdef.id)
            try:
                if pdef_dep_memo is not None:
                    sub_cf = [False]
                    sub_ids = _collect_expr_active_param_ids(
                        doc,
                        pdef.expr,
                        pdef.owner_node or pdef.scope_node or sc,
                        active_by_id,
                        pdef_dep_memo=pdef_dep_memo,
                        _active_pds=active_pds,
                        _cycle_flag=sub_cf,
                    )
                    if not sub_cf[0]:
                        pdef_dep_memo[pdef.id] = sub_ids
                    elif _cycle_flag is not None:
                        _cycle_flag[0] = True
                    out.update(sub_ids)
                else:
                    _walk(pdef.expr, pdef.owner_node or pdef.scope_node or sc, frozenset(), local_fns)
            finally:
                active_pds.discard(pdef.id)

    def _walk(
        node: ExprNode | None,
        sc: AstNode | None,
        bound: frozenset[str] = frozenset(),
        local_fns: dict[str, Any] | None = None,
    ) -> None:
        if node is None:
            return
        key = (id(node), id(sc) if sc is not None else 0)
        if key in seen_exprs:
            return
        seen_exprs.add(key)

        if isinstance(node, LiteralNode):
            return
        if isinstance(node, VarNode):
            if node.name not in bound:
                _lookup_and_record(node.name, sc, local_fns)
            return
        if isinstance(node, CallNode):
            if node.func in ("Get", "Error", "Get_Prm_Error") and node.args:
                a0 = node.args[0]
                if isinstance(a0, VarNode):
                    _lookup_and_record(a0.name, sc, local_fns)
                elif isinstance(a0, LiteralNode) and isinstance(a0.value, str):
                    _lookup_and_record(a0.value, sc, local_fns)
            for a in node.args:
                _walk(a, sc, bound, local_fns)
            fn_def = (local_fns.get(node.func) if local_fns else None) or doc.functions.get(node.func)
            if fn_def is not None and node.func not in active_fns:
                active_fns.add(node.func)
                try:
                    _walk(fn_def.body, sc, frozenset(fn_def.params), local_fns)
                finally:
                    active_fns.discard(node.func)
            return
        if isinstance(node, UnaryOpNode):
            _walk(node.operand, sc, bound, local_fns)
        elif isinstance(node, BinaryOpNode):
            _walk(node.left, sc, bound, local_fns)
            _walk(node.right, sc, bound, local_fns)
        elif isinstance(node, ConstantNode):
            _walk(node.inner, sc, bound, local_fns)
        elif isinstance(node, ScopedExprNode):
            _walk(node.inner, node.scope_node or sc, bound, local_fns)
        elif isinstance(node, (ReturnStmt, AssignNode)):
            _walk(node.value, sc, bound, local_fns)
        elif isinstance(node, DefStmt):
            for _nm, init in node.declarations:
                if init is not None:
                    _walk(init, sc, bound, local_fns)
        elif isinstance(node, LocalFnStmt):
            merged = dict(local_fns or {})
            merged[node.fn_def.name] = node.fn_def
            _walk(node.fn_def.body, sc, bound | frozenset(node.fn_def.params), merged)
        elif isinstance(node, IfBlockStmt):
            for cond, stmts in node.branches:
                _walk(cond, sc, bound, local_fns)
                cur_b = set(bound)
                for s in stmts:
                    _walk(s, sc, frozenset(cur_b), local_fns)
                    if isinstance(s, DefStmt):
                        cur_b.update(nm for nm, _ in s.declarations)
            cur_b = set(bound)
            for s in node.else_stmts:
                _walk(s, sc, frozenset(cur_b), local_fns)
                if isinstance(s, DefStmt):
                    cur_b.update(nm for nm, _ in s.declarations)
        elif isinstance(node, BlockExprNode):
            merged = dict(local_fns or {})
            merged.update(node.local_functions)
            cur_b = set(bound)
            for s in node.stmts:
                _walk(s, sc, frozenset(cur_b), merged)
                if isinstance(s, DefStmt):
                    cur_b.update(nm for nm, _ in s.declarations)

    _walk(expr, scope_node)
    return out


def _collect_site_coord_targets_for_doc(
    doc: InpDocument | None,
    active_specs: Sequence[ActiveParamSpec],
) -> list[tuple[tuple[SiteNode, StrNode | None, int, float, bool], ...]]:
    """Map each active param index to `(SiteNode, StrNode, ax_i, coeff, is_direct_or_affine)`."""
    n = len(active_specs)
    buckets: list[list[tuple[SiteNode, StrNode | None, int, float, bool]]] = [[] for _ in range(n)]
    seen: list[set[tuple[int, int, int]]] = [set() for _ in range(n)]

    def _add(j_idx: int, sn: SiteNode, str_n: StrNode | None, ax_i: int, coeff: float, is_da: bool) -> None:
        key = (id(sn), id(str_n) if str_n is not None else 0, ax_i)
        if key not in seen[j_idx]:
            seen[j_idx].add(key)
            buckets[j_idx].append((sn, str_n, ax_i, float(coeff), is_da))

    active_idx_by_id: dict[int, int] = {}
    active_by_id: dict[int, ActiveParamSpec] = {}
    for j, spec in enumerate(active_specs):
        if spec.param_id is not None:
            pid = int(spec.param_id)
            active_idx_by_id[pid] = j
            active_by_id[pid] = spec

    if doc is not None and active_by_id:
        pdef_memo: dict[int, tuple[float, dict[int, float]] | None] = {}
        pdef_dep_memo: dict[int, set[int]] = {}
        for node in doc.root.iter_subtree():
            if not isinstance(node, SiteNode):
                continue
            str_node = _enclosing_str_node(node)
            for ax_i, ax in enumerate(("x", "y", "z")):
                pd = node.node_params.get(ax)
                if not isinstance(pd, ParamDef):
                    continue
                if not pd.is_equation:
                    j_idx = active_idx_by_id.get(pd.id)
                    if j_idx is not None:
                        _add(j_idx, node, str_node, ax_i, 1.0, True)
                elif pd.expr is not None:
                    sc = pd.owner_node or pd.scope_node or node
                    affine = _extract_affine_in_active(
                        doc, pd.expr, sc, active_by_id, pdef_memo=pdef_memo
                    )
                    if affine is not None:
                        for src_pid, coeff in affine[1].items():
                            if coeff != 0.0:
                                j_idx = active_idx_by_id.get(src_pid)
                                if j_idx is not None:
                                    _add(j_idx, node, str_node, ax_i, float(coeff), True)
                    else:
                        for src_pid in _collect_expr_active_param_ids(
                            doc, pd.expr, sc, active_by_id, pdef_dep_memo=pdef_dep_memo
                        ):
                            j_idx = active_idx_by_id.get(src_pid)
                            if j_idx is not None:
                                _add(j_idx, node, str_node, ax_i, 1.0, False)

    for j, spec in enumerate(active_specs):
        if spec.keyword in ("x", "y", "z"):
            sn_node = (
                spec.param_def.owner_node
                if (spec.param_def is not None and isinstance(spec.param_def.owner_node, SiteNode))
                else (spec.scope_node if isinstance(spec.scope_node, SiteNode) else None)
            )
            if sn_node is not None:
                _add(j, sn_node, _enclosing_str_node(sn_node), "xyz".index(spec.keyword), 1.0, True)

    return [tuple(b) for b in buckets]


__all__ = [
    "ActiveParamSpec",
    "FitStats",
    "IterationSnapshot",
    "LivePatternFrame",
    "OptimizationProblem",
    "ParamResult",
    "SolveResult",
    "SolverConfig",
    "SolverConfigError",
    "SolverError",
    "TemperatureStep",
    "annotate_aliased_param_specs",
    "build_scoped_eval_context",
    "compute_fit_stats",
    "validate_param_equations",
    "_format_limit_tag_str",
]
