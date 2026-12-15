"""Lazy C++ bytecode VM compiler and cache bridge for ``crystra.inp.expr``."""

from __future__ import annotations

import atexit
from collections import OrderedDict
from dataclasses import dataclass
import math
import threading
from typing import Any, Callable, Mapping, Sequence
import weakref

_VM_CACHE_MAX = 16384
_VM_CACHE_LOCK = threading.RLock()
_MISSING = object()

# Cache maps cache_key -> (expr_weakref, doc_weakref, scope_weakref, fns_snapshot, compiled_or_none)
# Secondary index by expr_id -> set[cache_key] for weakref cleanup.
class VmCacheDict(dict[Any, Any]):
    """Weak-referenceable dict for auxiliary VM caches cleared at process exit."""

    __slots__ = ("__weakref__",)


class VmActiveIndexMap(dict[Any, int]):
    """Read-only active-param index map precomputing sorted VM cache key once."""

    __slots__ = ("_vm_sorted_key",)

    def __init__(self, data: Mapping[Any, int], is_int_key: bool = True) -> None:
        super().__init__(data)
        if is_int_key:
            self._vm_sorted_key: tuple[tuple[Any, int], ...] = tuple(
                sorted((int(k), int(v)) for k, v in self.items())
            )
        else:
            self._vm_sorted_key = tuple(
                sorted((str(k), int(v)) for k, v in self.items())
            )


_VM_CACHE: OrderedDict[tuple[Any, ...], tuple[Callable[[], Any], Callable[[], Any], Callable[[], Any] | None, Any, Any]] = OrderedDict()
_KEYS_BY_EXPR_ID: dict[int, set[tuple[Any, ...]]] = {}
_AUX_VM_CACHES: weakref.WeakValueDictionary[int, VmCacheDict] = weakref.WeakValueDictionary()
_AUX_VM_CACHE_STRONG: list[dict[Any, Any]] = []


def register_vm_cache_dict(cache: dict[Any, Any]) -> None:
    """Register an auxiliary dict holding VM programs so it is cleared at exit."""
    with _VM_CACHE_LOCK:
        if isinstance(cache, VmCacheDict):
            _AUX_VM_CACHES[id(cache)] = cache
        else:
            _AUX_VM_CACHE_STRONG.append(cache)


def _clear_vm_cache_on_exit() -> None:
    with _VM_CACHE_LOCK:
        _VM_CACHE.clear()
        _KEYS_BY_EXPR_ID.clear()
        for aux_c in list(_AUX_VM_CACHES.values()):
            aux_c.clear()
        _AUX_VM_CACHES.clear()
        for aux_s in _AUX_VM_CACHE_STRONG:
            aux_s.clear()
        _AUX_VM_CACHE_STRONG.clear()


def clear_transient_vm_caches() -> None:
    """Clear compiled VM caches at session boundaries to prevent cross-run retention."""
    _clear_vm_cache_on_exit()
    try:
        from crystra._native import get_core

        core = get_core()
        if core is not None and hasattr(core, "vm") and hasattr(core.vm, "clear_vm_caches"):
            core.vm.clear_vm_caches()
    except Exception:
        pass


atexit.register(_clear_vm_cache_on_exit)

# Opcodes matching src/crystra/_native/src/vm.hpp (enum class VmOp)
_OP_PUSH_CONST = 0
_OP_LOAD_PRM = 1
_OP_LOAD_RES_SCALAR = 2
_OP_LOAD_RES_ARRAY = 3
_OP_LOAD_CNODE = 4
_OP_LOAD_LOC = 5
_OP_STORE_LOC = 6
_OP_POP = 7
_OP_ZERO_DX = 8
_OP_UPLUS = 9
_OP_NEG = 10
_OP_NOT = 11
_OP_TO_BOOL = 12
_OP_ADD = 13
_OP_SUB = 14
_OP_MUL = 15
_OP_DIV = 16
_OP_POW = 17
_OP_LT = 18
_OP_LE = 19
_OP_GT = 20
_OP_GE = 21
_OP_EQ = 22
_OP_NE = 23
_OP_JMP = 24
_OP_JMP_IF_FALSE = 25
_OP_DUP_JMP_IF_FALSE = 26
_OP_DUP_JMP_IF_TRUE = 27
_OP_LOOP_CHECK = 28
_OP_CALL_FN = 29
_OP_RET = 30
_OP_CALL_CB = 31

_OP_ABS = 32
_OP_SQRT = 33
_OP_EXP = 34
_OP_LN = 35
_OP_LOG10 = 36
_OP_SIN = 37
_OP_COS = 38
_OP_TAN = 39
_OP_ASIN = 40
_OP_ACOS = 41
_OP_ATAN = 42
_OP_SINH = 43
_OP_COSH = 44
_OP_TANH = 45
_OP_FLOOR = 46
_OP_CEIL = 47
_OP_ROUND = 48
_OP_INT = 49
_OP_SIGN = 50
_OP_ERF = 51
_OP_ERFC = 52
_OP_GAMMA_APPROX = 53
_OP_GAMMA_LN = 54
_OP_AB_CYL_CORR = 55
_OP_AL_CYL_CORR = 56

_OP_ATAN2 = 57
_OP_MOD = 58
_OP_MIN = 59
_OP_MAX = 60
_OP_GAMMA_P = 61
_OP_GAMMA_Q = 62
_OP_VOIGT_FWHM_GL = 63
_OP_PV_LOR_FROM_GL = 64
_OP_VOIGT_IB_GL = 65

_OP_LN_NORMAL_X_AT_CD = 66
_OP_ENTER_CONST = 67
_OP_EXIT_CONST = 68

_BIN_OPS: dict[str, int] = {
    "+": _OP_ADD,
    "-": _OP_SUB,
    "*": _OP_MUL,
    "/": _OP_DIV,
    "^": _OP_POW,
    "<": _OP_LT,
    "<=": _OP_LE,
    ">": _OP_GT,
    ">=": _OP_GE,
    "==": _OP_EQ,
    "!=": _OP_NE,
}

_UNARY_1ARG_OPS: dict[str, int] = {
    "Abs": _OP_ABS,
    "Sqrt": _OP_SQRT,
    "Exp": _OP_EXP,
    "Ln": _OP_LN,
    "Log": _OP_LOG10,
    "Log10": _OP_LOG10,
    "Sin": _OP_SIN,
    "Cos": _OP_COS,
    "Cos_Approx": _OP_COS,
    "Tan": _OP_TAN,
    "Asin": _OP_ASIN,
    "ArcSin": _OP_ASIN,
    "Acos": _OP_ACOS,
    "ArcCos": _OP_ACOS,
    "Atan": _OP_ATAN,
    "ArcTan": _OP_ATAN,
    "Sinh": _OP_SINH,
    "Cosh": _OP_COSH,
    "Tanh": _OP_TANH,
    "Floor": _OP_FLOOR,
    "Ceil": _OP_CEIL,
    "Round": _OP_ROUND,
    "Int": _OP_INT,
    "Sign": _OP_SIGN,
    "Erf": _OP_ERF,
    "Erf_Approx": _OP_ERF,
    "Erfc": _OP_ERFC,
    "Erfc_Approx": _OP_ERFC,
    "Gamma_Approx": _OP_GAMMA_APPROX,
    "Gamma_Ln": _OP_GAMMA_LN,
    "Gamma_Ln_Approx": _OP_GAMMA_LN,
    "AB_Cyl_Corr": _OP_AB_CYL_CORR,
    "AL_Cyl_Corr": _OP_AL_CYL_CORR,
}

_BINARY_2ARG_OPS: dict[str, int] = {
    "Atan2": _OP_ATAN2,
    "ArcTan2": _OP_ATAN2,
    "Mod": _OP_MOD,
    "Gamma_P": _OP_GAMMA_P,
    "Gamma_Q": _OP_GAMMA_Q,
    "Voigt_FWHM_GL": _OP_VOIGT_FWHM_GL,
    "PV_Lor_from_GL": _OP_PV_LOR_FROM_GL,
    "Voigt_Integral_Breadth_GL": _OP_VOIGT_IB_GL,
}

_STATIC_MATH_CONSTS: dict[str, float] = {
    "Pi": math.pi,
    "Deg": math.pi / 180.0,
    "Rad": 180.0 / math.pi,
}

_WPPM_CI_NAMES: frozenset[str] = frozenset({"wppm_l", "wppm_ln_k", "wppm_dl"})

_PROBLEM_LIVE_GET_KEYS: frozenset[str] = frozenset({
    "r_wp", "r_p", "r_exp", "gof", "r_wp_dash", "r_p_dash", "r_exp_dash",
    "weighted_Durbin_Watson", "Iter", "Cycle", "Cycle_Iter", "T", "Val",
    "Change", "X", "X1", "X2", "Yobs", "Peak_Calculation_Step",
})

_DEFAULT_ZERO_CALLBACKS: frozenset[str] = frozenset({
    "Bkg_at",
    "Sites_Geometry_Distance",
    "Sites_Geometry_Angle",
    "Sites_Geometry_Dihedral_Angle",
    "Value_at_X",
    "Yobs_dx_at",
    "Yobs_dx_at_2",
    "Yobs_at",
    "Yobs_Sigma_at",
    "Ycalc_at",
    "AI_No_Self_Inter_Calc",
    "AI_Radius",
    "AI_Weight",
    "AI_R",
    "AI_Angle",
    "AI_Cos_Angle",
    "AI_Flatten",
    "QUOT",
})

_NUMERIC_CALLBACKS: frozenset[str] = _DEFAULT_ZERO_CALLBACKS - frozenset({
    "Sites_Geometry_Distance",
    "Sites_Geometry_Angle",
    "Sites_Geometry_Dihedral_Angle",
})


def get_native_vm() -> Any:
    """Lazily return ``crystra._native.get_core().vm`` if enabled/available, else ``None``."""
    from crystra._native import get_core

    core = get_core()
    return core.vm if core is not None else None


@dataclass(frozen=True)
class CompiledVmExpr:
    """Compiled ``VmProgram`` paired with Python-side slot binding metadata."""

    program: Any
    # Base param slots: (param_id, param_name, allow_name_override, initial_value, active_idx_or_neg1)
    base_prm_specs: tuple[tuple[int, str, bool, float, int], ...]
    # Live ParamDef references aligned with base_prm_specs (for live initial_value reads)
    base_pdefs: tuple[Any, ...]
    # Res scalar slots: (kind, key_name)
    res_scalar_specs: tuple[tuple[str, str], ...]
    # Res array keys: (kind, key_name)
    res_array_specs: tuple[tuple[str, str], ...]
    # Callback names for OP_CALL_CB
    cb_names: tuple[str, ...]
    # Active parameter indices this expression depends on (excluding ConstantNode)
    dep_active_indices: tuple[int, ...]
    # All referenced independent param ids (excluding ConstantNode)
    dep_param_ids: frozenset[int]
    # All referenced non-id var names
    dep_names: frozenset[str]
    # True when expression (or inlined/DAG deps) contains ConstantNode
    has_constant: bool = False


@dataclass
class CompiledFactoredUfn:
    """Repeated constant-arg user-function call factored out of problem terms."""

    ufn_name: str
    n_args: int
    scope_idx: int
    scope_node: Any
    compiled_expr: CompiledVmExpr
    active_to_base_slot: Any  # np.ndarray[int32]
    arg_arrays: list[Any]  # list[np.ndarray[float64]] of length n_args
    # (term_idx, unique_u_idx, scalar_key)
    term_slot_refs: list[tuple[int, int, str]]


@dataclass
class CompiledProblemTermsBundle:
    """Batch of restraint/penalty terms compiled against a shared base-parameter vector."""

    programs: list[Any]
    term_kinds: Any  # np.ndarray[int32] (0=penalty, 1=restraint)
    res_scalar_specs_per_term: list[tuple[tuple[str, str], ...]]
    scope_idx_per_term: list[int]
    unique_scopes: list[Any]
    base_prm_specs: tuple[tuple[int, str, bool, float, int], ...]
    n_active: int
    active_to_base_slot: Any  # np.ndarray[int32]
    n_pen: int
    n_rest: int
    dep_active_union: tuple[int, ...]
    factored_ufns: tuple[CompiledFactoredUfn, ...] = ()
    factored_scalar_keys: frozenset[str] = frozenset()


def _snapshot_doc_functions(fns: Mapping[str, Any]) -> tuple[tuple[str, Any, Any, tuple[str, ...]], ...]:
    return tuple(
        (k, v, getattr(v, "body", None), tuple(getattr(v, "params", ())))
        for k, v in fns.items()
    )


def _doc_functions_match(
    fns: Mapping[str, Any],
    snap: tuple[tuple[str, Any, Any, tuple[str, ...]], ...],
) -> bool:
    if len(fns) != len(snap):
        return False
    for k, v, body, params in snap:
        cur = fns.get(k, _MISSING)
        if cur is not v:
            return False
        if getattr(cur, "body", None) is not body or tuple(getattr(cur, "params", ())) != params:
            return False
    return True


def _make_expr_evict_cb(expr_id: int) -> Callable[[weakref.ref[Any]], None]:
    def _evict(dead_ref: weakref.ref[Any]) -> None:
        with _VM_CACHE_LOCK:
            keys = _KEYS_BY_EXPR_ID.pop(expr_id, None)
            if keys:
                for ck in keys:
                    entry = _VM_CACHE.get(ck)
                    if entry is not None and entry[0] is dead_ref:
                        _VM_CACHE.pop(ck, None)

    return _evict


class _CompileAbort(Exception):
    pass


class _SharedBasePrmTable:
    """Shared base parameter table for multi-term problem bundles."""

    def __init__(
        self,
        globals_by_name: Mapping[str, Any],
        active_id_to_idx: Mapping[int, int] | None,
        active_name_to_idx: Mapping[str, int] | None,
    ) -> None:
        self.globals_by_name = globals_by_name
        self.active_id_to_idx = active_id_to_idx
        self.active_name_to_idx = active_name_to_idx
        self.base_prm_specs: list[tuple[int, str, bool, float, int]] = []
        self.base_pdefs: list[Any] = []
        self.base_slot_by_pid: dict[int, int] = {}
        self.base_slot_by_name_ovr: dict[str, int] = {}

    def preallocate_active(self, active_specs: Sequence[Any]) -> None:
        for j, sp in enumerate(active_specs):
            pid = getattr(sp, "param_id", None)
            pname = str(getattr(sp, "name", "") or "")
            pdef = getattr(sp, "param_def", None)
            val = float(getattr(sp, "value", 0.0))
            if pid is not None:
                ipid = int(pid)
                if ipid not in self.base_slot_by_pid:
                    slot = len(self.base_prm_specs)
                    allow_nm = True
                    if pdef is not None:
                        allow_nm = (not pdef.is_local) or (pdef.name not in self.globals_by_name)
                    self.base_prm_specs.append((ipid, pname, allow_nm, val, j))
                    self.base_pdefs.append(pdef)
                    self.base_slot_by_pid[ipid] = slot
            elif pname and not pname.startswith("__anon_"):
                if pname not in self.base_slot_by_name_ovr:
                    slot = len(self.base_prm_specs)
                    self.base_prm_specs.append((-1, pname, True, val, j))
                    self.base_pdefs.append(None)
                    self.base_slot_by_name_ovr[pname] = slot

    def get_pdef_slot(self, pdef: Any) -> int:
        pid = int(pdef.id)
        slot = self.base_slot_by_pid.get(pid)
        if slot is None:
            slot = len(self.base_prm_specs)
            act_idx = self.active_id_to_idx.get(pid, -1) if self.active_id_to_idx is not None else -1
            allow_nm = (not pdef.is_local) or (pdef.name not in self.globals_by_name)
            self.base_prm_specs.append((pid, str(pdef.name), allow_nm, float(pdef.initial_value), act_idx))
            self.base_pdefs.append(pdef)
            self.base_slot_by_pid[pid] = slot
        return slot

    def get_named_active_slot(self, name: str) -> int | None:
        if self.active_name_to_idx is None or name not in self.active_name_to_idx:
            return None
        slot = self.base_slot_by_name_ovr.get(name)
        if slot is None:
            slot = len(self.base_prm_specs)
            self.base_prm_specs.append((-1, name, True, 0.0, self.active_name_to_idx[name]))
            self.base_pdefs.append(None)
            self.base_slot_by_name_ovr[name] = slot
        return slot


def compile_expr_to_vm(
    expr: Any,
    doc: Any,
    *,
    scope_node: Any = None,
    mode: str = "vec",
    array_keys: frozenset[str] = frozenset(),
    scalar_res_keys: frozenset[str] = frozenset(),
    state_str_keys: frozenset[str] = frozenset(),
    name_override_keys: frozenset[str] = frozenset(),
    callback_keys: frozenset[str] = frozenset(),
    active_id_to_idx: Mapping[int, int] | None = None,
    active_name_to_idx: Mapping[str, int] | None = None,
    allow_callbacks: bool = True,
) -> CompiledVmExpr | None:
    """Compile an AST ``ExprNode`` into a cached ``CompiledVmExpr``, or ``None`` if unsupported."""
    vm_mod = get_native_vm()
    if vm_mod is None or doc is None:
        return None

    eff_scope = scope_node if scope_node is not None else getattr(doc, "root", None)
    fns = getattr(doc, "functions", None) or {}
    expr_id = id(expr)

    act_id_key = getattr(active_id_to_idx, "_vm_sorted_key", None)
    if act_id_key is None and active_id_to_idx is not None:
        act_id_key = tuple(sorted((int(k), int(v)) for k, v in active_id_to_idx.items()))
    act_name_key = getattr(active_name_to_idx, "_vm_sorted_key", None)
    if act_name_key is None and active_name_to_idx is not None:
        act_name_key = tuple(sorted((str(k), int(v)) for k, v in active_name_to_idx.items()))

    cache_key = (
        expr_id,
        id(eff_scope) if eff_scope is not None else 0,
        id(doc),
        mode,
        tuple(sorted(array_keys)),
        tuple(sorted(scalar_res_keys)),
        tuple(sorted(state_str_keys)),
        tuple(sorted(name_override_keys)),
        tuple(sorted(callback_keys)),
        act_id_key,
        act_name_key,
        allow_callbacks,
    )

    with _VM_CACHE_LOCK:
        cached = _VM_CACHE.get(cache_key)
        if cached is not None:
            ref, doc_ref, sc_ref, fns_snap, compiled_val = cached
            if (
                ref() is expr
                and doc_ref() is doc
                and (eff_scope is None or (sc_ref is not None and sc_ref() is eff_scope))
                and _doc_functions_match(fns, fns_snap)
            ):
                _VM_CACHE.move_to_end(cache_key)
                return compiled_val

    globals_by_name = getattr(getattr(doc, "params", None), "globals_by_name", {}) or {}
    shared_tbl = _SharedBasePrmTable(globals_by_name, active_id_to_idx, active_name_to_idx)
    raw = _compile_expr_raw(
        expr,
        doc,
        eff_scope,
        fns,
        shared_tbl,
        mode=mode,
        array_keys=array_keys,
        scalar_res_keys=scalar_res_keys,
        state_str_keys=state_str_keys,
        name_override_keys=name_override_keys,
        callback_keys=callback_keys,
        allow_callbacks=allow_callbacks,
    )
    compiled_res = _finalize_raw_vm_expr(vm_mod, raw, shared_tbl) if raw is not None else None

    fns_snap = _snapshot_doc_functions(fns)
    try:
        expr_ref: Callable[[], Any] = weakref.ref(expr, _make_expr_evict_cb(expr_id))
    except TypeError:
        expr_ref = lambda _e=expr: _e  # noqa: E731
    try:
        doc_ref: Callable[[], Any] = weakref.ref(doc)
    except TypeError:
        doc_ref = lambda _d=doc: _d  # noqa: E731
    if eff_scope is not None:
        try:
            sc_ref: Callable[[], Any] | None = weakref.ref(eff_scope)
        except TypeError:
            sc_ref = lambda _s=eff_scope: _s  # noqa: E731
    else:
        sc_ref = None

    with _VM_CACHE_LOCK:
        if cache_key not in _VM_CACHE:
            while len(_VM_CACHE) >= _VM_CACHE_MAX:
                old_k, _ = _VM_CACHE.popitem(last=False)
                old_eid = old_k[0]
                kset = _KEYS_BY_EXPR_ID.get(old_eid)
                if kset is not None:
                    kset.discard(old_k)
                    if not kset:
                        _KEYS_BY_EXPR_ID.pop(old_eid, None)
        _VM_CACHE[cache_key] = (expr_ref, doc_ref, sc_ref, fns_snap, compiled_res)
        _VM_CACHE.move_to_end(cache_key)
        _KEYS_BY_EXPR_ID.setdefault(expr_id, set()).add(cache_key)

    return compiled_res


@dataclass(frozen=True)
class SharedScalarVmBatch:
    """Multiple scalar expressions compiled into one shared VmProgram with shared preamble DAG."""

    program: Any
    orig_to_term: dict[int, int]
    term_to_orig: tuple[int, ...]
    pc_starts: Any
    pc_ends: Any
    max_locs: Any
    term_dep_active: tuple[frozenset[int], ...]
    union_dep_active: frozenset[int]
    base_prm_specs: tuple[tuple[int, str, bool, float, int], ...]
    base_pdefs: tuple[Any, ...]
    res_scalar_specs: tuple[tuple[str, str], ...]


def compile_shared_scalar_batch_to_vm(
    items: Sequence[tuple[Any, Any]],
    doc: Any,
    *,
    scalar_res_keys: frozenset[str] = frozenset(),
    state_str_keys: frozenset[str] = frozenset(),
    active_id_to_idx: Mapping[int, int] | None = None,
    active_name_to_idx: Mapping[str, int] | None = None,
    allow_callbacks: bool = False,
) -> SharedScalarVmBatch | None:
    """Compile multiple scalar `(expr, scope_node)` items sharing ONE `VmProgram` and `preamble` DAG."""
    import numpy as np

    vm_mod = get_native_vm()
    if vm_mod is None or doc is None or not items:
        return None
    fns = getattr(doc, "functions", None) or {}
    globals_by_name = getattr(getattr(doc, "params", None), "globals_by_name", {}) or {}
    shared_tbl = _SharedBasePrmTable(globals_by_name, active_id_to_idx, active_name_to_idx)
    first_expr, first_scope = items[0]
    eff_first_scope = first_scope if first_scope is not None else getattr(doc, "root", None)
    raw = _compile_expr_raw(
        first_expr,
        doc,
        eff_first_scope,
        fns,
        shared_tbl,
        mode="scalar",
        array_keys=frozenset(),
        scalar_res_keys=scalar_res_keys,
        state_str_keys=state_str_keys,
        name_override_keys=frozenset(),
        callback_keys=frozenset(),
        allow_callbacks=allow_callbacks,
        batch_items=items,
    )
    if raw is None or raw.get("cb_names"):
        return None
    batch_entries = raw.get("batch_entries")
    if not batch_entries:
        return None

    n_base = len(shared_tbl.base_prm_specs)
    insts = raw["insts"]
    n_dag = raw["n_dag"]
    n_total = n_base + n_dag
    flat_code = np.empty(2 * len(insts), dtype=np.int32)
    for pc, (op, arg) in enumerate(insts):
        if op == _OP_LOAD_PRM and arg < 0:
            arg = n_base + (-arg - 1)
        flat_code[2 * pc] = op
        flat_code[2 * pc + 1] = arg

    preamble_tuples = [
        (is_cn, slot if is_cn else (n_base + slot), ps, pe)
        for is_cn, slot, ps, pe in raw["preamble_ops"]
    ]
    const_arr = np.asarray(raw["const_pool"], dtype=np.float64)
    union_dep_sorted = tuple(sorted({j for _oi, _ps, _pe, _ml, d_act in batch_entries for j in d_act}))
    dep_active_arr = np.asarray(union_dep_sorted, dtype=np.int32)

    prog = vm_mod.make_program(
        flat_code,
        const_arr,
        0,
        raw["main_pc_end"],
        preamble_tuples,
        raw["funcs_meta"],
        n_base,
        n_total,
        raw["n_cnodes"],
        raw["max_locals"],
        len(raw["res_scalar_specs"]),
        len(raw["res_array_specs"]),
        len(raw["cb_names"]),
        dep_active_arr,
    )

    n_ok = len(batch_entries)
    pc_starts = np.empty(n_ok, dtype=np.int32)
    pc_ends = np.empty(n_ok, dtype=np.int32)
    max_locs = np.empty(n_ok, dtype=np.int32)
    orig_to_term: dict[int, int] = {}
    term_to_orig: list[int] = []
    term_dep_active: list[frozenset[int]] = []
    for t_i, (orig_i, pc_s, pc_e, mloc, d_act) in enumerate(batch_entries):
        pc_starts[t_i] = pc_s
        pc_ends[t_i] = pc_e
        max_locs[t_i] = mloc
        orig_to_term[orig_i] = t_i
        term_to_orig.append(orig_i)
        term_dep_active.append(d_act)

    return SharedScalarVmBatch(
        program=prog,
        orig_to_term=orig_to_term,
        term_to_orig=tuple(term_to_orig),
        pc_starts=pc_starts,
        pc_ends=pc_ends,
        max_locs=max_locs,
        term_dep_active=tuple(term_dep_active),
        union_dep_active=frozenset(union_dep_sorted),
        base_prm_specs=tuple(shared_tbl.base_prm_specs),
        base_pdefs=tuple(shared_tbl.base_pdefs),
        res_scalar_specs=tuple(raw["res_scalar_specs"]),
    )


def compile_scalar_batch_to_vm(
    items: Sequence[tuple[Any, Any]],
    doc: Any,
    *,
    scalar_res_keys: frozenset[str] = frozenset(),
    state_str_keys: frozenset[str] = frozenset(),
    allow_callbacks: bool = False,
) -> tuple[
    tuple[tuple[int, int], ...],
    list[Any],
    tuple[tuple[int, str, bool, float, int], ...],
    tuple[Any, ...],
    list[tuple[tuple[int, str], ...]],
] | None:
    """Compile a batch of scalar `(expr, scope_node)` items sharing one `_SharedBasePrmTable`."""
    vm_mod = get_native_vm()
    if vm_mod is None or doc is None:
        return None
    fns = getattr(doc, "functions", None) or {}
    globals_by_name = getattr(getattr(doc, "params", None), "globals_by_name", {}) or {}
    shared_tbl = _SharedBasePrmTable(globals_by_name, None, None)

    raw_items: list[tuple[int, dict[str, Any]]] = []
    for idx, (expr, scope_node) in enumerate(items):
        if expr is None:
            continue
        eff_scope = scope_node if scope_node is not None else getattr(doc, "root", None)
        raw = _compile_expr_raw(
            expr,
            doc,
            eff_scope,
            fns,
            shared_tbl,
            mode="scalar",
            array_keys=frozenset(),
            scalar_res_keys=scalar_res_keys,
            state_str_keys=state_str_keys,
            name_override_keys=frozenset(),
            callback_keys=frozenset(),
            allow_callbacks=allow_callbacks,
        )
        if raw is not None and not raw["cb_names"]:
            raw_items.append((idx, raw))

    if not raw_items:
        return None

    item_indices: list[tuple[int, int]] = []
    progs: list[Any] = []
    res_specs_per_prog: list[tuple[tuple[int, str], ...]] = []
    for out_i, (orig_idx, raw) in enumerate(raw_items):
        comp = _finalize_raw_vm_expr(vm_mod, raw, shared_tbl)
        item_indices.append((orig_idx, out_i))
        progs.append(comp.program)
        res_specs_per_prog.append(comp.res_scalar_specs)

    return (
        tuple(item_indices),
        progs,
        tuple(shared_tbl.base_prm_specs),
        tuple(shared_tbl.base_pdefs),
        res_specs_per_prog,
    )


def _finalize_raw_vm_expr(
    vm_mod: Any,
    raw: dict[str, Any],
    shared_tbl: _SharedBasePrmTable,
) -> CompiledVmExpr:
    import numpy as np

    n_base = len(shared_tbl.base_prm_specs)
    insts = raw["insts"]
    n_dag = raw["n_dag"]
    n_total = n_base + n_dag

    flat_code = np.empty(2 * len(insts), dtype=np.int32)
    for pc, (op, arg) in enumerate(insts):
        if op == _OP_LOAD_PRM and arg < 0:
            arg = n_base + (-arg - 1)
        flat_code[2 * pc] = op
        flat_code[2 * pc + 1] = arg

    preamble_tuples = [
        (is_cn, slot if is_cn else (n_base + slot), ps, pe)
        for is_cn, slot, ps, pe in raw["preamble_ops"]
    ]
    const_arr = np.asarray(raw["const_pool"], dtype=np.float64)
    dep_active_sorted = raw["dep_active_sorted"]
    dep_active_arr = np.asarray(dep_active_sorted, dtype=np.int32)

    prog = vm_mod.make_program(
        flat_code,
        const_arr,
        0,
        raw["main_pc_end"],
        preamble_tuples,
        raw["funcs_meta"],
        n_base,
        n_total,
        raw["n_cnodes"],
        raw["max_locals"],
        len(raw["res_scalar_specs"]),
        len(raw["res_array_specs"]),
        len(raw["cb_names"]),
        dep_active_arr,
    )

    return CompiledVmExpr(
        program=prog,
        base_prm_specs=tuple(shared_tbl.base_prm_specs),
        base_pdefs=tuple(shared_tbl.base_pdefs),
        res_scalar_specs=tuple(raw["res_scalar_specs"]),
        res_array_specs=tuple(raw["res_array_specs"]),
        cb_names=tuple(raw["cb_names"]),
        dep_active_indices=dep_active_sorted,
        dep_param_ids=frozenset(raw["dep_param_ids"]),
        dep_names=frozenset(raw["dep_names"]),
        has_constant=bool(
            raw["n_cnodes"] > 0 or any(op == _OP_ENTER_CONST for op, _a in insts)
        ),
    )


def _compile_expr_raw(
    expr: Any,
    doc: Any,
    root_scope: Any,
    doc_fns: Mapping[str, Any],
    shared_tbl: _SharedBasePrmTable,
    *,
    mode: str,
    array_keys: frozenset[str],
    scalar_res_keys: frozenset[str],
    state_str_keys: frozenset[str],
    name_override_keys: frozenset[str],
    callback_keys: frozenset[str],
    allow_callbacks: bool,
    batch_items: Sequence[tuple[Any, Any]] | None = None,
) -> dict[str, Any] | None:
    from crystra.inp.ast_nodes import ParamDef
    from crystra.inp.expr import (
        _ATOMIC_WEIGHTS,
        _STATIC_RESERVED_VARS,
        AssignNode,
        BinaryOpNode,
        BlockExprNode,
        CallNode,
        ConstantNode,
        DefStmt,
        IfBlockStmt,
        LiteralNode,
        LocalFnStmt,
        ReturnStmt,
        ScopedExprNode,
        UnaryOpNode,
        VarNode,
        VOLATILE_RESERVED,
    )

    wppm_arr_ci: dict[str, str] = {k.lower(): k for k in array_keys if k.lower() in _WPPM_CI_NAMES}
    wppm_scalar_ci: dict[str, str] = {k.lower(): k for k in scalar_res_keys if k.lower() in _WPPM_CI_NAMES}

    insts: list[tuple[int, int]] = []
    const_pool: list[float] = []
    const_map: dict[tuple[bool, float], int] = {}

    preamble_ops: list[tuple[int, int, int, int]] = []  # (is_cnode, slot, pc_start, pc_end)
    dag_count = [0]
    cnode_count = [0]
    dag_slot_by_pid: dict[int, tuple[int, set[int], set[int], set[str]]] = {}
    dag_compiling_pids: set[int] = set()
    pdef_guard: set[int] = set()

    res_scalar_specs: list[tuple[str, str]] = []
    res_scalar_map: dict[tuple[str, str], int] = {}
    res_array_specs: list[tuple[str, str]] = []
    res_array_map: dict[tuple[str, str], int] = {}
    cb_names: list[str] = []
    cb_map: dict[str, int] = {}

    funcs_meta: list[tuple[int, int, int, int]] = []
    compiled_ufn_map: dict[tuple[int, int], int] = {}
    fn_deps_map: dict[int, tuple[set[int], set[int], set[str]]] = {}
    ufn_cse_pure_cache: dict[tuple[int, int], bool] = {}

    _doc_memo = getattr(doc, "_vm_doc_memo", None)
    _doc_p_cnt = len(getattr(getattr(doc, "params", None), "by_id", ()))
    _doc_fn_snap = _snapshot_doc_functions(doc_fns)
    if _doc_memo is None or _doc_memo.get("_sig") != (_doc_p_cnt, _doc_fn_snap):
        _doc_memo = VmCacheDict()
        _doc_memo["_sig"] = (_doc_p_cnt, _doc_fn_snap)
        _doc_memo["scope"] = {}
        _doc_memo["attr"] = {}
        _doc_memo["pdef_deps"] = {}
        try:
            setattr(doc, "_vm_doc_memo", _doc_memo)
            register_vm_cache_dict(_doc_memo)
        except Exception:
            pass
    scope_lookup_memo: dict[tuple[str, int], Any] = _doc_memo["scope"]
    attr_lookup_memo: dict[tuple[str, int], Any] = _doc_memo["attr"]
    _pdef_deps_all: dict[Any, dict[tuple[int, int], tuple[bool, bool]]] = _doc_memo["pdef_deps"]
    _pdef_deps_key = array_keys
    pdef_deps_memo: dict[tuple[int, int], tuple[bool, bool]] = _pdef_deps_all.get(_pdef_deps_key)  # type: ignore[assignment]
    if pdef_deps_memo is None:
        pdef_deps_memo = {}
        if len(_pdef_deps_all) < 32:
            _pdef_deps_all[_pdef_deps_key] = pdef_deps_memo
    _lookup_fn = getattr(doc, "_lookup_param_in_scope", None)
    _find_attr_fn = getattr(doc, "_find_attr_on_scope", None)

    def _lookup_cached(name: str, sc: Any) -> Any:
        if _lookup_fn is None:
            return None
        key = (name, id(sc) if sc is not None else 0)
        res = scope_lookup_memo.get(key, _MISSING)
        if res is not _MISSING:
            return res
        res = _lookup_fn(name, sc)
        scope_lookup_memo[key] = res
        return res

    def _find_attr_cached(name: str, sc: Any) -> Any:
        if _find_attr_fn is None:
            return None
        key = (name, id(sc) if sc is not None else 0)
        res = attr_lookup_memo.get(key, _MISSING)
        if res is not _MISSING:
            return res
        res = _find_attr_fn(name, sc)
        attr_lookup_memo[key] = res
        return res

    pure_cse_memo: dict[tuple[int, int, int], bool] = {}

    def _is_pure_expr_for_cse(
        nd: Any,
        c_fns: dict[str, Any],
        c_scope: Any,
        visiting: set[tuple[int, int]],
    ) -> bool:
        _pk_m = (id(nd), id(c_scope) if c_scope is not None else 0, id(c_fns))
        _pv_m = pure_cse_memo.get(_pk_m)
        if _pv_m is not None:
            return _pv_m
        if isinstance(nd, (LiteralNode, VarNode)):
            res_p = True
        elif isinstance(nd, UnaryOpNode):
            res_p = _is_pure_expr_for_cse(nd.operand, c_fns, c_scope, visiting)
        elif isinstance(nd, BinaryOpNode):
            res_p = (
                _is_pure_expr_for_cse(nd.left, c_fns, c_scope, visiting)
                and _is_pure_expr_for_cse(nd.right, c_fns, c_scope, visiting)
            )
        elif isinstance(nd, ScopedExprNode):
            res_p = _is_pure_expr_for_cse(nd.inner, c_fns, nd.scope_node or c_scope, visiting)
        elif isinstance(nd, ConstantNode):
            res_p = _is_pure_expr_for_cse(nd.inner, c_fns, c_scope, visiting)
        elif isinstance(nd, BlockExprNode):
            if (
                len(nd.stmts) == 1
                and isinstance(nd.stmts[0], ReturnStmt)
                and nd.stmts[0].value is not None
                and not nd.local_functions
            ):
                res_p = _is_pure_expr_for_cse(nd.stmts[0].value, c_fns, c_scope, visiting)
            else:
                res_p = False
        elif isinstance(nd, CallNode):
            fn_nm = nd.func
            if fn_nm in ("Rand", "Rnd", "rand", "Get") or fn_nm in callback_keys:
                res_p = False
            elif (
                fn_nm in ("If", "And", "Or", "Not", "Min", "Max", "Pow", "Load_Eval", "Ln_Normal_x_at_CD")
                or fn_nm in _UNARY_1ARG_OPS
                or fn_nm in _BINARY_2ARG_OPS
            ):
                res_p = all(_is_pure_expr_for_cse(a, c_fns, c_scope, visiting) for a in nd.args)
            elif fn_nm in c_fns:
                callee = c_fns[fn_nm]
                ck = (id(callee), id(c_scope) if c_scope is not None else 0)
                if ck in visiting:
                    return False
                if not all(_is_pure_expr_for_cse(a, c_fns, c_scope, visiting) for a in nd.args):
                    res_p = False
                else:
                    cached_p = ufn_cse_pure_cache.get(ck)
                    if cached_p is None:
                        visiting.add(ck)
                        try:
                            cached_p = _is_pure_expr_for_cse(callee.body, c_fns, c_scope, visiting)
                        finally:
                            visiting.discard(ck)
                        ufn_cse_pure_cache[ck] = cached_p
                    res_p = cached_p
            else:
                res_p = False
        else:
            res_p = False
        if not visiting:
            pure_cse_memo[_pk_m] = res_p
        return res_p

    def _cse_expr_key(
        nd: Any,
        c_scope: Any,
        loc_map: dict[str, int],
        c_fns: dict[str, Any],
        depth: int,
    ) -> Any:
        if isinstance(nd, LiteralNode):
            if isinstance(nd.value, (int, float)) and not isinstance(nd.value, bool):
                return ("L", float(nd.value))
            return None
        if isinstance(nd, VarNode):
            if nd.name in VOLATILE_RESERVED:
                return None
            return ("V", nd.name, loc_map.get(nd.name, -1), id(c_scope) if nd.name not in loc_map else 0)
        if isinstance(nd, UnaryOpNode) and nd.op == "-":
            ik = _cse_expr_key(nd.operand, c_scope, loc_map, c_fns, depth)
            return ("NEG", ik) if ik is not None else None
        if isinstance(nd, ScopedExprNode):
            return _cse_expr_key(nd.inner, nd.scope_node or c_scope, loc_map, c_fns, depth)
        if depth > 0 and isinstance(nd, CallNode) and nd.func in c_fns:
            ufn_c = c_fns[nd.func]
            if len(nd.args) != len(ufn_c.params):
                return None
            if _fn_uses_outer_locals(ufn_c, set(loc_map.keys())):
                return None
            uk = (id(ufn_c), id(c_scope) if c_scope is not None else 0)
            is_p = ufn_cse_pure_cache.get(uk)
            if is_p is None:
                is_p = _is_pure_expr_for_cse(ufn_c.body, dict(c_fns), c_scope, {uk})
                ufn_cse_pure_cache[uk] = is_p
            if not is_p:
                return None
            ak_list: list[Any] = []
            for a_c in nd.args:
                ak_i = _cse_expr_key(a_c, c_scope, loc_map, c_fns, depth - 1)
                if ak_i is None:
                    return None
                ak_list.append(ak_i)
            fn_idx_c = _compile_user_fn(ufn_c, c_scope, c_fns)
            return ("FN", fn_idx_c, tuple(ak_list))
        return None

    dep_active_set: set[int] = set()
    dep_param_ids: set[int] = set()
    dep_names: set[str] = set()
    const_depth = [0]
    cond_arr_depth = [0]
    arr_local_slots: set[int] = set()
    nonlocal_max_loc = [0]
    globals_by_name = shared_tbl.globals_by_name

    resolve_lattice_fn: Any = None
    if mode == "problem":
        try:
            from crystra.solver.problem import resolve_phase_lattice_default
            resolve_lattice_fn = resolve_phase_lattice_default
        except Exception:
            resolve_lattice_fn = None

    def _emit(op: int, arg: int = 0) -> int:
        pc = len(insts)
        insts.append((op, arg))
        return pc

    def _add_const(val: float) -> int:
        fval = float(val)
        key = (math.copysign(1.0, fval) < 0.0, fval)
        idx = const_map.get(key)
        if idx is None:
            idx = len(const_pool)
            const_pool.append(fval)
            const_map[key] = idx
        return idx

    def _res_scalar_slot(kind: str, key: str) -> int:
        skey = (kind, key)
        idx = res_scalar_map.get(skey)
        if idx is None:
            idx = len(res_scalar_specs)
            res_scalar_specs.append(skey)
            res_scalar_map[skey] = idx
        return idx

    def _res_array_slot(kind: str, key: str) -> int:
        akey = (kind, key)
        idx = res_array_map.get(akey)
        if idx is None:
            idx = len(res_array_specs)
            res_array_specs.append(akey)
            res_array_map[akey] = idx
        return idx

    def _cb_slot(name: str) -> int:
        idx = cb_map.get(name)
        if idx is None:
            if not allow_callbacks:
                raise _CompileAbort()
            idx = len(cb_names)
            cb_names.append(name)
            cb_map[name] = idx
        return idx

    def _base_prm_slot(pdef: Any) -> int:
        slot = shared_tbl.get_pdef_slot(pdef)
        if const_depth[0] == 0:
            pid = int(pdef.id)
            dep_param_ids.add(pid)
            act_idx = shared_tbl.base_prm_specs[slot][4]
            if act_idx >= 0:
                dep_active_set.add(act_idx)
        return slot

    def _named_active_slot(name: str) -> int | None:
        slot = shared_tbl.get_named_active_slot(name)
        if slot is not None and const_depth[0] == 0:
            dep_names.add(name)
            dep_active_set.add(shared_tbl.base_prm_specs[slot][4])
        return slot

    def _is_state_overridden_pdef(pdef: Any) -> bool:
        return (
            pdef.name in state_str_keys
            and (not pdef.is_local or pdef.name not in globals_by_name)
        )

    def _pdef_deps(
        pdef: Any,
        fallback_scope: Any,
        visited_pdefs: set[int],
        visited_fns: set[tuple[int, int]],
    ) -> tuple[bool, bool]:
        if _is_state_overridden_pdef(pdef) or pdef.expr is None:
            return (False, False)
        pid = int(pdef.id)
        if shared_tbl.active_id_to_idx is not None and pid in shared_tbl.active_id_to_idx:
            return (False, False)
        if pid in visited_pdefs:
            return (False, False)
        pdef_scope = pdef.owner_node or pdef.scope_node or fallback_scope
        dkey = (pid, id(pdef_scope) if pdef_scope is not None else 0)
        memo_res = pdef_deps_memo.get(dkey)
        if memo_res is not None:
            return memo_res
        visited_pdefs.add(pid)
        try:
            if array_keys and hasattr(doc, "collect_pdef_volatile_deps"):
                vol, _imp = doc.collect_pdef_volatile_deps(pdef)
                if any((v in array_keys or v.lower() in wppm_arr_ci) for v in vol):
                    pdef_deps_memo[dkey] = (True, False)
                    return (True, False)
            res_d = _analyze_expr_deps(
                pdef.expr,
                set(),
                doc_fns,
                pdef_scope,
                visited_pdefs,
                visited_fns,
            )
            pdef_deps_memo[dkey] = res_d
            return res_d
        finally:
            visited_pdefs.discard(pid)

    def _analyze_expr_deps(
        node: Any,
        local_names: set[str],
        cur_fns: Mapping[str, Any],
        cur_scope: Any = root_scope,
        visited_pdefs: set[int] | None = None,
        visited_fns: set[tuple[int, int]] | None = None,
        shadowed_names: frozenset[str] = frozenset(),
        arr_local_names: frozenset[str] | set[str] = frozenset(),
    ) -> tuple[bool, bool]:
        vp = visited_pdefs if visited_pdefs is not None else set()
        vf = visited_fns if visited_fns is not None else set()
        if node is None or isinstance(node, LiteralNode):
            return (False, False)
        if isinstance(node, VarNode):
            nm = node.name
            uses_arr = nm in arr_local_names
            uses_loc = nm in local_names
            if uses_loc or uses_arr:
                return (uses_arr, uses_loc)
            if nm in shadowed_names:
                return (False, False)
            if nm in array_keys or nm.lower() in wppm_arr_ci:
                return (True, False)
            if nm in scalar_res_keys or nm.lower() in wppm_scalar_ci or nm in _STATIC_MATH_CONSTS:
                return (False, False)
            pdef = _lookup_cached(nm, cur_scope)
            if pdef is not None:
                return _pdef_deps(pdef, cur_scope, vp, vf)
            return (False, False)
        if isinstance(node, UnaryOpNode):
            return _analyze_expr_deps(
                node.operand, local_names, cur_fns, cur_scope, vp, vf, shadowed_names, arr_local_names
            )
        if isinstance(node, BinaryOpNode):
            ua1, ul1 = _analyze_expr_deps(
                node.left, local_names, cur_fns, cur_scope, vp, vf, shadowed_names, arr_local_names
            )
            ua2, ul2 = _analyze_expr_deps(
                node.right, local_names, cur_fns, cur_scope, vp, vf, shadowed_names, arr_local_names
            )
            return (ua1 or ua2, ul1 or ul2)
        if isinstance(node, ConstantNode):
            return _analyze_expr_deps(
                node.inner, local_names, cur_fns, cur_scope, vp, vf, shadowed_names, arr_local_names
            )
        if isinstance(node, ScopedExprNode):
            return _analyze_expr_deps(
                node.inner,
                local_names,
                cur_fns,
                node.scope_node or cur_scope,
                vp,
                vf,
                shadowed_names,
                arr_local_names,
            )
        if isinstance(node, ReturnStmt):
            if node.value is None:
                return (False, False)
            return _analyze_expr_deps(
                node.value, local_names, cur_fns, cur_scope, vp, vf, shadowed_names, arr_local_names
            )
        if isinstance(node, AssignNode):
            ua, ul = _analyze_expr_deps(
                node.value, local_names, cur_fns, cur_scope, vp, vf, shadowed_names, arr_local_names
            )
            return (
                ua or (node.name in arr_local_names),
                ul or (node.name in local_names),
            )
        if isinstance(node, DefStmt):
            ua_all = False
            ul_all = False
            for _dn, init_e in node.declarations:
                if init_e is not None:
                    ua, ul = _analyze_expr_deps(
                        init_e, local_names, cur_fns, cur_scope, vp, vf, shadowed_names, arr_local_names
                    )
                    ua_all = ua_all or ua
                    ul_all = ul_all or ul
            return (ua_all, ul_all)
        if isinstance(node, LocalFnStmt):
            return (False, False)
        if isinstance(node, BlockExprNode):
            blk_fns = dict(cur_fns)
            if node.local_functions:
                blk_fns.update(node.local_functions)
            blk_shadow = set(shadowed_names)
            blk_arr_locs = set(arr_local_names)
            blk_locs = set(local_names)
            ua_all = False
            ul_all = False
            for st in node.stmts:
                if isinstance(st, LocalFnStmt):
                    blk_fns[st.fn_def.name] = st.fn_def
                    continue
                ua, ul = _analyze_expr_deps(
                    st, blk_locs, blk_fns, cur_scope, vp, vf, frozenset(blk_shadow), blk_arr_locs
                )
                ua_all = ua_all or ua
                ul_all = ul_all or ul
                if isinstance(st, DefStmt):
                    for dn, _init_e in st.declarations:
                        blk_shadow.add(dn)
                        blk_locs.discard(dn)
                        blk_arr_locs.discard(dn)
            return (ua_all, ul_all)
        if isinstance(node, IfBlockStmt):
            ua_all = False
            ul_all = False
            for cond_e, bstmts in node.branches:
                uac, ulc = _analyze_expr_deps(
                    cond_e, local_names, cur_fns, cur_scope, vp, vf, shadowed_names, arr_local_names
                )
                ua_all = ua_all or uac
                ul_all = ul_all or ulc
                br_fns = dict(cur_fns)
                br_shadow = set(shadowed_names)
                br_arr_locs = set(arr_local_names)
                br_locs = set(local_names)
                for st in bstmts:
                    if isinstance(st, LocalFnStmt):
                        br_fns[st.fn_def.name] = st.fn_def
                        continue
                    ua, ul = _analyze_expr_deps(
                        st, br_locs, br_fns, cur_scope, vp, vf, frozenset(br_shadow), br_arr_locs
                    )
                    ua_all = ua_all or ua
                    ul_all = ul_all or ul
                    if isinstance(st, DefStmt):
                        for dn, _init_e in st.declarations:
                            br_shadow.add(dn)
                            br_locs.discard(dn)
                            br_arr_locs.discard(dn)
            else_fns = dict(cur_fns)
            else_shadow = set(shadowed_names)
            else_arr_locs = set(arr_local_names)
            else_locs = set(local_names)
            for st in node.else_stmts:
                if isinstance(st, LocalFnStmt):
                    else_fns[st.fn_def.name] = st.fn_def
                    continue
                ua, ul = _analyze_expr_deps(
                    st, else_locs, else_fns, cur_scope, vp, vf, frozenset(else_shadow), else_arr_locs
                )
                ua_all = ua_all or ua
                ul_all = ul_all or ul
                if isinstance(st, DefStmt):
                    for dn, _init_e in st.declarations:
                        else_shadow.add(dn)
                        else_locs.discard(dn)
                        else_arr_locs.discard(dn)
            return (ua_all, ul_all)
        if isinstance(node, CallNode):
            fn = node.func
            if fn in ("Prm_There", "Obj_There", "Get_Element_Weight"):
                return (False, False)
            if fn == "Get":
                if len(node.args) != 1:
                    return (True, True)
                a0 = node.args[0]
                if isinstance(a0, LiteralNode) and isinstance(a0.value, str):
                    key = a0.value
                elif isinstance(a0, VarNode):
                    if a0.name in local_names:
                        return (a0.name in arr_local_names, True)
                    key = a0.name
                else:
                    return (True, True)
                if key in array_keys or key.lower() in wppm_arr_ci:
                    return (True, False)
                if key in scalar_res_keys or key.lower() in wppm_scalar_ci:
                    return (False, False)
                if mode == "problem":
                    if key in name_override_keys or key in _PROBLEM_LIVE_GET_KEYS:
                        return (False, False)
                    pdef_scoped = _lookup_cached(key, cur_scope)
                    found = _find_attr_cached(key, cur_scope)
                    if pdef_scoped is not None and (pdef_scoped.is_local or found is None or found is pdef_scoped):
                        return _pdef_deps(pdef_scoped, cur_scope, vp, vf)
                    if isinstance(found, ParamDef):
                        return _pdef_deps(found, cur_scope, vp, vf)
                    return (False, False)
                if key in VOLATILE_RESERVED:
                    return (False, False)
                found = _find_attr_cached(key, cur_scope)
                if found is None:
                    found = _lookup_cached(key, cur_scope)
                if isinstance(found, ParamDef):
                    return _pdef_deps(found, cur_scope, vp, vf)
                return (False, False)
            if fn == "Sum" and len(node.args) == 4:
                body_e, init_n, cond_n, step_n = node.args
                loop_shadow = set(shadowed_names)
                loop_locs = set(local_names)
                loop_arr_locs = set(arr_local_names)
                if isinstance(init_n, AssignNode) and init_n.op == "=":
                    ua0, ul0 = _analyze_expr_deps(
                        init_n.value, local_names, cur_fns, cur_scope, vp, vf, shadowed_names, arr_local_names
                    )
                    loop_shadow.add(init_n.name)
                    loop_locs.discard(init_n.name)
                    loop_arr_locs.discard(init_n.name)
                else:
                    ua0, ul0 = _analyze_expr_deps(
                        init_n, local_names, cur_fns, cur_scope, vp, vf, shadowed_names, arr_local_names
                    )
                sh_f = frozenset(loop_shadow)
                ua1, ul1 = _analyze_expr_deps(cond_n, loop_locs, cur_fns, cur_scope, vp, vf, sh_f, loop_arr_locs)
                ua2, ul2 = _analyze_expr_deps(body_e, loop_locs, cur_fns, cur_scope, vp, vf, sh_f, loop_arr_locs)
                ua3, ul3 = _analyze_expr_deps(step_n, loop_locs, cur_fns, cur_scope, vp, vf, sh_f, loop_arr_locs)
                return (ua0 or ua1 or ua2 or ua3, ul0 or ul1 or ul2 or ul3)
            if fn == "For" and len(node.args) >= 3:
                init_n, cond_n, step_n = node.args[0], node.args[1], node.args[2]
                loop_shadow = set(shadowed_names)
                loop_locs = set(local_names)
                loop_arr_locs = set(arr_local_names)
                if isinstance(init_n, AssignNode) and init_n.op == "=":
                    ua0, ul0 = _analyze_expr_deps(
                        init_n.value, local_names, cur_fns, cur_scope, vp, vf, shadowed_names, arr_local_names
                    )
                    loop_shadow.add(init_n.name)
                    loop_locs.discard(init_n.name)
                    loop_arr_locs.discard(init_n.name)
                else:
                    ua0, ul0 = _analyze_expr_deps(
                        init_n, local_names, cur_fns, cur_scope, vp, vf, shadowed_names, arr_local_names
                    )
                ua_all = ua0
                ul_all = ul0
                sh_f = frozenset(loop_shadow)
                for sub in (cond_n, step_n, *node.args[3:]):
                    uas, uls = _analyze_expr_deps(sub, loop_locs, cur_fns, cur_scope, vp, vf, sh_f, loop_arr_locs)
                    ua_all = ua_all or uas
                    ul_all = ul_all or uls
                return (ua_all, ul_all)
            ua_all = False
            ul_all = False
            for a in node.args:
                ua, ul = _analyze_expr_deps(
                    a, local_names, cur_fns, cur_scope, vp, vf, shadowed_names, arr_local_names
                )
                ua_all = ua_all or ua
                ul_all = ul_all or ul
            if fn in cur_fns:
                ufn = cur_fns[fn]
                fkey = (id(ufn), id(cur_scope) if cur_scope is not None else 0)
                if fkey not in vf:
                    vf.add(fkey)
                    try:
                        fn_fns = dict(cur_fns)
                        if isinstance(ufn.body, BlockExprNode) and ufn.body.local_functions:
                            fn_fns.update(ufn.body.local_functions)
                        fn_params = set(ufn.params)
                        ua_f, ul_f = _analyze_expr_deps(
                            ufn.body,
                            local_names - fn_params,
                            fn_fns,
                            cur_scope,
                            vp,
                            vf,
                            frozenset(fn_params),
                            arr_local_names - fn_params,
                        )
                        ua_all = ua_all or ua_f
                        ul_all = ul_all or ul_f
                    finally:
                        vf.discard(fkey)
            return (ua_all, ul_all)
        return (True, True)

    def _expr_uses_arrays_or_locals(
        node: Any,
        local_names: set[str],
        cur_fns: Mapping[str, Any],
        cur_scope: Any = root_scope,
        visited_pdefs: set[int] | None = None,
        visited_fns: set[tuple[int, int]] | None = None,
    ) -> bool:
        ua, ul = _analyze_expr_deps(
            node,
            local_names,
            cur_fns,
            cur_scope,
            visited_pdefs,
            visited_fns,
        )
        return ua or ul

    def _expr_has_constant(node: Any, cur_fns: Mapping[str, Any], visited_fns: set[int]) -> bool:
        if isinstance(node, ConstantNode):
            return True
        if isinstance(node, (LiteralNode, VarNode)):
            return False
        if isinstance(node, UnaryOpNode):
            return _expr_has_constant(node.operand, cur_fns, visited_fns)
        if isinstance(node, BinaryOpNode):
            return (
                _expr_has_constant(node.left, cur_fns, visited_fns)
                or _expr_has_constant(node.right, cur_fns, visited_fns)
            )
        if isinstance(node, ScopedExprNode):
            return _expr_has_constant(node.inner, cur_fns, visited_fns)
        if isinstance(node, ReturnStmt):
            return node.value is not None and _expr_has_constant(node.value, cur_fns, visited_fns)
        if isinstance(node, AssignNode):
            return _expr_has_constant(node.value, cur_fns, visited_fns)
        if isinstance(node, DefStmt):
            return any(
                init_e is not None and _expr_has_constant(init_e, cur_fns, visited_fns)
                for _dn, init_e in node.declarations
            )
        if isinstance(node, LocalFnStmt):
            return _expr_has_constant(node.fn_def.body, cur_fns, visited_fns)
        if isinstance(node, BlockExprNode):
            merged_fns = dict(cur_fns)
            if node.local_functions:
                merged_fns.update(node.local_functions)
            return any(_expr_has_constant(st, merged_fns, visited_fns) for st in node.stmts)
        if isinstance(node, IfBlockStmt):
            for cond_e, bstmts in node.branches:
                if _expr_has_constant(cond_e, cur_fns, visited_fns):
                    return True
                if any(_expr_has_constant(st, cur_fns, visited_fns) for st in bstmts):
                    return True
            return any(_expr_has_constant(st, cur_fns, visited_fns) for st in node.else_stmts)
        if isinstance(node, CallNode):
            if any(_expr_has_constant(a, cur_fns, visited_fns) for a in node.args):
                return True
            if node.func in cur_fns:
                ufn = cur_fns[node.func]
                uid = id(ufn)
                if uid not in visited_fns:
                    visited_fns.add(uid)
                    if _expr_has_constant(ufn.body, cur_fns, visited_fns):
                        return True
            return False
        return False

    def _pdef_needs_inline(pdef: Any) -> bool:
        if not array_keys or pdef.expr is None:
            return False
        ua, _ul = _pdef_deps(pdef, root_scope, set(), set())
        return ua

    def _compile_pdef_ref(pdef: Any, cur_scope: Any, *, branch_depth: int = 0, loop_depth: int = 0) -> None:
        if _is_state_overridden_pdef(pdef):
            slot = _base_prm_slot(pdef)
            _emit(_OP_LOAD_PRM, slot)
            return
        if pdef.expr is None:
            slot = _base_prm_slot(pdef)
            _emit(_OP_LOAD_PRM, slot)
            return
        pid = int(pdef.id)
        if shared_tbl.active_id_to_idx is not None and pid in shared_tbl.active_id_to_idx:
            slot = _base_prm_slot(pdef)
            _emit(_OP_LOAD_PRM, slot)
            return
        if pid in pdef_guard or pid in dag_compiling_pids:
            raise _CompileAbort()
        pdef_scope = pdef.owner_node or pdef.scope_node or cur_scope
        if _pdef_needs_inline(pdef):
            pdef_guard.add(pid)
            try:
                _compile_expr(
                    pdef.expr,
                    pdef_scope,
                    {},
                    set(),
                    doc_fns,
                    ret_patches=None,
                    in_fn=False,
                    break_patches=None,
                    next_loc=[0],
                    max_loc=[0],
                    branch_depth=branch_depth,
                    loop_depth=loop_depth,
                )
            finally:
                pdef_guard.discard(pid)
            return

        if pid in dag_slot_by_pid:
            dslot, d_act, d_pids, d_nms = dag_slot_by_pid[pid]
            if const_depth[0] == 0:
                dep_active_set.update(d_act)
                dep_param_ids.update(d_pids)
                dep_names.update(d_nms)
            _emit(_OP_LOAD_PRM, -(dslot + 1))
            return

        dag_compiling_pids.add(pid)
        saved_dep_act = set(dep_active_set)
        saved_dep_pids = set(dep_param_ids)
        saved_dep_nms = set(dep_names)
        saved_cd = const_depth[0]
        saved_arr_slots = set(arr_local_slots)
        const_depth[0] = 0
        arr_local_slots.clear()
        dep_active_set.clear()
        dep_param_ids.clear()
        dep_names.clear()
        try:
            jmp_over = _emit(_OP_JMP, 0)
            pc_start = len(insts)
            dag_loc = [0]
            dag_max_loc = [0]
            _compile_expr(
                pdef.expr,
                pdef_scope,
                {},
                set(),
                doc_fns,
                ret_patches=None,
                in_fn=False,
                break_patches=None,
                next_loc=dag_loc,
                max_loc=dag_max_loc,
                branch_depth=0,
                loop_depth=0,
            )
            pc_end = len(insts)
            insts[jmp_over] = (_OP_JMP, pc_end)
            nonlocal_max_loc[0] = max(nonlocal_max_loc[0], dag_max_loc[0])
            dslot = dag_count[0]
            dag_count[0] += 1
            preamble_ops.append((0, dslot, pc_start, pc_end))
            sub_act = set(dep_active_set)
            sub_pids = set(dep_param_ids)
            sub_nms = set(dep_names)
            dag_slot_by_pid[pid] = (dslot, sub_act, sub_pids, sub_nms)
        finally:
            dag_compiling_pids.discard(pid)
            const_depth[0] = saved_cd
            arr_local_slots.clear()
            arr_local_slots.update(saved_arr_slots)
            if saved_cd == 0:
                dep_active_set.update(saved_dep_act)
                dep_param_ids.update(saved_dep_pids)
                dep_names.update(saved_dep_nms)
            else:
                dep_active_set.clear()
                dep_active_set.update(saved_dep_act)
                dep_param_ids.clear()
                dep_param_ids.update(saved_dep_pids)
                dep_names.clear()
                dep_names.update(saved_dep_nms)

        _emit(_OP_LOAD_PRM, -(dslot + 1))

    def _compile_var(
        name: str,
        cur_scope: Any,
        local_map: Mapping[str, int],
        uninit: set[str],
        *,
        branch_depth: int = 0,
        loop_depth: int = 0,
    ) -> None:
        if name in local_map:
            if name in uninit:
                raise _CompileAbort()
            _emit(_OP_LOAD_LOC, local_map[name])
            return
        if name in array_keys:
            _emit(_OP_LOAD_RES_ARRAY, _res_array_slot("arr", name))
            return
        nm_low = name.lower()
        if nm_low in wppm_arr_ci:
            _emit(_OP_LOAD_RES_ARRAY, _res_array_slot("arr", wppm_arr_ci[nm_low]))
            return
        if name in scalar_res_keys:
            _emit(_OP_LOAD_RES_SCALAR, _res_scalar_slot("res", name))
            return
        if nm_low in wppm_scalar_ci:
            _emit(_OP_LOAD_RES_SCALAR, _res_scalar_slot("res", wppm_scalar_ci[nm_low]))
            return
        if name in _STATIC_MATH_CONSTS:
            _emit(_OP_PUSH_CONST, _add_const(_STATIC_MATH_CONSTS[name]))
            return
        pdef = _lookup_cached(name, cur_scope)
        if pdef is not None:
            _compile_pdef_ref(pdef, cur_scope, branch_depth=branch_depth, loop_depth=loop_depth)
            return
        if name in name_override_keys:
            slot = _named_active_slot(name)
            if slot is not None:
                _emit(_OP_LOAD_PRM, slot)
            else:
                _emit(_OP_LOAD_RES_SCALAR, _res_scalar_slot("ovr", name))
            return
        if name in state_str_keys:
            _emit(_OP_LOAD_RES_SCALAR, _res_scalar_slot("state_str", name))
            return
        raise _CompileAbort()

    def _compile_get(
        args: list[Any],
        cur_scope: Any,
        local_map: Mapping[str, int],
        *,
        branch_depth: int = 0,
        loop_depth: int = 0,
    ) -> None:
        if len(args) != 1:
            raise _CompileAbort()
        a0 = args[0]
        if isinstance(a0, LiteralNode) and isinstance(a0.value, str):
            key = a0.value
        elif isinstance(a0, VarNode):
            if a0.name in local_map:
                raise _CompileAbort()
            key = a0.name
        else:
            raise _CompileAbort()

        if mode == "problem":
            if key in name_override_keys:
                _emit(_OP_LOAD_RES_SCALAR, _res_scalar_slot("ovr", key))
                return
            if key in _PROBLEM_LIVE_GET_KEYS:
                if key in scalar_res_keys:
                    _emit(_OP_LOAD_RES_SCALAR, _res_scalar_slot("res", key))
                    return
                raise _CompileAbort()
            pdef_scoped = _lookup_cached(key, cur_scope)
            found = _find_attr_cached(key, cur_scope)
            if pdef_scoped is not None and (pdef_scoped.is_local or found is None or found is pdef_scoped):
                _compile_pdef_ref(pdef_scoped, cur_scope, branch_depth=branch_depth, loop_depth=loop_depth)
                return
            if isinstance(found, ParamDef):
                _compile_pdef_ref(found, cur_scope, branch_depth=branch_depth, loop_depth=loop_depth)
                return
            if isinstance(found, (int, float)) and not isinstance(found, bool):
                _emit(_OP_PUSH_CONST, _add_const(float(found)))
                return
            if found is not None:
                raise _CompileAbort()
            if key in scalar_res_keys:
                _emit(_OP_LOAD_RES_SCALAR, _res_scalar_slot("res", key))
                return
            if key in ("a", "b", "c", "al", "be", "ga") and resolve_lattice_fn is not None:
                from crystra.inp.ast_nodes import DIsNode, HklIsNode, StrNode, XoIsNode

                sc = cur_scope
                while sc is not None:
                    if isinstance(sc, (StrNode, HklIsNode, DIsNode, XoIsNode)):
                        captured_pdefs: list[Any] = []

                        def _capture_eval(p: Any) -> float:
                            captured_pdefs.append(p)
                            return float(p.initial_value)

                        val_def = resolve_lattice_fn(doc, sc, key, eval_param_fn=_capture_eval)
                        if val_def is not None:
                            if not captured_pdefs:
                                _emit(_OP_PUSH_CONST, _add_const(float(val_def)))
                                return
                            if len(captured_pdefs) == 1:
                                _compile_pdef_ref(captured_pdefs[0], sc, branch_depth=branch_depth, loop_depth=loop_depth)
                                return
                        raise _CompileAbort()
                    sc = getattr(sc, "parent", None)
            _emit(_OP_PUSH_CONST, _add_const(0.0))
            return

        # mode == "vec"
        if key in array_keys:
            _emit(_OP_LOAD_RES_ARRAY, _res_array_slot("arr", key))
            return
        key_low = key.lower()
        if key_low in wppm_arr_ci:
            _emit(_OP_LOAD_RES_ARRAY, _res_array_slot("arr", wppm_arr_ci[key_low]))
            return
        if key in scalar_res_keys:
            _emit(_OP_LOAD_RES_SCALAR, _res_scalar_slot("res", key))
            return
        if key_low in wppm_scalar_ci:
            _emit(_OP_LOAD_RES_SCALAR, _res_scalar_slot("res", wppm_scalar_ci[key_low]))
            return
        if key in VOLATILE_RESERVED:
            if key in state_str_keys:
                _emit(_OP_LOAD_RES_SCALAR, _res_scalar_slot("state_str", key))
                return
            raise _CompileAbort()
        found = _find_attr_cached(key, cur_scope)
        if found is None:
            found = _lookup_cached(key, cur_scope)
        if isinstance(found, ParamDef):
            _compile_pdef_ref(found, cur_scope, branch_depth=branch_depth, loop_depth=loop_depth)
            return
        if isinstance(found, (int, float)) and not isinstance(found, bool):
            _emit(_OP_PUSH_CONST, _add_const(float(found)))
            return
        if found is None and key in state_str_keys:
            _emit(_OP_LOAD_RES_SCALAR, _res_scalar_slot("state_str", key))
            return
        if found is None:
            if key in _STATIC_RESERVED_VARS:
                raise _CompileAbort()
            _emit(_OP_PUSH_CONST, _add_const(0.0))
            return
        raise _CompileAbort()

    def _compile_stmt_seq(
        stmts: Sequence[Any],
        cur_scope: Any,
        loc_map: dict[str, int],
        uninit: set[str],
        cur_fns: dict[str, Any],
        *,
        is_last_expr_result: bool,
        ret_patches: list[int] | None,
        in_fn: bool,
        break_patches: list[int] | None,
        next_loc: list[int],
        max_loc: list[int],
        branch_depth: int,
        loop_depth: int,
        call_cse: dict[Any, int] | None = None,
    ) -> None:
        if not stmts:
            if is_last_expr_result:
                _emit(_OP_PUSH_CONST, _add_const(0.0))
            return
        n_st = len(stmts)
        for idx, st in enumerate(stmts):
            is_last = is_last_expr_result and (idx == n_st - 1)
            if isinstance(st, DefStmt):
                if not st.declarations:
                    if is_last:
                        _emit(_OP_PUSH_CONST, _add_const(0.0))
                    continue
                last_sl = -1
                last_was_uninit = False
                for dname, init_e in st.declarations:
                    sl = next_loc[0]
                    next_loc[0] += 1
                    if next_loc[0] > max_loc[0]:
                        max_loc[0] = next_loc[0]
                    loc_map[dname] = sl
                    if init_e is None:
                        uninit.add(dname)
                        arr_local_slots.discard(sl)
                        last_was_uninit = True
                    else:
                        if mode == "vec" and array_keys:
                            arr_loc_nms = {nm for nm, s in loc_map.items() if s in arr_local_slots}
                            ua_init, _ = _analyze_expr_deps(
                                init_e, set(), cur_fns, cur_scope, set(), set(), arr_local_names=arr_loc_nms
                            )
                            if ua_init or cond_arr_depth[0] > 0:
                                arr_local_slots.add(sl)
                            else:
                                arr_local_slots.discard(sl)
                        _compile_expr(
                            init_e, cur_scope, loc_map, uninit, cur_fns,
                            ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                            next_loc=next_loc, max_loc=max_loc,
                            branch_depth=branch_depth, loop_depth=loop_depth,
                        )
                        uninit.discard(dname)
                        _emit(_OP_STORE_LOC, sl)
                        last_was_uninit = False
                    last_sl = sl
                if is_last:
                    if last_was_uninit or last_sl < 0:
                        _emit(_OP_PUSH_CONST, _add_const(0.0))
                    else:
                        _emit(_OP_LOAD_LOC, last_sl)
            elif isinstance(st, LocalFnStmt):
                cur_fns[st.fn_def.name] = st.fn_def
                if is_last:
                    _emit(_OP_PUSH_CONST, _add_const(0.0))
            elif isinstance(st, ReturnStmt):
                if st.value is not None:
                    _compile_expr(
                        st.value, cur_scope, loc_map, uninit, cur_fns,
                        ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                        next_loc=next_loc, max_loc=max_loc,
                        branch_depth=branch_depth, loop_depth=loop_depth,
                    )
                else:
                    _emit(_OP_PUSH_CONST, _add_const(0.0))
                if in_fn:
                    _emit(_OP_RET, 0)
                elif ret_patches is not None:
                    ret_patches.append(_emit(_OP_JMP, 0))
                else:
                    raise _CompileAbort()
            else:
                _compile_expr(
                    st, cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth, loop_depth=loop_depth,
                )
                if not is_last:
                    _emit(_OP_POP, 0)

    def _fn_uses_outer_locals(ufn: Any, outer_names: set[str]) -> bool:
        if not outer_names:
            return False
        fn_bound = set(ufn.params)

        def _walk(nd: Any, bnd: set[str]) -> bool:
            if isinstance(nd, VarNode):
                return nd.name in outer_names and nd.name not in bnd
            if isinstance(nd, LiteralNode):
                return False
            if isinstance(nd, UnaryOpNode):
                return _walk(nd.operand, bnd)
            if isinstance(nd, BinaryOpNode):
                return _walk(nd.left, bnd) or _walk(nd.right, bnd)
            if isinstance(nd, (ConstantNode, ScopedExprNode)):
                return _walk(nd.inner, bnd)
            if isinstance(nd, ReturnStmt):
                return nd.value is not None and _walk(nd.value, bnd)
            if isinstance(nd, AssignNode):
                return (nd.name in outer_names and nd.name not in bnd) or _walk(nd.value, bnd)
            if isinstance(nd, DefStmt):
                nb = set(bnd)
                for dn, ie in nd.declarations:
                    if ie is not None and _walk(ie, nb):
                        return True
                    nb.add(dn)
                return False
            if isinstance(nd, BlockExprNode):
                nb = set(bnd)
                for s in nd.stmts:
                    if isinstance(s, DefStmt):
                        for dn, ie in s.declarations:
                            if ie is not None and _walk(ie, nb):
                                return True
                            nb.add(dn)
                    elif _walk(s, nb):
                        return True
                return False
            if isinstance(nd, IfBlockStmt):
                for c, bsts in nd.branches:
                    if _walk(c, bnd):
                        return True
                    nb = set(bnd)
                    for s in bsts:
                        if isinstance(s, DefStmt):
                            for dn, ie in s.declarations:
                                if ie is not None and _walk(ie, nb):
                                    return True
                                nb.add(dn)
                        elif _walk(s, nb):
                            return True
                nb = set(bnd)
                for s in nd.else_stmts:
                    if isinstance(s, DefStmt):
                        for dn, ie in s.declarations:
                            if ie is not None and _walk(ie, nb):
                                return True
                            nb.add(dn)
                    elif _walk(s, nb):
                        return True
                return False
            if isinstance(nd, CallNode):
                return any(_walk(a, bnd) for a in nd.args)
            return True

        return _walk(ufn.body, fn_bound)

    def _compile_user_fn(ufn: Any, cur_scope: Any, cur_fns: dict[str, Any]) -> int:
        fkey = (id(ufn), id(cur_scope) if cur_scope is not None else 0)
        if fkey in compiled_ufn_map:
            fn_idx = compiled_ufn_map[fkey]
            if const_depth[0] == 0 and fn_idx in fn_deps_map:
                fa, fp, fnm = fn_deps_map[fn_idx]
                dep_active_set.update(fa)
                dep_param_ids.update(fp)
                dep_names.update(fnm)
            return fn_idx

        fn_idx = len(funcs_meta)
        funcs_meta.append((0, 0, len(ufn.params), len(ufn.params)))
        compiled_ufn_map[fkey] = fn_idx

        jmp_over = _emit(_OP_JMP, 0)
        pc_start = len(insts)
        fn_loc_map: dict[str, int] = {pname: i for i, pname in enumerate(ufn.params)}
        fn_next_loc = [len(ufn.params)]
        fn_max_loc = [len(ufn.params)]
        fn_fns = dict(cur_fns)
        if isinstance(ufn.body, BlockExprNode) and ufn.body.local_functions:
            fn_fns.update(ufn.body.local_functions)

        saved_dep_act = set(dep_active_set)
        saved_dep_pids = set(dep_param_ids)
        saved_dep_nms = set(dep_names)
        saved_cd = const_depth[0]
        saved_arr_slots = set(arr_local_slots)
        saved_cond_arr = cond_arr_depth[0]
        const_depth[0] = 0
        arr_local_slots.clear()
        cond_arr_depth[0] = 0
        dep_active_set.clear()
        dep_param_ids.clear()
        dep_names.clear()
        try:
            if (
                isinstance(ufn.body, BlockExprNode)
                and len(ufn.body.stmts) == 1
                and isinstance(ufn.body.stmts[0], ReturnStmt)
                and ufn.body.stmts[0].value is not None
                and not ufn.body.local_functions
            ):
                fn_cse_blk: dict[Any, int] | None = (
                    {} if _is_pure_expr_for_cse(ufn.body.stmts[0].value, fn_fns, cur_scope, {fkey}) else None
                )
                _compile_expr(
                    ufn.body.stmts[0].value,
                    cur_scope,
                    fn_loc_map,
                    set(),
                    fn_fns,
                    ret_patches=None,
                    in_fn=True,
                    break_patches=None,
                    next_loc=fn_next_loc,
                    max_loc=fn_max_loc,
                    branch_depth=1,
                    loop_depth=0,
                    call_cse=fn_cse_blk,
                )
            elif isinstance(ufn.body, BlockExprNode):
                _compile_stmt_seq(
                    ufn.body.stmts,
                    cur_scope,
                    fn_loc_map,
                    set(),
                    fn_fns,
                    is_last_expr_result=True,
                    ret_patches=None,
                    in_fn=True,
                    break_patches=None,
                    next_loc=fn_next_loc,
                    max_loc=fn_max_loc,
                    branch_depth=1,
                    loop_depth=0,
                )
            else:
                fn_cse: dict[Any, int] | None = None
                if _is_pure_expr_for_cse(ufn.body, fn_fns, cur_scope, {fkey}):
                    fn_cse = {}
                _compile_expr(
                    ufn.body,
                    cur_scope,
                    fn_loc_map,
                    set(),
                    fn_fns,
                    ret_patches=None,
                    in_fn=True,
                    break_patches=None,
                    next_loc=fn_next_loc,
                    max_loc=fn_max_loc,
                    branch_depth=1,
                    loop_depth=0,
                    call_cse=fn_cse,
                )
            _emit(_OP_RET, 0)
            pc_end = len(insts)
            insts[jmp_over] = (_OP_JMP, pc_end)
            funcs_meta[fn_idx] = (pc_start, pc_end, len(ufn.params), fn_max_loc[0])
            fn_deps_map[fn_idx] = (set(dep_active_set), set(dep_param_ids), set(dep_names))
        finally:
            const_depth[0] = saved_cd
            arr_local_slots.clear()
            arr_local_slots.update(saved_arr_slots)
            cond_arr_depth[0] = saved_cond_arr
            if saved_cd == 0:
                dep_active_set.update(saved_dep_act)
                dep_param_ids.update(saved_dep_pids)
                dep_names.update(saved_dep_nms)
            else:
                dep_active_set.clear()
                dep_active_set.update(saved_dep_act)
                dep_param_ids.clear()
                dep_param_ids.update(saved_dep_pids)
                dep_names.clear()
                dep_names.update(saved_dep_nms)
        return fn_idx

    def _compile_expr(
        node: Any,
        cur_scope: Any,
        loc_map: dict[str, int],
        uninit: set[str],
        cur_fns: dict[str, Any],
        *,
        ret_patches: list[int] | None,
        in_fn: bool,
        break_patches: list[int] | None,
        next_loc: list[int],
        max_loc: list[int],
        branch_depth: int,
        loop_depth: int,
        call_cse: dict[Any, int] | None = None,
    ) -> None:
        if isinstance(node, LiteralNode):
            val = node.value
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise _CompileAbort()
            _emit(_OP_PUSH_CONST, _add_const(float(val)))
            return

        if isinstance(node, VarNode):
            _compile_var(
                node.name,
                cur_scope,
                loc_map,
                uninit,
                branch_depth=branch_depth,
                loop_depth=loop_depth,
            )
            return

        if isinstance(node, ScopedExprNode):
            _compile_expr(
                node.inner,
                node.scope_node or cur_scope,
                loc_map,
                uninit,
                cur_fns,
                ret_patches=ret_patches,
                in_fn=in_fn,
                break_patches=break_patches,
                next_loc=next_loc,
                max_loc=max_loc,
                branch_depth=branch_depth,
                loop_depth=loop_depth,
                call_cse=call_cse,
            )
            return

        if isinstance(node, ConstantNode):
            if loop_depth > 0:
                raise _CompileAbort()
            arr_loc_nms = {nm for nm, s in loc_map.items() if s in arr_local_slots} if (mode == "vec" and arr_local_slots) else frozenset()
            uses_arr, uses_loc = _analyze_expr_deps(
                node.inner,
                set(loc_map.keys()),
                cur_fns,
                cur_scope,
                set(),
                set(),
                arr_local_names=arr_loc_nms,
            )
            if (
                branch_depth == 0
                and not loc_map
                and not uses_arr
                and not uses_loc
            ):
                jmp_over = _emit(_OP_JMP, 0)
                pc_start = len(insts)
                c_loc = [0]
                c_max_loc = [0]
                const_depth[0] += 1
                saved_arr_slots = set(arr_local_slots)
                saved_cond_arr = cond_arr_depth[0]
                arr_local_slots.clear()
                cond_arr_depth[0] = 0
                try:
                    _compile_expr(
                        node.inner,
                        cur_scope,
                        {},
                        set(),
                        cur_fns,
                        ret_patches=None,
                        in_fn=False,
                        break_patches=None,
                        next_loc=c_loc,
                        max_loc=c_max_loc,
                        branch_depth=0,
                        loop_depth=0,
                    )
                finally:
                    const_depth[0] -= 1
                    arr_local_slots.clear()
                    arr_local_slots.update(saved_arr_slots)
                    cond_arr_depth[0] = saved_cond_arr
                pc_end = len(insts)
                insts[jmp_over] = (_OP_JMP, pc_end)
                nonlocal_max_loc[0] = max(nonlocal_max_loc[0], c_max_loc[0])
                cslot = cnode_count[0]
                cnode_count[0] += 1
                preamble_ops.append((1, cslot, pc_start, pc_end))
                _emit(_OP_LOAD_CNODE, cslot)
                return
            if mode == "vec" and uses_arr:
                raise _CompileAbort()
            const_depth[0] += 1
            _emit(_OP_ENTER_CONST, 0)
            try:
                _compile_expr(
                    node.inner,
                    cur_scope,
                    loc_map,
                    uninit,
                    cur_fns,
                    ret_patches=ret_patches if in_fn else None,
                    in_fn=in_fn,
                    break_patches=None,
                    next_loc=next_loc,
                    max_loc=max_loc,
                    branch_depth=branch_depth,
                    loop_depth=loop_depth,
                )
            finally:
                const_depth[0] -= 1
            _emit(_OP_EXIT_CONST, 0)
            return

        if isinstance(node, UnaryOpNode):
            op = node.op
            if op == "!" and node.bang_candidate_name is not None and node.bang_candidate_name not in loc_map:
                pdef_b = doc._lookup_param_in_scope(node.bang_candidate_name, cur_scope)
                if pdef_b is not None and pdef_b.is_fixed and pdef_b.is_bang_fixed:
                    _compile_expr(
                        node.operand, cur_scope, loc_map, uninit, cur_fns,
                        ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                        next_loc=next_loc, max_loc=max_loc,
                        branch_depth=branch_depth, loop_depth=loop_depth,
                        call_cse=call_cse,
                    )
                    return
            _compile_expr(
                node.operand, cur_scope, loc_map, uninit, cur_fns,
                ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                next_loc=next_loc, max_loc=max_loc,
                branch_depth=branch_depth, loop_depth=loop_depth,
                call_cse=call_cse,
            )
            if op == "+":
                return
            if op == "-":
                _emit(_OP_NEG, 0)
                return
            if op == "!":
                _emit(_OP_NOT, 0)
                return
            raise _CompileAbort()

        if isinstance(node, BinaryOpNode):
            op = node.op
            if op in ("&&", "||"):
                _compile_expr(
                    node.left, cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth, loop_depth=loop_depth,
                    call_cse=call_cse,
                )
                jmp_op = _OP_DUP_JMP_IF_FALSE if op == "&&" else _OP_DUP_JMP_IF_TRUE
                jpc = _emit(jmp_op, 0)
                _compile_expr(
                    node.right, cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth + 1, loop_depth=loop_depth,
                )
                _emit(_OP_TO_BOOL, 0)
                insts[jpc] = (jmp_op, len(insts))
                return
            b_op = _BIN_OPS.get(op)
            if b_op is None:
                raise _CompileAbort()
            _compile_expr(
                node.left, cur_scope, loc_map, uninit, cur_fns,
                ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                next_loc=next_loc, max_loc=max_loc,
                branch_depth=branch_depth, loop_depth=loop_depth,
                call_cse=call_cse,
            )
            _compile_expr(
                node.right, cur_scope, loc_map, uninit, cur_fns,
                ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                next_loc=next_loc, max_loc=max_loc,
                branch_depth=branch_depth, loop_depth=loop_depth,
                call_cse=call_cse,
            )
            _emit(b_op, 0)
            return

        if isinstance(node, AssignNode):
            if node.name not in loc_map:
                raise _CompileAbort()
            sl = loc_map[node.name]
            if node.op == "=":
                if mode == "vec" and array_keys:
                    arr_loc_nms = {nm for nm, s in loc_map.items() if s in arr_local_slots}
                    ua_rhs, _ = _analyze_expr_deps(
                        node.value, set(), cur_fns, cur_scope, set(), set(), arr_local_names=arr_loc_nms
                    )
                    if ua_rhs or cond_arr_depth[0] > 0:
                        arr_local_slots.add(sl)
                    else:
                        arr_local_slots.discard(sl)
                _compile_expr(
                    node.value, cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth, loop_depth=loop_depth,
                )
                uninit.discard(node.name)
                _emit(_OP_STORE_LOC, sl)
                _emit(_OP_LOAD_LOC, sl)
                return
            if node.name in uninit:
                raise _CompileAbort()
            if mode == "vec" and array_keys:
                arr_loc_nms = {nm for nm, s in loc_map.items() if s in arr_local_slots}
                ua_rhs, _ = _analyze_expr_deps(
                    node.value, set(), cur_fns, cur_scope, set(), set(), arr_local_names=arr_loc_nms
                )
                if ua_rhs or cond_arr_depth[0] > 0:
                    arr_local_slots.add(sl)
            compound_map = {
                "+=": _OP_ADD,
                "-=": _OP_SUB,
                "*=": _OP_MUL,
                "/=": _OP_DIV,
                "^=": _OP_POW,
            }
            c_op = compound_map.get(node.op)
            if c_op is None:
                raise _CompileAbort()
            _emit(_OP_LOAD_LOC, sl)
            _compile_expr(
                node.value, cur_scope, loc_map, uninit, cur_fns,
                ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                next_loc=next_loc, max_loc=max_loc,
                branch_depth=branch_depth, loop_depth=loop_depth,
            )
            _emit(c_op, 0)
            _emit(_OP_STORE_LOC, sl)
            _emit(_OP_LOAD_LOC, sl)
            return

        if isinstance(node, BlockExprNode):
            blk_loc = dict(loc_map)
            blk_uninit = set(uninit)
            if node.local_functions:
                blk_fns = dict(cur_fns)
                blk_fns.update(node.local_functions)
            else:
                blk_fns = cur_fns
            saved_nl = next_loc[0]
            if node.is_function_body and not in_fn:
                blk_ret_patches: list[int] = []
                _compile_stmt_seq(
                    node.stmts, cur_scope, blk_loc, blk_uninit, blk_fns,
                    is_last_expr_result=True, ret_patches=blk_ret_patches, in_fn=False,
                    break_patches=break_patches, next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth, loop_depth=loop_depth,
                )
                end_pc = len(insts)
                for rp in blk_ret_patches:
                    insts[rp] = (_OP_JMP, end_pc)
            else:
                _compile_stmt_seq(
                    node.stmts, cur_scope, blk_loc, blk_uninit, blk_fns,
                    is_last_expr_result=True, ret_patches=ret_patches, in_fn=in_fn,
                    break_patches=break_patches, next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth, loop_depth=loop_depth,
                )
            for nm in list(uninit):
                if nm not in blk_uninit:
                    uninit.discard(nm)
            next_loc[0] = saved_nl
            return

        if isinstance(node, IfBlockStmt):
            end_patches: list[int] = []
            cond_arr_any = False
            for b_idx, (cond_e, bstmts) in enumerate(node.branches):
                if mode == "vec" and array_keys and not cond_arr_any:
                    arr_loc_nms = {nm for nm, s in loc_map.items() if s in arr_local_slots}
                    uac, _ = _analyze_expr_deps(
                        cond_e, set(), cur_fns, cur_scope, set(), set(), arr_local_names=arr_loc_nms
                    )
                    if uac:
                        cond_arr_any = True
                _compile_expr(
                    cond_e, cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth if b_idx == 0 else (branch_depth + 1),
                    loop_depth=loop_depth,
                )
                jf = _emit(_OP_JMP_IF_FALSE, 0)
                br_loc = dict(loc_map)
                br_uninit = set(uninit)
                br_fns = dict(cur_fns)
                saved_nl = next_loc[0]
                if cond_arr_any:
                    cond_arr_depth[0] += 1
                try:
                    _compile_stmt_seq(
                        bstmts, cur_scope, br_loc, br_uninit, br_fns,
                        is_last_expr_result=True, ret_patches=ret_patches, in_fn=in_fn,
                        break_patches=break_patches, next_loc=next_loc, max_loc=max_loc,
                        branch_depth=branch_depth + 1, loop_depth=loop_depth,
                    )
                finally:
                    if cond_arr_any:
                        cond_arr_depth[0] -= 1
                next_loc[0] = saved_nl
                end_patches.append(_emit(_OP_JMP, 0))
                insts[jf] = (_OP_JMP_IF_FALSE, len(insts))
            else_loc = dict(loc_map)
            else_uninit = set(uninit)
            else_fns = dict(cur_fns)
            saved_nl = next_loc[0]
            if cond_arr_any:
                cond_arr_depth[0] += 1
            try:
                _compile_stmt_seq(
                    node.else_stmts, cur_scope, else_loc, else_uninit, else_fns,
                    is_last_expr_result=True, ret_patches=ret_patches, in_fn=in_fn,
                    break_patches=break_patches, next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth + 1, loop_depth=loop_depth,
                )
            finally:
                if cond_arr_any:
                    cond_arr_depth[0] -= 1
            next_loc[0] = saved_nl
            end_pc = len(insts)
            for ep in end_patches:
                insts[ep] = (_OP_JMP, end_pc)
            return

        if isinstance(node, CallNode):
            fn = node.func
            if fn == "Break":
                if break_patches is None:
                    raise _CompileAbort()
                _emit(_OP_PUSH_CONST, _add_const(0.0))
                break_patches.append(_emit(_OP_JMP, 0))
                return
            if fn == "Load_Eval":
                if len(node.args) != 1:
                    raise _CompileAbort()
                _compile_expr(
                    node.args[0], cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth, loop_depth=loop_depth,
                    call_cse=call_cse,
                )
                return
            if fn == "Prm_There":
                if len(node.args) != 1:
                    raise _CompileAbort()
                a0 = node.args[0]
                if isinstance(a0, LiteralNode) and isinstance(a0.value, str):
                    key = a0.value
                elif isinstance(a0, VarNode):
                    key = a0.name
                else:
                    raise _CompileAbort()
                has_p = (
                    doc._lookup_param_in_scope(key, cur_scope) is not None
                    or key in name_override_keys
                    or key in state_str_keys
                )
                _emit(_OP_PUSH_CONST, _add_const(1.0 if has_p else 0.0))
                return
            if fn == "Obj_There":
                if len(node.args) != 1:
                    raise _CompileAbort()
                a0 = node.args[0]
                if isinstance(a0, LiteralNode) and isinstance(a0.value, str):
                    key = a0.value
                elif isinstance(a0, VarNode):
                    key = a0.name
                else:
                    raise _CompileAbort()
                has_o = bool(doc.obj_there(key, cur_scope))
                _emit(_OP_PUSH_CONST, _add_const(1.0 if has_o else 0.0))
                return
            if fn == "Get":
                _compile_get(
                    node.args,
                    cur_scope,
                    loc_map,
                    branch_depth=branch_depth,
                    loop_depth=loop_depth,
                )
                return
            if fn == "Get_Element_Weight":
                if len(node.args) != 1 or "Get_Element_Weight" in callback_keys:
                    raise _CompileAbort()
                a0 = node.args[0]
                if isinstance(a0, LiteralNode) and isinstance(a0.value, str):
                    sym = a0.value
                elif isinstance(a0, VarNode):
                    sym = a0.name
                else:
                    raise _CompileAbort()
                elem = "".join(ch for ch in sym if ch.isalpha()).upper()
                _emit(_OP_PUSH_CONST, _add_const(float(_ATOMIC_WEIGHTS.get(elem, 0.0))))
                return

            if fn in cur_fns:
                ufn = cur_fns[fn]
                if len(node.args) != len(ufn.params):
                    raise _CompileAbort()
                if _fn_uses_outer_locals(ufn, set(loc_map.keys())):
                    raise _CompileAbort()
                if loop_depth > 0 and _expr_has_constant(ufn.body, cur_fns, {id(ufn)}):
                    raise _CompileAbort()
                cse_fn_ck: Any = None
                if (
                    call_cse is not None
                    and loop_depth == 0
                    and branch_depth <= (1 if in_fn else 0)
                ):
                    uk_f = (id(ufn), id(cur_scope) if cur_scope is not None else 0)
                    is_p_f = ufn_cse_pure_cache.get(uk_f)
                    if is_p_f is None:
                        is_p_f = _is_pure_expr_for_cse(ufn.body, dict(cur_fns), cur_scope, {uk_f})
                        ufn_cse_pure_cache[uk_f] = is_p_f
                    if is_p_f:
                        ak_f = tuple(_cse_expr_key(a, cur_scope, loc_map, cur_fns, 0) for a in node.args)
                        if all(x is not None for x in ak_f):
                            fn_idx = _compile_user_fn(ufn, cur_scope, cur_fns)
                            cse_fn_ck = ("FN", 1 if const_depth[0] > 0 else 0, fn_idx, ak_f)
                            if cse_fn_ck in call_cse:
                                _emit(_OP_LOAD_LOC, call_cse[cse_fn_ck])
                                return
                for a in node.args:
                    _compile_expr(
                        a, cur_scope, loc_map, uninit, cur_fns,
                        ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                        next_loc=next_loc, max_loc=max_loc,
                        branch_depth=branch_depth, loop_depth=loop_depth,
                        call_cse=call_cse,
                    )
                fn_idx = _compile_user_fn(ufn, cur_scope, cur_fns)
                _emit(_OP_CALL_FN, fn_idx)
                if cse_fn_ck is not None:
                    sl_c = next_loc[0]
                    next_loc[0] += 1
                    if next_loc[0] > max_loc[0]:
                        max_loc[0] = next_loc[0]
                    _emit(_OP_STORE_LOC, sl_c)
                    _emit(_OP_LOAD_LOC, sl_c)
                    call_cse[cse_fn_ck] = sl_c
                return

            if fn == "If":
                if len(node.args) != 3:
                    raise _CompileAbort()
                _compile_expr(
                    node.args[0], cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth, loop_depth=loop_depth,
                )
                jf = _emit(_OP_JMP_IF_FALSE, 0)
                _compile_expr(
                    node.args[1], cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth + 1, loop_depth=loop_depth,
                )
                je = _emit(_OP_JMP, 0)
                insts[jf] = (_OP_JMP_IF_FALSE, len(insts))
                _compile_expr(
                    node.args[2], cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth + 1, loop_depth=loop_depth,
                )
                insts[je] = (_OP_JMP, len(insts))
                return

            if fn in ("And", "Or"):
                if not node.args:
                    raise _CompileAbort()
                jmp_op = _OP_DUP_JMP_IF_FALSE if fn == "And" else _OP_DUP_JMP_IF_TRUE
                patches: list[int] = []
                for a_idx, a in enumerate(node.args[:-1]):
                    _compile_expr(
                        a, cur_scope, loc_map, uninit, cur_fns,
                        ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                        next_loc=next_loc, max_loc=max_loc,
                        branch_depth=branch_depth if a_idx == 0 else (branch_depth + 1),
                        loop_depth=loop_depth,
                    )
                    patches.append(_emit(jmp_op, 0))
                _compile_expr(
                    node.args[-1], cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth if len(node.args) == 1 else (branch_depth + 1),
                    loop_depth=loop_depth,
                )
                _emit(_OP_TO_BOOL, 0)
                end_pc = len(insts)
                for p_pc in patches:
                    insts[p_pc] = (jmp_op, end_pc)
                return

            if fn == "Not":
                if len(node.args) != 1:
                    raise _CompileAbort()
                _compile_expr(
                    node.args[0], cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth, loop_depth=loop_depth,
                )
                _emit(_OP_NOT, 0)
                return

            if fn == "Sum":
                if len(node.args) != 4:
                    raise _CompileAbort()
                body_e, init_n, cond_n, step_n = node.args
                if not isinstance(init_n, AssignNode) or init_n.op != "=":
                    raise _CompileAbort()
                saved_nl = next_loc[0]
                acc_sl = next_loc[0]
                var_sl = next_loc[0] + 1
                cnt_sl = next_loc[0] + 2
                next_loc[0] += 3
                if next_loc[0] > max_loc[0]:
                    max_loc[0] = next_loc[0]
                loop_loc = dict(loc_map)
                loop_uninit = set(uninit)
                loop_loc[init_n.name] = var_sl
                loop_uninit.discard(init_n.name)

                _emit(_OP_PUSH_CONST, _add_const(0.0))
                _emit(_OP_STORE_LOC, acc_sl)
                _emit(_OP_PUSH_CONST, _add_const(0.0))
                _emit(_OP_STORE_LOC, cnt_sl)
                _compile_expr(
                    init_n.value, cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth, loop_depth=loop_depth,
                )
                _emit(_OP_STORE_LOC, var_sl)

                loop_start = len(insts)
                _compile_expr(
                    cond_n, cur_scope, loop_loc, loop_uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth + 1, loop_depth=loop_depth + 1,
                )
                jf = _emit(_OP_JMP_IF_FALSE, 0)
                _emit(_OP_LOOP_CHECK, cnt_sl)
                _emit(_OP_LOAD_LOC, acc_sl)
                _compile_expr(
                    body_e, cur_scope, loop_loc, loop_uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth + 1, loop_depth=loop_depth + 1,
                )
                _emit(_OP_ADD, 0)
                _emit(_OP_STORE_LOC, acc_sl)
                if isinstance(step_n, AssignNode):
                    _compile_expr(
                        step_n, cur_scope, loop_loc, loop_uninit, cur_fns,
                        ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                        next_loc=next_loc, max_loc=max_loc,
                        branch_depth=branch_depth + 1, loop_depth=loop_depth + 1,
                    )
                    _emit(_OP_POP, 0)
                else:
                    _compile_expr(
                        step_n, cur_scope, loop_loc, loop_uninit, cur_fns,
                        ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                        next_loc=next_loc, max_loc=max_loc,
                        branch_depth=branch_depth + 1, loop_depth=loop_depth + 1,
                    )
                    _emit(_OP_STORE_LOC, var_sl)
                _emit(_OP_JMP, loop_start)
                insts[jf] = (_OP_JMP_IF_FALSE, len(insts))
                _emit(_OP_LOAD_LOC, acc_sl)
                next_loc[0] = saved_nl
                return

            if fn == "For":
                if len(node.args) < 3:
                    raise _CompileAbort()
                init_n, cond_n, step_n = node.args[0], node.args[1], node.args[2]
                body_nodes = node.args[3:]
                saved_nl = next_loc[0]
                last_sl = next_loc[0]
                cnt_sl = next_loc[0] + 1
                next_loc[0] += 2
                loop_loc = dict(loc_map)
                loop_uninit = set(uninit)
                if isinstance(init_n, AssignNode) and init_n.op == "=":
                    var_sl = next_loc[0]
                    next_loc[0] += 1
                    loop_loc[init_n.name] = var_sl
                    loop_uninit.discard(init_n.name)
                if next_loc[0] > max_loc[0]:
                    max_loc[0] = next_loc[0]

                _emit(_OP_PUSH_CONST, _add_const(0.0))
                _emit(_OP_STORE_LOC, last_sl)
                _emit(_OP_PUSH_CONST, _add_const(0.0))
                _emit(_OP_STORE_LOC, cnt_sl)
                if isinstance(init_n, AssignNode) and init_n.op == "=":
                    _compile_expr(
                        init_n.value, cur_scope, loc_map, uninit, cur_fns,
                        ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                        next_loc=next_loc, max_loc=max_loc,
                        branch_depth=branch_depth, loop_depth=loop_depth,
                    )
                    _emit(_OP_STORE_LOC, loop_loc[init_n.name])
                else:
                    _compile_expr(
                        init_n, cur_scope, loop_loc, loop_uninit, cur_fns,
                        ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                        next_loc=next_loc, max_loc=max_loc,
                        branch_depth=branch_depth, loop_depth=loop_depth,
                    )
                    _emit(_OP_POP, 0)

                loop_start = len(insts)
                _compile_expr(
                    cond_n, cur_scope, loop_loc, loop_uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth + 1, loop_depth=loop_depth + 1,
                )
                jf = _emit(_OP_JMP_IF_FALSE, 0)
                _emit(_OP_LOOP_CHECK, cnt_sl)
                loop_breaks: list[int] = []
                for b_e in body_nodes:
                    _compile_expr(
                        b_e, cur_scope, loop_loc, loop_uninit, cur_fns,
                        ret_patches=ret_patches, in_fn=in_fn, break_patches=loop_breaks,
                        next_loc=next_loc, max_loc=max_loc,
                        branch_depth=branch_depth + 1, loop_depth=loop_depth + 1,
                    )
                    _emit(_OP_STORE_LOC, last_sl)
                _compile_expr(
                    step_n, cur_scope, loop_loc, loop_uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=loop_breaks,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth + 1, loop_depth=loop_depth + 1,
                )
                _emit(_OP_POP, 0)
                _emit(_OP_JMP, loop_start)
                insts[jf] = (_OP_JMP_IF_FALSE, len(insts))
                if loop_breaks:
                    jmp_ok = _emit(_OP_JMP, 0)
                    brk_store_pc = len(insts)
                    _emit(_OP_STORE_LOC, last_sl)
                    for bp in loop_breaks:
                        insts[bp] = (_OP_JMP, brk_store_pc)
                    insts[jmp_ok] = (_OP_JMP, len(insts))
                _emit(_OP_LOAD_LOC, last_sl)
                next_loc[0] = saved_nl
                return

            if fn in ("Min", "Max"):
                if not node.args:
                    raise _CompileAbort()
                _compile_expr(
                    node.args[0], cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth, loop_depth=loop_depth,
                )
                comb_op = _OP_MIN if fn == "Min" else _OP_MAX
                for a in node.args[1:]:
                    _compile_expr(
                        a, cur_scope, loc_map, uninit, cur_fns,
                        ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                        next_loc=next_loc, max_loc=max_loc,
                        branch_depth=branch_depth, loop_depth=loop_depth,
                    )
                    _emit(comb_op, 0)
                return

            if fn == "Pow":
                if len(node.args) != 2:
                    raise _CompileAbort()
                _compile_expr(
                    node.args[0], cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth, loop_depth=loop_depth,
                )
                _compile_expr(
                    node.args[1], cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth, loop_depth=loop_depth,
                )
                _emit(_OP_POW, 0)
                return

            op2 = _BINARY_2ARG_OPS.get(fn)
            if op2 is not None:
                if len(node.args) != 2:
                    raise _CompileAbort()
                _compile_expr(
                    node.args[0], cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth, loop_depth=loop_depth,
                )
                _compile_expr(
                    node.args[1], cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth, loop_depth=loop_depth,
                )
                _emit(op2, 0)
                return

            if fn == "Ln_Normal_x_at_CD":
                if len(node.args) != 4:
                    raise _CompileAbort()
                for a in node.args:
                    _compile_expr(
                        a, cur_scope, loc_map, uninit, cur_fns,
                        ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                        next_loc=next_loc, max_loc=max_loc,
                        branch_depth=branch_depth, loop_depth=loop_depth,
                    )
                _emit(_OP_LN_NORMAL_X_AT_CD, 0)
                return

            op1 = _UNARY_1ARG_OPS.get(fn)
            if op1 is not None:
                if len(node.args) != 1:
                    raise _CompileAbort()
                cse_u1_ck: Any = None
                if call_cse is not None and loop_depth == 0 and branch_depth <= (1 if in_fn else 0):
                    ak_u1 = _cse_expr_key(node.args[0], cur_scope, loc_map, cur_fns, 1)
                    if ak_u1 is not None:
                        cse_u1_ck = ("U1", 1 if const_depth[0] > 0 else 0, op1, ak_u1)
                        if cse_u1_ck in call_cse:
                            _emit(_OP_LOAD_LOC, call_cse[cse_u1_ck])
                            return
                _compile_expr(
                    node.args[0], cur_scope, loc_map, uninit, cur_fns,
                    ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                    next_loc=next_loc, max_loc=max_loc,
                    branch_depth=branch_depth, loop_depth=loop_depth,
                    call_cse=call_cse,
                )
                _emit(op1, 0)
                if cse_u1_ck is not None:
                    sl_u = next_loc[0]
                    next_loc[0] += 1
                    if next_loc[0] > max_loc[0]:
                        max_loc[0] = next_loc[0]
                    _emit(_OP_STORE_LOC, sl_u)
                    _emit(_OP_LOAD_LOC, sl_u)
                    call_cse[cse_u1_ck] = sl_u
                return

            if fn in callback_keys and fn in _NUMERIC_CALLBACKS:
                cb_i = _cb_slot(fn)
                if len(node.args) > 255 or cb_i > 0xFFFF:
                    raise _CompileAbort()
                for a in node.args:
                    _compile_expr(
                        a, cur_scope, loc_map, uninit, cur_fns,
                        ret_patches=ret_patches, in_fn=in_fn, break_patches=break_patches,
                        next_loc=next_loc, max_loc=max_loc,
                        branch_depth=branch_depth, loop_depth=loop_depth,
                    )
                _emit(_OP_CALL_CB, (cb_i << 8) | len(node.args))
                return

            raise _CompileAbort()

        raise _CompileAbort()

    batch_entries: list[tuple[int, int, int, int, frozenset[int]]] | None = None
    if batch_items is not None:
        batch_entries = []
        main_pc_end = 0
        for b_idx_item, (b_expr, b_scope) in enumerate(batch_items):
            if b_expr is None:
                continue
            eff_b_scope = b_scope if b_scope is not None else root_scope
            dep_active_set.clear()
            dep_param_ids.clear()
            dep_names.clear()
            b_pc_start = len(insts)
            b_main_loc = [0]
            b_main_max_loc = [0]
            b_ret_patches: list[int] = []
            b_fns_c = dict(doc_fns)
            b_cse: dict[Any, int] | None = {} if _is_pure_expr_for_cse(b_expr, b_fns_c, eff_b_scope, set()) else None
            try:
                _compile_expr(
                    b_expr,
                    eff_b_scope,
                    {},
                    set(),
                    b_fns_c,
                    ret_patches=b_ret_patches,
                    in_fn=False,
                    break_patches=None,
                    next_loc=b_main_loc,
                    max_loc=b_main_max_loc,
                    branch_depth=0,
                    loop_depth=0,
                    call_cse=b_cse,
                )
                b_pc_end = len(insts)
                for rp in b_ret_patches:
                    insts[rp] = (_OP_JMP, b_pc_end)
                nonlocal_max_loc[0] = max(nonlocal_max_loc[0], b_main_max_loc[0])
                if not cb_names and cnode_count[0] == 0:
                    batch_entries.append(
                        (
                            b_idx_item,
                            b_pc_start,
                            b_pc_end,
                            b_main_max_loc[0],
                            frozenset(dep_active_set),
                        )
                    )
                main_pc_end = b_pc_end
            except _CompileAbort:
                continue
        if not batch_entries:
            return None
    else:
        try:
            main_loc = [0]
            main_max_loc = [0]
            top_ret_patches: list[int] = []
            top_fns_c = dict(doc_fns)
            top_cse: dict[Any, int] | None = {} if _is_pure_expr_for_cse(expr, top_fns_c, root_scope, set()) else None
            _compile_expr(
                expr,
                root_scope,
                {},
                set(),
                top_fns_c,
                ret_patches=top_ret_patches,
                in_fn=False,
                break_patches=None,
                next_loc=main_loc,
                max_loc=main_max_loc,
                branch_depth=0,
                loop_depth=0,
                call_cse=top_cse,
            )
            main_pc_end = len(insts)
            for rp in top_ret_patches:
                insts[rp] = (_OP_JMP, main_pc_end)
            nonlocal_max_loc[0] = max(nonlocal_max_loc[0], main_max_loc[0])
        except _CompileAbort:
            return None

    return {
        "insts": insts,
        "const_pool": const_pool,
        "main_pc_end": main_pc_end,
        "preamble_ops": preamble_ops,
        "n_dag": dag_count[0],
        "n_cnodes": cnode_count[0],
        "funcs_meta": funcs_meta,
        "max_locals": nonlocal_max_loc[0],
        "res_scalar_specs": res_scalar_specs,
        "res_array_specs": res_array_specs,
        "cb_names": cb_names,
        "dep_active_sorted": tuple(sorted(dep_active_set)),
        "dep_param_ids": dep_param_ids,
        "dep_names": dep_names,
        "batch_entries": batch_entries,
    }


def compile_problem_terms_bundle(
    terms: Sequence[tuple[Any, Any, int]],  # (eqn, scope_node, kind_int: 0=pen, 1=rest)
    doc: Any,
    active_specs: Sequence[Any],
    *,
    scalar_res_keys: frozenset[str] = frozenset(),
    name_override_keys: frozenset[str] = frozenset(),
) -> CompiledProblemTermsBundle | None:
    """Compile all penalty/restraint terms against a shared active+unrefined base param vector."""
    vm_mod = get_native_vm()
    if vm_mod is None or doc is None or not terms:
        return None

    import numpy as np

    active_id_to_idx: dict[int, int] = {}
    active_name_to_idx: dict[str, int] = {}
    for j, sp in enumerate(active_specs):
        pid = getattr(sp, "param_id", None)
        pname = str(getattr(sp, "name", "") or "")
        if pid is not None:
            active_id_to_idx[int(pid)] = j
        elif pname and not pname.startswith("__anon_"):
            active_name_to_idx[pname] = j

    globals_by_name = getattr(getattr(doc, "params", None), "globals_by_name", {}) or {}
    shared_tbl = _SharedBasePrmTable(globals_by_name, active_id_to_idx, active_name_to_idx)
    shared_tbl.preallocate_active(active_specs)

    doc_fns = getattr(doc, "functions", None) or {}
    from crystra.inp.ast_nodes import BinaryOpNode, CallNode, LiteralNode, UnaryOpNode

    def _const_num_val(nd: Any) -> float | None:
        if isinstance(nd, LiteralNode) and isinstance(nd.value, (int, float)) and not isinstance(nd.value, bool):
            return float(nd.value)
        if isinstance(nd, UnaryOpNode) and isinstance(nd.operand, LiteralNode):
            v = nd.operand.value
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if nd.op == "-":
                    return -float(v)
                if nd.op == "+":
                    return float(v)
        return None

    # Factor out repeated constant-arg user-defined `fn` calls on restraint terms (e.g. sp2 QUOT(h,k,l))
    factored_ufns: list[CompiledFactoredUfn] = []
    factored_scalar_keys_set: set[str] = set()
    eff_terms: list[tuple[Any, Any, int]] = list(terms)
    if len(eff_terms) >= 8 and doc_fns:
        fn_counts: dict[tuple[str, int, int], int] = {}
        fn_first_scope: dict[tuple[str, int, int], Any] = {}

        def _count_ufn_calls(nd: Any, sc_obj: Any, kind_i: int) -> None:
            if nd is None or kind_i == 0:
                return
            if isinstance(nd, CallNode):
                if nd.func in doc_fns:
                    cvals = [_const_num_val(a) for a in nd.args]
                    if cvals and all(v is not None for v in cvals):
                        fk = (nd.func, id(sc_obj) if sc_obj is not None else 0, len(cvals))
                        fn_counts[fk] = fn_counts.get(fk, 0) + 1
                        fn_first_scope.setdefault(fk, sc_obj)
                        return
                for a in nd.args:
                    _count_ufn_calls(a, sc_obj, kind_i)
                return
            if isinstance(nd, UnaryOpNode):
                _count_ufn_calls(nd.operand, sc_obj, kind_i)
            elif isinstance(nd, BinaryOpNode):
                _count_ufn_calls(nd.left, sc_obj, kind_i)
                _count_ufn_calls(nd.right, sc_obj, kind_i)

        for eqn_t, sc_t, k_t in eff_terms:
            _count_ufn_calls(eqn_t, sc_t if sc_t is not None else getattr(doc, "root", None), int(k_t))

        cand_fks = [fk for fk, cnt in fn_counts.items() if cnt >= 8]
        if cand_fks:
            for fk_idx, fk in enumerate(cand_fks):
                fn_nm, _sc_id, n_args_f = fk
                sc_f = fn_first_scope[fk]
                uniq_args: dict[tuple[float, ...], int] = {}
                arg_rows: list[tuple[float, ...]] = []
                term_slot_refs: list[tuple[int, int, str]] = []
                local_counter = [0]

                def _rewrite_node(nd: Any, t_idx: int) -> tuple[Any, bool]:
                    if isinstance(nd, CallNode) and nd.func == fn_nm and len(nd.args) == n_args_f:
                        cvals = [_const_num_val(a) for a in nd.args]
                        if all(v is not None for v in cvals):
                            atup = tuple(float(v) for v in cvals if v is not None)
                            uid = uniq_args.get(atup)
                            if uid is None:
                                uid = len(arg_rows)
                                uniq_args[atup] = uid
                                arg_rows.append(atup)
                            s_key = f"__ufn_r_{fk_idx}_{local_counter[0]}__"
                            local_counter[0] += 1
                            factored_scalar_keys_set.add(s_key)
                            term_slot_refs.append((t_idx, uid, s_key))
                            rep = CallNode(
                                func="Get",
                                args=[LiteralNode(value=s_key, source_file=nd.source_file, source_line=nd.source_line)],
                                source_file=nd.source_file,
                                source_line=nd.source_line,
                            )
                            return rep, True
                    if isinstance(nd, UnaryOpNode):
                        op_new, chg = _rewrite_node(nd.operand, t_idx)
                        if chg:
                            return UnaryOpNode(op=nd.op, operand=op_new, source_file=nd.source_file, source_line=nd.source_line), True
                        return nd, False
                    if isinstance(nd, BinaryOpNode):
                        l_new, chg_l = _rewrite_node(nd.left, t_idx)
                        r_new, chg_r = _rewrite_node(nd.right, t_idx)
                        if chg_l or chg_r:
                            return BinaryOpNode(op=nd.op, left=l_new, right=r_new, source_file=nd.source_file, source_line=nd.source_line), True
                        return nd, False
                    if isinstance(nd, CallNode):
                        new_args: list[Any] = []
                        any_c = False
                        for a in nd.args:
                            an, ac = _rewrite_node(a, t_idx)
                            new_args.append(an)
                            any_c = any_c or ac
                        if any_c:
                            return CallNode(func=nd.func, args=new_args, source_file=nd.source_file, source_line=nd.source_line), True
                        return nd, False
                    return nd, False

                if arg_rows or term_slot_refs or True:
                    new_eff_terms: list[tuple[Any, Any, int]] = []
                    for t_idx, (eqn_t, sc_t, k_t) in enumerate(eff_terms):
                        eff_sc_t = sc_t if sc_t is not None else getattr(doc, "root", None)
                        if int(k_t) != 0 and (id(eff_sc_t) if eff_sc_t is not None else 0) == _sc_id:
                            eqn_new, _chg = _rewrite_node(eqn_t, t_idx)
                            new_eff_terms.append((eqn_new, sc_t, k_t))
                        else:
                            new_eff_terms.append((eqn_t, sc_t, k_t))

                    arg_keys_f = frozenset(f"__ufn_arg_{ai}__" for ai in range(n_args_f))
                    synth_call = CallNode(
                        func=fn_nm,
                        args=[
                            CallNode(func="Get", args=[LiteralNode(value=f"__ufn_arg_{ai}__")])
                            for ai in range(n_args_f)
                        ],
                    )
                    comp_fn = compile_expr_to_vm(
                        synth_call,
                        doc,
                        scope_node=sc_f,
                        mode="vec",
                        array_keys=arg_keys_f,
                        scalar_res_keys=scalar_res_keys,
                        name_override_keys=name_override_keys,
                        active_id_to_idx=active_id_to_idx,
                        active_name_to_idx=active_name_to_idx,
                        allow_callbacks=False,
                    )
                    if comp_fn is not None and arg_rows:
                        eff_terms = new_eff_terms
                        arg_arrays = [
                            np.array([row[ai] for row in arg_rows], dtype=np.float64)
                            for ai in range(n_args_f)
                        ]
                        fn_act_to_slot = np.full(len(active_specs), -1, dtype=np.int32)
                        for _sl, (_pid, _pnm, _al, _iv, act_i) in enumerate(comp_fn.base_prm_specs):
                            if 0 <= act_i < len(active_specs):
                                fn_act_to_slot[act_i] = _sl
                        factored_ufns.append(
                            CompiledFactoredUfn(
                                ufn_name=fn_nm,
                                n_args=n_args_f,
                                scope_idx=0,
                                scope_node=sc_f,
                                compiled_expr=comp_fn,
                                active_to_base_slot=fn_act_to_slot,
                                arg_arrays=arg_arrays,
                                term_slot_refs=term_slot_refs,
                            )
                        )
                    else:
                        factored_scalar_keys_set.clear()
                        factored_ufns.clear()
                        break

    eff_scalar_res_keys = scalar_res_keys | frozenset(factored_scalar_keys_set)
    raw_terms: list[dict[str, Any]] = []
    kinds: list[int] = []
    unique_scopes: list[Any] = []
    scope_idx_map: dict[int, int] = {}
    scope_idx_per_term: list[int] = []
    n_pen = 0
    n_rest = 0
    dep_union: set[int] = set()

    for eqn, sc, kind in eff_terms:
        eff_sc = sc if sc is not None else getattr(doc, "root", None)
        sc_id = id(eff_sc) if eff_sc is not None else 0
        s_idx = scope_idx_map.get(sc_id)
        if s_idx is None:
            s_idx = len(unique_scopes)
            unique_scopes.append(eff_sc)
            scope_idx_map[sc_id] = s_idx
        raw = _compile_expr_raw(
            eqn,
            doc,
            eff_sc,
            doc_fns,
            shared_tbl,
            mode="problem",
            array_keys=frozenset(),
            scalar_res_keys=eff_scalar_res_keys,
            state_str_keys=frozenset(),
            name_override_keys=name_override_keys,
            callback_keys=frozenset(),
            allow_callbacks=False,
        )
        if raw is None:
            return None
        raw_terms.append(raw)
        kinds.append(int(kind))
        scope_idx_per_term.append(s_idx)
        if kind == 0:
            n_pen += 1
        else:
            n_rest += 1
        dep_union.update(raw["dep_active_sorted"])

    compiled_list = [_finalize_raw_vm_expr(vm_mod, raw, shared_tbl) for raw in raw_terms]
    n_active = len(active_specs)
    act_to_slot = np.empty(n_active, dtype=np.int32)
    for j in range(n_active):
        sp = active_specs[j]
        pid = getattr(sp, "param_id", None)
        if pid is not None:
            act_to_slot[j] = shared_tbl.base_slot_by_pid.get(int(pid), -1)
        else:
            pname = str(getattr(sp, "name", "") or "")
            if pname and not pname.startswith("__anon_"):
                act_to_slot[j] = shared_tbl.base_slot_by_name_ovr.get(pname, -1)
            else:
                act_to_slot[j] = -1

    for fu in factored_ufns:
        dep_union.update(fu.compiled_expr.dep_active_indices)
        sc_fu = fu.scope_node if fu.scope_node is not None else getattr(doc, "root", None)
        fu.scope_idx = scope_idx_map.get(id(sc_fu) if sc_fu is not None else 0, 0)

    return CompiledProblemTermsBundle(
        programs=[c.program for c in compiled_list],
        term_kinds=np.asarray(kinds, dtype=np.int32),
        res_scalar_specs_per_term=[c.res_scalar_specs for c in compiled_list],
        scope_idx_per_term=scope_idx_per_term,
        unique_scopes=unique_scopes,
        base_prm_specs=tuple(shared_tbl.base_prm_specs),
        n_active=n_active,
        active_to_base_slot=act_to_slot,
        n_pen=n_pen,
        n_rest=n_rest,
        dep_active_union=tuple(sorted(dep_union)),
        factored_ufns=tuple(factored_ufns),
        factored_scalar_keys=frozenset(factored_scalar_keys_set),
    )


def pack_vm_inputs_for_vec(
    compiled: CompiledVmExpr,
    *,
    state: Mapping[Any, Any] | None,
    arr_map: Mapping[str, Any],
    scalar_res_f: Mapping[str, float],
    callbacks: Mapping[str, Any] | None,
) -> tuple[Any, Any, list[Any], list[Any]] | None:
    """Pack runtime NumPy/list buffers for ``_core.vm.eval_batch``."""
    import numpy as np

    n_base = len(compiled.base_prm_specs)
    base_prms = np.empty(n_base, dtype=np.float64)
    pdefs = compiled.base_pdefs
    if state:
        for slot, (pid, pname, allow_nm, init_v, _act_i) in enumerate(compiled.base_prm_specs):
            if pid in state:
                sv = state[pid]
            elif allow_nm and pname in state:
                sv = state[pname]
            else:
                pd = pdefs[slot] if slot < len(pdefs) else None
                base_prms[slot] = float(pd.initial_value) if pd is not None else init_v
                continue
            if isinstance(sv, bool) or not isinstance(sv, (int, float)):
                return None
            base_prms[slot] = float(sv)
    else:
        for slot, (_pid, _pname, _allow_nm, init_v, _act_i) in enumerate(compiled.base_prm_specs):
            pd = pdefs[slot] if slot < len(pdefs) else None
            base_prms[slot] = float(pd.initial_value) if pd is not None else init_v

    n_rs = len(compiled.res_scalar_specs)
    res_scalars = np.empty(n_rs, dtype=np.float64)
    for i, (_kind, key) in enumerate(compiled.res_scalar_specs):
        if key in scalar_res_f:
            res_scalars[i] = scalar_res_f[key]
        elif state is not None and key in state:
            sv = state[key]
            if isinstance(sv, bool) or not isinstance(sv, (int, float)):
                return None
            res_scalars[i] = float(sv)
        else:
            return None

    res_arrays = [np.ascontiguousarray(arr_map[key], dtype=np.float64) for _kind, key in compiled.res_array_specs]
    cb_objs = [callbacks[nm] for nm in compiled.cb_names] if compiled.cb_names and callbacks else []
    if len(cb_objs) != len(compiled.cb_names):
        return None
    return base_prms, res_scalars, res_arrays, cb_objs


def eval_expr_vectorized_native(
    expr: Any,
    doc: Any,
    *,
    scope_node: Any,
    state: Mapping[Any, Any] | None,
    arr_map: Mapping[str, Any],
    vec_len: int,
    scalar_res_f: Mapping[str, float],
    callbacks: Mapping[str, Any] | None,
) -> Any | None:
    """Attempt native ``_core.vm.eval_batch`` evaluation for ``eval_expr_vectorized``."""
    vm_mod = get_native_vm()
    if vm_mod is None or doc is None:
        return None

    import numpy as np

    eff_scope = scope_node if scope_node is not None else getattr(doc, "root", None)
    fns = getattr(doc, "functions", None) or {}
    fast_cache: dict[Any, Any] | None = getattr(doc, "_vec_vm_fast_cache", None)
    if fast_cache is None:
        try:
            fast_cache = VmCacheDict()
            setattr(doc, "_vec_vm_fast_cache", fast_cache)
            register_vm_cache_dict(fast_cache)
        except Exception:
            fast_cache = None

    cb_keys_view = callbacks.keys() if callbacks else ()
    _l1_k = (id(expr), id(eff_scope) if eff_scope is not None else 0)
    compiled: CompiledVmExpr | None = None
    _cache_hit = False
    _arr_kv = arr_map.keys()
    _sres_kv = scalar_res_f.keys()
    if fast_cache is not None:
        entry = fast_cache.get(_l1_k)
        if entry is not None and isinstance(entry, tuple):
            c_comp, c_expr, c_scope, c_fns, c_arr_fs, c_sres_fs, c_st_fs, c_cb_fs, c_st_all_fs = entry
            if (
                c_expr is expr
                and c_scope is eff_scope
                and c_arr_fs == _arr_kv
                and c_sres_fs == _sres_kv
                and (not callbacks and not c_cb_fs or (callbacks and c_cb_fs == cb_keys_view))
                and (not fns and not c_fns or (len(fns) == len(c_fns) and all(fns.get(k) is v for k, v in c_fns)))
            ):
                if not state and not c_st_fs:
                    compiled = c_comp
                    _cache_hit = True
                elif state:
                    if c_st_all_fs is not None and state.keys() == c_st_all_fs:
                        compiled = c_comp
                        _cache_hit = True
                    else:
                        cur_st_fs = frozenset(
                            k for k, v in state.items()
                            if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)
                        )
                        if cur_st_fs == c_st_fs:
                            compiled = c_comp
                            _cache_hit = True
        if not _cache_hit:
            fkey = (
                id(expr),
                id(eff_scope) if eff_scope is not None else 0,
                frozenset(_arr_kv),
                frozenset(_sres_kv),
            )
            bucket = fast_cache.get(fkey)
            if isinstance(bucket, list):
                _cur_st_fs_v = None
                for entry2 in bucket:
                    c_comp, c_expr, c_scope, c_fns, c_arr_fs, c_sres_fs, c_st_fs, c_cb_fs, c_st_all_fs = entry2
                    if (
                        c_expr is expr
                        and c_scope is eff_scope
                        and c_arr_fs == _arr_kv
                        and c_sres_fs == _sres_kv
                        and (not callbacks and not c_cb_fs or (callbacks and c_cb_fs == cb_keys_view))
                        and (not fns and not c_fns or (len(fns) == len(c_fns) and all(fns.get(k) is v for k, v in c_fns)))
                    ):
                        if not state and not c_st_fs:
                            compiled = c_comp
                            _cache_hit = True
                        elif state:
                            if c_st_all_fs is not None and state.keys() == c_st_all_fs:
                                compiled = c_comp
                                _cache_hit = True
                            else:
                                if _cur_st_fs_v is None:
                                    _cur_st_fs_v = frozenset(
                                        k for k, v in state.items()
                                        if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)
                                    )
                                if _cur_st_fs_v == c_st_fs:
                                    compiled = c_comp
                                    _cache_hit = True
                        if _cache_hit:
                            fast_cache[_l1_k] = entry2
                            break
    else:
        fkey = (
            id(expr),
            id(eff_scope) if eff_scope is not None else 0,
            frozenset(_arr_kv),
            frozenset(_sres_kv),
        )

    if not _cache_hit:
        state_str_keys: frozenset[str] = (
            frozenset(
                k for k, v in state.items()
                if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)
            )
            if state
            else frozenset()
        )
        all_num_st = bool(state) and all(
            (not isinstance(k, str)) or (isinstance(v, (int, float)) and not isinstance(v, bool))
            for k, v in state.items()
        )
        arr_fs = frozenset(_arr_kv)
        sres_fs = frozenset(_sres_kv)
        cb_fs = frozenset(callbacks.keys()) if callbacks else frozenset()
        compiled = compile_expr_to_vm(
            expr,
            doc,
            scope_node=scope_node,
            mode="vec",
            array_keys=arr_fs,
            scalar_res_keys=sres_fs,
            state_str_keys=state_str_keys,
            callback_keys=cb_fs,
            allow_callbacks=True,
        )
        if fast_cache is not None and len(fast_cache) < 16384:
            fns_snap = tuple((k, v) for k, v in fns.items()) if fns else ()
            st_all_snap = frozenset(state.keys()) if all_num_st and state is not None else None
            _new_ent = (
                compiled,
                expr,
                eff_scope,
                fns_snap,
                arr_fs,
                sres_fs,
                state_str_keys,
                cb_fs,
                st_all_snap,
            )
            _existing_b = fast_cache.get(fkey)
            if isinstance(_existing_b, list):
                if len(_existing_b) >= 4:
                    _existing_b.pop(0)
                _existing_b.append(_new_ent)
            else:
                fast_cache[fkey] = [_new_ent]
            fast_cache[_l1_k] = _new_ent
    if compiled is None:
        return None

    packed = pack_vm_inputs_for_vec(
        compiled,
        state=state,
        arr_map=arr_map,
        scalar_res_f=scalar_res_f,
        callbacks=callbacks,
    )
    if packed is None:
        return None
    base_prms, res_scalars, res_arrays, cb_objs = packed
    out = np.empty(vec_len, dtype=np.float64)
    ok = vm_mod.eval_batch(
        compiled.program,
        base_prms,
        res_scalars,
        res_arrays,
        vec_len,
        out,
        cb_objs,
    )
    if not ok:
        return None
    return out
