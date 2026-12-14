"""Shared lazy native-bridge helpers for ``crystra.modules``."""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Any, Callable, Mapping
import weakref

import numpy as np

# RPN opcodes matching src/crystra/_native/src/domain_kernels.cpp (enum RpnOp)
_OP_PUSH_CONST = 0
_OP_PUSH_R = 1
_OP_PUSH_RI = 2
_OP_NEG = 3
_OP_NOT = 4
_OP_ADD = 5
_OP_SUB = 6
_OP_MUL = 7
_OP_DIV = 8
_OP_POW = 9
_OP_MOD = 10
_OP_LT = 11
_OP_LE = 12
_OP_GT = 13
_OP_GE = 14
_OP_EQ = 15
_OP_NE = 16
_OP_ABS = 17
_OP_SIGN = 18
_OP_SQRT = 19
_OP_EXP = 20
_OP_LN = 21
_OP_LOG10 = 22
_OP_SIN = 23
_OP_COS = 24
_OP_TAN = 25
_OP_SINH = 26
_OP_COSH = 27
_OP_TANH = 28
_OP_ASIN = 29
_OP_ACOS = 30
_OP_ATAN = 31
_OP_ATAN2 = 32
_OP_FLOOR = 33
_OP_CEIL = 34
_OP_ROUND = 35
_OP_INT = 36
_OP_MIN = 37
_OP_MAX = 38
_OP_ERF_APPROX = 39
_OP_ERFC_APPROX = 40
_OP_JMP_IF_FALSE = 41
_OP_JMP = 42
_OP_DUP_JMP_IF_FALSE = 43
_OP_DUP_JMP_IF_TRUE = 44
_OP_TO_BOOL = 45
_OP_LOAD_LOC = 46
_OP_STORE_LOC = 47

_UNARY_FN_OPS: dict[str, int] = {
    "Abs": _OP_ABS,
    "Sign": _OP_SIGN,
    "Sqrt": _OP_SQRT,
    "Exp": _OP_EXP,
    "Ln": _OP_LN,
    "Log": _OP_LOG10,
    "Log10": _OP_LOG10,
    "Sin": _OP_SIN,
    "Cos": _OP_COS,
    "Tan": _OP_TAN,
    "Sinh": _OP_SINH,
    "Cosh": _OP_COSH,
    "Tanh": _OP_TANH,
    "ArcSin": _OP_ASIN,
    "Asin": _OP_ASIN,
    "ArcCos": _OP_ACOS,
    "Acos": _OP_ACOS,
    "ArcTan": _OP_ATAN,
    "Atan": _OP_ATAN,
    "Floor": _OP_FLOOR,
    "Ceil": _OP_CEIL,
    "Round": _OP_ROUND,
    "Int": _OP_INT,
    "Erf_Approx": _OP_ERF_APPROX,
    "Erfc_Approx": _OP_ERFC_APPROX,
}

_BINARY_OPS: dict[str, int] = {
    "+": _OP_ADD,
    "-": _OP_SUB,
    "*": _OP_MUL,
    "/": _OP_DIV,
    "^": _OP_POW,
    "%": _OP_MOD,
    "<": _OP_LT,
    "<=": _OP_LE,
    ">": _OP_GT,
    ">=": _OP_GE,
    "==": _OP_EQ,
    "!=": _OP_NE,
}

_RPN_CACHE_MAX = 512
_RPN_CACHE_LOCK = threading.RLock()
_MISSING = object()
_RPN_CACHE: OrderedDict[
    int,
    tuple[
        Callable[[], Any],
        tuple[tuple[str, Any, Any, tuple[str, ...]], ...],
        tuple[np.ndarray, np.ndarray, tuple[str, ...]] | None,
    ],
] = OrderedDict()


def _snapshot_doc_functions(
    fns: Mapping[str, Any],
) -> tuple[tuple[str, Any, Any, tuple[str, ...]], ...]:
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
        with _RPN_CACHE_LOCK:
            entry = _RPN_CACHE.get(expr_id)
            if entry is not None and entry[0] is dead_ref:
                _RPN_CACHE.pop(expr_id, None)

    return _evict


def get_native_domain() -> Any:
    """Return ``crystra._native.get_core().domain`` if enabled/available, else ``None``."""
    from crystra._native import get_core

    core = get_core()
    return core.domain if core is not None else None


def compile_repulsion_rpn(
    expr: Any,
    doc_functions: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]] | None:
    """Compile a repulsion AST expression into ``(opcodes_i32, lit_consts_f64, ext_names)``.

    Returns ``None`` if the AST uses unsupported dynamic constructs (e.g. ``Get``,
    ``Rand``, ``Break``, ``IfBlockStmt``, loops, recursion, or scoped overrides).
    """
    fns = doc_functions or {}
    expr_id = id(expr)
    with _RPN_CACHE_LOCK:
        cached = _RPN_CACHE.get(expr_id)
        if cached is not None:
            ref, fns_snap, cached_res = cached
            if ref() is expr and _doc_functions_match(fns, fns_snap):
                _RPN_CACHE.move_to_end(expr_id)
                return cached_res

    from crystra.inp.ast_nodes import (
        BinaryOpNode,
        CallNode,
        ConstantNode,
        LiteralNode,
        ScopedExprNode,
        UnaryOpNode,
        VarNode,
    )
    from crystra.inp.expr import (
        AssignNode,
        BlockExprNode,
        DefStmt,
        ReturnStmt,
    )

    insts: list[tuple[int, int]] = []
    lit_consts: list[float] = []
    lit_map: dict[float, int] = {}
    ext_names: list[str] = []
    ext_map: dict[str, int] = {}
    # Placeholder index encoding for external vars: encode as -(ext_idx + 1) during emit, resolve after
    compiling_fns: set[str] = set()
    next_loc_slot = [0]

    def _emit(op: int, arg: int = 0) -> int:
        pc = len(insts)
        insts.append((op, arg))
        return pc

    def _add_lit(v: float) -> int:
        if v == 0.0:
            # Distinguish +0.0/-0.0 cleanly as 0.0
            v = 0.0
        idx = lit_map.get(v)
        if idx is None:
            idx = len(lit_consts)
            lit_consts.append(v)
            lit_map[v] = idx
        return idx

    def _add_ext(name: str) -> int:
        idx = ext_map.get(name)
        if idx is None:
            idx = len(ext_names)
            ext_names.append(name)
            ext_map[name] = idx
        return -(idx + 1)

    def _alloc_loc() -> int:
        slot = next_loc_slot[0]
        if slot >= 128:
            return -1
        next_loc_slot[0] = slot + 1
        return slot

    def _compile_node(node: Any, loc_map: dict[str, int]) -> bool:
        if isinstance(node, LiteralNode):
            val = node.value
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return False
            fval = float(val)
            _emit(_OP_PUSH_CONST, _add_lit(fval))
            return True
        if isinstance(node, ConstantNode):
            return _compile_node(node.inner, loc_map)
        if isinstance(node, ScopedExprNode):
            if getattr(node, "scope_node", None) is not None:
                return False
            return _compile_node(node.inner, loc_map)
        if isinstance(node, VarNode):
            nm = node.name
            if nm in loc_map:
                _emit(_OP_LOAD_LOC, loc_map[nm])
                return True
            if nm == "R":
                _emit(_OP_PUSH_R, 0)
                return True
            if nm == "Ri":
                _emit(_OP_PUSH_RI, 0)
                return True
            _emit(_OP_PUSH_CONST, _add_ext(nm))
            return True
        if isinstance(node, UnaryOpNode):
            if not _compile_node(node.operand, loc_map):
                return False
            if node.op == "+":
                return True
            if node.op == "-":
                _emit(_OP_NEG, 0)
                return True
            if node.op == "!":
                _emit(_OP_NOT, 0)
                return True
            return False
        if isinstance(node, BinaryOpNode):
            op = node.op
            if op in ("&&", "||"):
                if not _compile_node(node.left, loc_map):
                    return False
                jmp_op = _OP_DUP_JMP_IF_FALSE if op == "&&" else _OP_DUP_JMP_IF_TRUE
                jpc = _emit(jmp_op, 0)
                if not _compile_node(node.right, loc_map):
                    return False
                _emit(_OP_TO_BOOL, 0)
                insts[jpc] = (jmp_op, len(insts))
                return True
            bin_op = _BINARY_OPS.get(op)
            if bin_op is None:
                return False
            if not _compile_node(node.left, loc_map):
                return False
            if not _compile_node(node.right, loc_map):
                return False
            _emit(bin_op, 0)
            return True
        if isinstance(node, CallNode):
            fn = node.func
            if fn in fns:
                ufn = fns[fn]
                if len(node.args) != len(ufn.params) or fn in compiling_fns:
                    return False
                compiling_fns.add(fn)
                for a in node.args:
                    if not _compile_node(a, loc_map):
                        compiling_fns.discard(fn)
                        return False
                fn_loc: dict[str, int] = {}
                param_slots: list[int] = []
                for pname in ufn.params:
                    sl = _alloc_loc()
                    if sl < 0:
                        compiling_fns.discard(fn)
                        return False
                    fn_loc[pname] = sl
                    param_slots.append(sl)
                for sl in reversed(param_slots):
                    _emit(_OP_STORE_LOC, sl)
                ok = _compile_node(ufn.body, fn_loc)
                compiling_fns.discard(fn)
                return ok
            if fn == "If":
                if len(node.args) != 3:
                    return False
                if not _compile_node(node.args[0], loc_map):
                    return False
                jf = _emit(_OP_JMP_IF_FALSE, 0)
                if not _compile_node(node.args[1], loc_map):
                    return False
                je = _emit(_OP_JMP, 0)
                insts[jf] = (_OP_JMP_IF_FALSE, len(insts))
                if not _compile_node(node.args[2], loc_map):
                    return False
                insts[je] = (_OP_JMP, len(insts))
                return True
            if fn in ("And", "Or"):
                if not node.args:
                    return False
                jmp_op = _OP_DUP_JMP_IF_FALSE if fn == "And" else _OP_DUP_JMP_IF_TRUE
                patches: list[int] = []
                for a in node.args[:-1]:
                    if not _compile_node(a, loc_map):
                        return False
                    patches.append(_emit(jmp_op, 0))
                if not _compile_node(node.args[-1], loc_map):
                    return False
                _emit(_OP_TO_BOOL, 0)
                end_pc = len(insts)
                for p_pc in patches:
                    insts[p_pc] = (jmp_op, end_pc)
                return True
            if fn == "Not":
                if len(node.args) != 1 or not _compile_node(node.args[0], loc_map):
                    return False
                _emit(_OP_NOT, 0)
                return True
            if fn in ("Min", "Max"):
                if not node.args:
                    return False
                if not _compile_node(node.args[0], loc_map):
                    return False
                comb_op = _OP_MIN if fn == "Min" else _OP_MAX
                for a in node.args[1:]:
                    if not _compile_node(a, loc_map):
                        return False
                    _emit(comb_op, 0)
                return True
            if fn in ("Atan2", "ArcTan2", "Pow", "Mod"):
                if len(node.args) != 2:
                    return False
                if not _compile_node(node.args[0], loc_map):
                    return False
                if not _compile_node(node.args[1], loc_map):
                    return False
                op2 = _OP_ATAN2 if fn in ("Atan2", "ArcTan2") else (_OP_POW if fn == "Pow" else _OP_MOD)
                _emit(op2, 0)
                return True
            u_op = _UNARY_FN_OPS.get(fn)
            if u_op is not None:
                if len(node.args) != 1 or not _compile_node(node.args[0], loc_map):
                    return False
                _emit(u_op, 0)
                return True
            return False
        if isinstance(node, BlockExprNode):
            if node.local_functions or not node.stmts:
                return False
            blk_loc = dict(loc_map)
            for idx_st, st in enumerate(node.stmts):
                is_last = idx_st == len(node.stmts) - 1
                if isinstance(st, DefStmt):
                    if not st.declarations:
                        return False
                    last_slot = -1
                    for dname, init_e in st.declarations:
                        if init_e is None or not _compile_node(init_e, blk_loc):
                            return False
                        sl = _alloc_loc()
                        if sl < 0:
                            return False
                        blk_loc[dname] = sl
                        _emit(_OP_STORE_LOC, sl)
                        last_slot = sl
                    if is_last:
                        _emit(_OP_LOAD_LOC, last_slot)
                elif isinstance(st, AssignNode):
                    if st.op != "=" or st.name not in blk_loc:
                        return False
                    if not _compile_node(st.value, blk_loc):
                        return False
                    sl = blk_loc[st.name]
                    _emit(_OP_STORE_LOC, sl)
                    if is_last:
                        _emit(_OP_LOAD_LOC, sl)
                elif isinstance(st, ReturnStmt):
                    if not is_last:
                        return False
                    if st.value is not None:
                        if not _compile_node(st.value, blk_loc):
                            return False
                    else:
                        _emit(_OP_PUSH_CONST, _add_lit(0.0))
                else:
                    if not is_last:
                        return False
                    if not _compile_node(st, blk_loc):
                        return False
            return True
        return False

    res: tuple[np.ndarray, np.ndarray, tuple[str, ...]] | None
    if not _compile_node(expr, {}):
        res = None
    else:
        n_lits = len(lit_consts)
        flat_ops = np.empty(2 * len(insts), dtype=np.int32)
        for pc, (op, arg) in enumerate(insts):
            if op == _OP_PUSH_CONST and arg < 0:
                arg = n_lits + (-arg - 1)
            flat_ops[2 * pc] = op
            flat_ops[2 * pc + 1] = arg
        lit_arr = np.asarray(lit_consts, dtype=np.float64)
        res = (flat_ops, lit_arr, tuple(ext_names))

    fns_snap = _snapshot_doc_functions(fns)
    try:
        expr_ref: Callable[[], Any] = weakref.ref(expr, _make_expr_evict_cb(expr_id))
    except TypeError:
        expr_ref = lambda _e=expr: _e  # noqa: E731

    with _RPN_CACHE_LOCK:
        if expr_id not in _RPN_CACHE:
            while len(_RPN_CACHE) >= _RPN_CACHE_MAX:
                _RPN_CACHE.popitem(last=False)
        _RPN_CACHE[expr_id] = (expr_ref, fns_snap, res)
        _RPN_CACHE.move_to_end(expr_id)
    return res
