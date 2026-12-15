"""Rigid-body kinematics, analytical tangent-linear Jacobians, and ESD propagation."""

from __future__ import annotations

from dataclasses import dataclass
import fnmatch
import math
from typing import Any, Mapping, Sequence

import numpy as np

_EMPTY_GRAD = np.zeros(0, dtype=np.float64)
_EMPTY_JAC3 = np.zeros((3, 0), dtype=np.float64)


def _get_native_domain() -> Any | None:
    try:
        from crystra.modules._native_bridge import get_native_domain

        return get_native_domain()
    except Exception:
        return None


def _expr_uses_rigid_point_lookup(
    expr: ExprNode,
    doc: InpDocument | None = None,
    scope_node: AstNode | None = None,
) -> bool:
    """Return True if `expr` references dynamic rigid point callbacks (`Point`, `Find_Child`, `Get`)."""
    stack: list[tuple[Any, Any]] = [(expr, scope_node)]
    seen: set[int] = set()
    _skip_fields = frozenset({"scope_node", "parent", "owner_node", "children"})
    while stack:
        node, cur_sc = stack.pop()
        nid = id(node)
        if nid in seen:
            continue
        seen.add(nid)
        if isinstance(node, CallNode):
            nm = str(getattr(node, "func", "") or "").lower()
            if nm in ("point", "find_child", "get"):
                return True
        if isinstance(node, VarNode) and doc is not None:
            vname = str(getattr(node, "name", "") or "")
            if vname == "point_for_sites":
                return True
            if vname:
                try:
                    pdef = doc._lookup_param_in_scope(vname, cur_sc)
                except Exception:
                    pdef = None
                if pdef is not None and pdef.expr is not None:
                    p_sc = pdef.scope_node if pdef.scope_node is not None else cur_sc
                    stack.append((pdef.expr, p_sc))
        if hasattr(node, "__dataclass_fields__"):
            next_sc = getattr(node, "scope_node", None)
            eff_sc = next_sc if next_sc is not None else cur_sc
            for fname in node.__dataclass_fields__:
                if fname in _skip_fields:
                    continue
                val = getattr(node, fname)
                if isinstance(val, (list, tuple)):
                    for item in val:
                        stack.append((item, eff_sc))
                elif hasattr(val, "__dataclass_fields__"):
                    stack.append((val, eff_sc))
    try:
        if "point_for_sites" in expr.referenced_vars():
            return True
    except Exception:
        return True
    return False


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array(
        (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ),
        dtype=np.float64,
    )


def _cross_jac_pair(j_a: np.ndarray, b: np.ndarray, a: np.ndarray, j_b: np.ndarray) -> np.ndarray:
    out = np.empty((3, j_a.shape[1]), dtype=np.float64)
    out[0] = (j_a[1] * b[2] - j_a[2] * b[1]) + (a[1] * j_b[2] - a[2] * j_b[1])
    out[1] = (j_a[2] * b[0] - j_a[0] * b[2]) + (a[2] * j_b[0] - a[0] * j_b[2])
    out[2] = (j_a[0] * b[1] - j_a[1] * b[0]) + (a[0] * j_b[1] - a[1] * j_b[0])
    return out

from crystra.crystal.hkl import UnitCell
from crystra.crystal.symmetry import SpaceGroup
from crystra.data.registry import DataRegistry, get_default_registry
from crystra.inp.ast_nodes import (
    AstNode,
    DirectiveNode,
    InpDocument,
    ParamDef,
    RigidNode,
    SiteNode,
    StrNode,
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
    UserFunction,
    VarNode,
)
from crystra.inp.parser import parse_inp
from crystra.inp.preprocessor import preprocess_inp
from crystra.solver.problem import (
    _LIVE_RESERVED_GET_KEYS,
    ActiveParamSpec,
    SolverError,
    build_scoped_eval_context,
)


class RigidBodyError(SolverError):
    """Base error for invalid rigid-body definitions or evaluation."""


class RigidBodyCollinearError(RigidBodyError):
    """Raised when Z-matrix reference atoms are collinear or coincident."""


_CELL_KEYS: tuple[str, ...] = ("a", "b", "c", "al", "be", "ga")
_CART_AXES: tuple[str, ...] = ("x", "y", "z")
_FRAC_AXES: tuple[str, ...] = ("a", "b", "c")


@dataclass(frozen=True)
class RigidParamSlot:
    """Single scalar parameter or expression bound to a rigid-body component."""

    expr: ExprNode | None
    param_def: ParamDef | None
    constant: float = 0.0
    param_key: int | str | None = None

    @classmethod
    def from_value(cls, val: Any) -> RigidParamSlot:
        if isinstance(val, RigidParamSlot):
            return val
        if isinstance(val, ParamDef):
            key: int | str | None = val.id if val.id is not None else val.name
            return cls(
                expr=val.expr,
                param_def=val,
                constant=float(val.initial_value),
                param_key=key,
            )
        if isinstance(val, ExprNode):
            return cls(expr=val, param_def=None, constant=0.0, param_key=None)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return cls(expr=None, param_def=None, constant=float(val), param_key=None)
        raise RigidBodyError(f"Unsupported rigid-body parameter value: {val!r}")


@dataclass(frozen=True)
class RigidPointSpec:
    """`point_for_site` operation placing/updating a named Cartesian or fractional point."""

    site_name: str
    u_cart: tuple[RigidParamSlot | None, RigidParamSlot | None, RigidParamSlot | None] = (
        None,
        None,
        None,
    )
    u_frac: tuple[RigidParamSlot | None, RigidParamSlot | None, RigidParamSlot | None] = (
        None,
        None,
        None,
    )
    in_fc: bool | None = None
    source_line: int | None = None


@dataclass(frozen=True)
class RigidZMatrixSpec:
    """`z_matrix` operation with 0, 1, 2, or 3 reference points."""

    site_name: str
    refs: tuple[tuple[str, RigidParamSlot], ...] = ()
    source_line: int | None = None


@dataclass(frozen=True)
class RigidRotateSpec:
    """`rotate` operation implementing active right-hand Rodrigues rotation."""

    angle: RigidParamSlot
    q_cart: tuple[RigidParamSlot | None, RigidParamSlot | None, RigidParamSlot | None] = (
        None,
        None,
        None,
    )
    q_frac: tuple[RigidParamSlot | None, RigidParamSlot | None, RigidParamSlot | None] = (
        None,
        None,
        None,
    )
    operate_on_points: tuple[str, ...] | None = None
    skip_site_check: bool = False
    in_fc: bool | None = None
    source_line: int | None = None


@dataclass(frozen=True)
class RigidTranslateSpec:
    """`translate` operation shifting selected points."""

    t_cart: tuple[RigidParamSlot | None, RigidParamSlot | None, RigidParamSlot | None] = (
        None,
        None,
        None,
    )
    t_frac: tuple[RigidParamSlot | None, RigidParamSlot | None, RigidParamSlot | None] = (
        None,
        None,
        None,
    )
    operate_on_points: tuple[str, ...] | None = None
    skip_site_check: bool = False
    in_fc: bool | None = None
    start_values_from_site: str | None = None
    rand_xyz: RigidParamSlot | None = None
    source_line: int | None = None


RigidOp = RigidPointSpec | RigidZMatrixSpec | RigidRotateSpec | RigidTranslateSpec


@dataclass(frozen=True)
class RigidBodyEvalResult:
    """Evaluated fractional & Cartesian coordinates plus optional analytical Jacobians."""

    site_names: tuple[str, ...]
    frac_coords: np.ndarray
    cart_coords: np.ndarray
    jacobian_frac: np.ndarray | None
    jacobian_cart: np.ndarray | None
    param_keys: tuple[int | str, ...]

    def site_dict(self) -> dict[str, np.ndarray]:
        return {name: self.frac_coords[i] for i, name in enumerate(self.site_names)}

    def site_jacobians(self) -> dict[str, np.ndarray]:
        if self.jacobian_frac is None:
            return {}
        return {
            name: self.jacobian_frac[3 * i : 3 * (i + 1), :]
            for i, name in enumerate(self.site_names)
        }


def _parse_operate_on_points(raw: Any) -> tuple[str, ...] | None:
    if raw is None:
        return None
    tokens: list[str] = []
    if isinstance(raw, str):
        tokens.extend(raw.split())
    elif isinstance(raw, Sequence):
        for item in raw:
            if isinstance(item, str):
                tokens.extend(item.split())
            else:
                tokens.append(str(item))
    else:
        tokens.extend(str(raw).split())
    return tuple(tok for tok in tokens if tok)


def _extract_in_fc_flag(attrs: Mapping[str, Any]) -> bool | None:
    has_fc = bool(attrs.get("in_FC"))
    has_cart = bool(attrs.get("in_cartesian"))
    if has_fc and not has_cart:
        return True
    if has_cart and not has_fc:
        return False
    return None


def _read_vec_slots(
    node: AstNode,
    prefix: str,
    axes: tuple[str, str, str],
) -> tuple[RigidParamSlot | None, RigidParamSlot | None, RigidParamSlot | None]:
    out: list[RigidParamSlot | None] = []
    for ax in axes:
        key = f"{prefix}{ax}"
        val = node.node_params.get(key)
        if val is None and key in node.attrs:
            val = node.attrs[key]
        out.append(RigidParamSlot.from_value(val) if val is not None else None)
    return (out[0], out[1], out[2])


def _slot_from_attr(node: AstNode, key: str) -> RigidParamSlot | None:
    val = node.node_params.get(key)
    if val is None and key in node.attrs:
        val = node.attrs[key]
    if val is None or isinstance(val, bool):
        return None
    return RigidParamSlot.from_value(val)


def _eval_scalar_raw(val: Any, ctx: EvalContext | None) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, ParamDef):
        if val.expr is not None and ctx is not None:
            return float(val.expr.eval_float(ctx))
        return float(val.initial_value)
    if isinstance(val, ExprNode):
        if ctx is None:
            return float(val.eval_float(EvalContext()))
        return float(val.eval_float(ctx))
    raise RigidBodyError(f"Cannot evaluate scalar value {val!r}")


def _coerce_space_group(sg_or_sym: Any) -> SpaceGroup | None:
    if sg_or_sym is None:
        return None
    if isinstance(sg_or_sym, SpaceGroup):
        return sg_or_sym
    if isinstance(sg_or_sym, StrNode):
        raw = sg_or_sym.space_group
        if raw is None:
            raw = sg_or_sym.attrs.get("space_group")
        if raw is None:
            return None
        if isinstance(raw, SpaceGroup):
            return raw
        sym = str(raw).strip()
        return SpaceGroup.from_symbol(sym) if sym else None
    sym = str(sg_or_sym).strip()
    return SpaceGroup.from_symbol(sym) if sym else None


def _extract_cell_from_str(
    str_node: StrNode,
    eval_ctx: EvalContext | None,
) -> tuple[UnitCell, dict[str, ParamDef]]:
    cell_defs: dict[str, ParamDef] = {}
    cell_vals: dict[str, float] = {}
    for k in _CELL_KEYS:
        pdef = str_node.node_params.get(k)
        if isinstance(pdef, ParamDef):
            cell_defs[k] = pdef
            cell_vals[k] = _eval_scalar_raw(pdef, eval_ctx)
        elif k in str_node.attrs:
            attr_v = str_node.attrs[k]
            if isinstance(attr_v, ParamDef):
                cell_defs[k] = attr_v
            cell_vals[k] = _eval_scalar_raw(attr_v, eval_ctx)

    if "a" not in cell_vals:
        raise RigidBodyError("StrNode is missing unit-cell parameter 'a'")

    sg = _coerce_space_group(str_node)
    if sg is not None:
        uc = UnitCell.from_space_group(sg, cell_vals, use_system_angles=True)
    else:
        uc = UnitCell(
            a=cell_vals["a"],
            b=cell_vals.get("b", cell_vals["a"]),
            c=cell_vals.get("c", cell_vals["a"]),
            al=cell_vals.get("al", 90.0),
            be=cell_vals.get("be", 90.0),
            ga=cell_vals.get("ga", 90.0),
        )
    return uc, cell_defs


def _coerce_unit_cell(
    cell: UnitCell | StrNode | Sequence[float],
    eval_ctx: EvalContext | None,
) -> tuple[UnitCell, dict[str, ParamDef]]:
    if isinstance(cell, UnitCell):
        return cell, {}
    if isinstance(cell, StrNode):
        return _extract_cell_from_str(cell, eval_ctx)
    if isinstance(cell, Sequence) and not isinstance(cell, (str, bytes)):
        vals = [float(v) for v in cell]
        if len(vals) == 3:
            return UnitCell(vals[0], vals[1], vals[2]), {}
        if len(vals) == 6:
            return UnitCell(*vals), {}
        raise RigidBodyError(f"Expected 3 or 6 unit-cell parameters, got {len(vals)}")
    raise RigidBodyError(f"Unsupported cell specification: {cell!r}")


def _extract_site_initial_xyz(
    site_nodes: Sequence[SiteNode],
    eval_ctx: EvalContext | None,
) -> dict[str, tuple[float, float, float]]:
    out: dict[str, tuple[float, float, float]] = {}
    for sn in site_nodes:
        coords: list[float] = []
        for ax in _CART_AXES:
            p = sn.node_params.get(ax)
            if isinstance(p, ParamDef):
                coords.append(float(p.initial_value))
            elif ax in sn.attrs:
                coords.append(_eval_scalar_raw(sn.attrs[ax], eval_ctx))
            else:
                coords.append(0.0)
        out[sn.site_name] = (coords[0], coords[1], coords[2])
    return out


def _select_points(
    defined_order: Sequence[str],
    patterns: tuple[str, ...] | None,
    *,
    skip_site_check: bool,
    known_points: set[str],
) -> list[str]:
    if patterns is None:
        return list(defined_order)
    if not patterns:
        return []
    positives = [t for t in patterns if not t.startswith("!")]
    negatives = [t[1:] for t in patterns if t.startswith("!") and len(t) > 1]

    if not skip_site_check:
        for pat in positives:
            if not any(ch in pat for ch in "*?[") and pat not in known_points:
                raise RigidBodyError(f"Cannot find point {pat!r} in operate_on_points")

    if not positives:
        return [
            nm
            for nm in defined_order
            if not any(fnmatch.fnmatchcase(nm, neg) for neg in negatives)
        ]

    return [
        nm
        for nm in defined_order
        if any(fnmatch.fnmatchcase(nm, pos) for pos in positives)
        and not any(fnmatch.fnmatchcase(nm, neg) for neg in negatives)
    ]


def _extract_str_or_ident(node: ExprNode, ctx: EvalContext) -> str:
    if isinstance(node, LiteralNode) and isinstance(node.value, str):
        return node.value
    if isinstance(node, VarNode):
        found, lval = ctx.lookup_local(node.name)
        if found and isinstance(lval, str):
            return lval
        return node.name
    val = node.eval(ctx)
    if isinstance(val, str):
        return val
    raise RigidBodyError(f"Expected point/field identifier, got {val!r}")


def _normalize_user_function(
    ufn: UserFunction,
    bound_locals: frozenset[str] = frozenset(),
) -> UserFunction:
    new_body = _normalize_point_calls(ufn.body, bound_locals | frozenset(ufn.params))
    if new_body is ufn.body:
        return ufn
    return UserFunction(
        ufn.name,
        list(ufn.params),
        new_body,
        noinline=ufn.noinline,
        source_file=ufn.source_file,
        source_line=ufn.source_line,
    )


def _normalize_functions_dict(functions: Mapping[str, UserFunction]) -> dict[str, UserFunction]:
    if not functions:
        return {}
    return {fname: _normalize_user_function(ufn) for fname, ufn in functions.items()}


_NORM_EXPR_CACHE: dict[int, tuple[ExprNode, ExprNode, bool]] = {}


def _expr_mentions_point(node: ExprNode) -> bool:
    if isinstance(node, LiteralNode):
        return False
    if isinstance(node, VarNode):
        return node.name.lower() == "point_for_sites"
    if isinstance(node, UnaryOpNode):
        return _expr_mentions_point(node.operand)
    if isinstance(node, BinaryOpNode):
        return _expr_mentions_point(node.left) or _expr_mentions_point(node.right)
    if isinstance(node, (ConstantNode, ScopedExprNode)):
        return _expr_mentions_point(node.inner)
    if isinstance(node, (AssignNode, ReturnStmt)):
        return _expr_mentions_point(node.value)
    if isinstance(node, CallNode):
        if node.func.lower() in ("point", "point_current_value", "find_child"):
            return True
        return any(_expr_mentions_point(a) for a in node.args)
    return True


def _normalize_point_calls(
    node: ExprNode,
    bound_locals: frozenset[str] = frozenset(),
) -> ExprNode:
    """Normalize unquoted `Point(site, comp)` `VarNode` args to `LiteralNode`s across all AST containers."""
    if isinstance(node, (LiteralNode, VarNode)):
        return node
    if isinstance(node, UnaryOpNode):
        sub = _normalize_point_calls(node.operand, bound_locals)
        if sub is node.operand:
            return node
        return UnaryOpNode(
            node.op,
            sub,
            node.source_file,
            node.source_line,
            bang_candidate_name=node.bang_candidate_name,
        )
    if isinstance(node, BinaryOpNode):
        nl = _normalize_point_calls(node.left, bound_locals)
        nr = _normalize_point_calls(node.right, bound_locals)
        if nl is node.left and nr is node.right:
            return node
        return BinaryOpNode(node.op, nl, nr, node.source_file, node.source_line)
    if isinstance(node, ConstantNode):
        ni = _normalize_point_calls(node.inner, bound_locals)
        if ni is node.inner:
            return node
        return ConstantNode(ni, node.source_file, node.source_line)
    if isinstance(node, ScopedExprNode):
        ni = _normalize_point_calls(node.inner, bound_locals)
        if ni is node.inner:
            return node
        return ScopedExprNode(ni, node.scope_node, node.source_file, node.source_line)
    if isinstance(node, AssignNode):
        nv = _normalize_point_calls(node.value, bound_locals)
        if nv is node.value:
            return node
        return AssignNode(node.name, node.op, nv, node.source_file, node.source_line)
    if isinstance(node, ReturnStmt):
        nv = _normalize_point_calls(node.value, bound_locals)
        if nv is node.value:
            return node
        return ReturnStmt(nv, node.source_file, node.source_line)
    if isinstance(node, DefStmt):
        cur_bound = set(bound_locals)
        new_decls: list[tuple[str, ExprNode | None]] = []
        changed = False
        for dname, init in node.declarations:
            if init is not None:
                ninit = _normalize_point_calls(init, frozenset(cur_bound))
                if ninit is not init:
                    changed = True
            else:
                ninit = None
            new_decls.append((dname, ninit))
            cur_bound.add(dname)
        if not changed:
            return node
        return DefStmt(new_decls, node.source_file, node.source_line)
    if isinstance(node, LocalFnStmt):
        nufn = _normalize_user_function(node.fn_def, bound_locals)
        if nufn is node.fn_def:
            return node
        return LocalFnStmt(nufn, node.source_file, node.source_line)
    if isinstance(node, IfBlockStmt):
        def _norm_seq(stmts: list[ExprNode], base_bound: frozenset[str]) -> tuple[list[ExprNode], bool]:
            cur_b = set(base_bound)
            out_stmts: list[ExprNode] = []
            seq_changed = False
            for st in stmts:
                nst = _normalize_point_calls(st, frozenset(cur_b))
                if nst is not st:
                    seq_changed = True
                out_stmts.append(nst)
                if isinstance(st, DefStmt):
                    for dname, _ in st.declarations:
                        cur_b.add(dname)
                elif isinstance(st, AssignNode) and st.op == "=":
                    cur_b.add(st.name)
            return out_stmts, seq_changed

        changed = False
        new_branches: list[tuple[ExprNode, list[ExprNode]]] = []
        for cond, bstmts in node.branches:
            ncond = _normalize_point_calls(cond, bound_locals)
            nbstmts, b_chg = _norm_seq(bstmts, bound_locals)
            if ncond is not cond or b_chg:
                changed = True
            new_branches.append((ncond, nbstmts))
        new_else, e_chg = _norm_seq(node.else_stmts, bound_locals)
        if e_chg:
            changed = True
        if not changed:
            return node
        return IfBlockStmt(new_branches, new_else, node.source_file, node.source_line)
    if isinstance(node, BlockExprNode):
        cur_b = set(bound_locals)
        new_stmts: list[ExprNode] = []
        new_local_fns: dict[str, UserFunction] = {}
        changed = False
        for st in node.stmts:
            nst = _normalize_point_calls(st, frozenset(cur_b))
            if nst is not st:
                changed = True
            new_stmts.append(nst)
            if isinstance(nst, LocalFnStmt):
                new_local_fns[nst.fn_def.name] = nst.fn_def
            if isinstance(st, DefStmt):
                for dname, _ in st.declarations:
                    cur_b.add(dname)
            elif isinstance(st, AssignNode) and st.op == "=":
                cur_b.add(st.name)
        for fname, ufn in node.local_functions.items():
            if fname not in new_local_fns:
                nufn = _normalize_user_function(ufn, bound_locals)
                if nufn is not ufn:
                    changed = True
                new_local_fns[fname] = nufn
        if not changed:
            return node
        return BlockExprNode(
            new_stmts,
            new_local_fns,
            node.source_file,
            node.source_line,
            is_function_body=node.is_function_body,
        )
    if isinstance(node, CallNode):
        fn = node.func
        if fn == "Point" and len(node.args) == 2:
            new_args: list[ExprNode] = []
            changed = False
            for a in node.args:
                if isinstance(a, VarNode) and a.name not in bound_locals:
                    new_args.append(LiteralNode(a.name, a.source_file, a.source_line))
                    changed = True
                else:
                    na = _normalize_point_calls(a, bound_locals)
                    if na is not a:
                        changed = True
                    new_args.append(na)
            if not changed:
                return node
            return CallNode(fn, new_args, node.source_file, node.source_line, node.is_percent_concat)
        if fn == "Sum" and len(node.args) == 4:
            body_expr, init_node, cond_node, step_node = node.args
            n_init = _normalize_point_calls(init_node, bound_locals)
            loop_bound = (
                bound_locals | {init_node.name}
                if isinstance(init_node, AssignNode)
                else bound_locals
            )
            n_body = _normalize_point_calls(body_expr, loop_bound)
            n_cond = _normalize_point_calls(cond_node, loop_bound)
            n_step = _normalize_point_calls(step_node, loop_bound)
            if n_body is body_expr and n_init is init_node and n_cond is cond_node and n_step is step_node:
                return node
            return CallNode(
                fn,
                [n_body, n_init, n_cond, n_step],
                node.source_file,
                node.source_line,
                node.is_percent_concat,
            )
        if fn == "For" and len(node.args) >= 3:
            init_node, cond_node, step_node = node.args[0], node.args[1], node.args[2]
            body_nodes = node.args[3:]
            n_init = _normalize_point_calls(init_node, bound_locals)
            loop_bound_s = set(bound_locals)
            if isinstance(init_node, AssignNode):
                loop_bound_s.add(init_node.name)
            l_frozen = frozenset(loop_bound_s)
            n_cond = _normalize_point_calls(cond_node, l_frozen)
            n_step = _normalize_point_calls(step_node, l_frozen)
            n_bodies: list[ExprNode] = []
            changed = (
                n_init is not init_node
                or n_cond is not cond_node
                or n_step is not step_node
            )
            cur_b = set(loop_bound_s)
            for b in body_nodes:
                nb = _normalize_point_calls(b, frozenset(cur_b))
                if nb is not b:
                    changed = True
                n_bodies.append(nb)
                if isinstance(b, DefStmt):
                    for dname, _ in b.declarations:
                        cur_b.add(dname)
                elif isinstance(b, AssignNode) and b.op == "=":
                    cur_b.add(b.name)
            if not changed:
                return node
            return CallNode(
                fn,
                [n_init, n_cond, n_step, *n_bodies],
                node.source_file,
                node.source_line,
                node.is_percent_concat,
            )
        new_args = []
        changed = False
        for a in node.args:
            na = _normalize_point_calls(a, bound_locals)
            if na is not a:
                changed = True
            new_args.append(na)
        if not changed:
            return node
        return CallNode(fn, new_args, node.source_file, node.source_line, node.is_percent_concat)
    return node


def _expr_contains_scoped(
    node: ExprNode,
    functions: Mapping[str, UserFunction] | None = None,
    _visited: frozenset[str] = frozenset(),
) -> bool:
    """Return True if `node` (or any inlineable UserFunction it calls) contains a ScopedExprNode."""
    if isinstance(node, ScopedExprNode):
        return True
    if isinstance(node, UnaryOpNode):
        return _expr_contains_scoped(node.operand, functions, _visited)
    if isinstance(node, BinaryOpNode):
        return (
            _expr_contains_scoped(node.left, functions, _visited)
            or _expr_contains_scoped(node.right, functions, _visited)
        )
    if isinstance(node, ConstantNode):
        return _expr_contains_scoped(node.inner, functions, _visited)
    if isinstance(node, AssignNode):
        return _expr_contains_scoped(node.value, functions, _visited)
    if isinstance(node, ReturnStmt):
        return _expr_contains_scoped(node.value, functions, _visited)
    if isinstance(node, DefStmt):
        return any(
            init is not None and _expr_contains_scoped(init, functions, _visited)
            for _, init in node.declarations
        )
    if isinstance(node, LocalFnStmt):
        if node.fn_def.name in _visited:
            return False
        return _expr_contains_scoped(
            node.fn_def.body,
            functions,
            _visited | {node.fn_def.name},
        )
    if isinstance(node, IfBlockStmt):
        for cond, bstmts in node.branches:
            if _expr_contains_scoped(cond, functions, _visited):
                return True
            if any(_expr_contains_scoped(st, functions, _visited) for st in bstmts):
                return True
        return any(_expr_contains_scoped(st, functions, _visited) for st in node.else_stmts)
    if isinstance(node, BlockExprNode):
        if any(_expr_contains_scoped(st, functions, _visited) for st in node.stmts):
            return True
        for fname, ufn in node.local_functions.items():
            if fname not in _visited and _expr_contains_scoped(
                ufn.body,
                functions,
                _visited | {fname},
            ):
                return True
        return False
    if isinstance(node, CallNode):
        if any(_expr_contains_scoped(a, functions, _visited) for a in node.args):
            return True
        if functions and node.func in functions and node.func not in _visited:
            ufn = functions[node.func]
            if not ufn.noinline and _expr_contains_scoped(
                ufn.body,
                functions,
                _visited | {node.func},
            ):
                return True
        return False
    return False


def _unwrap_point_query(expr: ExprNode, ctx: EvalContext) -> tuple[str, str] | None:
    """Detect `Point(a, xyz)` macro expansion or direct `Point(a, xyz)` call."""
    cur = expr
    if isinstance(cur, CallNode) and cur.func == "Point_Current_Value" and len(cur.args) == 1:
        cur = cur.args[0]
    if isinstance(cur, CallNode) and cur.func == "Point" and len(cur.args) == 2:
        return _extract_str_or_ident(cur.args[0], ctx), _extract_str_or_ident(cur.args[1], ctx)
    if isinstance(cur, CallNode) and cur.func == "Get" and len(cur.args) == 2:
        rec, field_node = cur.args
        if isinstance(rec, CallNode) and rec.func == "Find_Child" and len(rec.args) == 2:
            parent_arg, child_arg = rec.args
            if (
                isinstance(parent_arg, CallNode)
                and parent_arg.func == "Get"
                and len(parent_arg.args) == 1
                and _extract_str_or_ident(parent_arg.args[0], ctx) == "point_for_sites"
            ):
                return _extract_str_or_ident(child_arg, ctx), _extract_str_or_ident(field_node, ctx)
    return None


class _RigidStepEvalContext:
    """Lightweight EvalContext overlay exposing `point_for_sites` at the current rigid step."""

    def __init__(
        self,
        base_ctx: EvalContext,
        points_cart: Mapping[str, np.ndarray],
        l_inv: np.ndarray,
        doc: InpDocument | None = None,
        scope_node: AstNode | None = None,
        evaluating_guard: set[int] | None = None,
        forward_point_cart_fn: Callable[[str], np.ndarray | None] | None = None,
    ) -> None:
        raw_base = base_ctx
        while hasattr(raw_base, "_rigid_step_overlay"):
            overlay = getattr(raw_base, "_rigid_step_overlay")
            if isinstance(overlay, _RigidStepEvalContext):
                raw_base = overlay._base
            else:
                break
        self._base = base_ctx
        self._raw_base = raw_base
        self._points_cart = points_cart
        self._l_inv = l_inv
        self._doc: InpDocument | None = doc if doc is not None else getattr(base_ctx, "_solver_doc", None)
        base_scope = getattr(base_ctx, "_solver_scope_node", None)
        self._scope_node: AstNode | None = scope_node if scope_node is not None else base_scope
        self._guard: set[int] = evaluating_guard if evaluating_guard is not None else set()
        self._snapshot: dict[str, dict[str, float]] | None = None
        self._forward_point_cart_fn = forward_point_cart_fn or getattr(base_ctx, "_rigid_forward_point_cart_fn", None)
        self._scope_ctx_cache: dict[tuple[int, int, int, bool], EvalContext] = {}

    def _build_snapshot(self) -> dict[str, dict[str, float]]:
        if self._snapshot is None:
            snap: dict[str, dict[str, float]] = {}
            for name, v in self._points_cart.items():
                xf = self._l_inv @ v
                snap[name] = {
                    "rx": float(v[0]),
                    "ry": float(v[1]),
                    "rz": float(v[2]),
                    "ra": float(xf[0]),
                    "rb": float(xf[1]),
                    "rc": float(xf[2]),
                }
            self._snapshot = snap
        return self._snapshot

    def _make_ctx_for_scope(
        self,
        cur_scope: AstNode | None,
        caller_ctx: EvalContext | None = None,
        *,
        preserve_locals: bool = True,
    ) -> EvalContext:
        base = self._base
        doc = self._doc
        guard = self._guard
        id_values: dict[int, float] | None = getattr(base, "_solver_id_values", None)
        has_solver_ids = hasattr(base, "_solver_id_values")
        name_overrides: dict[str, Any] | None = getattr(base, "_solver_name_overrides", None)
        id_esds: dict[int, float] | None = getattr(base, "_solver_id_esds", None)
        base_get_attr = base.get_attr
        src_ctx = caller_ctx if caller_ctx is not None else base
        ctx_holder: list[EvalContext] = []

        def _find_child(parent_val: Any, child_name: str) -> Any:
            if isinstance(parent_val, Mapping):
                return parent_val.get(child_name, 0.0)
            if doc is not None:
                return doc.get_attr("__find_child__", parent_val, child_name, scope_node=cur_scope)
            if base_get_attr is not None:
                return base_get_attr("__find_child__", parent_val, child_name)
            return 0.0

        def _point_cb(pt_name: Any, comp: Any) -> float:
            snap = self._build_snapshot()
            pname = str(pt_name)
            rec = snap.get(pname)
            if rec is None and self._forward_point_cart_fn is not None:
                v_fwd = self._forward_point_cart_fn(pname)
                if v_fwd is not None:
                    xf_fwd = self._l_inv @ v_fwd
                    rec = {
                        "rx": float(v_fwd[0]),
                        "ry": float(v_fwd[1]),
                        "rz": float(v_fwd[2]),
                        "ra": float(xf_fwd[0]),
                        "rb": float(xf_fwd[1]),
                        "rc": float(xf_fwd[2]),
                    }
            if rec is None:
                raise RigidBodyError(f"Point {pt_name!r} referenced before definition")
            ckey = str(comp)
            if ckey not in rec:
                raise RigidBodyError(f"Unknown Point() component {ckey!r}")
            return float(rec[ckey])

        def _resolve_pdef_val(pdef: ParamDef, lookup_scope: AstNode | None) -> float:
            if id_values is not None and pdef.id in id_values:
                return float(id_values[pdef.id])
            if pdef.expr is None:
                if not has_solver_ids and doc is not None:
                    raw_base = self._raw_base
                    if raw_base.resolve_param is not None and pdef.name not in raw_base.reserved:
                        t_scope = pdef.owner_node or pdef.scope_node
                        if t_scope is None:
                            t_scope = (
                                lookup_scope
                                if doc._lookup_param_in_scope(pdef.name, lookup_scope) is pdef
                                else doc.root
                            )
                        if doc._lookup_param_in_scope(pdef.name, t_scope) is pdef:
                            if raw_base.eval_in_scope is not None:
                                caller = (
                                    raw_base
                                    if not raw_base.locals_stack
                                    else EvalContext(
                                        params=raw_base.params,
                                        param_esds=raw_base.param_esds,
                                        resolve_param=raw_base.resolve_param,
                                        resolve_error=raw_base.resolve_error,
                                        get_attr=raw_base.get_attr,
                                        prm_there=raw_base.prm_there,
                                        obj_there=raw_base.obj_there,
                                        eval_in_scope=raw_base.eval_in_scope,
                                        is_bang_fixed=raw_base.is_bang_fixed,
                                        functions=raw_base.functions,
                                        locals_stack=[],
                                        constants_cache=raw_base.constants_cache,
                                        reserved=raw_base.reserved,
                                        callbacks=raw_base.callbacks,
                                        rng=raw_base._rng_box[0],
                                        call_depth=raw_base.call_depth,
                                        max_call_depth=raw_base.max_call_depth,
                                    )
                                )
                                return float(raw_base.eval_in_scope(VarNode(pdef.name), t_scope, caller))
                            if (
                                getattr(raw_base, "_solver_scope_node", None) in (None, t_scope)
                                and doc._lookup_param_in_scope(pdef.name, self._scope_node) is pdef
                            ):
                                return float(raw_base.resolve_param(pdef.name))
                    elif (
                        raw_base.resolve_param is None
                        and not pdef.is_local
                        and not pdef.is_auto
                        and pdef.name in raw_base.params
                    ):
                        return float(raw_base.params[pdef.name])
                return float(pdef.initial_value)
            if pdef.id in guard:
                raise ExprEvalError(
                    f"Cyclic reference for parameter '{pdef.name}'",
                    pdef.source_file,
                    pdef.source_line,
                )
            guard.add(pdef.id)
            try:
                target_scope = pdef.owner_node or pdef.scope_node
                if target_scope is None:
                    target_scope = (
                        lookup_scope
                        if (doc is None or doc._lookup_param_in_scope(pdef.name, lookup_scope) is pdef)
                        else doc.root
                    )
                active_caller = ctx_holder[0] if ctx_holder else src_ctx
                sub_ctx = self._make_ctx_for_scope(
                    target_scope,
                    caller_ctx=active_caller,
                    preserve_locals=False,
                )
                norm_expr = _normalize_point_calls(pdef.expr)
                return float(norm_expr.eval_float(sub_ctx))
            finally:
                guard.discard(pdef.id)

        def _resolve_param(name: str) -> float:
            if doc is not None:
                pdef = doc._lookup_param_in_scope(name, cur_scope)
                if pdef is None:
                    if name_overrides is not None and name in name_overrides:
                        sval = name_overrides[name]
                        return float(sval) if isinstance(sval, (int, float)) else sval  # type: ignore[return-value]
                    if base.resolve_param is not None and not hasattr(base, "_solver_doc"):
                        return base.resolve_param(name)
                    if base.resolve_param is None and name in base.params:
                        return float(base.params[name])
                    raise ExprEvalError(f"Undefined parameter or variable {name!r}", doc.source_name)
                return _resolve_pdef_val(pdef, cur_scope)
            if base.resolve_param is not None:
                return base.resolve_param(name)
            if name in base.params:
                return float(base.params[name])
            raise ExprEvalError(f"Undefined parameter or variable {name!r}")

        def _resolve_error(name: str) -> float:
            if doc is not None:
                pdef = doc._lookup_param_in_scope(name, cur_scope)
                if pdef is not None:
                    if id_esds is not None and pdef.id in id_esds:
                        return float(id_esds[pdef.id])
                    if pdef.esd is not None:
                        return float(pdef.esd)
                if name in src_ctx.param_esds:
                    return float(src_ctx.param_esds[name])
                if base.resolve_error is not None and not hasattr(base, "_solver_doc"):
                    return float(base.resolve_error(name))
                return 0.0
            if base.resolve_error is not None:
                return float(base.resolve_error(name))
            return float(src_ctx.param_esds.get(name, 0.0))

        def _prm_there(name: str) -> bool:
            if doc is not None:
                if doc._lookup_param_in_scope(name, cur_scope) is not None:
                    return True
                if name_overrides is not None and name in name_overrides:
                    return True
                if not has_solver_ids and base.prm_there is not None and cur_scope == self._scope_node:
                    return bool(base.prm_there(name))
                return False
            if base.prm_there is not None:
                return bool(base.prm_there(name))
            return name in base.params

        def _is_bang_fixed(name: str) -> bool:
            if doc is not None:
                pdef = doc._lookup_param_in_scope(name, cur_scope)
                return pdef is not None and pdef.is_fixed and pdef.is_bang_fixed
            if base.is_bang_fixed is not None:
                return bool(base.is_bang_fixed(name))
            return False

        def _obj_there(name: str) -> bool:
            if doc is not None:
                return doc.obj_there(name, cur_scope)
            if base.obj_there is not None:
                return bool(base.obj_there(name))
            return False

        def _get_attr(*args: Any) -> Any:
            if not args:
                return 0.0
            if len(args) == 1 and str(args[0]) == "point_for_sites":
                return self._build_snapshot()
            if len(args) >= 3 and args[0] == "__find_child__":
                if isinstance(args[1], Mapping):
                    return args[1].get(args[2], 0.0)
                if doc is not None:
                    return doc.get_attr(*args, scope_node=cur_scope)
                if base_get_attr is not None:
                    return base_get_attr(*args)
                return 0.0
            if len(args) >= 2 and isinstance(args[0], Mapping):
                cur: Any = args[0]
                for f in args[1:]:
                    if isinstance(cur, Mapping):
                        cur = cur.get(f, 0.0)
                    else:
                        return 0.0
                return cur

            if doc is not None:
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
                    if not hasattr(base, "_solver_doc") and base_get_attr is not None:
                        return base_get_attr(*args)
                    if not has_solver_ids and base_get_attr is None and key in base.params:
                        return float(base.params[key])
                    return 0.0

                cur_obj: Any = first
                if isinstance(cur_obj, str):
                    cur_obj = _get_attr(cur_obj)
                for field_name in args[1:]:
                    if isinstance(cur_obj, Mapping):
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

            if base_get_attr is not None:
                return base_get_attr(*args)
            if str(args[0]) in base.reserved:
                return float(base.reserved[str(args[0])])
            if base.has_param(str(args[0])):
                return base.lookup_var(str(args[0]))
            return 0.0

        def _eval_in_scope(expr: ExprNode, target_scope: Any, caller: EvalContext) -> Any:
            if doc is not None:
                sub_ctx = self._make_ctx_for_scope(
                    target_scope,
                    caller_ctx=caller,
                    preserve_locals=True,
                )
                return _normalize_point_calls(expr).eval(sub_ctx)
            if base.eval_in_scope is not None:
                return base.eval_in_scope(expr, target_scope, caller)
            return _normalize_point_calls(expr).eval(caller)

        callbacks = dict(src_ctx.callbacks)
        callbacks["Find_Child"] = _find_child
        callbacks.setdefault("Point_Current_Value", lambda x: x)
        callbacks["Point"] = _point_cb

        ctx = EvalContext(
            params=dict(src_ctx.params),
            param_esds=dict(src_ctx.param_esds),
            resolve_param=_resolve_param,
            resolve_error=_resolve_error,
            get_attr=_get_attr,
            prm_there=_prm_there,
            obj_there=_obj_there,
            eval_in_scope=_eval_in_scope,
            is_bang_fixed=_is_bang_fixed,
            functions=_normalize_functions_dict(src_ctx.functions),
            locals_stack=(list(src_ctx.locals_stack) if preserve_locals else []),
            constants_cache=dict(src_ctx.constants_cache),
            reserved=dict(src_ctx.reserved),
            callbacks=callbacks,
            rng=src_ctx._rng_box[0],
            call_depth=src_ctx.call_depth,
            max_call_depth=src_ctx.max_call_depth,
        )
        ctx_holder.append(ctx)
        for attr in (
            "_solver_doc",
            "_solver_id_values",
            "_solver_name_overrides",
            "_solver_id_esds",
            "_solver_scope_node",
            "_solver_param_names",
            "_solver_param_ids",
        ):
            if hasattr(base, attr):
                setattr(ctx, attr, getattr(base, attr))
        for fwd_attr in ("_rigid_forward_point_dual_fn", "_rigid_forward_point_cart_fn"):
            if hasattr(src_ctx, fwd_attr):
                setattr(ctx, fwd_attr, getattr(src_ctx, fwd_attr))
            elif hasattr(base, fwd_attr):
                setattr(ctx, fwd_attr, getattr(base, fwd_attr))
        if not hasattr(ctx, "_rigid_forward_point_cart_fn") and self._forward_point_cart_fn is not None:
            setattr(ctx, "_rigid_forward_point_cart_fn", self._forward_point_cart_fn)
        if doc is not None and not hasattr(ctx, "_solver_doc"):
            setattr(ctx, "_solver_doc", doc)
        if cur_scope is not None:
            setattr(ctx, "_solver_scope_node", cur_scope)
        setattr(ctx, "_rigid_step_overlay", self)
        return ctx

    def make_ctx(self) -> EvalContext:
        return self._make_ctx_for_scope(self._scope_node, caller_ctx=None, preserve_locals=True)


def _eval_dual_orthog_matrix(
    a_d: tuple[float, np.ndarray],
    b_d: tuple[float, np.ndarray],
    c_d: tuple[float, np.ndarray],
    al_d: tuple[float, np.ndarray],
    be_d: tuple[float, np.ndarray],
    ga_d: tuple[float, np.ndarray],
    p_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute (L, L_inv, dL_dtheta[3,3,P]) in exact forward-mode dual arithmetic."""
    a, da = a_d
    b, db = b_d
    c, dc = c_d
    al, dal = al_d
    be, dbe = be_d
    ga, dga = ga_d

    has_deriv = (
        np.any(da != 0.0)
        or np.any(db != 0.0)
        or np.any(dc != 0.0)
        or np.any(dal != 0.0)
        or np.any(dbe != 0.0)
        or np.any(dga != 0.0)
    )

    deg = math.pi / 180.0
    al_r, be_r, ga_r = al * deg, be * deg, ga * deg
    ca, cb, cg = math.cos(al_r), math.cos(be_r), math.cos(ga_r)
    sa, sb, sg = math.sin(al_r), math.sin(be_r), math.sin(ga_r)

    if abs(sg) < 1e-12 or a <= 0.0 or b <= 0.0 or c <= 0.0:
        raise RigidBodyError(f"Degenerate unit cell parameters: {(a, b, c, al, be, ga)}")
    det_norm = 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg
    if det_norm <= 0.0:
        raise RigidBodyError(f"Non-positive metric determinant for cell: {(a, b, c, al, be, ga)}")
    s_det = math.sqrt(det_norm)

    numer = ca - cb * cg
    quot = numer / sg
    q3 = s_det / sg

    l_mat = np.array(
        [
            [a, b * cg, c * cb],
            [0.0, b * sg, c * quot],
            [0.0, 0.0, c * q3],
        ],
        dtype=np.float64,
    )
    l_inv = np.linalg.inv(l_mat)

    if not has_deriv or p_len == 0:
        return l_mat, l_inv, None

    dca = -sa * deg * dal
    dcb = -sb * deg * dbe
    dcg = -sg * deg * dga
    dsg = cg * deg * dga

    d_det = (
        (-2.0 * ca + 2.0 * cb * cg) * dca
        + (-2.0 * cb + 2.0 * ca * cg) * dcb
        + (-2.0 * cg + 2.0 * ca * cb) * dcg
    )
    d_sdet = (0.5 / s_det) * d_det
    d_numer = dca - (dcb * cg + cb * dcg)
    d_quot = (d_numer * sg - numer * dsg) / (sg * sg)
    d_q3 = (d_sdet * sg - s_det * dsg) / (sg * sg)

    d_l = np.zeros((3, 3, p_len), dtype=np.float64)
    d_l[0, 0, :] = da
    d_l[0, 1, :] = db * cg + b * dcg
    d_l[0, 2, :] = dc * cb + c * dcb
    d_l[1, 1, :] = db * sg + b * dsg
    d_l[1, 2, :] = dc * quot + c * d_quot
    d_l[2, 2, :] = dc * q3 + c * d_q3
    return l_mat, l_inv, d_l


def _parse_load_rigid_rows(
    rigid_node: RigidNode,
) -> list[RigidOp]:
    """Fallback conversion for `load point_for_site/rotate/translate` generic row attrs."""
    ops: list[RigidOp] = []
    for key, rows in rigid_node.attrs.items():
        if not isinstance(key, str) or not key.startswith("load_") or not isinstance(rows, list):
            continue
        rest = key[len("load_") :]
        cols = rest.split("_")
        # Reconstruct multi-word header keywords like point_for_site, operate_on_points
        parsed_cols: list[str] = []
        i = 0
        while i < len(cols):
            if i + 2 < len(cols) and "_".join(cols[i : i + 3]) in (
                "point_for_site",
                "operate_on_points",
            ):
                parsed_cols.append("_".join(cols[i : i + 3]))
                i += 3
            elif i + 3 < len(cols) and "_".join(cols[i : i + 4]) == "start_values_from_site":
                parsed_cols.append("start_values_from_site")
                i += 4
            else:
                parsed_cols.append(cols[i])
                i += 1

        if not parsed_cols or parsed_cols[0] not in ("point_for_site", "rotate", "translate"):
            continue

        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) != len(parsed_cols):
                continue
            pt_data: dict[str, Any] = {}
            rot_data: dict[str, Any] = {}
            tr_data: dict[str, Any] = {}
            cur_target = parsed_cols[0]
            for col_name, val in zip(parsed_cols, row):
                if col_name in ("point_for_site", "rotate", "translate"):
                    cur_target = col_name
                if cur_target == "point_for_site":
                    pt_data[col_name] = val
                elif cur_target == "rotate":
                    rot_data[col_name] = val
                elif cur_target == "translate":
                    tr_data[col_name] = val

            if "point_for_site" in pt_data:
                sname = str(pt_data["point_for_site"])
                u_cart = tuple(
                    RigidParamSlot.from_value(pt_data[ax]) if ax in pt_data else None
                    for ax in ("ux", "uy", "uz")
                )
                u_frac = tuple(
                    RigidParamSlot.from_value(pt_data[ax]) if ax in pt_data else None
                    for ax in ("ua", "ub", "uc")
                )
                ops.append(
                    RigidPointSpec(
                        site_name=sname,
                        u_cart=u_cart,  # type: ignore[arg-type]
                        u_frac=u_frac,  # type: ignore[arg-type]
                        source_line=rigid_node.source_line,
                    )
                )
            if "rotate" in rot_data:
                ang = RigidParamSlot.from_value(rot_data["rotate"])
                q_cart = tuple(
                    RigidParamSlot.from_value(rot_data[ax]) if ax in rot_data else None
                    for ax in ("qx", "qy", "qz")
                )
                q_frac = tuple(
                    RigidParamSlot.from_value(rot_data[ax]) if ax in rot_data else None
                    for ax in ("qa", "qb", "qc")
                )
                oop = _parse_operate_on_points(rot_data.get("operate_on_points"))
                ops.append(
                    RigidRotateSpec(
                        angle=ang,
                        q_cart=q_cart,  # type: ignore[arg-type]
                        q_frac=q_frac,  # type: ignore[arg-type]
                        operate_on_points=oop,
                        source_line=rigid_node.source_line,
                    )
                )
            if "translate" in tr_data or any(k in tr_data for k in ("tx", "ty", "tz", "ta", "tb", "tc")):
                t_cart = tuple(
                    RigidParamSlot.from_value(tr_data[ax]) if ax in tr_data else None
                    for ax in ("tx", "ty", "tz")
                )
                t_frac = tuple(
                    RigidParamSlot.from_value(tr_data[ax]) if ax in tr_data else None
                    for ax in ("ta", "tb", "tc")
                )
                oop = _parse_operate_on_points(tr_data.get("operate_on_points"))
                ops.append(
                    RigidTranslateSpec(
                        t_cart=t_cart,  # type: ignore[arg-type]
                        t_frac=t_frac,  # type: ignore[arg-type]
                        operate_on_points=oop,
                        start_values_from_site=(
                            str(tr_data["start_values_from_site"])
                            if "start_values_from_site" in tr_data
                            else None
                        ),
                        source_line=rigid_node.source_line,
                    )
                )
    return ops


class RigidBodyModel:
    """Compiled rigid-body model supporting sequential ops, analytical Jacobians, and ESDs."""

    def __init__(
        self,
        ops: Sequence[RigidOp],
        cell: UnitCell,
        *,
        bound_site_names: Sequence[str] | None = None,
        all_point_names: Sequence[str] | None = None,
        default_in_fc: bool | None = None,
        site_initial_xyz: Mapping[str, tuple[float, float, float]] | None = None,
        rigid_node: RigidNode | None = None,
        cell_param_defs: Mapping[str, ParamDef] | None = None,
        doc: InpDocument | None = None,
        scope_node: AstNode | None = None,
        space_group: SpaceGroup | str | None = None,
    ) -> None:
        self.ops: tuple[RigidOp, ...] = tuple(ops)
        self.cell: UnitCell = cell
        self.default_in_fc: bool | None = default_in_fc
        self.site_initial_xyz: dict[str, tuple[float, float, float]] = (
            {str(k): (float(v[0]), float(v[1]), float(v[2])) for k, v in site_initial_xyz.items()}
            if site_initial_xyz
            else {}
        )
        self.rigid_node: RigidNode | None = rigid_node
        self.cell_param_defs: dict[str, ParamDef] = dict(cell_param_defs or {})
        self.doc: InpDocument | None = doc
        self.scope_node: AstNode | None = scope_node
        self.space_group: SpaceGroup | None = _coerce_space_group(space_group)

        defined_points: list[str] = []
        seen_points: set[str] = set()
        for op in self.ops:
            if isinstance(op, (RigidPointSpec, RigidZMatrixSpec)):
                if op.site_name not in seen_points:
                    seen_points.add(op.site_name)
                    defined_points.append(op.site_name)

        self.all_point_names: tuple[str, ...] = (
            tuple(all_point_names) if all_point_names is not None else tuple(defined_points)
        )
        if bound_site_names is not None:
            self.bound_site_names: tuple[str, ...] = tuple(bound_site_names)
        else:
            self.bound_site_names = self.all_point_names
        self._native_plan_cache: tuple[Any, ...] | None | bool = False

    def _get_native_plan(self) -> tuple[Any, ...] | None:
        cached = getattr(self, "_native_plan_cache", False)
        if cached is not False:
            return cached  # type: ignore[return-value]
        plan = self._build_native_plan()
        self._native_plan_cache = plan
        return plan

    def _build_native_plan(self) -> tuple[Any, ...] | None:
        """Compile static C++ pipeline arrays when no mid-pipeline point callbacks exist."""
        pt_to_idx: dict[str, int] = {}
        point_order: list[str] = []
        known_all = set(self.all_point_names) | set(self.site_initial_xyz.keys())
        slots: list[RigidParamSlot] = []
        op_kinds_list: list[int] = []
        op_args_list: list[list[int]] = []
        tgt_idx_list: list[int] = []

        def _reg_pt(name: str) -> int:
            idx = pt_to_idx.get(name)
            if idx is None:
                idx = len(point_order)
                pt_to_idx[name] = idx
                point_order.append(name)
            return idx

        def _reg_slot(sl: RigidParamSlot | None) -> int:
            if sl is None:
                return -1
            if sl.expr is not None and _expr_uses_rigid_point_lookup(sl.expr, self.doc, self.scope_node):
                raise RigidBodyError("_NATIVE_SKIP")
            if (
                sl.param_def is not None
                and sl.param_def.is_equation
                and sl.param_def.expr is not None
                and _expr_uses_rigid_point_lookup(
                    sl.param_def.expr,
                    self.doc,
                    sl.param_def.scope_node if sl.param_def.scope_node is not None else self.scope_node,
                )
            ):
                raise RigidBodyError("_NATIVE_SKIP")
            s_idx = len(slots)
            slots.append(sl)
            return s_idx

        try:
            for op in self.ops:
                if isinstance(op, RigidPointSpec):
                    out_pt = _reg_pt(op.site_name)
                    in_fc = -1 if op.in_fc is None else (1 if op.in_fc else 0)
                    cs = [_reg_slot(s) for s in op.u_cart]
                    fs = [_reg_slot(s) for s in op.u_frac]
                    op_kinds_list.append(0)
                    op_args_list.append([out_pt, in_fc, cs[0], cs[1], cs[2], fs[0], fs[1], fs[2], 0, 0])
                elif isinstance(op, RigidZMatrixSpec):
                    n_refs = len(op.refs)
                    if n_refs == 0:
                        out_pt = _reg_pt(op.site_name)
                        op_kinds_list.append(1)
                        op_args_list.append([out_pt, 0, 0, 0, 0, 0, 0, 0, 0, 0])
                    elif n_refs == 1:
                        b_name, d_sl = op.refs[0]
                        if b_name not in pt_to_idx:
                            return None
                        r0 = pt_to_idx[b_name]
                        ds = _reg_slot(d_sl)
                        out_pt = _reg_pt(op.site_name)
                        op_kinds_list.append(2)
                        op_args_list.append([out_pt, r0, ds, 0, 0, 0, 0, 0, 0, 0])
                    elif n_refs == 2:
                        (b_name, d_sl), (c_name, a_sl) = op.refs
                        if b_name not in pt_to_idx or c_name not in pt_to_idx:
                            return None
                        r0, r1 = pt_to_idx[b_name], pt_to_idx[c_name]
                        ds, as_ = _reg_slot(d_sl), _reg_slot(a_sl)
                        out_pt = _reg_pt(op.site_name)
                        op_kinds_list.append(3)
                        op_args_list.append([out_pt, r0, ds, r1, as_, 0, 0, 0, 0, 0])
                    elif n_refs == 3:
                        (b_name, d_sl), (c_name, a_sl), (d_name, p_sl) = op.refs
                        if b_name not in pt_to_idx or c_name not in pt_to_idx or d_name not in pt_to_idx:
                            return None
                        r0, r1, r2 = pt_to_idx[b_name], pt_to_idx[c_name], pt_to_idx[d_name]
                        ds, as_, ps = _reg_slot(d_sl), _reg_slot(a_sl), _reg_slot(p_sl)
                        out_pt = _reg_pt(op.site_name)
                        op_kinds_list.append(4)
                        op_args_list.append([out_pt, r0, ds, r1, as_, r2, ps, 0, 0, 0])
                    else:
                        return None
                elif isinstance(op, RigidRotateSpec):
                    in_fc = -1 if op.in_fc is None else (1 if op.in_fc else 0)
                    ang_s = _reg_slot(op.angle)
                    qc = [_reg_slot(s) for s in op.q_cart]
                    qf = [_reg_slot(s) for s in op.q_frac]
                    targets = _select_points(
                        point_order,
                        op.operate_on_points,
                        skip_site_check=op.skip_site_check,
                        known_points=known_all,
                    )
                    t_off = len(tgt_idx_list)
                    for nm in targets:
                        tgt_idx_list.append(pt_to_idx[nm])
                    t_len = len(tgt_idx_list) - t_off
                    op_kinds_list.append(5)
                    op_args_list.append([in_fc, ang_s, qc[0], qc[1], qc[2], qf[0], qf[1], qf[2], t_off, t_len])
                elif isinstance(op, RigidTranslateSpec):
                    in_fc = -1 if op.in_fc is None else (1 if op.in_fc else 0)
                    tc = [_reg_slot(s) for s in op.t_cart]
                    tf = [_reg_slot(s) for s in op.t_frac]
                    targets = _select_points(
                        point_order,
                        op.operate_on_points,
                        skip_site_check=op.skip_site_check,
                        known_points=known_all,
                    )
                    t_off = len(tgt_idx_list)
                    for nm in targets:
                        tgt_idx_list.append(pt_to_idx[nm])
                    t_len = len(tgt_idx_list) - t_off
                    op_kinds_list.append(6)
                    op_args_list.append([in_fc, tc[0], tc[1], tc[2], tf[0], tf[1], tf[2], t_off, t_len, 0])
                else:
                    return None
        except RigidBodyError:
            return None

        bound_names = tuple(name for name in self.bound_site_names if name in pt_to_idx)
        bound_pts = np.asarray([pt_to_idx[name] for name in bound_names], dtype=np.int32)
        op_kinds_arr = np.asarray(op_kinds_list, dtype=np.int32)
        op_args_arr = (
            np.asarray(op_args_list, dtype=np.int32)
            if op_args_list
            else np.zeros((0, 10), dtype=np.int32)
        )
        tgt_idx_arr = np.asarray(tgt_idx_list, dtype=np.int32)

        const_slots: list[tuple[int, float]] = []
        direct_pdef_slots: list[tuple[int, ParamDef]] = []
        expr_slots: list[tuple[int, RigidParamSlot]] = []
        for si, sl in enumerate(slots):
            if sl.expr is not None:
                expr_slots.append((si, sl))
            elif sl.param_def is not None:
                direct_pdef_slots.append((si, sl.param_def))
            else:
                const_slots.append((si, float(sl.constant)))

        return (
            len(point_order),
            len(slots),
            bound_names,
            bound_pts,
            op_kinds_arr,
            op_args_arr,
            tgt_idx_arr,
            tuple(const_slots),
            tuple(direct_pdef_slots),
            tuple(expr_slots),
        )

    @classmethod
    def from_ast(
        cls,
        rigid_node: RigidNode,
        cell: UnitCell | StrNode | Sequence[float],
        data_reg: DataRegistry | None = None,
        eval_ctx: EvalContext | None = None,
        *,
        site_nodes: Sequence[SiteNode] | None = None,
        doc: InpDocument | None = None,
        space_group: SpaceGroup | str | None = None,
    ) -> RigidBodyModel:
        """Build RigidBodyModel from a parsed RigidNode, validating ops and site bindings."""
        _ = data_reg  # reserved for future external templates
        if doc is None and eval_ctx is not None:
            doc = getattr(eval_ctx, "_solver_doc", None)

        parent_str = rigid_node.parent if isinstance(rigid_node.parent, StrNode) else None
        if site_nodes is None and parent_str is not None:
            site_nodes = [c for c in parent_str.children if isinstance(c, SiteNode)]

        unit_cell, cell_defs = _coerce_unit_cell(cell, eval_ctx)
        if not cell_defs and parent_str is not None:
            _, cell_defs = _extract_cell_from_str(parent_str, eval_ctx)

        eff_sg = _coerce_space_group(space_group)
        if eff_sg is None and isinstance(cell, StrNode):
            eff_sg = _coerce_space_group(cell)
        if eff_sg is None and parent_str is not None:
            eff_sg = _coerce_space_group(parent_str)

        default_in_fc = _extract_in_fc_flag(rigid_node.attrs)

        # Collect DirectiveNodes in exact source order while capturing any standalone list members
        ordered_directives: list[DirectiveNode] = []
        seen_ids: set[int] = set()
        for ch in rigid_node.children:
            if isinstance(ch, DirectiveNode):
                seen_ids.add(id(ch))
                ordered_directives.append(ch)
        for lst in (rigid_node.points, rigid_node.z_matrix, rigid_node.ops):
            for dn in lst:
                if id(dn) not in seen_ids:
                    seen_ids.add(id(dn))
                    ordered_directives.append(dn)

        ops: list[RigidOp] = []
        for dn in ordered_directives:
            kw = dn.keyword
            if kw == "point_for_site":
                if not dn.args:
                    raise RigidBodyError("point_for_site missing site name")
                sname = str(dn.args[0])
                u_cart = _read_vec_slots(dn, "u", _CART_AXES)
                u_frac = _read_vec_slots(dn, "u", _FRAC_AXES)
                ops.append(
                    RigidPointSpec(
                        site_name=sname,
                        u_cart=u_cart,
                        u_frac=u_frac,
                        in_fc=_extract_in_fc_flag(dn.attrs),
                        source_line=dn.source_line,
                    )
                )
            elif kw == "z_matrix":
                if not dn.args:
                    raise RigidBodyError("z_matrix missing site name")
                sname = str(dn.args[0])
                raw_refs = dn.args[1:]
                if len(raw_refs) > 3:
                    raise RigidBodyError(f"z_matrix for {sname!r} has {len(raw_refs)} refs (max 3)")
                refs: list[tuple[str, RigidParamSlot]] = []
                for ref_item in raw_refs:
                    if not isinstance(ref_item, (tuple, list)) or len(ref_item) != 2:
                        raise RigidBodyError(f"Malformed z_matrix reference {ref_item!r} on {sname!r}")
                    refs.append((str(ref_item[0]), RigidParamSlot.from_value(ref_item[1])))
                ops.append(
                    RigidZMatrixSpec(
                        site_name=sname,
                        refs=tuple(refs),
                        source_line=dn.source_line,
                    )
                )
            elif kw == "rotate":
                ang_raw = dn.args[0] if dn.args else dn.node_params.get("rotate", dn.node_params.get("angle"))
                if ang_raw is None:
                    raise RigidBodyError("rotate directive missing angle specification")
                ang_slot = RigidParamSlot.from_value(ang_raw)
                q_cart = _read_vec_slots(dn, "q", _CART_AXES)
                q_frac = _read_vec_slots(dn, "q", _FRAC_AXES)
                skip_chk = bool(dn.attrs.get("operate_on_points_skip_site_check"))
                oop_raw = dn.attrs.get("operate_on_points")
                if oop_raw is None and skip_chk and isinstance(dn.attrs.get("operate_on_points_skip_site_check"), (str, list, tuple)):
                    oop_raw = dn.attrs.get("operate_on_points_skip_site_check")
                ops.append(
                    RigidRotateSpec(
                        angle=ang_slot,
                        q_cart=q_cart,
                        q_frac=q_frac,
                        operate_on_points=_parse_operate_on_points(oop_raw),
                        skip_site_check=skip_chk,
                        in_fc=_extract_in_fc_flag(dn.attrs),
                        source_line=dn.source_line,
                    )
                )
            elif kw == "translate":
                t_cart = _read_vec_slots(dn, "t", _CART_AXES)
                t_frac = _read_vec_slots(dn, "t", _FRAC_AXES)
                skip_chk = bool(dn.attrs.get("operate_on_points_skip_site_check"))
                oop_raw = dn.attrs.get("operate_on_points")
                if oop_raw is None and skip_chk and isinstance(dn.attrs.get("operate_on_points_skip_site_check"), (str, list, tuple)):
                    oop_raw = dn.attrs.get("operate_on_points_skip_site_check")
                sv_site = dn.attrs.get("start_values_from_site")
                if sv_site is None and "start_values_from_site_name" in dn.attrs:
                    sv_site = dn.attrs["start_values_from_site_name"]
                rand_slot = _slot_from_attr(dn, "rand_xyz")
                ops.append(
                    RigidTranslateSpec(
                        t_cart=t_cart,
                        t_frac=t_frac,
                        operate_on_points=_parse_operate_on_points(oop_raw),
                        skip_site_check=skip_chk,
                        in_fc=_extract_in_fc_flag(dn.attrs),
                        start_values_from_site=str(sv_site) if sv_site is not None else None,
                        rand_xyz=rand_slot,
                        source_line=dn.source_line,
                    )
                )
            elif kw == "operate_on_points" and ops:
                last = ops[-1]
                oop = _parse_operate_on_points(dn.args if dn.args else dn.attrs.get("operate_on_points"))
                if isinstance(last, RigidRotateSpec):
                    ops[-1] = RigidRotateSpec(
                        angle=last.angle,
                        q_cart=last.q_cart,
                        q_frac=last.q_frac,
                        operate_on_points=oop,
                        skip_site_check=last.skip_site_check,
                        in_fc=last.in_fc,
                        source_line=last.source_line,
                    )
                elif isinstance(last, RigidTranslateSpec):
                    ops[-1] = RigidTranslateSpec(
                        t_cart=last.t_cart,
                        t_frac=last.t_frac,
                        operate_on_points=oop,
                        skip_site_check=last.skip_site_check,
                        in_fc=last.in_fc,
                        start_values_from_site=last.start_values_from_site,
                        rand_xyz=last.rand_xyz,
                        source_line=last.source_line,
                    )
            elif kw == "start_values_from_site" and ops and isinstance(ops[-1], RigidTranslateSpec):
                sv = str(dn.args[0]) if dn.args else None
                last = ops[-1]
                ops[-1] = RigidTranslateSpec(
                    t_cart=last.t_cart,
                    t_frac=last.t_frac,
                    operate_on_points=last.operate_on_points,
                    skip_site_check=last.skip_site_check,
                    in_fc=last.in_fc,
                    start_values_from_site=sv,
                    rand_xyz=last.rand_xyz,
                    source_line=last.source_line,
                )

        load_ops = _parse_load_rigid_rows(rigid_node)
        if not ordered_directives:
            ops.extend(load_ops)
        elif load_ops:
            existing_pts = {
                op.site_name
                for op in ops
                if isinstance(op, (RigidPointSpec, RigidZMatrixSpec))
            }
            prepend_pts = [
                op
                for op in load_ops
                if isinstance(op, RigidPointSpec) and op.site_name not in existing_pts
            ]
            append_tr = [
                op
                for op in load_ops
                if not isinstance(op, RigidPointSpec) and op not in ops
            ]
            if prepend_pts:
                ops = prepend_pts + ops
            if append_tr:
                ops.extend(append_tr)

        # Handle rigid-level fallback `translate` / `rand_xyz` / `start_values_from_site` if no translate op
        has_tr = any(isinstance(op, RigidTranslateSpec) for op in ops)
        if not has_tr and any(
            k in rigid_node.node_params or k in rigid_node.attrs
            for k in ("tx", "ty", "tz", "ta", "tb", "tc")
        ):
            t_cart = _read_vec_slots(rigid_node, "t", _CART_AXES)
            t_frac = _read_vec_slots(rigid_node, "t", _FRAC_AXES)
            sv_site = rigid_node.attrs.get("start_values_from_site")
            ops.append(
                RigidTranslateSpec(
                    t_cart=t_cart,
                    t_frac=t_frac,
                    operate_on_points=_parse_operate_on_points(rigid_node.attrs.get("operate_on_points")),
                    skip_site_check=bool(rigid_node.attrs.get("operate_on_points_skip_site_check")),
                    in_fc=default_in_fc,
                    start_values_from_site=str(sv_site) if sv_site is not None else None,
                    rand_xyz=_slot_from_attr(rigid_node, "rand_xyz"),
                    source_line=rigid_node.source_line,
                )
            )

        site_init = _extract_site_initial_xyz(site_nodes, eval_ctx) if site_nodes is not None else {}
        bound_names: list[str] | None = None
        all_names: list[str] = []
        seen_pts: set[str] = set()
        for op in ops:
            if isinstance(op, (RigidPointSpec, RigidZMatrixSpec)):
                if op.site_name not in seen_pts:
                    seen_pts.add(op.site_name)
                    all_names.append(op.site_name)

        if site_nodes is not None:
            known_sites = {sn.site_name for sn in site_nodes}
            for pt_name in all_names:
                if pt_name not in known_sites:
                    raise RigidBodyError(f"Cannot find site: {pt_name}")
            bound_names = list(all_names)

        # Validate start_values_from_site references when site_nodes provided
        if site_nodes is not None:
            known_sites = {sn.site_name for sn in site_nodes}
            for op in ops:
                if isinstance(op, RigidTranslateSpec) and op.start_values_from_site is not None:
                    if op.start_values_from_site not in known_sites:
                        raise RigidBodyError(
                            f"start_values_from_site references unknown site {op.start_values_from_site!r}"
                        )

        eff_scope = (
            rigid_node.parent
            if rigid_node.parent is not None
            else (cell if isinstance(cell, StrNode) else rigid_node)
        )
        return cls(
            ops=ops,
            cell=unit_cell,
            bound_site_names=bound_names,
            all_point_names=all_names,
            default_in_fc=default_in_fc,
            site_initial_xyz=site_init,
            rigid_node=rigid_node,
            cell_param_defs=cell_defs,
            doc=doc,
            scope_node=eff_scope,
            space_group=eff_sg,
        )

    @classmethod
    def from_rgd(
        cls,
        rgd_name: str,
        cell: UnitCell | StrNode | Sequence[float],
        data_reg: DataRegistry | None = None,
        eval_ctx: EvalContext | None = None,
        *,
        site_nodes: Sequence[SiteNode] | None = None,
    ) -> list[RigidBodyModel]:
        """Load bundled .rgd template via DataRegistry.get_rgd(), preprocess+parse, and build models."""
        reg = data_reg or get_default_registry()
        rgd_text = reg.get_rgd(rgd_name)
        prep = preprocess_inp("", text_override=rgd_text)
        doc = parse_inp(prep)
        doc.eval_all_params()
        ctx = eval_ctx if eval_ctx is not None else doc.make_eval_context(scope_node=doc.root)
        rigid_nodes = [n for n in doc.all_nodes("rigid") if isinstance(n, RigidNode)]
        return [
            cls.from_ast(
                rn,
                cell,
                data_reg=reg,
                eval_ctx=ctx,
                site_nodes=site_nodes,
                doc=doc,
            )
            for rn in rigid_nodes
        ]

    def start_value_overrides(self) -> dict[int, float]:
        """Return `{param_id: val}` implied by `start_values_from_site <site>` directives."""
        overrides: dict[int, float] = {}
        for op in self.ops:
            if not isinstance(op, RigidTranslateSpec) or op.start_values_from_site is None:
                continue
            target = op.start_values_from_site
            if target not in self.site_initial_xyz:
                raise RigidBodyError(
                    f"start_values_from_site target site {target!r} has no initial coordinates"
                )
            xyz0 = self.site_initial_xyz[target]
            # Copy site fractional (x0, y0, z0) into ta/tb/tc (or tx/ty/tz if frac slots absent)
            slots = (
                op.t_frac
                if any(s is not None for s in op.t_frac)
                else op.t_cart
            )
            for ax_idx, slot in enumerate(slots):
                if slot is not None and slot.param_def is not None and slot.param_def.expr is None:
                    overrides[int(slot.param_def.id)] = float(xyz0[ax_idx])
        return overrides

    def apply_start_value_overrides(
        self,
        active_specs: Sequence[ActiveParamSpec],
        unrefined_specs: Sequence[ActiveParamSpec] = (),
    ) -> dict[int, float]:
        """Apply `start_value_overrides()` in-place to ActiveParamSpec collections and ParamDefs."""
        ov = self.start_value_overrides()
        if not ov:
            return ov
        for sp in active_specs:
            if sp.param_id is not None and int(sp.param_id) in ov:
                v = ov[int(sp.param_id)]
                sp.value = v
                sp.initial_value = v
                if sp.param_def is not None:
                    sp.param_def.initial_value = v
        for sp in unrefined_specs:
            if sp.param_id is not None and int(sp.param_id) in ov:
                v = ov[int(sp.param_id)]
                sp.value = v
                sp.initial_value = v
                if sp.param_def is not None:
                    sp.param_def.initial_value = v
        return ov

    def rand_xyz_specs(self) -> list[tuple[RigidTranslateSpec, tuple[RigidParamSlot | None, ...]]]:
        """Return translate ops carrying `rand_xyz` alongside their coordinate parameter slots."""
        out: list[tuple[RigidTranslateSpec, tuple[RigidParamSlot | None, ...]]] = []
        for op in self.ops:
            if isinstance(op, RigidTranslateSpec) and op.rand_xyz is not None:
                slots = op.t_frac if any(s is not None for s in op.t_frac) else op.t_cart
                out.append((op, slots))
        return out

    def _collect_default_params(
        self,
        eval_ctx: EvalContext,
        doc: InpDocument | None,
    ) -> tuple[list[int | None], list[str], list[ParamDef | None]]:
        p_ids: list[int | None] = []
        p_names: list[str] = []
        p_defs: list[ParamDef | None] = []
        seen_ids: set[int] = set()
        seen_names: set[str] = set()

        def _add_pdef(pd: ParamDef) -> None:
            if pd.id in seen_ids:
                return
            seen_ids.add(pd.id)
            if pd.name and (doc is None or not pd.is_local) and not pd.is_auto:
                seen_names.add(pd.name)
            p_ids.append(pd.id)
            p_names.append(pd.name)
            p_defs.append(pd)

        def _scan_slot(slot: RigidParamSlot | None) -> None:
            if slot is None:
                return
            if slot.param_def is not None:
                if slot.param_def.is_refined:
                    _add_pdef(slot.param_def)
                elif slot.param_def.expr is not None:
                    _scan_expr(slot.param_def.expr, slot.param_def.owner_node or slot.param_def.scope_node)
            if slot.expr is not None:
                _scan_expr(slot.expr, self.scope_node)

        norm_funcs = _normalize_functions_dict(eval_ctx.functions)

        def _scan_expr(expr: ExprNode, scope: AstNode | None, visiting: set[int] | None = None) -> None:
            vis = visiting if visiting is not None else set()
            norm_expr = _normalize_point_calls(expr)
            for rname in norm_expr.referenced_params(norm_funcs):
                if rname == "point_for_sites":
                    continue
                if doc is not None:
                    pd = doc._lookup_param_in_scope(rname, scope)
                    if pd is not None:
                        if pd.is_refined:
                            _add_pdef(pd)
                        elif pd.expr is not None and pd.id not in vis:
                            vis.add(pd.id)
                            _scan_expr(pd.expr, pd.owner_node or pd.scope_node or scope, vis)
                        continue
                if rname not in seen_names:
                    seen_names.add(rname)
                    p_ids.append(None)
                    p_names.append(rname)
                    p_defs.append(None)

        for op in self.ops:
            if isinstance(op, RigidPointSpec):
                for s in (*op.u_cart, *op.u_frac):
                    _scan_slot(s)
            elif isinstance(op, RigidZMatrixSpec):
                for _, s in op.refs:
                    _scan_slot(s)
            elif isinstance(op, RigidRotateSpec):
                _scan_slot(op.angle)
                for s in (*op.q_cart, *op.q_frac):
                    _scan_slot(s)
            elif isinstance(op, RigidTranslateSpec):
                for s in (*op.t_cart, *op.t_frac):
                    _scan_slot(s)

        for k in _CELL_KEYS:
            pd = self.cell_param_defs.get(k)
            if pd is not None:
                if pd.is_refined:
                    _add_pdef(pd)
                elif pd.expr is not None:
                    _scan_expr(pd.expr, pd.owner_node or pd.scope_node)

        return p_ids, p_names, p_defs

    def referenced_param_ids_and_names(
        self,
        doc: InpDocument | None = None,
    ) -> tuple[frozenset[int], frozenset[str]]:
        """Return `(param_ids, param_names)` referenced directly or transitively by this rigid model."""
        eff_doc = doc if doc is not None else self.doc
        ids: set[int] = set()
        names: set[str] = set()
        visiting: set[int] = set()
        norm_funcs = _normalize_functions_dict(eff_doc.functions) if eff_doc is not None else {}

        def _scan_expr(expr: ExprNode, scope: AstNode | None) -> None:
            norm_expr = _normalize_point_calls(expr)
            for rname in norm_expr.referenced_params(norm_funcs):
                if rname == "point_for_sites":
                    continue
                if eff_doc is not None:
                    pd = eff_doc._lookup_param_in_scope(
                        rname, scope or self.scope_node or self.rigid_node
                    )
                    if pd is not None:
                        _add_pdef(pd)
                        continue
                names.add(rname)

        def _add_pdef(pd: ParamDef) -> None:
            if pd.id in visiting:
                return
            visiting.add(pd.id)
            ids.add(pd.id)
            if pd.name and (eff_doc is None or not pd.is_local) and not pd.is_auto:
                names.add(pd.name)
            if pd.expr is not None:
                _scan_expr(pd.expr, pd.owner_node or pd.scope_node)

        def _scan_slot(slot: RigidParamSlot | None) -> None:
            if slot is None:
                return
            if slot.param_def is not None:
                _add_pdef(slot.param_def)
            elif slot.param_key is not None:
                if isinstance(slot.param_key, int):
                    ids.add(slot.param_key)
                elif isinstance(slot.param_key, str):
                    names.add(slot.param_key)
            if slot.expr is not None and (slot.param_def is None or slot.expr is not slot.param_def.expr):
                _scan_expr(slot.expr, self.scope_node or self.rigid_node)

        for op in self.ops:
            if isinstance(op, RigidPointSpec):
                for s in (*op.u_cart, *op.u_frac):
                    _scan_slot(s)
            elif isinstance(op, RigidZMatrixSpec):
                for _, s in op.refs:
                    _scan_slot(s)
            elif isinstance(op, RigidRotateSpec):
                _scan_slot(op.angle)
                for s in (*op.q_cart, *op.q_frac):
                    _scan_slot(s)
            elif isinstance(op, RigidTranslateSpec):
                for s in (*op.t_cart, *op.t_frac, op.rand_xyz):
                    _scan_slot(s)

        for k in _CELL_KEYS:
            pd = self.cell_param_defs.get(k)
            if pd is not None:
                _add_pdef(pd)

        return frozenset(ids), frozenset(names)

    @property
    def referenced_param_ids(self) -> frozenset[int]:
        return self.referenced_param_ids_and_names()[0]

    @property
    def referenced_param_names(self) -> frozenset[str]:
        return self.referenced_param_ids_and_names()[1]

    def _rebind_step_ctx(
        self,
        step_ctx: EvalContext,
        target_scope: AstNode | None,
        doc: InpDocument | None,
        *,
        preserve_locals: bool,
    ) -> EvalContext:
        eff_scope = (
            target_scope
            if target_scope is not None
            else getattr(step_ctx, "_solver_scope_node", self.scope_node)
        )
        cur_ctx_scope = getattr(step_ctx, "_solver_scope_node", None)
        need_rebind = (
            (eff_scope is not None and eff_scope is not cur_ctx_scope)
            or (not preserve_locals and bool(step_ctx.locals_stack))
        )
        if not need_rebind:
            return step_ctx
        overlay = getattr(step_ctx, "_rigid_step_overlay", None)
        if isinstance(overlay, _RigidStepEvalContext):
            if not step_ctx.locals_stack:
                _sck = (
                    id(eff_scope) if eff_scope is not None else 0,
                    id(getattr(step_ctx, "_rigid_forward_point_dual_fn", None)),
                    id(getattr(step_ctx, "_rigid_forward_point_cart_fn", None)),
                    bool(preserve_locals),
                )
                _cached_sc = overlay._scope_ctx_cache.get(_sck)
                if _cached_sc is not None:
                    return _cached_sc
                _built_sc = overlay._make_ctx_for_scope(
                    eff_scope,
                    caller_ctx=step_ctx,
                    preserve_locals=preserve_locals,
                )
                overlay._scope_ctx_cache[_sck] = _built_sc
                return _built_sc
            return overlay._make_ctx_for_scope(
                eff_scope,
                caller_ctx=step_ctx,
                preserve_locals=preserve_locals,
            )
        if doc is not None:
            wrap_scope = cur_ctx_scope if cur_ctx_scope is not None else self.scope_node
            return _RigidStepEvalContext(
                step_ctx,
                {},
                np.eye(3, dtype=np.float64),
                doc=doc,
                scope_node=wrap_scope,
            )._make_ctx_for_scope(
                eff_scope,
                caller_ctx=step_ctx,
                preserve_locals=preserve_locals,
            )
        if not preserve_locals and step_ctx.locals_stack:
            rebound = EvalContext(
                params=dict(step_ctx.params),
                param_esds=dict(step_ctx.param_esds),
                resolve_param=step_ctx.resolve_param,
                resolve_error=step_ctx.resolve_error,
                get_attr=step_ctx.get_attr,
                prm_there=step_ctx.prm_there,
                obj_there=step_ctx.obj_there,
                eval_in_scope=step_ctx.eval_in_scope,
                is_bang_fixed=step_ctx.is_bang_fixed,
                functions=dict(step_ctx.functions),
                locals_stack=[],
                constants_cache=dict(step_ctx.constants_cache),
                reserved=dict(step_ctx.reserved),
                callbacks=dict(step_ctx.callbacks),
                rng=step_ctx._rng_box[0],
                call_depth=step_ctx.call_depth,
                max_call_depth=step_ctx.max_call_depth,
            )
            for fwd_attr in ("_rigid_forward_point_dual_fn", "_rigid_forward_point_cart_fn"):
                if hasattr(step_ctx, fwd_attr):
                    setattr(rebound, fwd_attr, getattr(step_ctx, fwd_attr))
            return rebound
        return step_ctx

    def _eval_expr_dual(
        self,
        expr: ExprNode,
        step_ctx: EvalContext,
        scope_node: AstNode | None,
        point_duals: Mapping[str, tuple[np.ndarray, np.ndarray]],
        l_inv: np.ndarray,
        d_l: np.ndarray | None,
        id_to_idx: Mapping[int, int],
        name_to_idx: Mapping[str, int],
        p_len: int,
        doc: InpDocument | None,
        visiting: frozenset[int] = frozenset(),
        need_grad: bool = True,
        _normalized: bool = False,
        doc_param_ids: frozenset[int] = frozenset(),
        id_bound_names: frozenset[str] = frozenset(),
    ) -> tuple[float, np.ndarray]:
        """Forward-mode exact tangent-linear differentiation of a CAS ExprNode."""
        z = np.zeros(p_len, dtype=np.float64) if need_grad and p_len > 0 else _EMPTY_GRAD
        if not _normalized:
            _nc = _NORM_EXPR_CACHE.get(id(expr))
            if _nc is not None and _nc[0] is expr:
                expr, _has_pt_expr = _nc[1], _nc[2]
            else:
                norm_e = _normalize_point_calls(expr)
                _has_pt_expr = _expr_mentions_point(norm_e)
                if len(_NORM_EXPR_CACHE) > 4096:
                    _NORM_EXPR_CACHE.clear()
                _NORM_EXPR_CACHE[id(expr)] = (expr, norm_e, _has_pt_expr)
                expr = norm_e
            _normalized = True
            if not need_grad and not _has_pt_expr:
                try:
                    return float(expr.eval_float(step_ctx)), z
                except Exception:
                    pass
        elif not need_grad:
            _nc_sub = _NORM_EXPR_CACHE.get(id(expr))
            if _nc_sub is not None and _nc_sub[0] is expr:
                _has_pt_sub = _nc_sub[2]
            else:
                _has_pt_sub = _expr_mentions_point(expr)
                if len(_NORM_EXPR_CACHE) > 4096:
                    _NORM_EXPR_CACHE.clear()
                _NORM_EXPR_CACHE[id(expr)] = (expr, expr, _has_pt_sub)
            if not _has_pt_sub:
                try:
                    return float(expr.eval_float(step_ctx)), z
                except Exception:
                    pass

        pt_query = _unwrap_point_query(expr, step_ctx)
        if pt_query is not None:
            pt_name, comp = pt_query
            pt_entry = point_duals.get(pt_name)
            if pt_entry is None:
                fwd_dual_fn = getattr(step_ctx, "_rigid_forward_point_dual_fn", None)
                if fwd_dual_fn is not None:
                    pt_entry = fwd_dual_fn(pt_name)
            if pt_entry is None:
                raise RigidBodyError(f"Point {pt_name!r} referenced before definition")
            v_pt, j_pt = pt_entry
            if comp in ("rx", "ry", "rz"):
                idx = {"rx": 0, "ry": 1, "rz": 2}[comp]
                return float(v_pt[idx]), (j_pt[idx].copy() if need_grad else z)
            if comp in ("ra", "rb", "rc"):
                idx = {"ra": 0, "rb": 1, "rc": 2}[comp]
                x_pt = l_inv @ v_pt
                if not need_grad:
                    return float(x_pt[idx]), z
                if d_l is not None:
                    dl_x = np.einsum("ijk,j->ik", d_l, x_pt)
                    j_x = l_inv @ (j_pt - dl_x)
                else:
                    j_x = l_inv @ j_pt
                return float(x_pt[idx]), j_x[idx].copy()
            raise RigidBodyError(f"Unknown Point() component {comp!r}")

        if isinstance(expr, LiteralNode):
            if isinstance(expr.value, str):
                resolved = step_ctx.lookup_var(expr.value, expr.source_file, expr.source_line)
                return float(resolved), z
            return float(expr.value), z

        if isinstance(expr, ConstantNode):
            return float(expr.eval_float(step_ctx)), z

        if isinstance(expr, ScopedExprNode):
            target_scope = expr.scope_node or scope_node
            sub_step_ctx = self._rebind_step_ctx(
                step_ctx,
                target_scope,
                doc,
                preserve_locals=True,
            )
            return self._eval_expr_dual(
                expr.inner,
                sub_step_ctx,
                target_scope,
                point_duals,
                l_inv,
                d_l,
                id_to_idx,
                name_to_idx,
                p_len,
                doc,
                visiting,
                need_grad,
                _normalized=True,
                doc_param_ids=doc_param_ids,
                id_bound_names=id_bound_names,
            )

        if isinstance(expr, VarNode):
            vname = expr.name
            found_loc, lval = step_ctx.lookup_local(vname)
            if found_loc:
                return float(lval), z
            if vname in step_ctx.reserved:
                return float(step_ctx.reserved[vname]), z
            pdef: ParamDef | None = None
            if doc is not None:
                pdef = doc._lookup_param_in_scope(vname, scope_node)
                if pdef is None:
                    found_attr = doc._find_attr_on_scope(vname, scope_node)
                    if isinstance(found_attr, ParamDef):
                        pdef = found_attr
            if pdef is not None:
                id_vals = getattr(step_ctx, "_solver_id_values", None)
                if (
                    pdef.expr is not None
                    and pdef.id not in visiting
                    and not (id_vals is not None and pdef.id in id_vals)
                ):
                    target_scope = pdef.owner_node or pdef.scope_node
                    if target_scope is None:
                        target_scope = (
                            scope_node
                            if (doc is None or doc._lookup_param_in_scope(pdef.name, scope_node) is pdef)
                            else doc.root
                        )
                    sub_step_ctx = self._rebind_step_ctx(
                        step_ctx,
                        target_scope,
                        doc,
                        preserve_locals=False,
                    )
                    return self._eval_expr_dual(
                        pdef.expr,
                        sub_step_ctx,
                        target_scope,
                        point_duals,
                        l_inv,
                        d_l,
                        id_to_idx,
                        name_to_idx,
                        p_len,
                        doc,
                        visiting | {pdef.id},
                        need_grad,
                        doc_param_ids=doc_param_ids,
                        id_bound_names=id_bound_names,
                    )
                try:
                    val = float(step_ctx.lookup_var(vname, expr.source_file, expr.source_line))
                except ExprEvalError:
                    id_vals = getattr(step_ctx, "_solver_id_values", None)
                    val = (
                        float(id_vals[pdef.id])
                        if (id_vals is not None and pdef.id in id_vals)
                        else float(pdef.initial_value)
                    )
                if need_grad:
                    if pdef.id in id_to_idx:
                        g = z.copy()
                        g[id_to_idx[pdef.id]] = 1.0
                        return val, g
                    if (
                        (doc is None or not pdef.is_local)
                        and not pdef.is_auto
                        and pdef.name in name_to_idx
                        and not (
                            doc is not None
                            and pdef.id in doc_param_ids
                            and pdef.name in id_bound_names
                        )
                    ):
                        g = z.copy()
                        g[name_to_idx[pdef.name]] = 1.0
                        return val, g
                return val, z
            val = float(step_ctx.lookup_var(vname, expr.source_file, expr.source_line))
            if need_grad and vname in name_to_idx:
                g = z.copy()
                g[name_to_idx[vname]] = 1.0
                return val, g
            return val, z

        if isinstance(expr, UnaryOpNode):
            if expr.op == "!":
                return float(expr.eval_float(step_ctx)), z
            xv, xg = self._eval_expr_dual(
                expr.operand,
                step_ctx,
                scope_node,
                point_duals,
                l_inv,
                d_l,
                id_to_idx,
                name_to_idx,
                p_len,
                doc,
                visiting,
                need_grad,
                _normalized=True,
                doc_param_ids=doc_param_ids,
                id_bound_names=id_bound_names,
            )
            if expr.op == "-":
                return -xv, (-xg if need_grad else z)
            if expr.op == "+":
                return xv, (xg if need_grad else z)
            raise RigidBodyError(f"Unknown unary operator {expr.op!r}")

        if isinstance(expr, BinaryOpNode):
            op = expr.op
            if op in ("&&", "||", "==", "!=", "<", "<=", ">", ">="):
                return float(expr.eval_float(step_ctx)), z
            lv, lg = self._eval_expr_dual(
                expr.left,
                step_ctx,
                scope_node,
                point_duals,
                l_inv,
                d_l,
                id_to_idx,
                name_to_idx,
                p_len,
                doc,
                visiting,
                need_grad,
                _normalized=True,
                doc_param_ids=doc_param_ids,
                id_bound_names=id_bound_names,
            )
            rv, rg = self._eval_expr_dual(
                expr.right,
                step_ctx,
                scope_node,
                point_duals,
                l_inv,
                d_l,
                id_to_idx,
                name_to_idx,
                p_len,
                doc,
                visiting,
                need_grad,
                _normalized=True,
                doc_param_ids=doc_param_ids,
                id_bound_names=id_bound_names,
            )
            if op == "+":
                return lv + rv, (lg + rg if need_grad else z)
            if op == "-":
                return lv - rv, (lg - rg if need_grad else z)
            if op == "*":
                return lv * rv, (lg * rv + lv * rg if need_grad else z)
            if op == "/":
                if rv == 0.0:
                    raise ExprEvalError("Division by zero", expr.source_file, expr.source_line)
                return lv / rv, ((lg * rv - lv * rg) / (rv * rv) if need_grad else z)
            if op == "^":
                res = math.pow(lv, rv)
                if not need_grad:
                    return res, z
                if not np.any(rg != 0.0):
                    if rv == 0.0:
                        return 1.0, z
                    if rv == 1.0:
                        return lv, lg
                    return res, (rv * math.pow(lv, rv - 1.0)) * lg
                # General f^g
                if lv <= 0.0:
                    raise ExprEvalError(
                        f"Cannot differentiate {lv}^{rv} wrt exponent",
                        expr.source_file,
                        expr.source_line,
                    )
                return res, res * (rg * math.log(lv) + rv * lg / lv)
            return float(expr.eval_float(step_ctx)), z

        if isinstance(expr, CallNode):
            fn = expr.func
            if fn == "Load_Eval" and len(expr.args) == 1:
                return self._eval_expr_dual(
                    expr.args[0],
                    step_ctx,
                    scope_node,
                    point_duals,
                    l_inv,
                    d_l,
                    id_to_idx,
                    name_to_idx,
                    p_len,
                    doc,
                    visiting,
                    need_grad,
                    _normalized=True,
                    doc_param_ids=doc_param_ids,
                    id_bound_names=id_bound_names,
                )
            if fn == "If" and len(expr.args) == 3:
                cond_val = expr.args[0].eval(step_ctx)
                branch = expr.args[1] if (bool(cond_val) if isinstance(cond_val, str) else cond_val != 0.0) else expr.args[2]
                return self._eval_expr_dual(
                    branch,
                    step_ctx,
                    scope_node,
                    point_duals,
                    l_inv,
                    d_l,
                    id_to_idx,
                    name_to_idx,
                    p_len,
                    doc,
                    visiting,
                    need_grad,
                    _normalized=True,
                    doc_param_ids=doc_param_ids,
                    id_bound_names=id_bound_names,
                )
            if fn == "Get" and len(expr.args) == 1:
                key = _extract_str_or_ident(expr.args[0], step_ctx)
                name_ovs_g = getattr(step_ctx, "_solver_name_overrides", None)
                if name_ovs_g is not None and key in name_ovs_g:
                    return float(expr.eval_float(step_ctx)), z
                if key in _LIVE_RESERVED_GET_KEYS and key in step_ctx.reserved:
                    return float(expr.eval_float(step_ctx)), z
                pdef_g: ParamDef | None = None
                has_nonparam_attr_g = False
                if doc is not None:
                    pdef_g = doc._lookup_param_in_scope(key, scope_node)
                    found_g = doc._find_attr_on_scope(key, scope_node)
                    if pdef_g is not None and (pdef_g.is_local or found_g is None or found_g is pdef_g):
                        pass
                    elif isinstance(found_g, ParamDef):
                        pdef_g = found_g
                    elif found_g is not None:
                        pdef_g = None
                        has_nonparam_attr_g = True
                id_vals_g = getattr(step_ctx, "_solver_id_values", None)
                if (
                    pdef_g is not None
                    and pdef_g.expr is not None
                    and pdef_g.id not in visiting
                    and not (id_vals_g is not None and pdef_g.id in id_vals_g)
                ):
                    target_scope = pdef_g.owner_node or pdef_g.scope_node
                    if target_scope is None:
                        target_scope = (
                            scope_node
                            if (doc is None or doc._lookup_param_in_scope(pdef_g.name, scope_node) is pdef_g)
                            else doc.root
                        )
                    sub_step_ctx = self._rebind_step_ctx(
                        step_ctx,
                        target_scope,
                        doc,
                        preserve_locals=False,
                    )
                    return self._eval_expr_dual(
                        pdef_g.expr,
                        sub_step_ctx,
                        target_scope,
                        point_duals,
                        l_inv,
                        d_l,
                        id_to_idx,
                        name_to_idx,
                        p_len,
                        doc,
                        visiting | {pdef_g.id},
                        need_grad,
                        doc_param_ids=doc_param_ids,
                        id_bound_names=id_bound_names,
                    )
                val = float(expr.eval_float(step_ctx))
                if not need_grad:
                    return val, z
                if pdef_g is not None:
                    if pdef_g.id in id_to_idx:
                        g = z.copy()
                        g[id_to_idx[pdef_g.id]] = 1.0
                        return val, g
                if (
                    (pdef_g is None and not has_nonparam_attr_g)
                    or (
                        pdef_g is not None
                        and (doc is None or not pdef_g.is_local)
                        and not pdef_g.is_auto
                        and not (
                            doc is not None
                            and pdef_g.id in doc_param_ids
                            and key in id_bound_names
                        )
                    )
                ) and key in name_to_idx:
                    g = z.copy()
                    g[name_to_idx[key]] = 1.0
                    return val, g
                return val, z

            if fn == "Pow" and len(expr.args) == 2:
                return self._eval_expr_dual(
                    BinaryOpNode("^", expr.args[0], expr.args[1], expr.source_file, expr.source_line),
                    step_ctx,
                    scope_node,
                    point_duals,
                    l_inv,
                    d_l,
                    id_to_idx,
                    name_to_idx,
                    p_len,
                    doc,
                    visiting,
                    need_grad,
                    _normalized=True,
                    doc_param_ids=doc_param_ids,
                    id_bound_names=id_bound_names,
                )

            if fn in ("ArcTan2", "Atan2") and len(expr.args) == 2:
                yv, yg = self._eval_expr_dual(
                    expr.args[0], step_ctx, scope_node, point_duals, l_inv, d_l, id_to_idx, name_to_idx, p_len, doc, visiting, need_grad, _normalized=True, doc_param_ids=doc_param_ids, id_bound_names=id_bound_names
                )
                xv, xg = self._eval_expr_dual(
                    expr.args[1], step_ctx, scope_node, point_duals, l_inv, d_l, id_to_idx, name_to_idx, p_len, doc, visiting, need_grad, _normalized=True, doc_param_ids=doc_param_ids, id_bound_names=id_bound_names
                )
                r2 = xv * xv + yv * yv
                val = math.atan2(yv, xv)
                if not need_grad or r2 <= 0.0:
                    return val, z
                return val, (xv * yg - yv * xg) / r2

            if fn in ("Min", "Max") and len(expr.args) >= 1:
                items = [
                    self._eval_expr_dual(
                        a, step_ctx, scope_node, point_duals, l_inv, d_l, id_to_idx, name_to_idx, p_len, doc, visiting, need_grad, _normalized=True, doc_param_ids=doc_param_ids, id_bound_names=id_bound_names
                    )
                    for a in expr.args
                ]
                chosen = min(items, key=lambda it: it[0]) if fn == "Min" else max(items, key=lambda it: it[0])
                return chosen

            if fn in (
                "Abs",
                "Sqrt",
                "Sin",
                "Cos",
                "Cos_Approx",
                "Tan",
                "Sinh",
                "Cosh",
                "Tanh",
                "ArcSin",
                "Asin",
                "ArcCos",
                "Acos",
                "ArcTan",
                "Atan",
                "Ln",
                "Log",
                "Log10",
                "Exp",
                "Erf_Approx",
                "Erfc_Approx",
                "Sign",
                "Round",
                "Floor",
                "Ceil",
                "Int",
            ) and len(expr.args) == 1:
                xv, xg = self._eval_expr_dual(
                    expr.args[0], step_ctx, scope_node, point_duals, l_inv, d_l, id_to_idx, name_to_idx, p_len, doc, visiting, need_grad, _normalized=True, doc_param_ids=doc_param_ids, id_bound_names=id_bound_names
                )
                val = float(CallNode(fn, [LiteralNode(xv)]).eval_float(step_ctx))
                if not need_grad or not np.any(xg != 0.0):
                    return val, z
                if fn == "Abs":
                    df = 1.0 if xv > 0.0 else (-1.0 if xv < 0.0 else 0.0)
                elif fn == "Sqrt":
                    df = 0.5 / val if val > 0.0 else 0.0
                elif fn == "Sin":
                    df = math.cos(xv)
                elif fn in ("Cos", "Cos_Approx"):
                    df = -math.sin(xv)
                elif fn == "Tan":
                    c = math.cos(xv)
                    df = 1.0 / (c * c)
                elif fn == "Sinh":
                    df = math.cosh(xv)
                elif fn == "Cosh":
                    df = math.sinh(xv)
                elif fn == "Tanh":
                    ch = math.cosh(xv)
                    df = 1.0 / (ch * ch)
                elif fn in ("ArcSin", "Asin"):
                    df = 1.0 / math.sqrt(max(1e-30, 1.0 - xv * xv))
                elif fn in ("ArcCos", "Acos"):
                    df = -1.0 / math.sqrt(max(1e-30, 1.0 - xv * xv))
                elif fn in ("ArcTan", "Atan"):
                    df = 1.0 / (1.0 + xv * xv)
                elif fn == "Ln":
                    df = 1.0 / xv
                elif fn in ("Log", "Log10"):
                    df = 1.0 / (xv * math.log(10.0))
                elif fn == "Exp":
                    df = val
                elif fn == "Erf_Approx":
                    df = (2.0 / math.sqrt(math.pi)) * math.exp(-xv * xv)
                elif fn == "Erfc_Approx":
                    df = -(2.0 / math.sqrt(math.pi)) * math.exp(-xv * xv)
                else:
                    df = 0.0
                return val, df * xg

            if fn in step_ctx.functions and not step_ctx.functions[fn].noinline:
                ufn = step_ctx.functions[fn]
                if (
                    len(expr.args) == len(ufn.params)
                    and not isinstance(ufn.body, BlockExprNode)
                    and not _expr_contains_scoped(ufn.body, step_ctx.functions, frozenset({fn}))
                ):
                    inlined = ufn.body.substitute(dict(zip(ufn.params, expr.args)))
                    return self._eval_expr_dual(
                        inlined, step_ctx, scope_node, point_duals, l_inv, d_l, id_to_idx, name_to_idx, p_len, doc, visiting, need_grad, doc_param_ids=doc_param_ids, id_bound_names=id_bound_names
                    )

        # Fallback for BlockExprNode / Sum / For / complex CallNode: central FD over active params, point_duals & l_inv
        val = float(expr.eval_float(step_ctx))
        if not need_grad or p_len == 0:
            return val, z
        grad = z.copy()
        raw_solver_ids = getattr(step_ctx, "_solver_id_values", None)
        params_by_id: dict[int, ParamDef] = (
            {p.id: p for p in doc.params.all_params} if doc is not None else {}
        )
        base_names: dict[str, Any] = dict(getattr(step_ctx, "_solver_name_overrides", None) or {})
        clean_ctx = self._rebind_step_ctx(step_ctx, scope_node, doc, preserve_locals=False)
        if raw_solver_ids is not None:
            base_ids: dict[int, float] = dict(raw_solver_ids)
        else:
            base_ids = {}
            if doc is not None:
                scope_ctx_cache: dict[int, EvalContext] = {}
                if scope_node is not None:
                    scope_ctx_cache[id(scope_node)] = clean_ctx
                for p in doc.params.all_params:
                    if p.expr is not None:
                        continue
                    if p.is_anonymous or p.is_auto:
                        base_ids[p.id] = float(p.initial_value)
                        continue
                    t_scope = p.owner_node or p.scope_node
                    if t_scope is None:
                        t_scope = scope_node if doc._lookup_param_in_scope(p.name, scope_node) is p else doc.root
                    if doc._lookup_param_in_scope(p.name, t_scope) is p:
                        sid = id(t_scope) if t_scope is not None else -1
                        p_ctx = scope_ctx_cache.get(sid)
                        if p_ctx is None:
                            p_ctx = self._rebind_step_ctx(
                                clean_ctx,
                                t_scope,
                                doc,
                                preserve_locals=False,
                            )
                            scope_ctx_cache[sid] = p_ctx
                        try:
                            if p_ctx.resolve_param is not None:
                                base_ids[p.id] = float(p_ctx.resolve_param(p.name))
                            elif p.name in p_ctx.params:
                                base_ids[p.id] = float(p_ctx.params[p.name])
                            else:
                                base_ids[p.id] = float(p.initial_value)
                        except ExprEvalError:
                            base_ids[p.id] = float(p.initial_value)
                    else:
                        base_ids[p.id] = float(p.initial_value)

                # Seed any non-ParamDef state variables referenced by expr or its ParamDef chain
                top_vars = {
                    vn
                    for vn in expr.referenced_vars(step_ctx.functions)
                    if not any(vn in fr for fr in step_ctx.locals_stack)
                }
                todo_vars: list[tuple[str, AstNode | None]] = [(vn, scope_node) for vn in top_vars]
                seen_pdef_ids: set[int] = set()
                while todo_vars:
                    vname, vscope = todo_vars.pop()
                    if vname in base_names or vname in clean_ctx.reserved or vname == "point_for_sites":
                        continue
                    pd_ref = doc._lookup_param_in_scope(vname, vscope)
                    if pd_ref is not None:
                        if pd_ref.expr is not None and pd_ref.id not in seen_pdef_ids:
                            seen_pdef_ids.add(pd_ref.id)
                            pd_scope = pd_ref.owner_node or pd_ref.scope_node or vscope
                            for dep_v in _normalize_point_calls(pd_ref.expr).referenced_vars(clean_ctx.functions):
                                todo_vars.append((dep_v, pd_scope))
                        continue
                    sid = id(vscope) if vscope is not None else -1
                    v_ctx = scope_ctx_cache.get(sid)
                    if v_ctx is None:
                        v_ctx = self._rebind_step_ctx(
                            clean_ctx,
                            vscope,
                            doc,
                            preserve_locals=False,
                        )
                        scope_ctx_cache[sid] = v_ctx
                    try:
                        v_val = v_ctx.lookup_var(vname)
                        if isinstance(v_val, (int, float)) and not isinstance(v_val, bool):
                            base_names[vname] = float(v_val)
                    except ExprEvalError:
                        pass
                for nm_k in name_to_idx:
                    if not nm_k or nm_k in base_names or nm_k in clean_ctx.reserved:
                        continue
                    if doc._lookup_param_in_scope(nm_k, scope_node) is None:
                        try:
                            v_val = clean_ctx.lookup_var(nm_k)
                            if isinstance(v_val, (int, float)) and not isinstance(v_val, bool):
                                base_names[nm_k] = float(v_val)
                        except ExprEvalError:
                            pass

        base_callbacks = {
            k: v
            for k, v in step_ctx.callbacks.items()
            if k not in ("Find_Child", "Point")
        }
        pts_snap = {k: v.copy() for k, (v, _) in point_duals.items()}
        raw_base = step_ctx
        while hasattr(raw_base, "_rigid_step_overlay"):
            overlay = getattr(raw_base, "_rigid_step_overlay")
            if isinstance(overlay, _RigidStepEvalContext):
                raw_base = overlay._base
            else:
                break

        def _fd_eval(
            idx: int,
            delta: float,
            id_ov: dict[int, float] | None = None,
            nm_ov: dict[str, float] | None = None,
        ) -> float:
            if doc is not None:
                m_ids = dict(base_ids)
                if id_ov:
                    m_ids.update(id_ov)
                m_nms = dict(base_names)
                if nm_ov:
                    m_nms.update(nm_ov)
                sub = build_scoped_eval_context(
                    doc,
                    m_ids,
                    name_overrides=m_nms or None,
                    scope_node=scope_node,
                    reserved=step_ctx.reserved,
                    rng=step_ctx._rng_box[0],
                    callbacks=base_callbacks,
                    param_esds=step_ctx.param_esds or None,
                    id_esds=getattr(step_ctx, "_solver_id_esds", None),
                )
                sub.functions = dict(step_ctx.functions)
            else:
                m_prm = dict(raw_base.params)
                if nm_ov:
                    m_prm.update(nm_ov)
                base_resolve = raw_base.resolve_param
                base_prm_there = raw_base.prm_there
                base_get_attr = raw_base.get_attr
                sub = EvalContext(
                    params=m_prm,
                    resolve_param=(
                        (
                            lambda n, _ov=nm_ov, _r=base_resolve: (
                                float(_ov[n]) if (_ov is not None and n in _ov) else _r(n)
                            )
                        )
                        if base_resolve is not None
                        else None
                    ),
                    resolve_error=raw_base.resolve_error,
                    get_attr=(
                        (
                            lambda *args, _ov=nm_ov, _g=base_get_attr: (
                                float(_ov[str(args[0])])
                                if (_ov is not None and len(args) == 1 and str(args[0]) in _ov)
                                else _g(*args)
                            )
                        )
                        if base_get_attr is not None
                        else None
                    ),
                    prm_there=(
                        (lambda n, _m=m_prm, _p=base_prm_there: (n in _m) or bool(_p(n)))
                        if base_prm_there is not None
                        else None
                    ),
                    obj_there=raw_base.obj_there,
                    eval_in_scope=raw_base.eval_in_scope,
                    is_bang_fixed=raw_base.is_bang_fixed,
                    functions=dict(step_ctx.functions),
                    reserved=dict(step_ctx.reserved),
                    callbacks=dict(base_callbacks),
                    param_esds=dict(step_ctx.param_esds),
                    rng=raw_base._rng_box[0],
                )
            if step_ctx.locals_stack:
                sub.locals_stack = [dict(s) for s in step_ctx.locals_stack]
            if point_duals:
                pts_pert = {
                    k: (v0 + delta * j_pt[:, idx] if np.any(j_pt[:, idx] != 0.0) else v0)
                    for k, (v0, j_pt) in point_duals.items()
                }
            else:
                pts_pert = pts_snap
            if d_l is not None and np.any(d_l[:, :, idx] != 0.0):
                d_linv_idx = -(l_inv @ d_l[:, :, idx] @ l_inv)
                l_inv_pert = l_inv + delta * d_linv_idx
            else:
                l_inv_pert = l_inv
            sub = _RigidStepEvalContext(
                sub,
                pts_pert,
                l_inv_pert,
                doc=doc,
                scope_node=scope_node,
                forward_point_cart_fn=getattr(step_ctx, "_rigid_forward_point_cart_fn", None),
            ).make_ctx()
            return float(expr.eval_float(sub))

        idx_to_pid: dict[int, int] = {idx: pid for pid, idx in id_to_idx.items()}
        idx_to_name: dict[int, str] = {idx: nm for nm, idx in name_to_idx.items()}

        def _lookup_external_param_val(name: str) -> float:
            if clean_ctx.resolve_param is not None:
                return float(clean_ctx.resolve_param(name))
            if name in clean_ctx.params:
                return float(clean_ctx.params[name])
            raise ExprEvalError(f"Undefined parameter or variable {name!r}")

        for idx in range(p_len):
            pid = idx_to_pid.get(idx)
            nm = idx_to_name.get(idx)
            id_plus: dict[int, float] | None = None
            id_minus: dict[int, float] | None = None
            nm_plus: dict[str, float] | None = None
            nm_minus: dict[str, float] | None = None
            bv: float | None = None

            if pid is not None:
                pdef_pid = params_by_id.get(pid)
                if pid in base_ids:
                    bv = float(base_ids[pid])
                elif pdef_pid is not None:
                    if pdef_pid.expr is None:
                        bv = float(pdef_pid.initial_value)
                    else:
                        t_scope = pdef_pid.owner_node or pdef_pid.scope_node
                        if t_scope is None:
                            t_scope = (
                                scope_node
                                if (doc is None or doc._lookup_param_in_scope(pdef_pid.name, scope_node) is pdef_pid)
                                else doc.root
                            )
                        p_ctx = self._rebind_step_ctx(clean_ctx, t_scope, doc, preserve_locals=False)
                        try:
                            bv = float(pdef_pid.expr.eval_float(p_ctx))
                        except ExprEvalError:
                            bv = None
                if bv is not None and doc is not None:
                    h = 1e-6 * max(1.0, abs(bv))
                    id_plus = {pid: bv + h}
                    id_minus = {pid: bv - h}
                elif nm is not None:
                    try:
                        bv = _lookup_external_param_val(nm)
                        h = 1e-6 * max(1.0, abs(bv))
                        nm_plus = {nm: bv + h}
                        nm_minus = {nm: bv - h}
                    except ExprEvalError:
                        bv = None
            elif nm is not None:
                pd_by_name = doc._lookup_param_in_scope(nm, scope_node) if doc is not None else None
                if pd_by_name is not None and pd_by_name.expr is None:
                    if pd_by_name.id in base_ids:
                        bv = float(base_ids[pd_by_name.id])
                    else:
                        try:
                            bv = _lookup_external_param_val(nm)
                        except ExprEvalError:
                            bv = float(pd_by_name.initial_value)
                    h = 1e-6 * max(1.0, abs(bv))
                    id_plus = {pd_by_name.id: bv + h}
                    id_minus = {pd_by_name.id: bv - h}
                else:
                    try:
                        bv = _lookup_external_param_val(nm)
                        h = 1e-6 * max(1.0, abs(bv))
                        nm_plus = {nm: bv + h}
                        nm_minus = {nm: bv - h}
                    except ExprEvalError:
                        bv = None

            if bv is None:
                has_pt_dep = any(np.any(j_pt[:, idx] != 0.0) for _, j_pt in point_duals.values())
                has_l_dep = d_l is not None and bool(np.any(d_l[:, :, idx] != 0.0))
                if not has_pt_dep and not has_l_dep:
                    continue
                h = 1e-6

            try:
                vp = _fd_eval(idx, +h, id_ov=id_plus, nm_ov=nm_plus)
                vm = _fd_eval(idx, -h, id_ov=id_minus, nm_ov=nm_minus)
                grad[idx] += (vp - vm) / (2.0 * h)
            except (ZeroDivisionError, ValueError, OverflowError, ArithmeticError, ExprEvalError):
                pass
        return val, grad

    def _eval_slot_dual(
        self,
        slot: RigidParamSlot,
        step_ctx: EvalContext,
        point_duals: Mapping[str, tuple[np.ndarray, np.ndarray]],
        l_inv: np.ndarray,
        d_l: np.ndarray | None,
        id_to_idx: Mapping[int, int],
        name_to_idx: Mapping[str, int],
        p_len: int,
        doc: InpDocument | None,
        need_grad: bool,
        doc_param_ids: frozenset[int] = frozenset(),
        id_bound_names: frozenset[str] = frozenset(),
    ) -> tuple[float, np.ndarray]:
        z = np.zeros(p_len, dtype=np.float64) if need_grad and p_len > 0 else _EMPTY_GRAD
        pdef = slot.param_def
        if pdef is not None:
            scope = pdef.owner_node or pdef.scope_node
            if scope is None:
                scope = (
                    self.scope_node
                    if (doc is None or doc._lookup_param_in_scope(pdef.name, self.scope_node) is pdef)
                    else doc.root
                )
            if pdef.expr is not None:
                sub_step_ctx = self._rebind_step_ctx(
                    step_ctx,
                    scope,
                    doc,
                    preserve_locals=False,
                )
                return self._eval_expr_dual(
                    pdef.expr,
                    sub_step_ctx,
                    scope,
                    point_duals,
                    l_inv,
                    d_l,
                    id_to_idx,
                    name_to_idx,
                    p_len,
                    doc,
                    need_grad=need_grad,
                    doc_param_ids=doc_param_ids,
                    id_bound_names=id_bound_names,
                )
            # Scalar ParamDef — fast path via _solver_id_values avoids _rebind_step_ctx
            id_vals = getattr(step_ctx, "_solver_id_values", None)
            nm_ov = getattr(step_ctx, "_solver_name_overrides", None)
            if (
                id_vals is not None
                and nm_ov is None
                and pdef.id in id_vals
                and (
                    pdef.is_anonymous
                    or pdef.is_auto
                    or (
                        pdef.name not in step_ctx.reserved
                        and (doc is None or scope is pdef.owner_node or doc._lookup_param_in_scope(pdef.name, scope) is pdef)
                    )
                )
            ):
                val = float(id_vals[pdef.id])
            else:
                sub_step_ctx = self._rebind_step_ctx(
                    step_ctx,
                    scope,
                    doc,
                    preserve_locals=False,
                )
                if not pdef.is_anonymous and not pdef.is_auto:
                    try:
                        val = float(sub_step_ctx.lookup_var(pdef.name))
                    except ExprEvalError:
                        sub_id_vals = getattr(sub_step_ctx, "_solver_id_values", None)
                        val = float(sub_id_vals[pdef.id]) if (sub_id_vals is not None and pdef.id in sub_id_vals) else float(pdef.initial_value)
                else:
                    sub_id_vals = getattr(sub_step_ctx, "_solver_id_values", None)
                    val = float(sub_id_vals[pdef.id]) if (sub_id_vals is not None and pdef.id in sub_id_vals) else float(pdef.initial_value)
            if need_grad:
                if pdef.id in id_to_idx:
                    g = z.copy()
                    g[id_to_idx[pdef.id]] = 1.0
                    return val, g
                if (
                    (doc is None or not pdef.is_local)
                    and not pdef.is_auto
                    and pdef.name in name_to_idx
                    and not (
                        doc is not None
                        and pdef.id in doc_param_ids
                        and pdef.name in id_bound_names
                    )
                ):
                    g = z.copy()
                    g[name_to_idx[pdef.name]] = 1.0
                    return val, g
            return val, z

        if slot.expr is not None:
            return self._eval_expr_dual(
                slot.expr,
                step_ctx,
                self.scope_node,
                point_duals,
                l_inv,
                d_l,
                id_to_idx,
                name_to_idx,
                p_len,
                doc,
                need_grad=need_grad,
                doc_param_ids=doc_param_ids,
                id_bound_names=id_bound_names,
            )

        if slot.param_key is not None and isinstance(slot.param_key, str):
            try:
                val = float(step_ctx.lookup_var(slot.param_key))
            except ExprEvalError:
                val = float(slot.constant)
            if need_grad and slot.param_key in name_to_idx:
                g = z.copy()
                g[name_to_idx[slot.param_key]] = 1.0
                return val, g
            return val, z

        return float(slot.constant), z

    def _run_pipeline(
        self,
        eval_ctx: EvalContext,
        *,
        need_jacobian: bool,
        param_ids: Sequence[int | None] = (),
        param_names: Sequence[str] = (),
        param_specs: Sequence[ActiveParamSpec] | None = None,
        cell: UnitCell | StrNode | Sequence[float] | None = None,
        cell_param_names: Mapping[str, int | str] | None = None,
        doc: InpDocument | None = None,
        space_group: SpaceGroup | str | None = None,
    ) -> RigidBodyEvalResult:
        eff_doc = doc or self.doc or getattr(eval_ctx, "_solver_doc", None)
        _solver_ids_map = getattr(eval_ctx, "_solver_id_values", None)
        _cache_slot: dict[Any, Any] | None = None
        _cache_key_base: Any = None
        _cache_key_jac: Any = None
        if (
            _solver_ids_map is not None
            and eff_doc is not None
            and eff_doc is self.doc
            and cell_param_names is None
            and (cell is None or isinstance(cell, UnitCell))
            and not getattr(eval_ctx, "name_overrides", None)
            and not getattr(eval_ctx, "extra_id_values", None)
        ):
            _ref_pair = getattr(self, "_cached_ref_ids_names_pair", None)
            if _ref_pair is None:
                _r_ids, _r_nms = self.referenced_param_ids_and_names()
                _r_ids_t = tuple(sorted(_r_ids))
                _r_nms_t = tuple(sorted(_r_nms))
                _fns_rb = eff_doc.functions if eff_doc is not None else None
                _has_scoped_rb = False
                for _op_rb in self.ops:
                    if isinstance(_op_rb, RigidPointSpec):
                        _slots_rb = (*_op_rb.u_cart, *_op_rb.u_frac)
                    elif isinstance(_op_rb, RigidZMatrixSpec):
                        _slots_rb = tuple(_s for _, _s in _op_rb.refs)
                    elif isinstance(_op_rb, RigidRotateSpec):
                        _slots_rb = (_op_rb.angle, *_op_rb.q_cart, *_op_rb.q_frac)
                    elif isinstance(_op_rb, RigidTranslateSpec):
                        _slots_rb = (*_op_rb.t_cart, *_op_rb.t_frac, _op_rb.rand_xyz)
                    else:
                        _slots_rb = ()
                    for _sl_rb in _slots_rb:
                        if _sl_rb is not None:
                            if _sl_rb.expr is not None and _expr_contains_scoped(_sl_rb.expr, _fns_rb):
                                _has_scoped_rb = True
                                break
                            if (
                                _sl_rb.param_def is not None
                                and _sl_rb.param_def.expr is not None
                                and _expr_contains_scoped(_sl_rb.param_def.expr, _fns_rb)
                            ):
                                _has_scoped_rb = True
                                break
                    if _has_scoped_rb:
                        break
                _has_vol = _has_scoped_rb or any(
                    nm in ("Iter", "Cycle", "Cycle_Iter", "T", "r_wp", "Get") for nm in _r_nms_t
                )
                _ref_pair = (_r_ids_t, _r_nms_t, _has_vol)
                try:
                    setattr(self, "_cached_ref_ids_names_pair", _ref_pair)
                except Exception:
                    pass
            _r_ids_t, _r_nms_t, _has_vol = _ref_pair
            if not _has_vol:
                _res_ev = eval_ctx.reserved
                _cb_ev = eval_ctx.callbacks
                if (
                    (not _res_ev or not any((nm in _res_ev and nm not in _CELL_KEYS) for nm in _r_nms_t))
                    and (not _cb_ev or not any(nm in _cb_ev for nm in _r_nms_t))
                ):
                    _bc_c = cell if isinstance(cell, UnitCell) else self.cell
                    _sg_c = _coerce_space_group(space_group) or self.space_group
                    _cell_sig = (
                        round(float(_bc_c.a), 15),
                        round(float(_bc_c.b), 15),
                        round(float(_bc_c.c), 15),
                        round(float(_bc_c.al), 15),
                        round(float(_bc_c.be), 15),
                        round(float(_bc_c.ga), 15),
                    )
                    _id_vals_sig = tuple((pid, _solver_ids_map[pid]) for pid in _r_ids_t if pid in _solver_ids_map)
                    _ctx_p = eval_ctx.params
                    _nm_vals_sig = (
                        tuple(
                            (k, float(_ctx_p[k]))
                            for k in _r_nms_t
                            if k in _ctx_p and isinstance(_ctx_p[k], (int, float)) and not isinstance(_ctx_p[k], bool)
                        )
                        if (_ctx_p and _r_nms_t)
                        else ()
                    )
                    _res_vals_sig = (
                        tuple(
                            (nm, float(_res_ev[nm]))
                            for nm in _r_nms_t
                            if nm not in _CELL_KEYS and nm in _res_ev and isinstance(_res_ev[nm], (int, float)) and not isinstance(_res_ev[nm], bool)
                        )
                        if (_res_ev and _r_nms_t)
                        else ()
                    )
                    _cache_slot = getattr(eff_doc, "_rb_solver_eval_cache", None)
                    if _cache_slot is None:
                        _cache_slot = {}
                        try:
                            setattr(eff_doc, "_rb_solver_eval_cache", _cache_slot)
                        except Exception:
                            _cache_slot = None
                    if _cache_slot is not None:
                        _mdl_key = (id(self.scope_node), self.bound_site_names, len(self.ops))
                        _cache_key_base = (
                            _mdl_key,
                            _cell_sig,
                            _sg_c.hm_symbol if _sg_c is not None else None,
                            _id_vals_sig,
                            _nm_vals_sig,
                            _res_vals_sig,
                        )
                        if need_jacobian:
                            if param_specs is not None:
                                _cache_key_jac = tuple(int(sp.param_id) if sp.param_id is not None else sp.name for sp in param_specs)
                            elif param_ids or param_names:
                                _p_c_n = max(len(param_ids), len(param_names))
                                _cache_key_jac = tuple(
                                    int(param_ids[j]) if (j < len(param_ids) and param_ids[j] is not None) else str(param_names[j] if j < len(param_names) else "")
                                    for j in range(_p_c_n)
                                )
                            else:
                                _ctx_pids_c = getattr(eval_ctx, "_solver_param_ids", None)
                                _ctx_pnms_c = getattr(eval_ctx, "_solver_param_names", None)
                                if _ctx_pids_c is not None and _ctx_pnms_c is not None and len(_ctx_pids_c) == len(_ctx_pnms_c):
                                    _cache_key_jac = tuple(
                                        int(pid) if pid is not None else str(nm)
                                        for pid, nm in zip(_ctx_pids_c, _ctx_pnms_c)
                                    )
                                else:
                                    _cache_key_jac = "default"
                        _mdl_bucket = _cache_slot.get(_mdl_key)
                        _hit = _mdl_bucket.get(_cache_key_base) if _mdl_bucket is not None else None
                        if _hit is not None:
                            if not need_jacobian:
                                return _hit[1]
                            if _hit[0] == _cache_key_jac and _hit[1].jacobian_frac is not None:
                                return _hit[1]

        if param_specs is not None:
            p_ids: list[int | None] = [sp.param_id for sp in param_specs]
            p_names: list[str] = [sp.name for sp in param_specs]
            p_defs: list[ParamDef | None] = [sp.param_def for sp in param_specs]
        elif param_ids or param_names:
            p_cnt = max(len(param_ids), len(param_names))
            p_ids = [param_ids[j] if j < len(param_ids) else None for j in range(p_cnt)]
            p_names = [str(param_names[j]) if j < len(param_names) else "" for j in range(p_cnt)]
            p_defs = [None] * p_cnt
        elif need_jacobian:
            ctx_pids = getattr(eval_ctx, "_solver_param_ids", None)
            ctx_pnames = getattr(eval_ctx, "_solver_param_names", None)
            if ctx_pids is not None and ctx_pnames is not None and len(ctx_pids) == len(ctx_pnames):
                p_ids = list(ctx_pids)
                p_names = [str(n) for n in ctx_pnames]
                p_defs = [None] * len(p_names)
            else:
                p_ids, p_names, p_defs = self._collect_default_params(eval_ctx, eff_doc)
        else:
            p_ids, p_names, p_defs = [], [], []

        p_len = len(p_names)
        param_keys: list[int | str] = []
        id_to_idx: dict[int, int] = {}
        name_to_idx: dict[str, int] = {}
        doc_param_ids: set[int] = (
            {p.id for p in eff_doc.params.all_params} if (need_jacobian and eff_doc is not None) else set()
        )
        for j in range(p_len):
            pid = p_ids[j]
            pname = p_names[j]
            pdef_j = p_defs[j]
            if pid is not None:
                id_to_idx[int(pid)] = j
            allow_name = (
                pdef_j is None
                or not pdef_j.is_local
                or eff_doc is None
                or (
                    pid is not None
                    and int(pid) not in doc_param_ids
                    and eff_doc._lookup_param_in_scope(pname, self.scope_node) is None
                )
            )
            if pname and not pname.startswith("__anon_") and allow_name:
                name_to_idx.setdefault(pname, j)
            param_keys.append(int(pid) if pid is not None else pname)
        frozen_doc_param_ids: frozenset[int] = frozenset(doc_param_ids)
        id_bound_names: frozenset[str] = frozenset(
            pname for pname, idx in name_to_idx.items() if p_ids[idx] is not None
        )

        # Resolve unit cell, space group & cell parameter derivatives
        eff_sg = _coerce_space_group(space_group)
        if eff_sg is None and isinstance(cell, StrNode):
            eff_sg = _coerce_space_group(cell)
        if eff_sg is None:
            eff_sg = self.space_group

        if cell is not None:
            base_cell, cell_defs = _coerce_unit_cell(cell, eval_ctx)
        else:
            base_cell = self.cell
            cell_defs = dict(self.cell_param_defs)

        base_cell_vals = {
            "a": float(base_cell.a),
            "b": float(base_cell.b),
            "c": float(base_cell.c),
            "al": float(base_cell.al),
            "be": float(base_cell.be),
            "ga": float(base_cell.ga),
        }

        def _eval_cell_comp(key: str) -> tuple[float, np.ndarray]:
            z = np.zeros(p_len, dtype=np.float64)
            if cell_param_names and key in cell_param_names:
                ref = cell_param_names[key]
                if isinstance(ref, int) and ref in id_to_idx:
                    idx = id_to_idx[ref]
                    pname = p_names[idx]
                    val = base_cell_vals[key]
                    if pname:
                        try:
                            val = float(eval_ctx.lookup_var(pname))
                        except ExprEvalError:
                            pass
                    if need_jacobian:
                        g = z.copy()
                        g[idx] = 1.0
                        return val, g
                    return val, z
                if isinstance(ref, str):
                    try:
                        val = float(eval_ctx.lookup_var(ref))
                    except ExprEvalError:
                        val = base_cell_vals[key]
                    if need_jacobian and ref in name_to_idx:
                        g = z.copy()
                        g[name_to_idx[ref]] = 1.0
                        return val, g
                    return val, z
            if key in cell_defs:
                slot = RigidParamSlot.from_value(cell_defs[key])
                return self._eval_slot_dual(
                    slot,
                    eval_ctx,
                    {},
                    np.eye(3, dtype=np.float64),
                    None,
                    id_to_idx,
                    name_to_idx,
                    p_len,
                    eff_doc,
                    need_jacobian,
                    doc_param_ids=frozen_doc_param_ids,
                    id_bound_names=id_bound_names,
                )
            return base_cell_vals[key], z

        if (cell is None and (cell_defs or cell_param_names)) or isinstance(cell, StrNode) or cell_param_names:
            lc = eff_sg.lattice_constraints() if eff_sg is not None else None
            cell_duals: dict[str, tuple[float, np.ndarray]] = {}
            for k in _CELL_KEYS:
                has_explicit = (cell_param_names is not None and k in cell_param_names) or (k in cell_defs)
                if has_explicit:
                    cell_duals[k] = _eval_cell_comp(k)
                elif lc is not None and k in lc.tied_lengths and lc.tied_lengths[k] in cell_duals:
                    mv, mg = cell_duals[lc.tied_lengths[k]]
                    cell_duals[k] = (mv, mg.copy())
                elif lc is not None and k in lc.tied_angles and lc.tied_angles[k] in cell_duals:
                    mv, mg = cell_duals[lc.tied_angles[k]]
                    cell_duals[k] = (mv, mg.copy())
                elif lc is not None and k in lc.fixed_angles:
                    cell_duals[k] = (float(lc.fixed_angles[k]), np.zeros(p_len, dtype=np.float64))
                else:
                    cell_duals[k] = _eval_cell_comp(k)
            l_mat, l_inv, d_l = _eval_dual_orthog_matrix(
                cell_duals["a"],
                cell_duals["b"],
                cell_duals["c"],
                cell_duals["al"],
                cell_duals["be"],
                cell_duals["ga"],
                p_len,
            )
        else:
            l_mat = base_cell.orthogonalization_matrix
            l_inv = np.linalg.inv(l_mat)
            d_l = None

        dom = _get_native_domain()
        if dom is not None and hasattr(dom, "eval_rigid_body_pipeline_native"):
            plan = self._get_native_plan()
            if plan is not None:
                (
                    n_pts,
                    n_slots,
                    site_names,
                    bound_pts,
                    op_kinds_arr,
                    op_args_arr,
                    tgt_idx_arr,
                    const_slots,
                    direct_pdef_slots,
                    expr_slots,
                ) = plan
                if len(site_names) == 0:
                    return RigidBodyEvalResult(
                        site_names=(),
                        frac_coords=np.zeros((0, 3), dtype=np.float64),
                        cart_coords=np.zeros((0, 3), dtype=np.float64),
                        jacobian_frac=np.zeros((0, p_len), dtype=np.float64) if need_jacobian else None,
                        jacobian_cart=np.zeros((0, p_len), dtype=np.float64) if need_jacobian else None,
                        param_keys=tuple(param_keys),
                    )
                slot_vals = np.zeros(n_slots, dtype=np.float64)
                slot_jac = (
                    np.zeros((n_slots, p_len), dtype=np.float64)
                    if (need_jacobian and p_len > 0)
                    else np.zeros((0, 0), dtype=np.float64)
                )
                for si, cval in const_slots:
                    slot_vals[si] = cval
                id_vals = getattr(eval_ctx, "_solver_id_values", None)
                res_fn = eval_ctx.resolve_param
                ctx_params = eval_ctx.params
                for si, pd in direct_pdef_slots:
                    if id_vals is not None and pd.id in id_vals:
                        slot_vals[si] = float(id_vals[pd.id])
                    elif res_fn is not None and not pd.is_local and not pd.is_anonymous and not pd.is_auto:
                        try:
                            slot_vals[si] = float(res_fn(pd.name))
                        except ExprEvalError:
                            slot_vals[si] = float(pd.initial_value)
                    elif pd.name in ctx_params and not pd.is_local and not pd.is_anonymous and not pd.is_auto:
                        slot_vals[si] = float(ctx_params[pd.name])
                    else:
                        slot_vals[si] = float(pd.initial_value)
                    if need_jacobian and p_len > 0:
                        if pd.id in id_to_idx:
                            slot_jac[si, id_to_idx[pd.id]] = 1.0
                        elif pd.name in name_to_idx:
                            slot_jac[si, name_to_idx[pd.name]] = 1.0
                if expr_slots:
                    expr_ctx = _RigidStepEvalContext(
                        eval_ctx,
                        {},
                        l_inv,
                        doc=eff_doc,
                        scope_node=self.scope_node,
                    ).make_ctx()
                    for si, sl in expr_slots:
                        v_sl, g_sl = self._eval_slot_dual(
                            sl,
                            expr_ctx,
                            {},
                            l_inv,
                            d_l,
                            id_to_idx,
                            name_to_idx,
                            p_len,
                            eff_doc,
                            need_jacobian,
                            doc_param_ids=frozen_doc_param_ids,
                            id_bound_names=id_bound_names,
                        )
                        slot_vals[si] = float(v_sl)
                        if need_jacobian and p_len > 0:
                            slot_jac[si, :] = g_sl
                l_mat_c = np.ascontiguousarray(l_mat, dtype=np.float64)
                l_inv_c = np.ascontiguousarray(l_inv, dtype=np.float64)
                d_l_c = (
                    np.ascontiguousarray(d_l, dtype=np.float64)
                    if (need_jacobian and d_l is not None and d_l.shape == (3, 3, p_len) and p_len > 0)
                    else np.zeros((0, 0, 0), dtype=np.float64)
                )
                try:
                    frac_c, cart_c, jfrac_c, jcart_c = dom.eval_rigid_body_pipeline_native(
                        l_mat_c,
                        l_inv_c,
                        d_l_c,
                        int(n_pts),
                        op_kinds_arr,
                        op_args_arr,
                        tgt_idx_arr,
                        slot_vals,
                        slot_jac,
                        bound_pts,
                        int(p_len),
                        bool(need_jacobian),
                    )
                except ValueError as exc:
                    msg = str(exc)
                    if msg.startswith("RigidBodyCollinearError:"):
                        raise RigidBodyCollinearError(msg.split(":", 1)[1].strip()) from exc
                    if msg.startswith("RigidBodyError:"):
                        raise RigidBodyError(msg.split(":", 1)[1].strip()) from exc
                    raise
                out_nat_res = RigidBodyEvalResult(
                    site_names=site_names,
                    frac_coords=np.asarray(frac_c, dtype=np.float64),
                    cart_coords=np.asarray(cart_c, dtype=np.float64),
                    jacobian_frac=np.asarray(jfrac_c, dtype=np.float64) if need_jacobian else None,
                    jacobian_cart=np.asarray(jcart_c, dtype=np.float64) if need_jacobian else None,
                    param_keys=tuple(param_keys),
                )
                if _cache_slot is not None and _cache_key_base is not None:
                    _mb = _cache_slot.setdefault(_mdl_key, {})
                    if _cache_key_base not in _mb and len(_mb) >= 32:
                        _mb.pop(next(iter(_mb)))
                    _mb[_cache_key_base] = (_cache_key_jac if need_jacobian else None, out_nat_res)
                return out_nat_res

        points_cart: dict[str, np.ndarray] = {}
        points_jac: dict[str, np.ndarray] = {}
        point_duals: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        point_order: list[str] = []
        known_all = set(self.all_point_names) | set(self.site_initial_xyz.keys())

        def _vec_dual_from_slots(
            cart_slots: tuple[RigidParamSlot | None, RigidParamSlot | None, RigidParamSlot | None],
            frac_slots: tuple[RigidParamSlot | None, RigidParamSlot | None, RigidParamSlot | None],
            op_in_fc: bool | None,
            step_ctx: EvalContext,
        ) -> tuple[np.ndarray, np.ndarray]:
            eff_in_fc = op_in_fc if op_in_fc is not None else self.default_in_fc
            v_total = np.zeros(3, dtype=np.float64)
            j_total = np.zeros((3, p_len), dtype=np.float64)

            # Cart-named slots (`ux/tx/qx`)
            if any(s is not None for s in cart_slots):
                vc = np.zeros(3, dtype=np.float64)
                jc = np.zeros((3, p_len), dtype=np.float64)
                for ax_i, sl in enumerate(cart_slots):
                    if sl is not None:
                        val_i, g_i = self._eval_slot_dual(
                            sl, step_ctx, point_duals, l_inv, d_l, id_to_idx, name_to_idx, p_len, eff_doc, need_jacobian, doc_param_ids=frozen_doc_param_ids, id_bound_names=id_bound_names
                        )
                        vc[ax_i] = val_i
                        if need_jacobian:
                            jc[ax_i, :] = g_i
                if eff_in_fc is True:
                    v_total = v_total + l_mat @ vc
                    if need_jacobian:
                        j_total = j_total + l_mat @ jc
                        if d_l is not None:
                            j_total = j_total + np.einsum("ijk,j->ik", d_l, vc)
                else:
                    v_total = v_total + vc
                    if need_jacobian:
                        j_total = j_total + jc

            # Frac-named slots (`ua/ta/qa`)
            if any(s is not None for s in frac_slots):
                vf = np.zeros(3, dtype=np.float64)
                jf = np.zeros((3, p_len), dtype=np.float64)
                for ax_i, sl in enumerate(frac_slots):
                    if sl is not None:
                        val_i, g_i = self._eval_slot_dual(
                            sl, step_ctx, point_duals, l_inv, d_l, id_to_idx, name_to_idx, p_len, eff_doc, need_jacobian, doc_param_ids=frozen_doc_param_ids, id_bound_names=id_bound_names
                        )
                        vf[ax_i] = val_i
                        if need_jacobian:
                            jf[ax_i, :] = g_i
                if eff_in_fc is False:
                    v_total = v_total + vf
                    if need_jacobian:
                        j_total = j_total + jf
                else:
                    v_total = v_total + l_mat @ vf
                    if need_jacobian:
                        j_total = j_total + l_mat @ jf
                        if d_l is not None:
                            j_total = j_total + np.einsum("ijk,j->ik", d_l, vf)

            return v_total, j_total

        for op_idx, op in enumerate(self.ops):
            forward_dual_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            forward_resolving: set[str] = set()

            def _resolve_forward_dual(pt_nm: str) -> tuple[np.ndarray, np.ndarray] | None:
                if pt_nm in point_duals:
                    return point_duals[pt_nm]
                if pt_nm in forward_dual_cache:
                    return forward_dual_cache[pt_nm]
                if pt_nm in forward_resolving:
                    return None
                target_sp: RigidPointSpec | None = None
                for cand_op in self.ops[op_idx + 1:]:
                    if isinstance(cand_op, RigidPointSpec) and cand_op.site_name == pt_nm:
                        target_sp = cand_op
                        break
                if target_sp is None:
                    return None
                forward_resolving.add(pt_nm)
                try:
                    fwd_ctx = _RigidStepEvalContext(
                        eval_ctx,
                        points_cart,
                        l_inv,
                        doc=eff_doc,
                        scope_node=self.scope_node,
                        forward_point_cart_fn=_resolve_forward_cart,
                    ).make_ctx()
                    setattr(fwd_ctx, "_rigid_forward_point_dual_fn", _resolve_forward_dual)
                    setattr(fwd_ctx, "_rigid_forward_point_cart_fn", _resolve_forward_cart)
                    v_fwd, j_fwd = _vec_dual_from_slots(
                        target_sp.u_cart, target_sp.u_frac, target_sp.in_fc, fwd_ctx
                    )
                    forward_dual_cache[pt_nm] = (v_fwd, j_fwd)
                    return forward_dual_cache[pt_nm]
                finally:
                    forward_resolving.discard(pt_nm)

            def _resolve_forward_cart(pt_nm: str) -> np.ndarray | None:
                res = _resolve_forward_dual(pt_nm)
                return res[0] if res is not None else None

            step_ctx = _RigidStepEvalContext(
                eval_ctx,
                points_cart,
                l_inv,
                doc=eff_doc,
                scope_node=self.scope_node,
                forward_point_cart_fn=_resolve_forward_cart,
            ).make_ctx()
            setattr(step_ctx, "_rigid_forward_point_dual_fn", _resolve_forward_dual)
            setattr(step_ctx, "_rigid_forward_point_cart_fn", _resolve_forward_cart)

            if isinstance(op, RigidPointSpec):
                v_pt, j_pt = _vec_dual_from_slots(op.u_cart, op.u_frac, op.in_fc, step_ctx)
                points_cart[op.site_name] = v_pt
                points_jac[op.site_name] = j_pt
                point_duals[op.site_name] = (v_pt, j_pt)
                if op.site_name not in point_order:
                    point_order.append(op.site_name)

            elif isinstance(op, RigidZMatrixSpec):
                n_refs = len(op.refs)
                if n_refs == 0:
                    v_pt = np.zeros(3, dtype=np.float64)
                    j_pt = np.zeros((3, p_len), dtype=np.float64)
                elif n_refs == 1:
                    b_name, d_slot = op.refs[0]
                    if b_name not in points_cart:
                        raise RigidBodyError(f"Undefined Z-matrix reference point {b_name!r} at {op.site_name!r}")
                    d_val, d_grad = self._eval_slot_dual(
                        d_slot, step_ctx, point_duals, l_inv, d_l, id_to_idx, name_to_idx, p_len, eff_doc, need_jacobian, doc_param_ids=frozen_doc_param_ids, id_bound_names=id_bound_names
                    )
                    v_pt = points_cart[b_name] + np.array([0.0, 0.0, d_val], dtype=np.float64)
                    j_pt = points_jac[b_name].copy()
                    if need_jacobian:
                        j_pt[2, :] += d_grad
                elif n_refs == 2:
                    (b_name, d_slot), (c_name, ang_slot) = op.refs
                    for rn in (b_name, c_name):
                        if rn not in points_cart:
                            raise RigidBodyError(f"Undefined Z-matrix reference point {rn!r} at {op.site_name!r}")
                    d_val, d_grad = self._eval_slot_dual(
                        d_slot, step_ctx, point_duals, l_inv, d_l, id_to_idx, name_to_idx, p_len, eff_doc, need_jacobian, doc_param_ids=frozen_doc_param_ids, id_bound_names=id_bound_names
                    )
                    ang_deg, ang_grad = self._eval_slot_dual(
                        ang_slot, step_ctx, point_duals, l_inv, d_l, id_to_idx, name_to_idx, p_len, eff_doc, need_jacobian, doc_param_ids=frozen_doc_param_ids, id_bound_names=id_bound_names
                    )
                    v_b, j_b = points_cart[b_name], points_jac[b_name]
                    v_c, j_c = points_cart[c_name], points_jac[c_name]
                    u = v_c - v_b
                    r_u = float(np.linalg.norm(u))
                    if r_u < 1e-12:
                        raise RigidBodyCollinearError(
                            f"Coincident Z-matrix reference points {b_name!r} and {c_name!r} at {op.site_name!r}"
                        )
                    e1 = u / r_u
                    th = math.radians(ang_deg)
                    ct, st = math.cos(th), math.sin(th)
                    # Rotate e1 about (0, -1, 0) by +theta
                    e_rot = np.array(
                        [e1[0] * ct - e1[2] * st, e1[1], e1[0] * st + e1[2] * ct],
                        dtype=np.float64,
                    )
                    v_pt = v_b + d_val * e_rot
                    if need_jacobian:
                        j_u = j_c - j_b
                        j_e1 = (j_u - e1[:, None] * (e1 @ j_u)[None, :]) / r_u
                        j_th = (math.pi / 180.0) * ang_grad
                        j_ct = -st * j_th
                        j_st = ct * j_th
                        j_erot = np.empty((3, p_len), dtype=np.float64)
                        j_erot[0, :] = j_e1[0, :] * ct + e1[0] * j_ct - j_e1[2, :] * st - e1[2] * j_st
                        j_erot[1, :] = j_e1[1, :]
                        j_erot[2, :] = j_e1[0, :] * st + e1[0] * j_st + j_e1[2, :] * ct + e1[2] * j_ct
                        j_pt = j_b + e_rot[:, None] * d_grad[None, :] + d_val * j_erot
                    else:
                        j_pt = _EMPTY_JAC3
                elif n_refs == 3:
                    (b_name, d_slot), (c_name, ang_slot), (d_name, dih_slot) = op.refs
                    for rn in (b_name, c_name, d_name):
                        if rn not in points_cart:
                            raise RigidBodyError(f"Undefined Z-matrix reference point {rn!r} at {op.site_name!r}")
                    d_val, d_grad = self._eval_slot_dual(
                        d_slot, step_ctx, point_duals, l_inv, d_l, id_to_idx, name_to_idx, p_len, eff_doc, need_jacobian, doc_param_ids=frozen_doc_param_ids, id_bound_names=id_bound_names
                    )
                    ang_deg, ang_grad = self._eval_slot_dual(
                        ang_slot, step_ctx, point_duals, l_inv, d_l, id_to_idx, name_to_idx, p_len, eff_doc, need_jacobian, doc_param_ids=frozen_doc_param_ids, id_bound_names=id_bound_names
                    )
                    dih_deg, dih_grad = self._eval_slot_dual(
                        dih_slot, step_ctx, point_duals, l_inv, d_l, id_to_idx, name_to_idx, p_len, eff_doc, need_jacobian, doc_param_ids=frozen_doc_param_ids, id_bound_names=id_bound_names
                    )
                    v_b, j_b = points_cart[b_name], points_jac[b_name]
                    v_c, j_c = points_cart[c_name], points_jac[c_name]
                    v_d, j_d = points_cart[d_name], points_jac[d_name]
                    u = v_c - v_b
                    r_u = float(np.linalg.norm(u))
                    if r_u < 1e-12:
                        raise RigidBodyCollinearError(
                            f"Coincident Z-matrix reference points {b_name!r} and {c_name!r} at {op.site_name!r}"
                        )
                    e1 = u / r_u
                    dc = v_d - v_c
                    w = _cross3(e1, dc)
                    w_norm = float(np.linalg.norm(w))
                    if w_norm < 1e-12:
                        raise RigidBodyCollinearError(
                            f"Collinear Z-matrix reference points at {op.site_name!r} / {b_name!r} / {c_name!r} / {d_name!r}"
                        )
                    e3 = w / w_norm
                    e2 = _cross3(e3, e1)

                    a_rad = math.radians(ang_deg)
                    phi_rad = math.radians(dih_deg)
                    ca, sa = math.cos(a_rad), math.sin(a_rad)
                    cp, sp = math.cos(phi_rad), math.sin(phi_rad)
                    dir_vec = ca * e1 + sa * (cp * e2 - sp * e3)
                    v_pt = v_b + d_val * dir_vec

                    if need_jacobian:
                        j_u = j_c - j_b
                        j_e1 = (j_u - e1[:, None] * (e1 @ j_u)[None, :]) / r_u
                        j_dc = j_d - j_c
                        j_w = _cross_jac_pair(j_e1, dc, e1, j_dc)
                        j_e3 = (j_w - e3[:, None] * (e3 @ j_w)[None, :]) / w_norm
                        j_e2 = _cross_jac_pair(j_e3, e1, e3, j_e1)

                        j_a = (math.pi / 180.0) * ang_grad
                        j_phi = (math.pi / 180.0) * dih_grad
                        j_ca, j_sa = -sa * j_a, ca * j_a
                        j_cp, j_sp = -sp * j_phi, cp * j_phi

                        plane_vec = cp * e2 - sp * e3
                        j_plane = (
                            e2[:, None] * j_cp[None, :]
                            + cp * j_e2
                            - e3[:, None] * j_sp[None, :]
                            - sp * j_e3
                        )
                        j_dir = (
                            e1[:, None] * j_ca[None, :]
                            + ca * j_e1
                            + plane_vec[:, None] * j_sa[None, :]
                            + sa * j_plane
                        )
                        j_pt = j_b + dir_vec[:, None] * d_grad[None, :] + d_val * j_dir
                    else:
                        j_pt = _EMPTY_JAC3
                else:
                    raise RigidBodyError(f"Unsupported Z-matrix arity {n_refs} on {op.site_name!r}")

                points_cart[op.site_name] = v_pt
                points_jac[op.site_name] = j_pt
                point_duals[op.site_name] = (v_pt, j_pt)
                if op.site_name not in point_order:
                    point_order.append(op.site_name)

            elif isinstance(op, RigidRotateSpec):
                ang_deg, ang_grad = self._eval_slot_dual(
                    op.angle, step_ctx, point_duals, l_inv, d_l, id_to_idx, name_to_idx, p_len, eff_doc, need_jacobian, doc_param_ids=frozen_doc_param_ids, id_bound_names=id_bound_names
                )
                q_vec, j_q = _vec_dual_from_slots(op.q_cart, op.q_frac, op.in_fc, step_ctx)
                q_norm = float(np.linalg.norm(q_vec))
                if q_norm < 1e-12:
                    if abs(ang_deg) < 1e-15:
                        continue
                    raise RigidBodyError("Zero rotation axis vector in rigid rotate directive")
                k = q_vec / q_norm
                th = math.radians(ang_deg)
                ct, st = math.cos(th), math.sin(th)
                omc = 1.0 - ct

                targets = _select_points(
                    point_order,
                    op.operate_on_points,
                    skip_site_check=op.skip_site_check,
                    known_points=known_all,
                )
                if need_jacobian:
                    j_k = (j_q - k[:, None] * (k @ j_q)[None, :]) / q_norm
                    j_th = (math.pi / 180.0) * ang_grad
                    j_ct = -st * j_th
                    j_st = ct * j_th
                    j_omc = -j_ct

                for pname in targets:
                    v = points_cart[pname]
                    kxv = _cross3(k, v)
                    kd = float(np.dot(k, v))
                    v_new = v * ct + kxv * st + k * (kd * omc)
                    if need_jacobian:
                        j_v = points_jac[pname]
                        j_kxv = _cross_jac_pair(j_k, v, k, j_v)
                        j_kd = k @ j_v + v @ j_k
                        j_new = (
                            (j_v * ct + v[:, None] * j_ct[None, :])
                            + (j_kxv * st + kxv[:, None] * j_st[None, :])
                            + (j_k * (kd * omc) + k[:, None] * (j_kd * omc + kd * j_omc)[None, :])
                        )
                    else:
                        j_new = points_jac[pname]
                    points_cart[pname] = v_new
                    points_jac[pname] = j_new
                    point_duals[pname] = (v_new, j_new)

            elif isinstance(op, RigidTranslateSpec):
                dt_vec, j_dt = _vec_dual_from_slots(op.t_cart, op.t_frac, op.in_fc, step_ctx)
                targets = _select_points(
                    point_order,
                    op.operate_on_points,
                    skip_site_check=op.skip_site_check,
                    known_points=known_all,
                )
                for pname in targets:
                    v_new = points_cart[pname] + dt_vec
                    j_new = (points_jac[pname] + j_dt) if need_jacobian else points_jac[pname]
                    points_cart[pname] = v_new
                    points_jac[pname] = j_new
                    point_duals[pname] = (v_new, j_new)

        site_names = tuple(name for name in self.bound_site_names if name in points_cart)
        n_sites = len(site_names)
        if n_sites == 0:
            return RigidBodyEvalResult(
                site_names=(),
                frac_coords=np.zeros((0, 3), dtype=np.float64),
                cart_coords=np.zeros((0, 3), dtype=np.float64),
                jacobian_frac=np.zeros((0, p_len), dtype=np.float64) if need_jacobian else None,
                jacobian_cart=np.zeros((0, p_len), dtype=np.float64) if need_jacobian else None,
                param_keys=tuple(param_keys),
            )

        cart_coords = np.vstack([points_cart[nm] for nm in site_names])
        frac_coords = (l_inv @ cart_coords.T).T

        if not need_jacobian:
            out_res = RigidBodyEvalResult(
                site_names=site_names,
                frac_coords=frac_coords,
                cart_coords=cart_coords,
                jacobian_frac=None,
                jacobian_cart=None,
                param_keys=tuple(param_keys),
            )
            if _cache_slot is not None and _cache_key_base is not None:
                _mb = _cache_slot.setdefault(_mdl_key, {})
                if _cache_key_base not in _mb and len(_mb) >= 32:
                    _mb.pop(next(iter(_mb)))
                _mb[_cache_key_base] = (None, out_res)
            return out_res

        jac_cart = np.vstack([points_jac[nm] for nm in site_names])
        jac_frac_rows: list[np.ndarray] = []
        for idx, nm in enumerate(site_names):
            jp = points_jac[nm]
            if d_l is not None:
                xf = frac_coords[idx]
                dl_xf = np.einsum("ijk,j->ik", d_l, xf)
                jf = l_inv @ (jp - dl_xf)
            else:
                jf = l_inv @ jp
            jac_frac_rows.append(jf)
        jac_frac = np.vstack(jac_frac_rows) if jac_frac_rows else np.zeros((0, p_len), dtype=np.float64)

        out_res = RigidBodyEvalResult(
            site_names=site_names,
            frac_coords=frac_coords,
            cart_coords=cart_coords,
            jacobian_frac=jac_frac,
            jacobian_cart=jac_cart,
            param_keys=tuple(param_keys),
        )
        if _cache_slot is not None and _cache_key_base is not None:
            _mb = _cache_slot.setdefault(_mdl_key, {})
            if _cache_key_base not in _mb and len(_mb) >= 32:
                _mb.pop(next(iter(_mb)))
            _mb[_cache_key_base] = (_cache_key_jac, out_res)
        return out_res

    def evaluate(
        self,
        eval_ctx: EvalContext | None = None,
        cell: UnitCell | StrNode | Sequence[float] | None = None,
        *,
        space_group: SpaceGroup | str | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate fractional `(x, y, z)` coordinates for all bound sites."""
        ctx = eval_ctx
        if ctx is None:
            ctx = self.doc.make_eval_context(scope_node=self.scope_node) if self.doc is not None else EvalContext()
        res = self._run_pipeline(ctx, need_jacobian=False, cell=cell, space_group=space_group)
        return res.site_dict()

    def evaluate_with_jacobian(
        self,
        eval_ctx: EvalContext | None = None,
        param_specs: Sequence[ActiveParamSpec] | None = None,
        *,
        param_ids: Sequence[int | None] = (),
        param_names: Sequence[str] = (),
        cell: UnitCell | StrNode | Sequence[float] | None = None,
        cell_param_names: Mapping[str, int | str] | None = None,
        doc: InpDocument | None = None,
        space_group: SpaceGroup | str | None = None,
    ) -> RigidBodyEvalResult:
        """Evaluate fractional/Cartesian coords and exact analytical Jacobian d(frac_xyz)/d(theta)."""
        ctx = eval_ctx
        if ctx is None:
            eff_doc = doc or self.doc
            ctx = eff_doc.make_eval_context(scope_node=self.scope_node) if eff_doc is not None else EvalContext()
        return self._run_pipeline(
            ctx,
            need_jacobian=True,
            param_ids=param_ids,
            param_names=param_names,
            param_specs=param_specs,
            cell=cell,
            cell_param_names=cell_param_names,
            doc=doc,
            space_group=space_group,
        )

    def propagate_site_esds(
        self,
        eval_ctx: EvalContext,
        cov_or_esds: np.ndarray,
        param_names: Sequence[str] = (),
        param_ids: Sequence[int | None] | None = None,
        *,
        cell: UnitCell | StrNode | Sequence[float] | None = None,
        cell_param_names: Mapping[str, int | str] | None = None,
        doc: InpDocument | None = None,
        correlated: bool = False,
        space_group: SpaceGroup | str | None = None,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return `{site_name: (frac_xyz[3], esd_xyz[3])}` propagating parameter uncertainties."""
        arr = np.asarray(cov_or_esds, dtype=np.float64)
        if arr.ndim == 0:
            arr = arr.reshape(1, 1) if arr.size == 1 else np.zeros((0, 0), dtype=np.float64)
        if arr.ndim == 1:
            diag_esds = np.abs(arr)
            cov = np.diag(diag_esds * diag_esds)
        elif arr.ndim == 2:
            cov = arr
            diag_esds = np.sqrt(np.maximum(0.0, np.abs(np.diag(cov)))) if cov.size > 0 else np.zeros(0, dtype=np.float64)
        else:
            raise ValueError(f"cov_or_esds must be 1D or 2D, got shape {arr.shape}")

        p_cov = int(cov.shape[0])
        if not param_names and (param_ids is None or len(param_ids) == 0):
            ctx_names = getattr(eval_ctx, "_solver_param_names", None)
            ctx_ids = getattr(eval_ctx, "_solver_param_ids", None)
            if ctx_names is not None and len(ctx_names) == p_cov:
                param_names = list(ctx_names)
                if param_ids is None and ctx_ids is not None:
                    param_ids = list(ctx_ids)

        eval_res = self.evaluate_with_jacobian(
            eval_ctx,
            param_ids=param_ids or (),
            param_names=param_names,
            cell=cell,
            cell_param_names=cell_param_names,
            doc=doc,
            space_group=space_group,
        )
        jac = eval_res.jacobian_frac
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for idx, sname in enumerate(eval_res.site_names):
            xyz = eval_res.frac_coords[idx].copy()
            if jac is None or jac.shape[1] == 0 or p_cov == 0:
                esd = np.zeros(3, dtype=np.float64)
            else:
                j_site = jac[3 * idx : 3 * (idx + 1), :]
                if j_site.shape[1] != p_cov:
                    raise ValueError(
                        f"Jacobian column count {j_site.shape[1]} != covariance size {p_cov}"
                    )
                if correlated:
                    site_cov = j_site @ cov @ j_site.T
                    esd = np.sqrt(np.maximum(0.0, np.diag(site_cov)))
                else:
                    esd = np.sqrt(np.sum((j_site * diag_esds[None, :]) ** 2, axis=1))
            out[sname] = (xyz, esd)
        return out


class PhaseRigidCoordinator:
    """Orchestrates one or more `RigidBodyModel`s attached to a crystallographic phase (`StrNode`)."""

    def __init__(
        self,
        models: Sequence[RigidBodyModel],
        str_node: StrNode | None = None,
    ) -> None:
        self.models: tuple[RigidBodyModel, ...] = tuple(models)
        self.str_node: StrNode | None = str_node

    @classmethod
    def from_str_node(
        cls,
        str_node: StrNode,
        *,
        cell: UnitCell | StrNode | Sequence[float] | None = None,
        data_reg: DataRegistry | None = None,
        eval_ctx: EvalContext | None = None,
        doc: InpDocument | None = None,
    ) -> PhaseRigidCoordinator:
        rigid_nodes = [c for c in str_node.children if isinstance(c, RigidNode)]
        site_nodes = [c for c in str_node.children if isinstance(c, SiteNode)]
        target_cell = cell if cell is not None else str_node
        sg = _coerce_space_group(str_node)
        models = [
            RigidBodyModel.from_ast(
                rn,
                target_cell,
                data_reg=data_reg,
                eval_ctx=eval_ctx,
                site_nodes=site_nodes,
                doc=doc,
                space_group=sg,
            )
            for rn in rigid_nodes
        ]
        return cls(models, str_node=str_node)

    @property
    def has_rigid_bodies(self) -> bool:
        return len(self.models) > 0

    def referenced_param_ids_and_names(
        self,
        doc: InpDocument | None = None,
    ) -> tuple[frozenset[int], frozenset[str]]:
        ids: set[int] = set()
        names: set[str] = set()
        for m in self.models:
            m_ids, m_names = m.referenced_param_ids_and_names(doc=doc)
            ids.update(m_ids)
            names.update(m_names)
        return frozenset(ids), frozenset(names)

    @property
    def referenced_param_ids(self) -> frozenset[int]:
        return self.referenced_param_ids_and_names()[0]

    @property
    def referenced_param_names(self) -> frozenset[str]:
        return self.referenced_param_ids_and_names()[1]

    def bound_site_names(self) -> set[str]:
        names: set[str] = set()
        for m in self.models:
            names.update(m.bound_site_names)
        return names

    def start_value_overrides(self) -> dict[int, float]:
        merged: dict[int, float] = {}
        for m in self.models:
            merged.update(m.start_value_overrides())
        return merged

    def apply_start_value_overrides(
        self,
        active_specs: Sequence[ActiveParamSpec],
        unrefined_specs: Sequence[ActiveParamSpec] = (),
    ) -> dict[int, float]:
        merged: dict[int, float] = {}
        for m in self.models:
            merged.update(m.apply_start_value_overrides(active_specs, unrefined_specs))
        return merged

    def rand_xyz_specs(self) -> list[tuple[RigidTranslateSpec, tuple[RigidParamSlot | None, ...]]]:
        out: list[tuple[RigidTranslateSpec, tuple[RigidParamSlot | None, ...]]] = []
        for m in self.models:
            out.extend(m.rand_xyz_specs())
        return out

    def resolve_site_positions(
        self,
        eval_ctx: EvalContext,
        cell: UnitCell | StrNode | Sequence[float] | None = None,
    ) -> dict[str, np.ndarray]:
        merged: dict[str, np.ndarray] = {}
        for m in self.models:
            merged.update(m.evaluate(eval_ctx, cell=cell))
        return merged

    def evaluate_all_with_jacobian(
        self,
        eval_ctx: EvalContext,
        param_specs: Sequence[ActiveParamSpec] | None = None,
        *,
        param_ids: Sequence[int | None] = (),
        param_names: Sequence[str] = (),
        cell: UnitCell | StrNode | Sequence[float] | None = None,
        cell_param_names: Mapping[str, int | str] | None = None,
        doc: InpDocument | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Return `(site_fracs, site_jacs)` merged across all rigid blocks (last writer wins)."""
        fracs: dict[str, np.ndarray] = {}
        jacs: dict[str, np.ndarray] = {}
        for m in self.models:
            res = m.evaluate_with_jacobian(
                eval_ctx,
                param_specs,
                param_ids=param_ids,
                param_names=param_names,
                cell=cell,
                cell_param_names=cell_param_names,
                doc=doc,
            )
            fracs.update(res.site_dict())
            jacs.update(res.site_jacobians())
        return fracs, jacs

    def propagate_all_site_esds(
        self,
        eval_ctx: EvalContext,
        cov_or_esds: np.ndarray,
        param_names: Sequence[str] = (),
        param_ids: Sequence[int | None] | None = None,
        *,
        cell: UnitCell | StrNode | Sequence[float] | None = None,
        cell_param_names: Mapping[str, int | str] | None = None,
        doc: InpDocument | None = None,
        correlated: bool = False,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        merged: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for m in self.models:
            merged.update(
                m.propagate_site_esds(
                    eval_ctx,
                    cov_or_esds,
                    param_names,
                    param_ids,
                    cell=cell,
                    cell_param_names=cell_param_names,
                    doc=doc,
                    correlated=correlated,
                )
            )
        return merged


__all__ = [
    "PhaseRigidCoordinator",
    "RigidBodyCollinearError",
    "RigidBodyError",
    "RigidBodyEvalResult",
    "RigidBodyModel",
    "RigidOp",
    "RigidParamSlot",
    "RigidPointSpec",
    "RigidRotateSpec",
    "RigidTranslateSpec",
    "RigidZMatrixSpec",
]
