"""Typed AST nodes, parameter registry (`ParamTable`), and `InpDocument` for TOPAS .inp files."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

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
    RESERVED_PARAM_NAMES,
    ReturnStmt,
    ScopedExprNode,
    UnaryOpNode,
    UserFunction,
    VOLATILE_RESERVED,
    VarNode,
    _IMPURE_CALL_FUNCS,
    _STATIC_RESERVED_VARS,
    parse_cas_expr,
)
from crystra.inp.lexer import InpParseError
from crystra.inp.macros import LineMapping


def exprs_equal(a: ExprNode | None, b: ExprNode | None) -> bool:
    """Structural equality of two ExprNodes ignoring source file/line metadata."""
    if a is None and b is None:
        return True
    if a is None or b is None or type(a) is not type(b):
        return False
    if isinstance(a, LiteralNode) and isinstance(b, LiteralNode):
        return a.value == b.value and type(a.value) is type(b.value)
    if isinstance(a, VarNode) and isinstance(b, VarNode):
        return a.name == b.name
    if isinstance(a, UnaryOpNode) and isinstance(b, UnaryOpNode):
        return a.op == b.op and exprs_equal(a.operand, b.operand)
    if isinstance(a, BinaryOpNode) and isinstance(b, BinaryOpNode):
        return a.op == b.op and exprs_equal(a.left, b.left) and exprs_equal(a.right, b.right)
    if isinstance(a, ConstantNode) and isinstance(b, ConstantNode):
        return exprs_equal(a.inner, b.inner)
    if isinstance(a, CallNode) and isinstance(b, CallNode):
        return (
            a.func == b.func
            and a.is_percent_concat == b.is_percent_concat
            and len(a.args) == len(b.args)
            and all(exprs_equal(x, y) for x, y in zip(a.args, b.args))
        )
    if isinstance(a, ReturnStmt) and isinstance(b, ReturnStmt):
        return exprs_equal(a.value, b.value)
    if isinstance(a, ScopedExprNode) and isinstance(b, ScopedExprNode):
        return a.scope_node is b.scope_node and exprs_equal(a.inner, b.inner)
    if isinstance(a, DefStmt) and isinstance(b, DefStmt):
        return len(a.declarations) == len(b.declarations) and all(
            n1 == n2 and exprs_equal(e1, e2)
            for (n1, e1), (n2, e2) in zip(a.declarations, b.declarations)
        )
    if isinstance(a, BlockExprNode) and isinstance(b, BlockExprNode):
        return len(a.stmts) == len(b.stmts) and all(
            exprs_equal(x, y) for x, y in zip(a.stmts, b.stmts)
        )
    if isinstance(a, LocalFnStmt) and isinstance(b, LocalFnStmt):
        return (
            a.fn_def.name == b.fn_def.name
            and a.fn_def.params == b.fn_def.params
            and exprs_equal(a.fn_def.body, b.fn_def.body)
        )
    if isinstance(a, IfBlockStmt) and isinstance(b, IfBlockStmt):
        return (
            len(a.branches) == len(b.branches)
            and all(
                exprs_equal(c1, c2)
                and len(s1) == len(s2)
                and all(exprs_equal(x, y) for x, y in zip(s1, s2))
                for (c1, s1), (c2, s2) in zip(a.branches, b.branches)
            )
            and len(a.else_stmts) == len(b.else_stmts)
            and all(exprs_equal(x, y) for x, y in zip(a.else_stmts, b.else_stmts))
        )
    return a == b


# ---------------------------------------------------------------------------
# Parameter Table & Default Bounds (Table 2-1)
# ---------------------------------------------------------------------------


_DEFAULT_BOUND_SPECS: dict[str, tuple[str | None, str | None]] = {
    "la": ("1e-5", "2 * Val + 0.1"),
    "lo": ("Max(0.01, Val - 0.01)", "Min(100, Val + 0.01)"),
    "lh": ("0.001", "5"),
    "lg": ("0.001", "5"),
    "a": ("Max(1.5, 0.995 * Val - 0.05)", "1.005 * Val + 0.05"),
    "b": ("Max(1.5, 0.995 * Val - 0.05)", "1.005 * Val + 0.05"),
    "c": ("Max(1.5, 0.995 * Val - 0.05)", "1.005 * Val + 0.05"),
    "al": ("Max(1.5, Val - 0.2)", "Val + 0.2"),
    "be": ("Max(1.5, Val - 0.2)", "Val + 0.2"),
    "ga": ("Max(1.5, Val - 0.2)", "Val + 0.2"),
    "scale": ("1e-11", None),
    "sh_Cij_prm": ("-2 * Abs(Val) - 0.1", "2 * Abs(Val) + 0.1"),
    "occ": ("0", "2 * Val + 1"),
    "beq": ("Max(-10, Val - 10)", "Min(20, Val + 10)"),
    "pv_fwhm": ("1e-6", "2 * Val + 20 * Peak_Calculation_Step"),
    "h1": ("1e-6", "2 * Val + 20 * Peak_Calculation_Step"),
    "h2": ("1e-6", "2 * Val + 20 * Peak_Calculation_Step"),
    "spv_h1": ("1e-6", "2 * Val + 20 * Peak_Calculation_Step"),
    "spv_h2": ("1e-6", "2 * Val + 20 * Peak_Calculation_Step"),
    "pv_lor": ("0", "1"),
    "spv_l1": ("0", "1"),
    "spv_l2": ("0", "1"),
    "m1": ("0.75", "30"),
    "m2": ("0.75", "30"),
    "d": ("1e-6", None),
    "xo": ("Max(X1, Val - 40 * Peak_Calculation_Step)", "Min(X2, Val + 40 * Peak_Calculation_Step)"),
    "I": ("1e-11", None),
    "z_matrix_radius": ("Max(0.5, Val * 0.5)", "2 * Val"),
    "z_matrix_angle": ("Val - 90", "Val + 90"),
    "z_matrix": ("Max(0.5, Val * 0.5)", "2 * Val"),
    "rotate": ("Val - 180", "Val + 180"),
    "x": ("Val - 1 / Get(a)", "Val + 1 / Get(a)"),
    "ta": ("Val - 1 / Get(a)", "Val + 1 / Get(a)"),
    "qa": ("Val - 1 / Get(a)", "Val + 1 / Get(a)"),
    "ua": ("Val - 1 / Get(a)", "Val + 1 / Get(a)"),
    "y": ("Val - 1 / Get(b)", "Val + 1 / Get(b)"),
    "tb": ("Val - 1 / Get(b)", "Val + 1 / Get(b)"),
    "qb": ("Val - 1 / Get(b)", "Val + 1 / Get(b)"),
    "ub": ("Val - 1 / Get(b)", "Val + 1 / Get(b)"),
    "z": ("Val - 1 / Get(c)", "Val + 1 / Get(c)"),
    "tc": ("Val - 1 / Get(c)", "Val + 1 / Get(c)"),
    "qc": ("Val - 1 / Get(c)", "Val + 1 / Get(c)"),
    "uc": ("Val - 1 / Get(c)", "Val + 1 / Get(c)"),
    "u11": ("Val * If(Val < 0, 2, 0.5) - 0.05", "Val * If(Val < 0, 0.5, 2) + 0.05"),
    "u22": ("Val * If(Val < 0, 2, 0.5) - 0.05", "Val * If(Val < 0, 0.5, 2) + 0.05"),
    "u33": ("Val * If(Val < 0, 2, 0.5) - 0.05", "Val * If(Val < 0, 0.5, 2) + 0.05"),
    "u12": ("Val * If(Val < 0, 2, 0.5) - 0.025", "Val * If(Val < 0, 0.5, 2) + 0.025"),
    "u13": ("Val * If(Val < 0, 2, 0.5) - 0.025", "Val * If(Val < 0, 0.5, 2) + 0.025"),
    "u23": ("Val * If(Val < 0, 2, 0.5) - 0.025", "Val * If(Val < 0, 0.5, 2) + 0.025"),
    "filament_length": ("0.0001", "2 * Val + 1"),
    "sample_length": ("0.0001", "2 * Val + 1"),
    "receiving_slit_length": ("0.0001", "2 * Val + 1"),
    "primary_soller_angle": ("0.0001", "2 * Val + 1"),
    "secondary_soller_angle": ("0.0001", "2 * Val + 1"),
    "lpsd_th2_angular_range_degrees": ("0.0001", "2 * Val + 1"),
    "lpsd_equitorial_divergence_degrees": ("0.0001", "2 * Val + 1"),
    "lpsd_equitorial_sample_length_mm": ("0.0001", "2 * Val + 1"),
}

_COMPILED_BOUNDS_CACHE: dict[str, tuple[ExprNode | None, ExprNode | None]] = {}


def get_default_bounds(keyword: str) -> tuple[ExprNode | None, ExprNode | None]:
    """Return compiled Table 2-1 default (min_expr, max_expr) for a parameter keyword."""
    if keyword in _COMPILED_BOUNDS_CACHE:
        return _COMPILED_BOUNDS_CACHE[keyword]
    spec = _DEFAULT_BOUND_SPECS.get(keyword)
    if spec is None:
        _COMPILED_BOUNDS_CACHE[keyword] = (None, None)
        return (None, None)
    lo_s, hi_s = spec
    lo_e = parse_cas_expr(lo_s) if lo_s is not None else None
    hi_e = parse_cas_expr(hi_s) if hi_s is not None else None
    _COMPILED_BOUNDS_CACHE[keyword] = (lo_e, hi_e)
    return (lo_e, hi_e)


@dataclass(slots=True)
class ParamAttr:
    """Modifier attribute attached to a parameter (`min`, `max`, `del`, `update`, `stop_when`, `val_on_continue`, `_rem`)."""

    name: str
    expr: ExprNode
    span: tuple[int, int] | None = None


@dataclass(slots=True)
class ParamDef:
    """Represents a parameter slot or named/local parameter in the AST."""

    id: int
    name: str
    keyword: str
    owner_node: AstNode | None = field(default=None, repr=False)
    scope_node: AstNode | None = field(default=None, repr=False)
    is_local: bool = False
    is_auto: bool = False
    is_fixed: bool = False
    is_bang_fixed: bool = False
    is_refined: bool = False
    is_equation: bool = False
    is_anonymous: bool = False
    has_error_param: bool = False
    initial_value: float = 0.0
    esd: float | None = None
    limit_tag: str | None = None
    has_backtick: bool = False
    expr: ExprNode | None = None
    readback_value: float | None = None
    readback_span: tuple[int, int] | None = None
    value_span: tuple[int, int] | None = None
    eq_span: tuple[int, int] | None = None
    extra_spans: list[tuple[int, int]] = field(default_factory=list)
    attrs: dict[str, ParamAttr] = field(default_factory=dict)
    default_min: ExprNode | None = None
    default_max: ExprNode | None = None
    dependences_tag: str | None = None
    source_file: str | None = None
    source_line: int | None = None


class ParamTable:
    """Scoped registry for global (`prm`), `local`, keyword-named, and `@` auto parameters."""

    def __init__(self) -> None:
        self.all_params: list[ParamDef] = []
        self.globals_by_name: dict[str, ParamDef] = {}
        self.locals_by_scope: dict[int, dict[str, ParamDef]] = {}
        self.prms_by_owner: dict[int, dict[str, ParamDef]] = {}
        self._next_id = 0
        self._next_auto = 0
        self._version = 0
        self._owner_cache_len = -1
        self._params_by_owner_id: dict[int, list[ParamDef]] = {}
        self._param_indices_by_owner_id: dict[int, list[int]] = {}

    def alloc_id(self) -> int:
        pid = self._next_id
        self._next_id += 1
        return pid

    def next_auto_name(self) -> str:
        name = f"@_{self._next_auto}"
        self._next_auto += 1
        return name

    @staticmethod
    def _is_identical_redecl(existing: ParamDef, candidate: ParamDef) -> bool:
        if existing.is_equation != candidate.is_equation:
            return False
        if existing.is_equation:
            return exprs_equal(existing.expr, candidate.expr)
        return existing.initial_value == candidate.initial_value

    def register(self, param: ParamDef) -> ParamDef:
        """Register a ParamDef, checking lexical scope and identical-vs-conflicting redeclarations."""
        if param.is_local:
            scope_id = id(param.scope_node)
            scope_map = self.locals_by_scope.setdefault(scope_id, {})
            if param.name in scope_map:
                existing = scope_map[param.name]
                if not self._is_identical_redecl(existing, param):
                    raise InpParseError(
                        f"Local parameter '{param.name}' is defined more than once with different values or equations.",
                        source_file=param.source_file,
                        source_line=param.source_line,
                    )
                if param.value_span is not None:
                    existing.extra_spans.append(param.value_span)
                return existing
            scope_map[param.name] = param
            self._version += 1
            if param.scope_node is not None:
                param.scope_node.local_scope[param.name] = param
            self.all_params.append(param)
            return param

        if not param.is_auto and not param.is_anonymous:
            if param.name in self.globals_by_name:
                existing = self.globals_by_name[param.name]
                if not self._is_identical_redecl(existing, param):
                    raise InpParseError(
                        f"Parameter '{param.name}' is defined more than once with different values or equations.",
                        source_file=param.source_file,
                        source_line=param.source_line,
                    )
                # Keep refined if either declaration is non-fixed
                if param.is_refined and not existing.is_refined:
                    existing.is_refined = True
                    existing.is_fixed = False
                    existing.is_bang_fixed = False
                if param.value_span is not None:
                    existing.extra_spans.append(param.value_span)
                if param.readback_span is not None and existing.readback_span is None:
                    existing.readback_span = param.readback_span
                if (
                    param.keyword in ("prm", "prm_with_error")
                    and param.owner_node is not None
                ):
                    self.prms_by_owner.setdefault(id(param.owner_node), {})[param.name] = existing
                    self._version += 1
                return existing
            self.globals_by_name[param.name] = param
            self._version += 1
            if (
                param.keyword in ("prm", "prm_with_error")
                and param.owner_node is not None
            ):
                self.prms_by_owner.setdefault(id(param.owner_node), {})[param.name] = param

        self.all_params.append(param)
        self._version += 1
        return param

    def lookup(self, name: str, scope_node: AstNode | None = None) -> ParamDef | None:
        cur = scope_node
        while cur is not None:
            scope_map = self.locals_by_scope.get(id(cur))
            if scope_map is not None and name in scope_map:
                return scope_map[name]
            cur = cur.parent
        return self.globals_by_name.get(name)

    def has(self, name: str, scope_node: AstNode | None = None) -> bool:
        return self.lookup(name, scope_node) is not None

    def _ensure_owner_index(self) -> None:
        n_all = len(self.all_params)
        if self._owner_cache_len == n_all:
            return
        by_id: dict[int, list[ParamDef]] = {}
        idx_by_id: dict[int, list[int]] = {}
        for idx_p, p in enumerate(self.all_params):
            if p.owner_node is not None:
                oid = id(p.owner_node)
                by_id.setdefault(oid, []).append(p)
                idx_by_id.setdefault(oid, []).append(idx_p)
        self._params_by_owner_id = by_id
        self._param_indices_by_owner_id = idx_by_id
        self._owner_cache_len = n_all

    def params_by_owner_id(self, oid: int) -> list[ParamDef]:
        self._ensure_owner_index()
        return self._params_by_owner_id.get(oid, [])

    def params_by_owner(self, owner_node: AstNode | None) -> list[ParamDef]:
        if owner_node is None:
            return []
        return self.params_by_owner_id(id(owner_node))

    def param_indices_by_owner_id(self, oid: int) -> list[int]:
        self._ensure_owner_index()
        return self._param_indices_by_owner_id.get(oid, [])

    def param_indices_by_owner(self, owner_node: AstNode | None) -> list[int]:
        if owner_node is None:
            return []
        return self.param_indices_by_owner_id(id(owner_node))

    def refined_params(self) -> list[ParamDef]:
        return [p for p in self.all_params if p.is_refined]


# ---------------------------------------------------------------------------
# AST Node Hierarchy
# ---------------------------------------------------------------------------


@dataclass
class AstNode:
    """Base AST node in the TOPAS `Ttop` .. `Tout_record` object hierarchy."""

    node_type: str = "node"
    name: str | None = None
    parent: AstNode | None = field(default=None, repr=False, compare=False)
    children: list[AstNode] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    node_params: dict[str, ParamDef] = field(default_factory=dict)
    local_scope: dict[str, ParamDef] = field(default_factory=dict, repr=False)
    source_file: str | None = None
    source_line: int | None = None
    span: tuple[int, int] | None = None

    def add_child(self, child: AstNode) -> AstNode:
        child.parent = self
        self.children.append(child)
        return child

    def iter_subtree(self):
        stack = [self]
        while stack:
            node = stack.pop()
            yield node
            ch = node.children
            if ch:
                stack.extend(reversed(ch))


@dataclass
class TopNode(AstNode):
    node_type: str = "top"
    r_wp: float | None = None
    r_p: float | None = None
    r_exp: float | None = None
    gof: float | None = None


@dataclass
class XddNode(AstNode):
    node_type: str = "xdd"
    file_path: str | None = None
    inline_data: str | None = None
    data_format: str | None = None
    range_idx: int | None = None
    is_neutron: bool = False
    r_factor_spans: dict[str, tuple[int, int]] = field(default_factory=dict)


@dataclass
class XddScrNode(AstNode):
    node_type: str = "xdd_scr"
    file_path: str | None = None
    data_format: str | None = None
    is_neutron: bool = False
    r_factor_spans: dict[str, tuple[int, int]] = field(default_factory=dict)


@dataclass
class IndexingNode(AstNode):
    node_type: str = "indexing"


@dataclass
class ChargeFlippingNode(AstNode):
    node_type: str = "charge_flipping"


@dataclass
class StrNode(AstNode):
    node_type: str = "str"
    is_dummy: bool = False
    space_group: str | None = None
    mag_space_group: str | None = None
    phase_name: str | None = None


@dataclass
class HklIsNode(AstNode):
    node_type: str = "hkl_Is"
    space_group: str | None = None
    phase_name: str | None = None


@dataclass
class DIsNode(AstNode):
    node_type: str = "d_Is"
    phase_name: str | None = None


@dataclass
class XoIsNode(AstNode):
    node_type: str = "xo_Is"
    phase_name: str | None = None


@dataclass
class FitObjNode(AstNode):
    node_type: str = "fit_obj"
    fit_obj_name: str | None = None
    eqn: ExprNode | None = None
    min_x_op: str | None = None
    min_x_expr: ExprNode | None = None
    max_x_op: str | None = None
    max_x_expr: ExprNode | None = None


@dataclass
class SiteNode(AstNode):
    node_type: str = "site"
    site_name: str = ""
    occupancies: list[tuple[str, ParamDef]] = field(default_factory=list)
    adps: dict[str, ParamDef] = field(default_factory=dict)
    layer: str | None = None


@dataclass
class RigidNode(AstNode):
    node_type: str = "rigid"
    points: list[DirectiveNode] = field(default_factory=list)
    z_matrix: list[DirectiveNode] = field(default_factory=list)
    ops: list[DirectiveNode] = field(default_factory=list)


@dataclass
class ConvNode(AstNode):
    node_type: str = "conv"
    conv_kind: str = ""


@dataclass
class LamNode(AstNode):
    node_type: str = "lam"
    lines: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PeakTypeNode(AstNode):
    node_type: str = "peak_type"
    kind: str = ""


@dataclass
class BkgNode(AstNode):
    node_type: str = "bkg"
    coeffs: list[ParamDef] = field(default_factory=list)


@dataclass
class OutRecordNode(AstNode):
    node_type: str = "out_record"
    items: list[tuple[str, Any]] = field(default_factory=list)


@dataclass
class OutNode(AstNode):
    node_type: str = "out"
    out_kind: str = "out"
    file_path: str = ""
    append: bool = False
    adps: bool = False
    records: list[OutRecordNode] = field(default_factory=list)


@dataclass
class RestraintNode(AstNode):
    node_type: str = "restraint"
    kind: str = ""
    eqn: ExprNode | None = None


@dataclass
class DirectiveNode(AstNode):
    node_type: str = "directive"
    keyword: str = ""
    args: list[Any] = field(default_factory=list)


# ---------------------------------------------------------------------------
# InpDocument
# ---------------------------------------------------------------------------


@dataclass
class InpDocument:
    """Complete parsed Phase 2 representation of a TOPAS .inp file."""

    root: TopNode
    params: ParamTable
    functions: dict[str, UserFunction]
    source_text: str
    source_name: str = "<inline>"
    line_map: list[LineMapping] = field(default_factory=list)
    inp_texts: dict[str, str] = field(default_factory=dict)
    preprocessor_defines: dict[str, str] = field(default_factory=dict)
    preprocessor_prms: dict[str, float | str] = field(default_factory=dict)
    r_factor_spans: dict[str, tuple[int, int]] = field(default_factory=dict)
    _expr_deps_cache: dict[tuple[int, int], tuple[frozenset[str], bool]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _pdef_deps_cache: dict[int, tuple[frozenset[str], bool]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _pdef_theta_pure_cache: dict[int, bool] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _pdef_deterministic_cache: dict[int, bool] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _peak_type_template_cache: dict[tuple[int, int, int], Any] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _conv_template_cache: dict[tuple[Any, ...], Any] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    _LIVE_QPA_ATTR_KEYWORDS: frozenset[str] = frozenset({
        "cell_mass", "cell_volume", "weight_percent", "corrected_weight_percent",
        "weight_percent_amorphous", "phase_MAC", "mixture_MAC",
        "mixture_density_g_on_cm3", "Mixture_LAC_1_on_cm",
        "Phase_Density_g_on_cm3", "Phase_LAC_1_on_cm",
    })

    def collect_expr_volatile_deps(
        self,
        expr: ExprNode | None,
        scope_node: AstNode | None = None,
        *,
        _visiting_pdefs: set[int] | None = None,
        _visiting_fns: set[str] | None = None,
        _bound: frozenset[str] = frozenset(),
        _cycle_flag: list[bool] | None = None,
    ) -> tuple[frozenset[str], bool]:
        """Return ``(volatile_vars_used, has_impure_construct)`` transitively for ``expr``."""
        if expr is None:
            return frozenset(), False
        if not _bound and not _visiting_pdefs and not _visiting_fns:
            ckey = (id(expr), id(scope_node) if scope_node is not None else 0)
            cached = self._expr_deps_cache.get(ckey)
            if cached is not None:
                return cached

        vis_p = _visiting_pdefs if _visiting_pdefs is not None else set()
        vis_f = _visiting_fns if _visiting_fns is not None else set()
        vol: set[str] = set()
        impure = False

        def _walk_pdef(pdef: ParamDef) -> None:
            nonlocal impure
            if pdef.keyword in self._LIVE_QPA_ATTR_KEYWORDS:
                vol.add(pdef.keyword)
            if pdef.name in VOLATILE_RESERVED:
                vol.add(pdef.name)
            if pdef.expr is None:
                return
            if pdef.id in vis_p:
                if _cycle_flag is not None:
                    _cycle_flag[0] = True
                return
            cached_p = self._pdef_deps_cache.get(pdef.id)
            if cached_p is not None:
                vol.update(cached_p[0])
                if cached_p[1]:
                    impure = True
                return
            vis_p.add(pdef.id)
            sub_cycle = [False]
            try:
                pv, pi = self.collect_expr_volatile_deps(
                    pdef.expr,
                    pdef.owner_node or pdef.scope_node or scope_node,
                    _visiting_pdefs=vis_p,
                    _visiting_fns=vis_f,
                    _cycle_flag=sub_cycle,
                )
                if sub_cycle[0] and _cycle_flag is not None:
                    _cycle_flag[0] = True
                if not sub_cycle[0] and not vis_f:
                    p_vol = set(pv)
                    if pdef.keyword in self._LIVE_QPA_ATTR_KEYWORDS:
                        p_vol.add(pdef.keyword)
                    if pdef.name in VOLATILE_RESERVED:
                        p_vol.add(pdef.name)
                    self._pdef_deps_cache[pdef.id] = (frozenset(p_vol), bool(pi))
                vol.update(pv)
                if pi:
                    impure = True
            finally:
                vis_p.discard(pdef.id)

        def _walk(node: ExprNode | None, sc: AstNode | None, bnd: frozenset[str]) -> None:
            nonlocal impure
            if node is None:
                return
            if isinstance(node, LiteralNode):
                return
            if isinstance(node, VarNode):
                nm = node.name
                if nm in bnd:
                    return
                if nm in VOLATILE_RESERVED:
                    vol.add(nm)
                    return
                pdef = self._lookup_param_in_scope(nm, sc)
                if pdef is not None:
                    _walk_pdef(pdef)
                elif nm not in _STATIC_RESERVED_VARS:
                    vol.add(nm)
                return
            if isinstance(node, UnaryOpNode):
                _walk(node.operand, sc, bnd)
                return
            if isinstance(node, BinaryOpNode):
                _walk(node.left, sc, bnd)
                _walk(node.right, sc, bnd)
                return
            if isinstance(node, ConstantNode):
                _walk(node.inner, sc, bnd)
                return
            if isinstance(node, ScopedExprNode):
                _walk(node.inner, node.scope_node or sc, bnd)
                return
            if isinstance(node, ReturnStmt):
                _walk(node.value, sc, bnd)
                return
            if isinstance(node, AssignNode):
                _walk(node.value, sc, bnd)
                return
            if isinstance(node, DefStmt):
                for _nm, init_e in node.declarations:
                    if init_e is not None:
                        _walk(init_e, sc, bnd)
                return
            if isinstance(node, LocalFnStmt):
                _walk(node.fn_def.body, sc, bnd | frozenset(node.fn_def.params))
                return
            if isinstance(node, IfBlockStmt):
                for cond, stmts in node.branches:
                    _walk(cond, sc, bnd)
                    cur_b = set(bnd)
                    for st in stmts:
                        _walk(st, sc, frozenset(cur_b))
                        if isinstance(st, DefStmt):
                            cur_b.update(n for n, _ in st.declarations)
                cur_b = set(bnd)
                for st in node.else_stmts:
                    _walk(st, sc, frozenset(cur_b))
                    if isinstance(st, DefStmt):
                        cur_b.update(n for n, _ in st.declarations)
                return
            if isinstance(node, BlockExprNode):
                cur_b = set(bnd)
                for st in node.stmts:
                    _walk(st, sc, frozenset(cur_b))
                    if isinstance(st, DefStmt):
                        cur_b.update(n for n, _ in st.declarations)
                return
            if isinstance(node, CallNode):
                fn = node.func
                if fn in _IMPURE_CALL_FUNCS:
                    impure = True
                    return
                if fn == "Get":
                    if len(node.args) == 1:
                        a0 = node.args[0]
                        if isinstance(a0, LiteralNode) and isinstance(a0.value, str):
                            key = a0.value
                        elif isinstance(a0, VarNode):
                            if a0.name in bnd:
                                impure = True
                                return
                            key = a0.name
                        else:
                            impure = True
                            return
                        if key in VOLATILE_RESERVED:
                            vol.add(key)
                            return
                        found = self._find_attr_on_scope(key, sc)
                        if isinstance(found, ParamDef):
                            _walk_pdef(found)
                        elif found is None and key not in _STATIC_RESERVED_VARS:
                            vol.add(key)
                        return
                    if (
                        len(node.args) == 2
                        and isinstance(node.args[0], (VarNode, LiteralNode))
                        and isinstance(node.args[1], (VarNode, LiteralNode))
                    ):
                        k0 = node.args[0].value if isinstance(node.args[0], LiteralNode) else node.args[0].name
                        k1 = node.args[1].value if isinstance(node.args[1], LiteralNode) else node.args[1].name
                        if str(k0) == "hkl_I_d2Th_dL" and str(k1) == "offset":
                            vol.add("hkl_I_d2Th_dL")
                            return
                    impure = True
                    return
                if fn == "Sum" and len(node.args) == 4:
                    body_e, init_n, cond_n, step_n = node.args
                    if isinstance(init_n, AssignNode):
                        _walk(init_n.value, sc, bnd)
                        nb = bnd | {init_n.name}
                    else:
                        _walk(init_n, sc, bnd)
                        nb = bnd
                    _walk(body_e, sc, nb)
                    _walk(cond_n, sc, nb)
                    _walk(step_n, sc, nb)
                    return
                if fn == "For" and len(node.args) >= 3:
                    init_n, cond_n, step_n = node.args[0], node.args[1], node.args[2]
                    if isinstance(init_n, AssignNode):
                        _walk(init_n.value, sc, bnd)
                        nb = bnd | {init_n.name}
                    else:
                        _walk(init_n, sc, bnd)
                        nb = bnd
                    _walk(cond_n, sc, nb)
                    _walk(step_n, sc, nb)
                    for sub in node.args[3:]:
                        _walk(sub, sc, nb)
                    return
                if fn in ("Prm_There", "Obj_There", "Concat", "To_String", "String"):
                    for a in node.args:
                        if isinstance(a, CallNode):
                            _walk(a, sc, bnd)
                    return
                for a in node.args:
                    _walk(a, sc, bnd)
                if fn in self.functions:
                    if fn in vis_f:
                        if _cycle_flag is not None:
                            _cycle_flag[0] = True
                    else:
                        ufn = self.functions[fn]
                        vis_f.add(fn)
                        try:
                            _walk(ufn.body, sc, bnd | frozenset(ufn.params))
                        finally:
                            vis_f.discard(fn)
                return

        _walk(expr, scope_node, _bound)
        res = (frozenset(vol), impure)
        if not _bound and not vis_p and not vis_f:
            ckey = (id(expr), id(scope_node) if scope_node is not None else 0)
            self._expr_deps_cache[ckey] = res
        return res

    def collect_pdef_volatile_deps(self, pdef: ParamDef) -> tuple[frozenset[str], bool]:
        cached = self._pdef_deps_cache.get(pdef.id)
        if cached is not None:
            return cached
        vol_set: set[str] = set()
        impure = False
        if pdef.keyword in self._LIVE_QPA_ATTR_KEYWORDS:
            vol_set.add(pdef.keyword)
        if pdef.name in VOLATILE_RESERVED:
            vol_set.add(pdef.name)
        if pdef.expr is not None:
            ev, ei = self.collect_expr_volatile_deps(
                pdef.expr, pdef.owner_node or pdef.scope_node
            )
            vol_set.update(ev)
            impure = ei
        res = (frozenset(vol_set), impure)
        self._pdef_deps_cache[pdef.id] = res
        return res

    def is_pdef_theta_pure(self, pdef: ParamDef) -> bool:
        """True iff ``pdef`` is deterministic and depends only on fixed-per-(theta, phase) params."""
        cached = self._pdef_theta_pure_cache.get(pdef.id)
        if cached is not None:
            return cached
        if pdef.expr is None:
            self._pdef_theta_pure_cache[pdef.id] = True
            return True
        vol, impure = self.collect_pdef_volatile_deps(pdef)
        pure = (not impure) and (len(vol) == 0)
        self._pdef_theta_pure_cache[pdef.id] = pure
        return pure

    def is_pdef_deterministic(self, pdef: ParamDef) -> bool:
        """True iff ``pdef`` does not invoke non-deterministic RNG / impure introspection."""
        cached = self._pdef_deterministic_cache.get(pdef.id)
        if cached is not None:
            return cached
        if pdef.expr is None:
            self._pdef_deterministic_cache[pdef.id] = True
            return True
        _, impure = self.collect_pdef_volatile_deps(pdef)
        det = not impure
        self._pdef_deterministic_cache[pdef.id] = det
        return det

    def pdef_depends_on_any(self, pdef: ParamDef, target_names: frozenset[str]) -> bool:
        vol, impure = self.collect_pdef_volatile_deps(pdef)
        return impure or bool(vol & target_names)

    def expr_has_volatile_constant(self, expr: ExprNode | None, scope_node: AstNode | None = None) -> bool:
        if expr is None:
            return False
        stack: list[ExprNode] = [expr]
        while stack:
            cur = stack.pop()
            if isinstance(cur, ConstantNode):
                vol, impure = self.collect_expr_volatile_deps(cur.inner, scope_node)
                if impure or vol:
                    return True
            elif isinstance(cur, UnaryOpNode):
                stack.append(cur.operand)
            elif isinstance(cur, BinaryOpNode):
                stack.append(cur.left)
                stack.append(cur.right)
            elif isinstance(cur, ScopedExprNode):
                if self.expr_has_volatile_constant(cur.inner, cur.scope_node or scope_node):
                    return True
            elif isinstance(cur, CallNode):
                stack.extend(cur.args)
            elif isinstance(cur, (ReturnStmt, AssignNode)):
                stack.append(cur.value)
            elif isinstance(cur, DefStmt):
                for _nm, init_e in cur.declarations:
                    if init_e is not None:
                        stack.append(init_e)
            elif isinstance(cur, BlockExprNode):
                stack.extend(cur.stmts)
            elif isinstance(cur, IfBlockStmt):
                for cond, stmts in cur.branches:
                    stack.append(cond)
                    stack.extend(stmts)
                stack.extend(cur.else_stmts)
        return False

    @property
    def xdds(self) -> list[XddNode | XddScrNode]:
        return [c for c in self.root.children if isinstance(c, (XddNode, XddScrNode))]

    def all_nodes(self, node_type: str | None = None) -> list[AstNode]:
        if node_type is None:
            return list(self.root.iter_subtree())
        return [n for n in self.root.iter_subtree() if n.node_type == node_type]

    def _find_attr_on_scope(self, key: str, scope_node: AstNode | None) -> Any:
        cur = scope_node or self.root
        while cur is not None:
            if key in cur.node_params:
                return cur.node_params[key]
            if key in cur.attrs:
                return cur.attrs[key]
            # Check direct child nodes if looking up phase/site attribute from phase level
            if key in ("space_group", "phase_name") and hasattr(cur, key):
                val = getattr(cur, key)
                if val is not None:
                    return val
            cur = cur.parent
        # Also check ParamTable global/local
        pdef = self.params.lookup(key, scope_node)
        if pdef is not None:
            return pdef
        return None

    def get_attr(
        self,
        *args: Any,
        scope_node: AstNode | None = None,
        state: Mapping[Any, Any] | None = None,
        eval_cache: dict[int, float] | None = None,
        shared_eval_cache: bool = False,
        caller_ctx: EvalContext | None = None,
    ) -> Any:
        """Resolve `Get($key[, field1, ...])` against solver state or parsed AST."""
        if not args:
            return 0.0
        if len(args) >= 3 and args[0] == "__find_child__":
            parent_obj, child_name = args[1], args[2]
            if isinstance(parent_obj, dict):
                return parent_obj.get(child_name, 0.0)
            if isinstance(parent_obj, list):
                for item in parent_obj:
                    if isinstance(item, dict) and item.get("site") == child_name:
                        return item
                    if isinstance(item, AstNode) and (
                        item.name == child_name or getattr(item, "site_name", None) == child_name
                    ):
                        return item
            if isinstance(parent_obj, AstNode):
                for ch in parent_obj.children:
                    if ch.name == child_name or getattr(ch, "site_name", None) == child_name:
                        return ch
            return 0.0

        eff_reserved = caller_ctx.reserved if caller_ctx is not None else None
        first = args[0]
        if len(args) == 1:
            if (
                isinstance(first, str)
                and eff_reserved is not None
                and first in eff_reserved
                and (first in VOLATILE_RESERVED or self._find_attr_on_scope(first, scope_node) is None)
            ):
                return eff_reserved[first]
            found = self._find_attr_on_scope(str(first), scope_node)
            if isinstance(found, ParamDef):
                if state is not None and found.id in state:
                    return state[found.id]
                if (
                    state is not None
                    and found.name in state
                    and (not found.is_local or found.name not in self.params.globals_by_name)
                ):
                    return state[found.name]
                if found.expr is not None:
                    is_shared = bool(shared_eval_cache or state or (eval_cache is None))
                    use_cache = (eval_cache is not None) and (
                        self.is_pdef_theta_pure(found) if is_shared else self.is_pdef_deterministic(found)
                    )
                    pid = id(found)
                    if use_cache and pid in eval_cache:  # type: ignore[operator]
                        return eval_cache[pid]  # type: ignore[index]
                    ctx = self.make_eval_context(
                        scope_node=found.owner_node or found.scope_node or scope_node,
                        state=state,
                        eval_cache=eval_cache,
                        shared_eval_cache=is_shared,
                    )
                    if caller_ctx is not None:
                        ctx.reserved = caller_ctx.reserved
                        ctx.callbacks = caller_ctx.callbacks
                        ctx.constants_cache = caller_ctx.constants_cache
                        ctx.share_rng_from(caller_ctx)
                    val = found.expr.eval(ctx)
                    if use_cache and isinstance(val, (int, float)):
                        eval_cache[pid] = float(val)  # type: ignore[index]
                    return val
                return found.initial_value
            if state is not None and isinstance(first, str) and first in state:
                st_val = state[first]
                if first in ("r_exp", "r_wp", "r_p", "gof"):
                    try:
                        if float(st_val) > 0.0:
                            return st_val
                    except (TypeError, ValueError):
                        pass
                if found is not None:
                    return found
                return st_val
            if found is not None:
                return found
            if str(first) == "site_recs":
                cur_sr = scope_node or self.root
                while cur_sr is not None:
                    if isinstance(cur_sr, StrNode):
                        return cur_sr
                    cur_sr = cur_sr.parent
            return 0.0

        # Multi-arg Get(record, field1, field2, ...)
        if (
            len(args) == 2
            and isinstance(args[0], str)
            and args[0] == "hkl_I_d2Th_dL"
            and isinstance(args[1], str)
            and args[1] == "offset"
        ):
            if eff_reserved is not None and "__hkl_I_d2Th_dL_offset__" in eff_reserved:
                return float(eff_reserved["__hkl_I_d2Th_dL_offset__"])
            if state is not None and "__hkl_I_d2Th_dL_offset__" in state:
                return float(state["__hkl_I_d2Th_dL_offset__"])
            return 0.0
        cur_obj = first
        if isinstance(cur_obj, str):
            cur_obj = self.get_attr(
                cur_obj,
                scope_node=scope_node,
                state=state,
                eval_cache=eval_cache,
                shared_eval_cache=shared_eval_cache,
                caller_ctx=caller_ctx,
            )

        def _eval_field_param(node_scope: AstNode, p: ParamDef) -> Any:
            if state is not None and p.id in state:
                return state[p.id]
            if state is not None and p.name in state:
                return state[p.name]
            if p.expr:
                sub_ctx = self.make_eval_context(
                    node_scope,
                    state=state,
                    eval_cache=eval_cache,
                    shared_eval_cache=bool(shared_eval_cache or state or (eval_cache is None)),
                )
                if caller_ctx is not None:
                    sub_ctx.reserved = caller_ctx.reserved
                    sub_ctx.callbacks = caller_ctx.callbacks
                    sub_ctx.constants_cache = caller_ctx.constants_cache
                    sub_ctx.share_rng_from(caller_ctx)
                return p.expr.eval(sub_ctx)
            return p.initial_value

        for field_name in args[1:]:
            if isinstance(cur_obj, dict):
                cur_obj = cur_obj.get(field_name, 0.0)
            elif isinstance(cur_obj, SiteNode):
                if field_name in cur_obj.node_params:
                    cur_obj = _eval_field_param(cur_obj, cur_obj.node_params[field_name])
                elif field_name in cur_obj.adps:
                    cur_obj = _eval_field_param(cur_obj, cur_obj.adps[field_name])
                elif field_name == "site":
                    cur_obj = cur_obj.site_name
                else:
                    cur_obj = cur_obj.attrs.get(field_name, 0.0)
            elif isinstance(cur_obj, AstNode):
                if field_name in cur_obj.node_params:
                    cur_obj = _eval_field_param(cur_obj, cur_obj.node_params[field_name])
                else:
                    cur_obj = cur_obj.attrs.get(field_name, 0.0)
            else:
                return 0.0
        return cur_obj

    def obj_there(self, key: str, scope_node: AstNode | None = None) -> bool:
        """Check whether an AST object or keyword attribute exists in scope (`Obj_There`)."""
        cur = scope_node or self.root
        if key == "top":
            return True
        if key in cur.node_params or key in cur.attrs:
            return True
        # Check descendants of current scope (e.g. `if Obj_There(xdd)` or `if Obj_There(a)` on phase)
        for node in cur.iter_subtree():
            if node.node_type == key or node.name == key:
                return True
            if key in node.node_params or key in node.attrs:
                return True
            if key == "neutron" and getattr(node, "is_neutron", False):
                return True
        # Check ancestors
        anc = cur.parent
        while anc is not None:
            if anc.node_type == key or anc.name == key or key in anc.node_params or key in anc.attrs:
                return True
            if key == "neutron" and getattr(anc, "is_neutron", False):
                return True
            anc = anc.parent
        return False

    def make_eval_context(
        self,
        scope_node: AstNode | None = None,
        state: Mapping[Any, Any] | None = None,
        evaluating_guard: set[int] | None = None,
        eval_cache: dict[int, float] | None = None,
        shared_eval_cache: bool = False,
        rng: Any | None = None,
        constants_cache: dict[int, float] | None = None,
        _pdef_scope_cache: dict[tuple[int, str], ParamDef | None] | None = None,
        _sub_ctx_cache: dict[tuple[int, bool, int, int], EvalContext] | None = None,
    ) -> EvalContext:
        """Build an EvalContext wired to this document's ParamTable, functions, and AST."""
        guard = evaluating_guard if evaluating_guard is not None else set()
        is_shared_cache = bool(shared_eval_cache or state or (eval_cache is None))
        cache = eval_cache if eval_cache is not None else {}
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

        pdef_scope_cache: dict[tuple[int, str], ParamDef | None] = (
            _pdef_scope_cache if _pdef_scope_cache is not None else {}
        )
        sub_ctx_cache: dict[tuple[int, bool, int, int], EvalContext] = (
            _sub_ctx_cache if _sub_ctx_cache is not None else {}
        )

        def _lookup_cached(name: str, sc: AstNode | None) -> ParamDef | None:
            ck = (id(sc), name)
            if ck in pdef_scope_cache:
                return pdef_scope_cache[ck]
            res_p = self._lookup_param_in_scope(name, sc)
            pdef_scope_cache[ck] = res_p
            return res_p

        def _resolve_param(name: str) -> float:
            pdef = _lookup_cached(name, scope_node)
            if pdef is None:
                if state is not None and name in state:
                    sval = state[name]
                    return float(sval) if isinstance(sval, (int, float)) else sval  # type: ignore[return-value]
                raise ExprEvalError(f"Undefined parameter or variable {name!r}", self.source_name)
            if state is not None and pdef.id in state:
                sval = state[pdef.id]
                return float(sval) if isinstance(sval, (int, float)) else sval  # type: ignore[return-value]
            if (
                state is not None
                and pdef.name in state
                and (not pdef.is_local or pdef.name not in self.params.globals_by_name)
            ):
                sval = state[pdef.name]
                return float(sval) if isinstance(sval, (int, float)) else sval  # type: ignore[return-value]
            if pdef.expr is None:
                return pdef.initial_value
            pid = id(pdef)
            cache_env = _cache_active()
            use_cache = cache_env and (
                self.is_pdef_theta_pure(pdef) if is_shared_cache else self.is_pdef_deterministic(pdef)
            )
            if use_cache and pid in cache:  # type: ignore[operator]
                return cache[pid]  # type: ignore[index]
            if pdef.id in guard:
                raise ExprEvalError(
                    f"Cyclic reference for parameter '{pdef.name}'",
                    pdef.source_file,
                    pdef.source_line,
                )
            guard.add(pdef.id)
            try:
                sub_sc = pdef.owner_node or pdef.scope_node or scope_node
                c0 = ctx_holder[0] if ctx_holder else None
                _sc_key = (
                    id(sub_sc),
                    bool(cache_env),
                    id(c0.reserved) if c0 is not None else 0,
                    id(c0.callbacks) if c0 is not None else 0,
                )
                sub_ctx = sub_ctx_cache.get(_sc_key)
                if sub_ctx is None or sub_ctx.locals_stack:
                    new_sub = self.make_eval_context(
                        scope_node=sub_sc,
                        state=state,
                        evaluating_guard=guard,
                        eval_cache=cache if cache_env else None,
                        shared_eval_cache=is_shared_cache,
                        _pdef_scope_cache=pdef_scope_cache,
                        _sub_ctx_cache=sub_ctx_cache,
                    )
                    if c0 is not None:
                        new_sub.reserved = c0.reserved
                        new_sub.callbacks = c0.callbacks
                        new_sub.constants_cache = c0.constants_cache
                        new_sub._zero_fn_cache = c0._zero_fn_cache
                        new_sub.share_rng_from(c0)
                    if sub_ctx is None:
                        sub_ctx_cache[_sc_key] = new_sub
                    sub_ctx = new_sub
                elif c0 is not None:
                    sub_ctx.constants_cache = c0.constants_cache
                    sub_ctx._zero_fn_cache = c0._zero_fn_cache
                    sub_ctx.share_rng_from(c0)
                val = pdef.expr.eval_float(sub_ctx)
                if use_cache:
                    cache[pid] = val  # type: ignore[index]
                return val
            finally:
                guard.discard(pdef.id)

        def _resolve_error(name: str) -> float:
            pdef = self._lookup_param_in_scope(name, scope_node)
            if pdef is not None and pdef.esd is not None:
                return pdef.esd
            return 0.0

        def _prm_there(name: str) -> bool:
            return self._lookup_param_in_scope(name, scope_node) is not None

        def _is_bang_fixed(name: str) -> bool:
            pdef = self._lookup_param_in_scope(name, scope_node)
            return pdef is not None and pdef.is_fixed and pdef.is_bang_fixed

        def _obj_there(name: str) -> bool:
            return self.obj_there(name, scope_node)

        def _get_attr(*args: Any) -> Any:
            return self.get_attr(
                *args,
                scope_node=scope_node,
                state=state,
                eval_cache=cache if _cache_active() else None,
                shared_eval_cache=is_shared_cache,
                caller_ctx=ctx_holder[0] if ctx_holder else None,
            )

        def _eval_in_scope(expr: ExprNode, target_scope: Any, caller_ctx: EvalContext) -> Any:
            sub_ctx = self.make_eval_context(
                scope_node=target_scope,
                state=state,
                evaluating_guard=guard,
                eval_cache=cache if _cache_active() else None,
                shared_eval_cache=is_shared_cache,
            )
            sub_ctx.functions = dict(caller_ctx.functions)
            sub_ctx.locals_stack = caller_ctx.locals_stack
            sub_ctx.constants_cache = caller_ctx.constants_cache
            sub_ctx.reserved = caller_ctx.reserved
            sub_ctx.callbacks = caller_ctx.callbacks
            sub_ctx.share_rng_from(caller_ctx)
            return expr.eval(sub_ctx)

        ctx = EvalContext(
            resolve_param=_resolve_param,
            resolve_error=_resolve_error,
            get_attr=_get_attr,
            prm_there=_prm_there,
            obj_there=_obj_there,
            eval_in_scope=_eval_in_scope,
            is_bang_fixed=_is_bang_fixed,
            functions=dict(self.functions),
        )
        if rng is not None:
            ctx.rng = rng
        if constants_cache is not None:
            ctx.constants_cache = constants_cache
        setattr(ctx, "doc", self)
        setattr(ctx, "_scope_node", scope_node)
        ctx_holder.append(ctx)
        return ctx

    def _lookup_param_in_scope(self, name: str, scope_node: AstNode | None) -> ParamDef | None:
        if name not in ("Rs", "Rp", "lebail"):
            _p_reg = self.params
            _pv = _p_reg._version
            _pn = len(_p_reg.all_params)
            _sc_cache = getattr(self, "_scope_lookup_dict", None)
            if _sc_cache is None or getattr(self, "_scope_lookup_v", -1) != _pv or getattr(self, "_scope_lookup_n", -1) != _pn:
                _sc_cache = {}
                object.__setattr__(self, "_scope_lookup_dict", _sc_cache)
                object.__setattr__(self, "_scope_lookup_v", _pv)
                object.__setattr__(self, "_scope_lookup_n", _pn)
            _ck = (id(scope_node), name)
            _hit = _sc_cache.get(_ck, self)
            if _hit is not self:
                return _hit  # type: ignore[return-value]
        else:
            _sc_cache = None
            _ck = None
        cur = scope_node
        res: ParamDef | None = None
        while cur is not None:
            scope_map = self.params.locals_by_scope.get(id(cur))
            if scope_map is not None and name in scope_map:
                res = scope_map[name]
                break
            prm_map = self.params.prms_by_owner.get(id(cur))
            if prm_map is not None and name in prm_map:
                res = prm_map[name]
                break
            if name in cur.node_params:
                res = cur.node_params[name]
                break
            cur = cur.parent
        else:
            res = self.params.globals_by_name.get(name)
        if _sc_cache is not None and _ck is not None:
            if len(_sc_cache) >= 32768:
                _sc_cache.clear()
            _sc_cache[_ck] = res
        return res

    def resolve_bang_expr(
        self,
        expr: ExprNode,
        scope_node: AstNode | None = None,
        bound_vars: frozenset[str] = frozenset(),
    ) -> ExprNode:
        """Resolve deferred `!ident` candidates using lexical scope and local-binding awareness."""
        if isinstance(expr, (LiteralNode, VarNode)):
            return expr
        cur_scope = scope_node or self.root

        def _walk(node: ExprNode, sc: AstNode, bound: frozenset[str]) -> ExprNode:
            if isinstance(node, (LiteralNode, VarNode)):
                return node
            if isinstance(node, UnaryOpNode):
                inner = _walk(node.operand, sc, bound)
                if node.bang_candidate_name is not None:
                    cname = node.bang_candidate_name
                    if cname not in bound:
                        pdef = self._lookup_param_in_scope(cname, sc)
                        if pdef is not None and pdef.is_fixed and pdef.is_bang_fixed:
                            return inner
                    return UnaryOpNode("!", inner, node.source_file, node.source_line)
                if inner is node.operand:
                    return node
                return UnaryOpNode(node.op, inner, node.source_file, node.source_line)
            if isinstance(node, BinaryOpNode):
                l = _walk(node.left, sc, bound)
                r = _walk(node.right, sc, bound)
                if l is node.left and r is node.right:
                    return node
                return BinaryOpNode(node.op, l, r, node.source_file, node.source_line)
            if isinstance(node, ConstantNode):
                inner = _walk(node.inner, sc, bound)
                if inner is node.inner:
                    return node
                return ConstantNode(inner, node.source_file, node.source_line)
            if isinstance(node, ScopedExprNode):
                inner = _walk(node.inner, node.scope_node or sc, bound)
                if inner is node.inner:
                    return node
                return ScopedExprNode(inner, node.scope_node, node.source_file, node.source_line)
            if isinstance(node, AssignNode):
                val = _walk(node.value, sc, bound)
                if val is node.value:
                    return node
                return AssignNode(node.name, node.op, val, node.source_file, node.source_line)
            if isinstance(node, ReturnStmt):
                val = _walk(node.value, sc, bound)
                if val is node.value:
                    return node
                return ReturnStmt(val, node.source_file, node.source_line)
            if isinstance(node, DefStmt):
                cur_bound = set(bound)
                new_decls: list[tuple[str, ExprNode | None]] = []
                for n, init in node.declarations:
                    r_init = _walk(init, sc, frozenset(cur_bound)) if init is not None else None
                    new_decls.append((n, r_init))
                    cur_bound.add(n)
                return DefStmt(new_decls, node.source_file, node.source_line)
            if isinstance(node, LocalFnStmt):
                ufn = node.fn_def
                fn_bound = bound | frozenset(ufn.params)
                new_body = _walk(ufn.body, sc, fn_bound)
                if new_body is ufn.body:
                    return node
                new_ufn = UserFunction(
                    ufn.name,
                    list(ufn.params),
                    new_body,
                    ufn.noinline,
                    ufn.source_file,
                    ufn.source_line,
                )
                return LocalFnStmt(new_ufn, node.source_file, node.source_line)
            if isinstance(node, IfBlockStmt):
                def _walk_seq(stmts: list[ExprNode], init_bound: frozenset[str]) -> list[ExprNode]:
                    b = set(init_bound)
                    out: list[ExprNode] = []
                    for s in stmts:
                        rs = _walk(s, sc, frozenset(b))
                        out.append(rs)
                        if isinstance(rs, DefStmt):
                            b.update(n for n, _ in rs.declarations)
                    return out

                new_branches = [
                    (_walk(cond, sc, bound), _walk_seq(bstmts, bound))
                    for cond, bstmts in node.branches
                ]
                new_else = _walk_seq(node.else_stmts, bound)
                return IfBlockStmt(new_branches, new_else, node.source_file, node.source_line)
            if isinstance(node, BlockExprNode):
                b = set(bound)
                new_stmts: list[ExprNode] = []
                new_local_fns: dict[str, UserFunction] = {}
                for st in node.stmts:
                    rst = _walk(st, sc, frozenset(b))
                    new_stmts.append(rst)
                    if isinstance(rst, LocalFnStmt):
                        new_local_fns[rst.fn_def.name] = rst.fn_def
                    if isinstance(rst, DefStmt):
                        b.update(n for n, _ in rst.declarations)
                for fname, ufn in node.local_functions.items():
                    if fname not in new_local_fns:
                        fn_bound = bound | frozenset(ufn.params)
                        new_body = _walk(ufn.body, sc, fn_bound)
                        new_local_fns[fname] = (
                            ufn
                            if new_body is ufn.body
                            else UserFunction(
                                ufn.name,
                                list(ufn.params),
                                new_body,
                                ufn.noinline,
                                ufn.source_file,
                                ufn.source_line,
                            )
                        )
                return BlockExprNode(
                    new_stmts,
                    new_local_fns,
                    node.source_file,
                    node.source_line,
                    is_function_body=node.is_function_body,
                )
            if isinstance(node, CallNode):
                if node.func == "Sum" and len(node.args) == 4:
                    body, init_n, cond_n, step_n = node.args
                    r_init = _walk(init_n, sc, bound)
                    loop_bound = bound | ({init_n.name} if isinstance(init_n, AssignNode) else frozenset())
                    r_body = _walk(body, sc, loop_bound)
                    r_cond = _walk(cond_n, sc, loop_bound)
                    r_step = _walk(step_n, sc, loop_bound)
                    return CallNode(node.func, [r_body, r_init, r_cond, r_step], node.source_file, node.source_line, node.is_percent_concat)
                if node.func == "For" and len(node.args) >= 3:
                    init_n, cond_n, step_n = node.args[0], node.args[1], node.args[2]
                    r_init = _walk(init_n, sc, bound)
                    loop_bound = bound | ({init_n.name} if isinstance(init_n, AssignNode) else frozenset())
                    r_cond = _walk(cond_n, sc, loop_bound)
                    r_step = _walk(step_n, sc, loop_bound)
                    r_rest = [_walk(a, sc, loop_bound) for a in node.args[3:]]
                    return CallNode(node.func, [r_init, r_cond, r_step, *r_rest], node.source_file, node.source_line, node.is_percent_concat)
                new_args = [_walk(a, sc, bound) for a in node.args]
                return CallNode(node.func, new_args, node.source_file, node.source_line, node.is_percent_concat)
            return node

        return _walk(expr, cur_scope, bound_vars)

    def resolve_bang_idents(self) -> None:
        """Pass 2 resolution of `!ident` across all parameters, user functions, and AST nodes."""
        if "!" not in self.source_text:
            return
        for p in self.params.all_params:
            sc = p.owner_node or p.scope_node
            pe = p.expr
            if pe is not None and not isinstance(pe, LiteralNode) and not (isinstance(pe, VarNode) and not pe.name.startswith("!")):
                p.expr = self.resolve_bang_expr(pe, sc)
            for attr in p.attrs.values():
                ae = attr.expr
                if not isinstance(ae, LiteralNode) and not (isinstance(ae, VarNode) and not ae.name.startswith("!")):
                    attr.expr = self.resolve_bang_expr(ae, sc)
        for ufn in self.functions.values():
            ufn.body = self.resolve_bang_expr(ufn.body, self.root, frozenset(ufn.params))
        for node in self.root.iter_subtree():
            if isinstance(node, FitObjNode):
                if node.eqn is not None:
                    node.eqn = self.resolve_bang_expr(node.eqn, node)
                if node.min_x_expr is not None:
                    node.min_x_expr = self.resolve_bang_expr(node.min_x_expr, node)
                if node.max_x_expr is not None:
                    node.max_x_expr = self.resolve_bang_expr(node.max_x_expr, node)
            elif isinstance(node, RestraintNode) and node.eqn is not None:
                node.eqn = self.resolve_bang_expr(node.eqn, node)
            elif isinstance(node, OutRecordNode):
                node.items = [
                    (k, self.resolve_bang_expr(v, node) if isinstance(v, ExprNode) else v)
                    for k, v in node.items
                ]
            for attr_key in ("min_X", "max_X"):
                if attr_key in node.attrs and isinstance(node.attrs[attr_key], tuple):
                    op_s, e = node.attrs[attr_key]
                    if isinstance(e, ExprNode):
                        node.attrs[attr_key] = (op_s, self.resolve_bang_expr(e, node))

    def simplify_all(self) -> None:
        """Run Pass 2 algebraic simplification and inlining on all parameter and AST equations."""
        for p in self.params.all_params:
            if p.expr is not None and not isinstance(p.expr, (LiteralNode, VarNode)):
                p.expr = p.expr.simplify(self.functions, inline_fns=True)
            for attr in p.attrs.values():
                if not isinstance(attr.expr, (LiteralNode, VarNode)):
                    attr.expr = attr.expr.simplify(self.functions, inline_fns=True)
        for node in self.root.iter_subtree():
            if isinstance(node, FitObjNode):
                if node.eqn is not None:
                    node.eqn = node.eqn.simplify(self.functions, inline_fns=True)
                if node.min_x_expr is not None:
                    node.min_x_expr = node.min_x_expr.simplify(self.functions, inline_fns=True)
                if node.max_x_expr is not None:
                    node.max_x_expr = node.max_x_expr.simplify(self.functions, inline_fns=True)
            elif isinstance(node, RestraintNode) and node.eqn is not None:
                node.eqn = node.eqn.simplify(self.functions, inline_fns=True)
            elif isinstance(node, OutRecordNode):
                node.items = [
                    (k, v.simplify(self.functions, inline_fns=True) if isinstance(v, ExprNode) else v)
                    for k, v in node.items
                ]

    def validate_no_cycles(self) -> None:
        """Pass 2 cycle detection across all parameter equations and user functions."""
        # Pre-warm UserFunction parameter-ref caches in definition order (bottom-up DAG -> O(N))
        for ufn in self.functions.values():
            if ufn._cached_param_refs is None:
                ufn._cached_param_refs = ufn.body.referenced_params(
                    self.functions,
                    frozenset({ufn.name}),
                    frozenset(ufn.params),
                )
        # Build dependency graph keyed by ParamDef.id
        visiting: set[int] = set()
        visited: set[int] = set()

        def _collect_scoped_refs(expr: ExprNode, cur_scope: AstNode | None) -> list[tuple[str, AstNode | None]]:
            if isinstance(expr, ScopedExprNode):
                return _collect_scoped_refs(expr.inner, expr.scope_node or cur_scope)
            if isinstance(expr, BinaryOpNode):
                return _collect_scoped_refs(expr.left, cur_scope) + _collect_scoped_refs(expr.right, cur_scope)
            if isinstance(expr, UnaryOpNode):
                return _collect_scoped_refs(expr.operand, cur_scope)
            if isinstance(expr, ConstantNode):
                return _collect_scoped_refs(expr.inner, cur_scope)
            return [(rname, cur_scope) for rname in expr.referenced_params(self.functions)]

        def _dfs(p: ParamDef) -> None:
            if p.id in visited or p.expr is None:
                return
            if p.id in visiting:
                raise InpParseError(
                    f"Cyclic reference for parameter '{p.name}'",
                    source_file=p.source_file,
                    source_line=p.source_line,
                )
            visiting.add(p.id)
            default_scope = p.owner_node or p.scope_node
            for rname, ref_scope in _collect_scoped_refs(p.expr, default_scope):
                dep = self._lookup_param_in_scope(rname, ref_scope)
                if dep is None and p.owner_node is not None and p.owner_node is not ref_scope:
                    dep = p.owner_node.node_params.get(rname)
                if dep is not None and dep.id != p.id:
                    _dfs(dep)
                elif dep is not None and dep.id == p.id:
                    raise InpParseError(
                        f"Cyclic reference for parameter '{p.name}'",
                        source_file=p.source_file,
                        source_line=p.source_line,
                    )
            visiting.remove(p.id)
            visited.add(p.id)

        for p in self.params.all_params:
            _dfs(p)

    def eval_all_params(self) -> dict[str, float]:
        """Evaluate all named/global parameters in dependency order."""
        out: dict[str, float] = {}
        eval_cache: dict[int, float] = {}
        for p in self.params.all_params:
            if p.is_anonymous:
                continue
            if p.expr is not None:
                pid = id(p)
                if pid in eval_cache:
                    p.initial_value = eval_cache[pid]
                else:
                    ctx = self.make_eval_context(
                        scope_node=p.owner_node or p.scope_node,
                        eval_cache=eval_cache,
                    )
                    val = p.expr.eval_float(ctx)
                    eval_cache[pid] = val
                    p.initial_value = val
            if not p.is_local and not p.is_auto:
                out[p.name] = p.initial_value
        return out


__all__ = [
    "AstNode",
    "BkgNode",
    "ChargeFlippingNode",
    "ConvNode",
    "DIsNode",
    "DirectiveNode",
    "FitObjNode",
    "HklIsNode",
    "IndexingNode",
    "InpDocument",
    "LamNode",
    "OutNode",
    "OutRecordNode",
    "ParamAttr",
    "ParamDef",
    "ParamTable",
    "PeakTypeNode",
    "RestraintNode",
    "RigidNode",
    "SiteNode",
    "StrNode",
    "TopNode",
    "XddNode",
    "XddScrNode",
    "XoIsNode",
    "exprs_equal",
    "get_default_bounds",
]
