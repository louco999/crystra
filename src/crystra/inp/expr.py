"""Phase 2 TOPAS CAS expression AST, parser, evaluator, simplifier, and differentiator."""

from __future__ import annotations

import math
import random
import re
import weakref
from dataclasses import InitVar, dataclass, field
from typing import Any, Callable, Mapping, Union

from crystra.inp.lexer import InpParseError, Token, TokenKind, tokenize_inp

ExprValue = Union[float, str]
MAX_LOOP_ITERS = 1_000_000
MAX_CALL_DEPTH = 256


class ExprEvalError(Exception):
    """Runtime or domain error raised during CAS expression evaluation."""

    def __init__(
        self,
        message: str,
        source_file: str | None = None,
        source_line: int | None = None,
    ) -> None:
        self.message = message
        self.source_file = source_file
        self.source_line = source_line
        if source_file and source_line is not None:
            formatted = f"{source_file}:{source_line}: {message}"
        elif source_file:
            formatted = f"{source_file}: {message}"
        elif source_line is not None:
            formatted = f"line {source_line}: {message}"
        else:
            formatted = message
        super().__init__(formatted)


class _ReturnSignal(Exception):
    def __init__(self, value: ExprValue) -> None:
        self.value = value


class _BreakSignal(Exception):
    pass


class _UninitializedSentinel:
    pass


_UNINIT = _UninitializedSentinel()


# Reserved TOPAS CAS keywords/variables (Tables 2-2, 2-3, 2-4) that cannot be used as user `prm` names.
RESERVED_PARAM_NAMES: frozenset[str] = frozenset({
    "Iter",
    "Cycle",
    "Cycle_Iter",
    "T",
    "A_star",
    "B_star",
    "C_star",
    "Lpa",
    "Lpb",
    "Lpc",
    "Lam",
    "Rp",
    "Rs",
    "H",
    "K",
    "L",
    "M",
    "Mi",
    "Th",
    "Xo",
    "D_spacing",
    "Peak_Calculation_Step",
    "Laue_Lam",
    "Mobs",
    "A01",
    "A11",
    "B01",
    "B11",
    "Iobs_no_scale_pks",
    "Iobs_no_scale_pks_err",
    "I_no_scale_pks",
    "I_after_scale_pks",
    "X",
    "X1",
    "X2",
    "Xi",
    "Yobs",
    "Ycalc",
    "SigmaYobs",
    "R",
    "Ri",
    "AI_R_CM",
    "Val",
    "Change",
    "QR_Removed",
    "QR_Num_Times_Consecutively_Small",
    "Fcalc",
    "Fobs",
    "WPPM_L",
    "WPPM_Ln_k",
    "WPPM_dL",
    "FT_K",
    "FT_Break",
})

BUILTIN_FUNCS: frozenset[str] = frozenset({
    # Logic / control
    "And",
    "Or",
    "If",
    "For",
    "Sum",
    "Break",
    "Break_Cycle",
    # Math
    "Abs",
    "ArcCos",
    "Acos",
    "ArcSin",
    "Asin",
    "ArcTan",
    "Atan",
    "ArcTan2",
    "Atan2",
    "Cos",
    "Cos_Approx",
    "Cosh",
    "Erf_Approx",
    "Erfc_Approx",
    "Exp",
    "Gamma_Approx",
    "Gamma_Ln_Approx",
    "Gamma_P",
    "Gamma_Q",
    "Ln",
    "Log",
    "Log10",
    "Max",
    "Min",
    "Mod",
    "Pow",
    "Round",
    "Floor",
    "Ceil",
    "Int",
    "Sign",
    "Sin",
    "Sinh",
    "Sqrt",
    "Tan",
    "Tanh",
    # Random
    "Rand",
    "Rand_Normal",
    # Introspection / string / eval
    "Get",
    "Get_From_String",
    "Find_Child",
    "Point_Current_Value",
    "Variable_Name_From_String",
    "Prm_There",
    "Obj_There",
    "Error",
    "Get_Prm_Error",
    "Constant",
    "Load_Eval",
    "Concat",
    "To_Prm",
    "To_String",
    "String",
    # Crystallographic / profile helpers
    "AB_Cyl_Corr",
    "AL_Cyl_Corr",
    "Bkg_at",
    "Ln_Normal_x_at_CD",
    "PV_Lor_from_GL",
    "Voigt_FWHM_GL",
    "Voigt_Integral_Breadth_GL",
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
    "Get_Element_Weight",
    "Pick",
    "QUOT",
})

# Standard IUPAC atomic weights (g/mol) for Get_Element_Weight
_ATOMIC_WEIGHTS: dict[str, float] = {
    "H": 1.008, "HE": 4.0026, "LI": 6.94, "BE": 9.0122, "B": 10.81, "C": 12.011,
    "N": 14.007, "O": 15.999, "F": 18.998, "NE": 20.180, "NA": 22.990, "MG": 24.305,
    "AL": 26.982, "SI": 28.085, "P": 30.974, "S": 32.06, "CL": 35.45, "AR": 39.948,
    "K": 39.098, "CA": 40.078, "SC": 44.956, "TI": 47.867, "V": 50.942, "CR": 51.996,
    "MN": 54.938, "FE": 55.845, "CO": 58.933, "NI": 58.693, "CU": 63.546, "ZN": 65.38,
    "GA": 69.723, "GE": 72.630, "AS": 74.922, "SE": 78.971, "BR": 79.904, "KR": 83.798,
    "RB": 85.468, "SR": 87.62, "Y": 88.906, "ZR": 91.224, "NB": 92.906, "MO": 95.95,
    "TC": 98.0, "RU": 101.07, "RH": 102.91, "PD": 106.42, "AG": 107.87, "CD": 112.41,
    "IN": 114.82, "SN": 118.71, "SB": 121.76, "TE": 127.60, "I": 126.90, "XE": 131.29,
    "CS": 132.91, "BA": 137.33, "LA": 138.91, "CE": 140.12, "PR": 140.91, "ND": 144.24,
    "PM": 145.0, "SM": 150.36, "EU": 151.96, "GD": 157.25, "TB": 158.93, "DY": 162.50,
    "HO": 164.93, "ER": 167.26, "TM": 168.93, "YB": 173.05, "LU": 174.97, "HF": 178.49,
    "TA": 180.95, "W": 183.84, "RE": 186.21, "OS": 190.23, "IR": 192.22, "PT": 195.08,
    "AU": 196.97, "HG": 200.59, "TL": 204.38, "PB": 207.2, "BI": 208.98, "PO": 209.0,
    "AT": 210.0, "RN": 222.0, "FR": 223.0, "RA": 226.0, "AC": 227.0, "TH": 232.04,
    "PA": 231.04, "U": 238.03,
}

# Precomputed 16-point Gauss-Legendre nodes/weights on [-1, 1] for cylindrical absorption
_GL16_NODES = (
    -0.9894009349916499, -0.9445750230732326, -0.8656312023878318, -0.7554044083550030,
    -0.6178762444026438, -0.4580167776572274, -0.2816035507792589, -0.0950125098376374,
    0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438,
    0.7554044083550030, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499,
)
_GL16_WEIGHTS = (
    0.0271524594117541, 0.0622535239386479, 0.0951585116824928, 0.1246289712555339,
    0.1495959888165767, 0.1691565193950025, 0.1826034150449236, 0.1894506104550685,
    0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767,
    0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541,
)


def _cyl_corr_al(mu_r: float) -> float:
    if mu_r <= 0.0:
        return 1.0
    total = 0.0
    for y, w in zip(_GL16_NODES, _GL16_WEIGHTS):
        chord = math.sqrt(max(0.0, 1.0 - y * y))
        total += w * (2.0 * chord) * math.exp(-2.0 * mu_r * chord)
    return total / math.pi


def _cyl_corr_ab(mu_r: float) -> float:
    if mu_r <= 1e-12:
        return 1.0
    total = 0.0
    for y, w in zip(_GL16_NODES, _GL16_WEIGHTS):
        chord = math.sqrt(max(0.0, 1.0 - y * y))
        total += w * (-math.expm1(-4.0 * mu_r * chord)) / (2.0 * mu_r)
    return total / math.pi


def _voigt_fwhm_gl(g: float, l: float) -> float:
    g = max(0.0, g)
    l = max(0.0, l)
    val = (
        g**5
        + 2.69269 * g**4 * l
        + 2.42843 * g**3 * l**2
        + 4.47163 * g**2 * l**3
        + 0.07842 * g * l**4
        + l**5
    )
    return val**0.2 if val > 0.0 else 0.0


def _pv_lor_from_gl(g: float, l: float) -> float:
    hv = _voigt_fwhm_gl(g, l)
    if hv <= 0.0:
        return 0.0
    q = max(0.0, l) / hv
    return 1.36603 * q - 0.47719 * q**2 + 0.1116 * q**3


def _voigt_integral_breadth_gl(g: float, l: float) -> float:
    g = max(0.0, g)
    l = max(0.0, l)
    if g <= 1e-15 and l <= 1e-15:
        return 0.0
    if g <= 1e-15:
        return 0.5 * math.pi * l
    if l <= 1e-15:
        return 0.5 * math.sqrt(math.pi / math.log(2.0)) * g
    sqrt_ln2 = math.sqrt(math.log(2.0))
    k = sqrt_ln2 * l / g
    from scipy import special as _scipy_special  # type: ignore[import-untyped]

    w_val = _scipy_special.wofz(1j * k)
    re_w = float(w_val.real)
    if re_w <= 0.0:
        return 0.5 * math.pi * l
    return (0.5 * math.sqrt(math.pi) / sqrt_ln2) * g / re_w


def _is_truthy(val: ExprValue) -> bool:
    if isinstance(val, str):
        return len(val) > 0
    return val != 0.0


def _require_num(val: ExprValue, ctx_name: str, src: str | None, line: int | None) -> float:
    if isinstance(val, str):
        raise ExprEvalError(f"{ctx_name} expected numeric value, got {val!r}", src, line)
    if math.isnan(val) or math.isinf(val):
        raise ExprEvalError(f"{ctx_name} produced non-finite value {val}", src, line)
    return float(val)


@dataclass
class UserFunction:
    """User-defined CAS function (`[noinline] fn name(args) ...`)."""

    name: str
    params: list[str]
    body: ExprNode
    noinline: bool = False
    source_file: str | None = None
    source_line: int | None = None
    _cached_param_refs: set[str] | None = field(default=None, init=False, repr=False, compare=False)
    _cached_var_refs: set[str] | None = field(default=None, init=False, repr=False, compare=False)


@dataclass
class EvalContext:
    """Evaluation environment for Phase 2 CAS expressions."""

    params: dict[str, float] = field(default_factory=dict)
    param_esds: dict[str, float] = field(default_factory=dict)
    resolve_param: Callable[[str], float] | None = None
    resolve_error: Callable[[str], float] | None = None
    get_attr: Callable[..., Any] | None = None
    prm_there: Callable[[str], bool] | None = None
    obj_there: Callable[[str], bool] | None = None
    eval_in_scope: Callable[[ExprNode, Any, EvalContext], ExprValue] | None = None
    is_bang_fixed: Callable[[str], bool] | None = None
    functions: dict[str, UserFunction] = field(default_factory=dict)
    locals_stack: list[dict[str, Any]] = field(default_factory=list)
    constants_cache: dict[int, ExprValue] = field(default_factory=dict)
    _zero_fn_cache: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)
    reserved: dict[str, float] = field(default_factory=lambda: {
        "Pi": math.pi,
        "Deg": math.pi / 180.0,
        "Rad": 180.0 / math.pi,
    })
    callbacks: dict[str, Callable[..., ExprValue]] = field(default_factory=dict)
    rng: InitVar[random.Random | None] = None
    _rng_box: list[random.Random | None] = field(default_factory=lambda: [None], init=False, repr=False, compare=False)
    call_depth: int = 0
    max_call_depth: int = MAX_CALL_DEPTH
    break_flag: bool = False
    break_cycle_flag: bool = False

    def __post_init__(self, rng: random.Random | None) -> None:
        if rng is not None:
            self._rng_box = [rng]

    def _get_rng(self) -> random.Random:
        r = self._rng_box[0]
        if r is None:
            r = random.Random(12345)
            self._rng_box[0] = r
        return r

    def _set_rng(self, value: random.Random | None) -> None:
        self._rng_box = [value]

    def share_rng_from(self, other: EvalContext) -> None:
        self._rng_box = other._rng_box

    def has_rng(self) -> bool:
        return self._rng_box[0] is not None

    def lookup_local(self, name: str) -> tuple[bool, Any]:
        for scope in reversed(self.locals_stack):
            if name in scope:
                return True, scope[name]
        return False, None

    def set_existing_local(self, name: str, val: Any) -> bool:
        for scope in reversed(self.locals_stack):
            if name in scope:
                scope[name] = val
                return True
        return False

    def lookup_var(self, name: str, src: str | None = None, line: int | None = None) -> ExprValue:
        found, lval = self.lookup_local(name)
        if found:
            if lval is _UNINIT:
                raise ExprEvalError(f"Use of uninitialised variable {name!r}", src, line)
            return lval
        if name in self.reserved:
            return float(self.reserved[name])
        if self.resolve_param is not None:
            return self.resolve_param(name)
        if name in self.params:
            return float(self.params[name])
        raise ExprEvalError(f"Undefined parameter or variable {name!r}", src, line)

    def has_param(self, name: str) -> bool:
        if self.prm_there is not None:
            return self.prm_there(name)
        return name in self.params

    def has_obj(self, name: str) -> bool:
        if self.obj_there is not None:
            return self.obj_there(name)
        return False

    def get_esd(self, name: str) -> float:
        if self.resolve_error is not None:
            return float(self.resolve_error(name))
        return float(self.param_esds.get(name, 0.0))


EvalContext.rng = property(EvalContext._get_rng, EvalContext._set_rng)  # type: ignore[assignment,method-assign]


# ---------------------------------------------------------------------------
# CAS AST Nodes
# ---------------------------------------------------------------------------


class ExprNode:
    """Base class for Phase 2 CAS expression AST nodes."""

    __slots__ = ()
    source_file: str | None
    source_line: int | None

    def eval(self, ctx: EvalContext) -> ExprValue:
        raise NotImplementedError

    def eval_float(self, ctx: EvalContext) -> float:
        val = self.eval(ctx)
        if isinstance(val, str):
            # If string is a dynamic parameter reference (e.g. def s = Concat(...); s^2)
            resolved = ctx.lookup_var(val, self.source_file, self.source_line)
            return _require_num(resolved, "expression", self.source_file, self.source_line)
        return _require_num(val, "expression", self.source_file, self.source_line)

    def simplify(
        self,
        functions: dict[str, UserFunction] | None = None,
        inline_fns: bool = True,
        _inlining: frozenset[str] = frozenset(),
    ) -> ExprNode:
        return self

    def diff(self, var: str, functions: dict[str, UserFunction] | None = None) -> ExprNode:
        return self._diff_with_locals(var, {}, functions)

    def _diff_with_locals(
        self,
        var: str,
        local_derivs: dict[str, ExprNode],
        functions: dict[str, UserFunction] | None = None,
    ) -> ExprNode:
        return LiteralNode(0.0)

    def referenced_params(
        self,
        functions: dict[str, UserFunction] | None = None,
        _visited: frozenset[str] = frozenset(),
        _bound: frozenset[str] = frozenset(),
    ) -> set[str]:
        return set()

    def referenced_vars(
        self,
        functions: dict[str, UserFunction] | None = None,
        _visited: frozenset[str] = frozenset(),
        _bound: frozenset[str] = frozenset(),
    ) -> set[str]:
        return set()

    def substitute(self, mapping: dict[str, ExprNode]) -> ExprNode:
        return self


@dataclass(slots=True)
class LiteralNode(ExprNode):
    value: ExprValue
    source_file: str | None = None
    source_line: int | None = None

    def eval(self, ctx: EvalContext) -> ExprValue:
        return self.value

    def diff(self, var: str, functions: dict[str, UserFunction] | None = None) -> ExprNode:
        return self._diff_with_locals(var, {}, functions)

    def _diff_with_locals(
        self,
        var: str,
        local_derivs: dict[str, ExprNode],
        functions: dict[str, UserFunction] | None = None,
    ) -> ExprNode:
        return LiteralNode(0.0)


@dataclass(slots=True)
class VarNode(ExprNode):
    name: str
    source_file: str | None = None
    source_line: int | None = None

    def eval(self, ctx: EvalContext) -> ExprValue:
        return ctx.lookup_var(self.name, self.source_file, self.source_line)

    def referenced_params(
        self,
        functions: dict[str, UserFunction] | None = None,
        _visited: frozenset[str] = frozenset(),
        _bound: frozenset[str] = frozenset(),
    ) -> set[str]:
        if self.name in _bound or self.name in RESERVED_PARAM_NAMES:
            return set()
        return {self.name}

    def referenced_vars(
        self,
        functions: dict[str, UserFunction] | None = None,
        _visited: frozenset[str] = frozenset(),
        _bound: frozenset[str] = frozenset(),
    ) -> set[str]:
        if self.name in _bound:
            return set()
        return {self.name}

    def _diff_with_locals(
        self,
        var: str,
        local_derivs: dict[str, ExprNode],
        functions: dict[str, UserFunction] | None = None,
    ) -> ExprNode:
        if self.name in local_derivs:
            return local_derivs[self.name]
        return LiteralNode(1.0 if self.name == var else 0.0)

    def substitute(self, mapping: dict[str, ExprNode]) -> ExprNode:
        if self.name in mapping:
            return mapping[self.name]
        return self


@dataclass(slots=True)
class UnaryOpNode(ExprNode):
    op: str
    operand: ExprNode
    source_file: str | None = None
    source_line: int | None = None
    bang_candidate_name: str | None = field(default=None, repr=False, compare=False)

    def eval(self, ctx: EvalContext) -> ExprValue:
        if self.op == "!":
            if self.bang_candidate_name is not None:
                found_local, _ = ctx.lookup_local(self.bang_candidate_name)
                if (
                    not found_local
                    and ctx.is_bang_fixed is not None
                    and ctx.is_bang_fixed(self.bang_candidate_name)
                ):
                    return self.operand.eval(ctx)
            v = self.operand.eval(ctx)
            return 0.0 if _is_truthy(v) else 1.0
        x = self.operand.eval_float(ctx)
        if self.op == "-":
            return -x
        if self.op == "+":
            return +x
        raise ExprEvalError(f"Unknown unary operator {self.op!r}", self.source_file, self.source_line)

    def simplify(
        self,
        functions: dict[str, UserFunction] | None = None,
        inline_fns: bool = True,
        _inlining: frozenset[str] = frozenset(),
    ) -> ExprNode:
        sub = self.operand.simplify(functions, inline_fns, _inlining)
        if self.bang_candidate_name is not None:
            return UnaryOpNode(
                self.op,
                sub,
                self.source_file,
                self.source_line,
                bang_candidate_name=self.bang_candidate_name,
            )
        if isinstance(sub, LiteralNode) and isinstance(sub.value, (int, float)):
            v = float(sub.value)
            if self.op == "-":
                return LiteralNode(-v)
            if self.op == "+":
                return LiteralNode(+v)
            if self.op == "!":
                return LiteralNode(0.0 if v != 0.0 else 1.0)
        if self.op == "+":
            return sub
        if self.op == "-" and isinstance(sub, UnaryOpNode) and sub.op == "-":
            return sub.operand
        return UnaryOpNode(self.op, sub, self.source_file, self.source_line)

    def _diff_with_locals(
        self,
        var: str,
        local_derivs: dict[str, ExprNode],
        functions: dict[str, UserFunction] | None = None,
    ) -> ExprNode:
        d = self.operand._diff_with_locals(var, local_derivs, functions)
        if self.op == "-":
            return UnaryOpNode("-", d).simplify(functions, inline_fns=False)
        if self.op == "+":
            return d
        return LiteralNode(0.0)

    def referenced_params(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        return self.operand.referenced_params(functions, _visited, _bound)

    def referenced_vars(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        return self.operand.referenced_vars(functions, _visited, _bound)

    def substitute(self, mapping: dict[str, ExprNode]) -> ExprNode:
        return UnaryOpNode(
            self.op,
            self.operand.substitute(mapping),
            self.source_file,
            self.source_line,
            bang_candidate_name=self.bang_candidate_name,
        )


@dataclass(slots=True)
class BinaryOpNode(ExprNode):
    op: str
    left: ExprNode
    right: ExprNode
    source_file: str | None = None
    source_line: int | None = None

    def eval(self, ctx: EvalContext) -> ExprValue:
        op = self.op
        if op == "&&":
            return 1.0 if (_is_truthy(self.left.eval(ctx)) and _is_truthy(self.right.eval(ctx))) else 0.0
        if op == "||":
            return 1.0 if (_is_truthy(self.left.eval(ctx)) or _is_truthy(self.right.eval(ctx))) else 0.0

        # Short-circuit 0 * expr when literal 0? Already simplified, but also evaluate operands normally unless string
        lv = self.left.eval(ctx)
        rv = self.right.eval(ctx)

        if op == "==":
            if isinstance(lv, str) and isinstance(rv, str):
                return 1.0 if lv == rv else 0.0
            if isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
                return 1.0 if float(lv) == float(rv) else 0.0
            return 0.0
        if op == "!=":
            if isinstance(lv, str) and isinstance(rv, str):
                return 1.0 if lv != rv else 0.0
            if isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
                return 1.0 if float(lv) != float(rv) else 0.0
            return 1.0

        if isinstance(lv, str) and isinstance(rv, str) and op in ("<", "<=", ">", ">=", "+"):
            if op == "<":
                return 1.0 if lv < rv else 0.0
            if op == "<=":
                return 1.0 if lv <= rv else 0.0
            if op == ">":
                return 1.0 if lv > rv else 0.0
            if op == ">=":
                return 1.0 if lv >= rv else 0.0
            return lv + rv

        # Coerce string param names in arithmetic context
        if isinstance(lv, str):
            lv = ctx.lookup_var(lv, self.source_file, self.source_line)
        if isinstance(rv, str):
            rv = ctx.lookup_var(rv, self.source_file, self.source_line)

        lf = _require_num(lv, f"operator {op}", self.source_file, self.source_line)
        rf = _require_num(rv, f"operator {op}", self.source_file, self.source_line)

        if op == "+":
            return lf + rf
        if op == "-":
            return lf - rf
        if op == "*":
            return lf * rf
        if op == "/":
            if rf == 0.0:
                raise ExprEvalError("Division by zero", self.source_file, self.source_line)
            return lf / rf
        if op == "^":
            try:
                res = math.pow(lf, rf)
            except (ValueError, OverflowError) as exc:
                raise ExprEvalError(f"Invalid exponentiation {lf} ^ {rf}: {exc}", self.source_file, self.source_line) from exc
            if math.isnan(res) or math.isinf(res):
                raise ExprEvalError(f"Non-finite exponentiation {lf} ^ {rf}", self.source_file, self.source_line)
            return res
        if op == "<":
            return 1.0 if lf < rf else 0.0
        if op == "<=":
            return 1.0 if lf <= rf else 0.0
        if op == ">":
            return 1.0 if lf > rf else 0.0
        if op == ">=":
            return 1.0 if lf >= rf else 0.0
        raise ExprEvalError(f"Unknown binary operator {op!r}", self.source_file, self.source_line)

    def simplify(
        self,
        functions: dict[str, UserFunction] | None = None,
        inline_fns: bool = True,
        _inlining: frozenset[str] = frozenset(),
    ) -> ExprNode:
        l = self.left.simplify(functions, inline_fns, _inlining)
        r = self.right.simplify(functions, inline_fns, _inlining)
        op = self.op

        # Algebraic zero-product elimination (TOPAS CAS drops `0 * undefined`!)
        if op == "*":
            if isinstance(l, LiteralNode) and isinstance(l.value, (int, float)) and float(l.value) == 0.0:
                return LiteralNode(0.0)
            if isinstance(r, LiteralNode) and isinstance(r.value, (int, float)) and float(r.value) == 0.0:
                return LiteralNode(0.0)
            if isinstance(l, LiteralNode) and isinstance(l.value, (int, float)) and float(l.value) == 1.0:
                return r
            if isinstance(r, LiteralNode) and isinstance(r.value, (int, float)) and float(r.value) == 1.0:
                return l

        if op == "+":
            if isinstance(l, LiteralNode) and isinstance(l.value, (int, float)) and float(l.value) == 0.0:
                return r
            if isinstance(r, LiteralNode) and isinstance(r.value, (int, float)) and float(r.value) == 0.0:
                return l

        if op == "-":
            if isinstance(r, LiteralNode) and isinstance(r.value, (int, float)) and float(r.value) == 0.0:
                return l
            if isinstance(l, LiteralNode) and isinstance(l.value, (int, float)) and float(l.value) == 0.0:
                return UnaryOpNode("-", r).simplify(functions, inline_fns, _inlining)

        if op == "/":
            if isinstance(r, LiteralNode) and isinstance(r.value, (int, float)) and float(r.value) == 1.0:
                return l
            if (
                isinstance(l, LiteralNode)
                and isinstance(l.value, (int, float))
                and float(l.value) == 0.0
                and isinstance(r, LiteralNode)
                and isinstance(r.value, (int, float))
                and float(r.value) != 0.0
            ):
                return LiteralNode(0.0)

        if op == "^":
            if isinstance(r, LiteralNode) and isinstance(r.value, (int, float)):
                rv = float(r.value)
                if rv == 0.0:
                    return LiteralNode(1.0)
                if rv == 1.0:
                    return l
            if isinstance(l, LiteralNode) and isinstance(l.value, (int, float)) and float(l.value) == 1.0:
                return LiteralNode(1.0)

        if isinstance(l, LiteralNode) and isinstance(r, LiteralNode):
            if isinstance(l.value, (int, float)) and isinstance(r.value, (int, float)):
                lf, rf = float(l.value), float(r.value)
                try:
                    if op == "+":
                        return LiteralNode(lf + rf)
                    if op == "-":
                        return LiteralNode(lf - rf)
                    if op == "*":
                        return LiteralNode(lf * rf)
                    if op == "/" and rf != 0.0:
                        return LiteralNode(lf / rf)
                    if op == "^":
                        return LiteralNode(math.pow(lf, rf))
                    if op == "==":
                        return LiteralNode(1.0 if lf == rf else 0.0)
                    if op == "!=":
                        return LiteralNode(1.0 if lf != rf else 0.0)
                    if op == "<":
                        return LiteralNode(1.0 if lf < rf else 0.0)
                    if op == "<=":
                        return LiteralNode(1.0 if lf <= rf else 0.0)
                    if op == ">":
                        return LiteralNode(1.0 if lf > rf else 0.0)
                    if op == ">=":
                        return LiteralNode(1.0 if lf >= rf else 0.0)
                    if op == "&&":
                        return LiteralNode(1.0 if (lf != 0.0 and rf != 0.0) else 0.0)
                    if op == "||":
                        return LiteralNode(1.0 if (lf != 0.0 or rf != 0.0) else 0.0)
                except (ValueError, OverflowError):
                    pass

        return BinaryOpNode(op, l, r, self.source_file, self.source_line)

    def _diff_with_locals(
        self,
        var: str,
        local_derivs: dict[str, ExprNode],
        functions: dict[str, UserFunction] | None = None,
    ) -> ExprNode:
        op = self.op
        f, g = self.left, self.right
        df = f._diff_with_locals(var, local_derivs, functions)
        dg = g._diff_with_locals(var, local_derivs, functions)
        if op in ("+", "-"):
            return BinaryOpNode(op, df, dg).simplify(functions, inline_fns=False)
        if op == "*":
            return BinaryOpNode(
                "+",
                BinaryOpNode("*", df, g),
                BinaryOpNode("*", f, dg),
            ).simplify(functions, inline_fns=False)
        if op == "/":
            return BinaryOpNode(
                "/",
                BinaryOpNode("-", BinaryOpNode("*", df, g), BinaryOpNode("*", f, dg)),
                BinaryOpNode("^", g, LiteralNode(2.0)),
            ).simplify(functions, inline_fns=False)
        if op == "^":
            # Power rule when exponent has no dependence on var
            if isinstance(dg, LiteralNode) and dg.value == 0.0:
                return BinaryOpNode(
                    "*",
                    BinaryOpNode("*", g, BinaryOpNode("^", f, BinaryOpNode("-", g, LiteralNode(1.0)))),
                    df,
                ).simplify(functions, inline_fns=False)
            # General f(x)^g(x)
            return BinaryOpNode(
                "*",
                BinaryOpNode("^", f, g),
                BinaryOpNode(
                    "+",
                    BinaryOpNode("*", dg, CallNode("Ln", [f])),
                    BinaryOpNode("*", g, BinaryOpNode("/", df, f)),
                ),
            ).simplify(functions, inline_fns=False)
        return LiteralNode(0.0)

    def referenced_params(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        return self.left.referenced_params(functions, _visited, _bound) | self.right.referenced_params(functions, _visited, _bound)

    def referenced_vars(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        return self.left.referenced_vars(functions, _visited, _bound) | self.right.referenced_vars(functions, _visited, _bound)

    def substitute(self, mapping: dict[str, ExprNode]) -> ExprNode:
        return BinaryOpNode(self.op, self.left.substitute(mapping), self.right.substitute(mapping), self.source_file, self.source_line)


@dataclass(slots=True)
class ConstantNode(ExprNode):
    """Evaluates its inner expression once and caches per EvalContext (derivative is 0)."""

    inner: ExprNode
    source_file: str | None = None
    source_line: int | None = None

    def eval(self, ctx: EvalContext) -> ExprValue:
        key = id(self)
        if key not in ctx.constants_cache:
            ctx.constants_cache[key] = self.inner.eval(ctx)
        return ctx.constants_cache[key]

    def simplify(self, functions=None, inline_fns=True, _inlining=frozenset()) -> ExprNode:
        return ConstantNode(self.inner.simplify(functions, inline_fns, _inlining), self.source_file, self.source_line)

    def diff(self, var: str, functions: dict[str, UserFunction] | None = None) -> ExprNode:
        return self._diff_with_locals(var, {}, functions)

    def _diff_with_locals(
        self,
        var: str,
        local_derivs: dict[str, ExprNode],
        functions: dict[str, UserFunction] | None = None,
    ) -> ExprNode:
        return LiteralNode(0.0)

    def referenced_params(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        return self.inner.referenced_params(functions, _visited, _bound)

    def referenced_vars(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        return self.inner.referenced_vars(functions, _visited, _bound)

    def substitute(self, mapping: dict[str, ExprNode]) -> ExprNode:
        return ConstantNode(self.inner.substitute(mapping), self.source_file, self.source_line)


@dataclass(slots=True)
class AssignNode(ExprNode):
    """Assignment statement/expression (`var = expr` or `var += expr`, etc.)."""

    name: str
    op: str
    value: ExprNode
    source_file: str | None = None
    source_line: int | None = None

    def eval(self, ctx: EvalContext) -> ExprValue:
        rhs = self.value.eval(ctx)
        if self.op == "=":
            if ctx.set_existing_local(self.name, rhs):
                return rhs
            if ctx.has_param(self.name) or self.name in ctx.reserved:
                raise ExprEvalError(
                    f"Cannot assign to write-protected parameter {self.name!r}",
                    self.source_file,
                    self.source_line,
                )
            if ctx.locals_stack:
                ctx.locals_stack[-1][self.name] = rhs
                return rhs
            raise ExprEvalError(f"Cannot assign to non-local parameter {self.name!r}", self.source_file, self.source_line)

        found, cur = ctx.lookup_local(self.name)
        if not found:
            raise ExprEvalError(f"Cannot mutate non-local parameter {self.name!r}", self.source_file, self.source_line)
        if cur is _UNINIT:
            raise ExprEvalError(f"Use of uninitialised variable {self.name!r}", self.source_file, self.source_line)
        lf = _require_num(cur, self.op, self.source_file, self.source_line)
        rf = _require_num(rhs, self.op, self.source_file, self.source_line)
        if self.op == "+=":
            res = lf + rf
        elif self.op == "-=":
            res = lf - rf
        elif self.op == "*=":
            res = lf * rf
        elif self.op == "/=":
            if rf == 0.0:
                raise ExprEvalError("Division by zero in /=", self.source_file, self.source_line)
            res = lf / rf
        elif self.op == "^=":
            res = math.pow(lf, rf)
        else:
            raise ExprEvalError(f"Unknown assignment operator {self.op!r}", self.source_file, self.source_line)
        ctx.set_existing_local(self.name, res)
        return res

    def simplify(self, functions=None, inline_fns=True, _inlining=frozenset()) -> ExprNode:
        return AssignNode(self.name, self.op, self.value.simplify(functions, inline_fns, _inlining), self.source_file, self.source_line)

    def referenced_params(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        return self.value.referenced_params(functions, _visited, _bound)

    def referenced_vars(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        return self.value.referenced_vars(functions, _visited, _bound)

    def substitute(self, mapping: dict[str, ExprNode]) -> ExprNode:
        return AssignNode(self.name, self.op, self.value.substitute(mapping), self.source_file, self.source_line)


@dataclass(slots=True)
class DefStmt(ExprNode):
    """`def a = expr;` or `def a, b;` local variable declaration inside a block."""

    declarations: list[tuple[str, ExprNode | None]]
    source_file: str | None = None
    source_line: int | None = None

    def eval(self, ctx: EvalContext) -> ExprValue:
        if not ctx.locals_stack:
            ctx.locals_stack.append({})
        scope = ctx.locals_stack[-1]
        last: ExprValue = 0.0
        for name, init in self.declarations:
            if init is None:
                scope[name] = _UNINIT
            else:
                val = init.eval(ctx)
                scope[name] = val
                last = val
        return last

    def simplify(self, functions=None, inline_fns=True, _inlining=frozenset()) -> ExprNode:
        new_decls = [
            (n, expr.simplify(functions, inline_fns, _inlining) if expr is not None else None)
            for n, expr in self.declarations
        ]
        return DefStmt(new_decls, self.source_file, self.source_line)

    def referenced_params(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        out: set[str] = set()
        for _, expr in self.declarations:
            if expr is not None:
                out |= expr.referenced_params(functions, _visited, _bound)
        return out

    def referenced_vars(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        out: set[str] = set()
        for _, expr in self.declarations:
            if expr is not None:
                out |= expr.referenced_vars(functions, _visited, _bound)
        return out

    def substitute(self, mapping: dict[str, ExprNode]) -> ExprNode:
        cur_map = dict(mapping)
        new_decls: list[tuple[str, ExprNode | None]] = []
        for n, e in self.declarations:
            sub_e = e.substitute(cur_map) if e is not None else None
            new_decls.append((n, sub_e))
            cur_map.pop(n, None)
        return DefStmt(new_decls, self.source_file, self.source_line)


@dataclass(slots=True)
class ReturnStmt(ExprNode):
    value: ExprNode
    source_file: str | None = None
    source_line: int | None = None

    def eval(self, ctx: EvalContext) -> ExprValue:
        raise _ReturnSignal(self.value.eval(ctx))

    def simplify(self, functions=None, inline_fns=True, _inlining=frozenset()) -> ExprNode:
        return ReturnStmt(self.value.simplify(functions, inline_fns, _inlining), self.source_file, self.source_line)

    def referenced_params(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        return self.value.referenced_params(functions, _visited, _bound)

    def referenced_vars(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        return self.value.referenced_vars(functions, _visited, _bound)

    def substitute(self, mapping: dict[str, ExprNode]) -> ExprNode:
        return ReturnStmt(self.value.substitute(mapping), self.source_file, self.source_line)


@dataclass(slots=True)
class IfBlockStmt(ExprNode):
    branches: list[tuple[ExprNode, list[ExprNode]]]
    else_stmts: list[ExprNode]
    source_file: str | None = None
    source_line: int | None = None

    def eval(self, ctx: EvalContext) -> ExprValue:
        chosen: list[ExprNode] | None = None
        for cond, stmts in self.branches:
            if _is_truthy(cond.eval(ctx)):
                chosen = stmts
                break
        if chosen is None:
            chosen = self.else_stmts
        saved_fns = dict(ctx.functions)
        ctx.locals_stack.append({})
        try:
            last: ExprValue = 0.0
            for st in chosen:
                last = st.eval(ctx)
            return last
        finally:
            ctx.locals_stack.pop()
            ctx.functions.clear()
            ctx.functions.update(saved_fns)

    def simplify(self, functions=None, inline_fns=True, _inlining=frozenset()) -> ExprNode:
        def _simp_seq(stmts: list[ExprNode]) -> list[ExprNode]:
            cur_fns = dict(functions or {})
            out: list[ExprNode] = []
            for s in stmts:
                simp_s = s.simplify(cur_fns, inline_fns, _inlining)
                out.append(simp_s)
                if isinstance(simp_s, LocalFnStmt):
                    cur_fns[simp_s.fn_def.name] = simp_s.fn_def
            return out

        new_branches = [
            (cond.simplify(functions, inline_fns, _inlining), _simp_seq(stmts))
            for cond, stmts in self.branches
        ]
        new_else = _simp_seq(self.else_stmts)
        return IfBlockStmt(new_branches, new_else, self.source_file, self.source_line)

    def substitute(self, mapping: dict[str, ExprNode]) -> ExprNode:
        def _sub_seq(stmts: list[ExprNode]) -> list[ExprNode]:
            cur_map = dict(mapping)
            out: list[ExprNode] = []
            for s in stmts:
                out.append(s.substitute(cur_map))
                if isinstance(s, DefStmt):
                    for n, _ in s.declarations:
                        cur_map.pop(n, None)
            return out

        new_branches = [
            (cond.substitute(mapping), _sub_seq(stmts))
            for cond, stmts in self.branches
        ]
        new_else = _sub_seq(self.else_stmts)
        return IfBlockStmt(new_branches, new_else, self.source_file, self.source_line)

    def referenced_params(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        out: set[str] = set()
        for cond, stmts in self.branches:
            out |= cond.referenced_params(functions, _visited, _bound)
            b = set(_bound)
            b_fns = dict(functions or {})
            for s in stmts:
                if isinstance(s, LocalFnStmt):
                    b_fns[s.fn_def.name] = s.fn_def
                out |= s.referenced_params(b_fns, _visited, frozenset(b))
                if isinstance(s, DefStmt):
                    b.update(n for n, _ in s.declarations)
        b = set(_bound)
        b_fns = dict(functions or {})
        for s in self.else_stmts:
            if isinstance(s, LocalFnStmt):
                b_fns[s.fn_def.name] = s.fn_def
            out |= s.referenced_params(b_fns, _visited, frozenset(b))
            if isinstance(s, DefStmt):
                b.update(n for n, _ in s.declarations)
        return out

    def referenced_vars(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        out: set[str] = set()
        for cond, stmts in self.branches:
            out |= cond.referenced_vars(functions, _visited, _bound)
            b = set(_bound)
            b_fns = dict(functions or {})
            for s in stmts:
                if isinstance(s, LocalFnStmt):
                    b_fns[s.fn_def.name] = s.fn_def
                out |= s.referenced_vars(b_fns, _visited, frozenset(b))
                if isinstance(s, DefStmt):
                    b.update(n for n, _ in s.declarations)
        b = set(_bound)
        b_fns = dict(functions or {})
        for s in self.else_stmts:
            if isinstance(s, LocalFnStmt):
                b_fns[s.fn_def.name] = s.fn_def
            out |= s.referenced_vars(b_fns, _visited, frozenset(b))
            if isinstance(s, DefStmt):
                b.update(n for n, _ in s.declarations)
        return out


@dataclass(slots=True)
class LocalFnStmt(ExprNode):
    """Nested `fn name(args) ...` defined inside a block expression."""

    fn_def: UserFunction
    source_file: str | None = None
    source_line: int | None = None

    def eval(self, ctx: EvalContext) -> ExprValue:
        ctx.functions[self.fn_def.name] = self.fn_def
        return 0.0

    def simplify(self, functions=None, inline_fns=True, _inlining=frozenset()) -> ExprNode:
        merged_fns = dict(functions or {})
        merged_fns[self.fn_def.name] = self.fn_def
        new_body = self.fn_def.body.simplify(merged_fns, inline_fns, _inlining | {self.fn_def.name})
        new_ufn = UserFunction(
            self.fn_def.name,
            list(self.fn_def.params),
            new_body,
            self.fn_def.noinline,
            self.fn_def.source_file,
            self.fn_def.source_line,
        )
        return LocalFnStmt(new_ufn, self.source_file, self.source_line)

    def referenced_params(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        merged_fns = dict(functions or {})
        merged_fns[self.fn_def.name] = self.fn_def
        return self.fn_def.body.referenced_params(
            merged_fns,
            _visited | {self.fn_def.name},
            _bound | frozenset(self.fn_def.params),
        )

    def referenced_vars(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        merged_fns = dict(functions or {})
        merged_fns[self.fn_def.name] = self.fn_def
        return self.fn_def.body.referenced_vars(
            merged_fns,
            _visited | {self.fn_def.name},
            _bound | frozenset(self.fn_def.params),
        )

    def substitute(self, mapping: dict[str, ExprNode]) -> ExprNode:
        sub_map = {k: v for k, v in mapping.items() if k not in self.fn_def.params}
        new_body = self.fn_def.body.substitute(sub_map)
        new_ufn = UserFunction(
            self.fn_def.name,
            list(self.fn_def.params),
            new_body,
            self.fn_def.noinline,
            self.fn_def.source_file,
            self.fn_def.source_line,
        )
        return LocalFnStmt(new_ufn, self.source_file, self.source_line)


def _block_assigns_any(stmts: list[ExprNode], names: set[str]) -> bool:
    for st in stmts:
        if isinstance(st, AssignNode) and st.name in names:
            return True
        if isinstance(st, IfBlockStmt):
            if any(_block_assigns_any(bstmts, names) for _, bstmts in st.branches) or _block_assigns_any(st.else_stmts, names):
                return True
        if isinstance(st, BlockExprNode) and _block_assigns_any(st.stmts, names):
            return True
    return False


def _diff_block_stmts(
    stmts: list[ExprNode],
    var: str,
    local_derivs: dict[str, ExprNode],
    functions: dict[str, UserFunction] | None,
    counter: list[int],
) -> list[ExprNode]:
    def _next_id() -> int:
        counter[0] += 1
        return counter[0]

    cur_fns = dict(functions or {})
    out: list[ExprNode] = []
    n_stmts = len(stmts)
    for idx, st in enumerate(stmts):
        if isinstance(st, DefStmt):
            for name, init in st.declarations:
                d_name = f"__d_{name}" if name not in local_derivs else f"__d_{name}_{_next_id()}"
                d_init = (
                    init._diff_with_locals(var, local_derivs, cur_fns)
                    if init is not None
                    else LiteralNode(0.0)
                )
                # Emit derivative declaration BEFORE (re)declaring `name` so shadowed `def a = a^2;`
                # computes its derivative using the prior `a` and prior `__d_a`.
                out.append(DefStmt([(d_name, d_init)], st.source_file, st.source_line))
                out.append(DefStmt([(name, init)], st.source_file, st.source_line))
                local_derivs[name] = VarNode(d_name)
        elif isinstance(st, AssignNode):
            drhs = st.value._diff_with_locals(var, local_derivs, cur_fns)
            existing_d = local_derivs.get(st.name)
            if isinstance(existing_d, VarNode):
                d_name = existing_d.name
            else:
                d_name = f"__d_{st.name}_{_next_id()}"
                out.append(DefStmt([(d_name, LiteralNode(0.0))], st.source_file, st.source_line))
                local_derivs[st.name] = VarNode(d_name)
            if st.op in ("=", "+=", "-="):
                out.append(AssignNode(d_name, st.op, drhs, st.source_file, st.source_line))
            elif st.op == "*=":
                d_prod = BinaryOpNode(
                    "+",
                    BinaryOpNode("*", VarNode(d_name), st.value),
                    BinaryOpNode("*", VarNode(st.name), drhs),
                ).simplify(cur_fns, inline_fns=False)
                out.append(AssignNode(d_name, "=", d_prod, st.source_file, st.source_line))
            elif st.op == "/=":
                d_quot = BinaryOpNode(
                    "/",
                    BinaryOpNode(
                        "-",
                        BinaryOpNode("*", VarNode(d_name), st.value),
                        BinaryOpNode("*", VarNode(st.name), drhs),
                    ),
                    BinaryOpNode("^", st.value, LiteralNode(2.0)),
                ).simplify(cur_fns, inline_fns=False)
                out.append(AssignNode(d_name, "=", d_quot, st.source_file, st.source_line))
            elif st.op == "^=":
                d_pow = BinaryOpNode("^", VarNode(st.name), st.value)._diff_with_locals(
                    var, local_derivs, cur_fns
                )
                out.append(AssignNode(d_name, "=", d_pow, st.source_file, st.source_line))
            out.append(st)
        elif isinstance(st, ReturnStmt):
            d_ret = st.value._diff_with_locals(var, local_derivs, cur_fns)
            out.append(ReturnStmt(d_ret, st.source_file, st.source_line))
        elif isinstance(st, IfBlockStmt):
            new_branches = [
                (cond, _diff_block_stmts(bstmts, var, dict(local_derivs), cur_fns, counter))
                for cond, bstmts in st.branches
            ]
            new_else = _diff_block_stmts(st.else_stmts, var, dict(local_derivs), cur_fns, counter)
            out.append(IfBlockStmt(new_branches, new_else, st.source_file, st.source_line))
        elif isinstance(st, BlockExprNode):
            sub_fns = dict(cur_fns)
            sub_fns.update(st.local_functions)
            new_inner = _diff_block_stmts(st.stmts, var, dict(local_derivs), sub_fns, counter)
            out.append(
                BlockExprNode(
                    new_inner,
                    dict(st.local_functions),
                    st.source_file,
                    st.source_line,
                    is_function_body=st.is_function_body,
                )
            )
        elif isinstance(st, LocalFnStmt):
            cur_fns[st.fn_def.name] = st.fn_def
            out.append(st)
        elif idx == n_stmts - 1:
            out.append(st._diff_with_locals(var, local_derivs, cur_fns))
        else:
            out.append(st)
    return out


@dataclass(slots=True)
class BlockExprNode(ExprNode):
    """Block expression `{ def ... fn ... return expr; }`."""

    stmts: list[ExprNode]
    local_functions: dict[str, UserFunction] = field(default_factory=dict)
    source_file: str | None = None
    source_line: int | None = None
    is_function_body: bool = False

    def eval(self, ctx: EvalContext) -> ExprValue:
        saved_fns = dict(ctx.functions)
        ctx.locals_stack.append({})
        for fn_name, fn_def in self.local_functions.items():
            ctx.functions[fn_name] = fn_def
        try:
            last: ExprValue = 0.0
            for st in self.stmts:
                last = st.eval(ctx)
            return last
        except _ReturnSignal as ret:
            if self.is_function_body:
                return ret.value
            raise
        finally:
            ctx.locals_stack.pop()
            ctx.functions.clear()
            ctx.functions.update(saved_fns)

    def simplify(self, functions=None, inline_fns=True, _inlining=frozenset()) -> ExprNode:
        merged_fns = dict(functions or {})
        merged_fns.update(self.local_functions)
        new_stmts: list[ExprNode] = []
        new_local_fns: dict[str, UserFunction] = {}
        for s in self.stmts:
            simp_s = s.simplify(merged_fns, inline_fns, _inlining)
            new_stmts.append(simp_s)
            if isinstance(simp_s, LocalFnStmt):
                merged_fns[simp_s.fn_def.name] = simp_s.fn_def
                new_local_fns[simp_s.fn_def.name] = simp_s.fn_def
        for fname, ufn in self.local_functions.items():
            if fname not in new_local_fns:
                new_local_fns[fname] = ufn
        return BlockExprNode(
            new_stmts,
            new_local_fns,
            self.source_file,
            self.source_line,
            is_function_body=self.is_function_body,
        )

    def _diff_with_locals(
        self,
        var: str,
        local_derivs: dict[str, ExprNode],
        functions: dict[str, UserFunction] | None = None,
    ) -> ExprNode:
        merged_fns = dict(functions or {})
        merged_fns.update(self.local_functions)
        new_stmts = _diff_block_stmts(
            self.stmts,
            var,
            dict(local_derivs),
            merged_fns,
            [0],
        )
        return BlockExprNode(
            new_stmts,
            dict(self.local_functions),
            self.source_file,
            self.source_line,
            is_function_body=self.is_function_body,
        )

    def referenced_params(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        merged_fns = dict(functions or {})
        merged_fns.update(self.local_functions)
        out: set[str] = set()
        bound = set(_bound)
        for st in self.stmts:
            out |= st.referenced_params(merged_fns, _visited, frozenset(bound))
            if isinstance(st, DefStmt):
                bound.update(n for n, _ in st.declarations)
        return out

    def referenced_vars(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        merged_fns = dict(functions or {})
        merged_fns.update(self.local_functions)
        out: set[str] = set()
        bound = set(_bound)
        for st in self.stmts:
            out |= st.referenced_vars(merged_fns, _visited, frozenset(bound))
            if isinstance(st, DefStmt):
                bound.update(n for n, _ in st.declarations)
        return out

    def substitute(self, mapping: dict[str, ExprNode]) -> ExprNode:
        new_map = dict(mapping)
        new_stmts: list[ExprNode] = []
        new_local_fns: dict[str, UserFunction] = {}
        for st in self.stmts:
            sub_st = st.substitute(new_map)
            new_stmts.append(sub_st)
            if isinstance(sub_st, LocalFnStmt):
                new_local_fns[sub_st.fn_def.name] = sub_st.fn_def
            if isinstance(st, DefStmt):
                for n, _ in st.declarations:
                    new_map.pop(n, None)
        for fname, ufn in self.local_functions.items():
            if fname not in new_local_fns:
                sub_map = {k: v for k, v in mapping.items() if k not in ufn.params}
                new_local_fns[fname] = UserFunction(
                    ufn.name,
                    list(ufn.params),
                    ufn.body.substitute(sub_map),
                    ufn.noinline,
                    ufn.source_file,
                    ufn.source_line,
                )
        return BlockExprNode(
            new_stmts,
            new_local_fns,
            self.source_file,
            self.source_line,
            is_function_body=self.is_function_body,
        )


@dataclass(slots=True)
class ScopedExprNode(ExprNode):
    """Wraps an expression bound to a specific AST lexical scope (e.g. cross-scope `existing_prm` RHS)."""

    inner: ExprNode
    scope_node: Any = field(default=None, repr=False)
    source_file: str | None = None
    source_line: int | None = None

    def eval(self, ctx: EvalContext) -> ExprValue:
        if ctx.eval_in_scope is not None and self.scope_node is not None:
            return ctx.eval_in_scope(self.inner, self.scope_node, ctx)
        return self.inner.eval(ctx)

    def eval_float(self, ctx: EvalContext) -> float:
        val = self.eval(ctx)
        if isinstance(val, str):
            if ctx.eval_in_scope is not None and self.scope_node is not None:
                val = ctx.eval_in_scope(VarNode(val, self.source_file, self.source_line), self.scope_node, ctx)
            else:
                val = ctx.lookup_var(val, self.source_file, self.source_line)
        return _require_num(val, "expression", self.source_file, self.source_line)

    def simplify(self, functions=None, inline_fns=True, _inlining=frozenset()) -> ExprNode:
        s_inner = self.inner.simplify(functions, inline_fns, _inlining)
        if isinstance(s_inner, LiteralNode):
            return s_inner
        return ScopedExprNode(s_inner, self.scope_node, self.source_file, self.source_line)

    def _diff_with_locals(
        self,
        var: str,
        local_derivs: dict[str, ExprNode],
        functions: dict[str, UserFunction] | None = None,
    ) -> ExprNode:
        d_inner = self.inner._diff_with_locals(var, local_derivs, functions)
        if isinstance(d_inner, LiteralNode):
            return d_inner
        return ScopedExprNode(d_inner, self.scope_node, self.source_file, self.source_line)

    def referenced_params(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        return self.inner.referenced_params(functions, _visited, _bound)

    def referenced_vars(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        return self.inner.referenced_vars(functions, _visited, _bound)

    def substitute(self, mapping: dict[str, ExprNode]) -> ExprNode:
        return ScopedExprNode(self.inner.substitute(mapping), self.scope_node, self.source_file, self.source_line)


def _eval_string_or_ident(node: ExprNode, ctx: EvalContext) -> str:
    """Resolve an argument that may be a quoted string, a def-local string, or an unquoted symbol."""
    if isinstance(node, LiteralNode) and isinstance(node.value, str):
        return node.value
    if isinstance(node, VarNode):
        found, lval = ctx.lookup_local(node.name)
        if found and lval is not _UNINIT:
            if isinstance(lval, str):
                return lval
        return node.name
    val = node.eval(ctx)
    if isinstance(val, str):
        return val
    raise ExprEvalError(
        f"Expected string or identifier, got numeric {val!r}",
        node.source_file,
        node.source_line,
    )


def _eval_concat_arg(node: ExprNode, ctx: EvalContext, allow_numeric: bool = False) -> str:
    if isinstance(node, LiteralNode):
        if isinstance(node.value, str):
            return node.value
        if allow_numeric:
            fv = float(node.value)
            return str(int(fv)) if fv.is_integer() else f"{fv:.15g}"
        raise ExprEvalError(
            f"Concat() requires string or symbol arguments, got numeric {node.value!r}",
            node.source_file,
            node.source_line,
        )
    if isinstance(node, VarNode):
        found, lval = ctx.lookup_local(node.name)
        if found and lval is not _UNINIT:
            if isinstance(lval, str):
                return lval
            if allow_numeric:
                fv = float(lval)
                return str(int(fv)) if fv.is_integer() else f"{fv:.15g}"
            raise ExprEvalError(
                f"Concat() requires string arguments, got numeric {lval!r}",
                node.source_file,
                node.source_line,
            )
        return node.name
    val = node.eval(ctx)
    if isinstance(val, str):
        return val
    if allow_numeric:
        fv = float(val)
        return str(int(fv)) if fv.is_integer() else f"{fv:.15g}"
    raise ExprEvalError(
        f"Concat() requires string arguments, got numeric {val!r}",
        node.source_file,
        node.source_line,
    )


@dataclass(slots=True)
class CallNode(ExprNode):
    func: str
    args: list[ExprNode]
    source_file: str | None = None
    source_line: int | None = None
    is_percent_concat: bool = False

    def eval(self, ctx: EvalContext) -> ExprValue:
        fn = self.func
        src = self.source_file
        line = self.source_line

        if fn == "Break":
            ctx.break_flag = True
            return 0.0
        if fn == "Break_Cycle":
            ctx.break_cycle_flag = True
            return 0.0

        # Lazy / special control forms
        if fn == "If":
            if len(self.args) != 3:
                raise ExprEvalError("If() requires 3 arguments", src, line)
            cond = self.args[0].eval(ctx)
            return self.args[1].eval(ctx) if _is_truthy(cond) else self.args[2].eval(ctx)

        if fn == "And":
            if not self.args:
                raise ExprEvalError("And() requires at least 1 argument", src, line)
            for a in self.args:
                if not _is_truthy(a.eval(ctx)):
                    return 0.0
            return 1.0

        if fn == "Or":
            if not self.args:
                raise ExprEvalError("Or() requires at least 1 argument", src, line)
            for a in self.args:
                if _is_truthy(a.eval(ctx)):
                    return 1.0
            return 0.0

        if fn == "Sum":
            if len(self.args) != 4:
                raise ExprEvalError("Sum() requires 4 arguments: Sum(expr, var=init, cond, step)", src, line)
            body_expr, init_node, cond_node, step_node = self.args
            if not isinstance(init_node, AssignNode):
                raise ExprEvalError("Sum() 2nd argument must be loop initialization (var = init)", src, line)
            loop_scope: dict[str, Any] = {}
            ctx.locals_stack.append(loop_scope)
            try:
                loop_scope[init_node.name] = init_node.value.eval(ctx)
                total = 0.0
                iters = 0
                while _is_truthy(cond_node.eval(ctx)):
                    iters += 1
                    if iters > MAX_LOOP_ITERS:
                        raise ExprEvalError("Sum() exceeded maximum iteration limit", src, line)
                    total += body_expr.eval_float(ctx)
                    if isinstance(step_node, AssignNode):
                        step_node.eval(ctx)
                    else:
                        loop_scope[init_node.name] = step_node.eval(ctx)
                return total
            finally:
                ctx.locals_stack.pop()

        if fn == "For":
            if len(self.args) < 3:
                raise ExprEvalError("For() requires at least 3 arguments", src, line)
            init_node, cond_node, step_node = self.args[0], self.args[1], self.args[2]
            body_nodes = self.args[3:]
            ctx.locals_stack.append({})
            prev_break = ctx.break_flag
            ctx.break_flag = False
            try:
                if isinstance(init_node, AssignNode):
                    ctx.locals_stack[-1][init_node.name] = init_node.value.eval(ctx)
                else:
                    init_node.eval(ctx)
                last: ExprValue = 0.0
                iters = 0
                while _is_truthy(cond_node.eval(ctx)):
                    iters += 1
                    if iters > MAX_LOOP_ITERS:
                        raise ExprEvalError("For() exceeded maximum iteration limit", src, line)
                    for b in body_nodes:
                        last = b.eval(ctx)
                        if ctx.break_flag:
                            break
                    if ctx.break_flag:
                        break
                    step_node.eval(ctx)
                return last
            finally:
                ctx.break_flag = prev_break
                ctx.locals_stack.pop()

        if fn == "Load_Eval":
            if len(self.args) != 1:
                raise ExprEvalError("Load_Eval() requires 1 argument", src, line)
            return self.args[0].eval(ctx)

        if fn == "Concat":
            if not self.args:
                raise ExprEvalError("Concat() requires at least 1 argument", src, line)
            return "".join(_eval_concat_arg(a, ctx, allow_numeric=self.is_percent_concat) for a in self.args)

        if fn == "Prm_There":
            if len(self.args) != 1:
                raise ExprEvalError("Prm_There() requires 1 argument", src, line)
            name = _eval_string_or_ident(self.args[0], ctx)
            return 1.0 if ctx.has_param(name) else 0.0

        if fn == "Obj_There":
            if len(self.args) != 1:
                raise ExprEvalError("Obj_There() requires 1 argument", src, line)
            name = _eval_string_or_ident(self.args[0], ctx)
            return 1.0 if ctx.has_obj(name) else 0.0

        if fn == "Get":
            if not self.args:
                raise ExprEvalError("Get() requires at least 1 argument", src, line)
            if len(self.args) == 1:
                key = _eval_string_or_ident(self.args[0], ctx)
                if ctx.get_attr is not None:
                    val = ctx.get_attr(key)
                    return val if val is not None else 0.0
                if key in ctx.reserved:
                    return float(ctx.reserved[key])
                if ctx.has_param(key):
                    return ctx.lookup_var(key, src, line)
                return 0.0
            # Multi-arg Get(rec_or_key, field1, field2, ...)
            first_arg = self.args[0]
            if isinstance(first_arg, (CallNode,)):
                rec = first_arg.eval(ctx)
            else:
                rec = _eval_string_or_ident(first_arg, ctx)
            fields = [_eval_string_or_ident(a, ctx) for a in self.args[1:]]
            if ctx.get_attr is not None:
                val = ctx.get_attr(rec, *fields)
                return val if val is not None else 0.0
            return 0.0

        if fn == "Find_Child":
            if len(self.args) != 2:
                raise ExprEvalError("Find_Child() requires 2 arguments", src, line)
            parent_val = self.args[0].eval(ctx) if isinstance(self.args[0], CallNode) else _eval_string_or_ident(self.args[0], ctx)
            child_name = _eval_string_or_ident(self.args[1], ctx)
            if "Find_Child" in ctx.callbacks:
                return ctx.callbacks["Find_Child"](parent_val, child_name)
            if isinstance(parent_val, dict):
                return parent_val.get(child_name, 0.0)
            if ctx.get_attr is not None:
                res = ctx.get_attr("__find_child__", parent_val, child_name)
                return res if res is not None else 0.0
            return 0.0

        if fn == "Get_From_String":
            if len(self.args) != 2:
                raise ExprEvalError("Get_From_String() requires 2 arguments", src, line)
            rec_val = self.args[0].eval(ctx)
            field_name = _eval_string_or_ident(self.args[1], ctx)
            if "Get_From_String" in ctx.callbacks:
                return ctx.callbacks["Get_From_String"](rec_val, field_name)
            if isinstance(rec_val, dict):
                return rec_val.get(field_name, 0.0)
            if ctx.get_attr is not None:
                res = ctx.get_attr(rec_val, field_name)
                return res if res is not None else 0.0
            return 0.0

        if fn == "Point_Current_Value":
            if len(self.args) != 1:
                raise ExprEvalError("Point_Current_Value() requires 1 argument", src, line)
            if "Point_Current_Value" in ctx.callbacks:
                return ctx.callbacks["Point_Current_Value"](self.args[0].eval(ctx))
            return self.args[0].eval(ctx)

        if fn in ("Variable_Name_From_String", "To_Prm"):
            if len(self.args) != 1:
                raise ExprEvalError(f"{fn}() requires 1 argument", src, line)
            name = _eval_string_or_ident(self.args[0], ctx)
            return ctx.lookup_var(name, src, line)

        if fn in ("To_String", "String"):
            if len(self.args) != 1:
                raise ExprEvalError(f"{fn}() requires 1 argument", src, line)
            v = self.args[0].eval(ctx)
            if isinstance(v, str):
                return v
            return str(int(v)) if float(v).is_integer() else f"{float(v):.15g}"

        if fn == "Get_Prm_Error":
            if len(self.args) != 1:
                raise ExprEvalError("Get_Prm_Error() requires 1 argument", src, line)
            name = _eval_string_or_ident(self.args[0], ctx)
            return ctx.get_esd(name)

        if fn == "Error":
            if len(self.args) != 1:
                raise ExprEvalError("Error() requires 1 argument", src, line)
            if "Error" in ctx.callbacks:
                return ctx.callbacks["Error"](self.args[0], ctx)
            inner = self.args[0]
            if isinstance(inner, VarNode):
                return ctx.get_esd(inner.name)
            if isinstance(inner, CallNode) and inner.func == "Get" and len(inner.args) == 1:
                key = _eval_string_or_ident(inner.args[0], ctx)
                return ctx.get_esd(key)
            # Linear error propagation sqrt(sum((df/dp * sigma_p)^2))
            refs = inner.referenced_params(ctx.functions)
            var_sq = 0.0
            for pname in refs:
                sig = ctx.get_esd(pname)
                if sig != 0.0:
                    deriv = inner.diff(pname, ctx.functions).eval_float(ctx)
                    var_sq += (deriv * sig) ** 2
            return math.sqrt(var_sq)

        if fn == "Get_Element_Weight":
            if len(self.args) != 1:
                raise ExprEvalError("Get_Element_Weight() requires 1 argument", src, line)
            sym = _eval_string_or_ident(self.args[0], ctx)
            if "__get_element_weight_ctx__" in ctx.callbacks:
                return ctx.callbacks["__get_element_weight_ctx__"](sym, ctx)
            if "Get_Element_Weight" in ctx.callbacks:
                return ctx.callbacks["Get_Element_Weight"](sym)
            # Strip oxidation state (+/- digits)
            elem = "".join(ch for ch in sym if ch.isalpha()).upper()
            if elem in _ATOMIC_WEIGHTS:
                return _ATOMIC_WEIGHTS[elem]
            return 0.0

        # Check user-defined functions first (may have been declared locally or globally)
        if fn in ctx.functions:
            ufn = ctx.functions[fn]
            if len(self.args) != len(ufn.params):
                raise ExprEvalError(
                    f"Function {fn}() expects {len(ufn.params)} argument(s), got {len(self.args)}",
                    src,
                    line,
                )
            if not self.args:
                zcache = ctx._zero_fn_cache
                if fn in zcache:
                    return zcache[fn]
                if ctx.call_depth >= ctx.max_call_depth:
                    raise ExprEvalError(
                        f"Maximum function recursion depth ({ctx.max_call_depth}) exceeded in {fn}()",
                        src,
                        line,
                    )
                pure_flag = getattr(ufn, "_zero_cacheable", None)
                if pure_flag is None:
                    refs_z = ufn.body.referenced_params(ctx.functions)
                    _dyn_res = frozenset({
                        "X", "Xo", "Th", "2Th", "D_spacing", "H", "K", "L", "M", "Mobs",
                        "Peak_Calculation_Step", "Yobs", "Ycalc", "SigmaYobs", "Xi",
                        "Val", "Change", "I_no_scale_pks", "Lam", "Rs", "Rp",
                    })
                    pure_flag = not bool(refs_z & _dyn_res)
                    if pure_flag:
                        # Ensure no stochastic/callback calls in transitive AST
                        txt_check = repr(ufn.body)
                        for bad_tok in ("'Rand'", "'Rand_Normal'", "'Gauss'", "'Get'", "'Error'", "'Bkg_at'", "'Yobs_at'", "'Ycalc_at'", "'Value_at_X'"):
                            if bad_tok in txt_check:
                                pure_flag = False
                                break
                    setattr(ufn, "_zero_cacheable", (pure_flag, frozenset(refs_z)))
                is_pure_z, refs_z_set = getattr(ufn, "_zero_cacheable")
                can_z = is_pure_z and not (ctx.locals_stack and any(k in refs_z_set for fr in ctx.locals_stack for k in fr))
                ctx.call_depth += 1
                try:
                    if isinstance(ufn.body, BlockExprNode):
                        try:
                            res_z = ufn.body.eval(ctx)
                        except _ReturnSignal as ret:
                            res_z = ret.value
                    else:
                        res_z = ufn.body.eval(ctx)
                finally:
                    ctx.call_depth -= 1
                if can_z:
                    zcache[fn] = res_z
                return res_z
            if ctx.call_depth >= ctx.max_call_depth:
                raise ExprEvalError(
                    f"Maximum function recursion depth ({ctx.max_call_depth}) exceeded in {fn}()",
                    src,
                    line,
                )
            arg_vals = [a.eval(ctx) for a in self.args]
            frame = dict(zip(ufn.params, arg_vals))
            ctx.locals_stack.append(frame)
            ctx.call_depth += 1
            try:
                if isinstance(ufn.body, BlockExprNode):
                    try:
                        return ufn.body.eval(ctx)
                    except _ReturnSignal as ret:
                        return ret.value
                return ufn.body.eval(ctx)
            finally:
                ctx.call_depth -= 1
                ctx.locals_stack.pop()

        # Check runtime callbacks (crystallographic / profile hooks)
        if fn in ctx.callbacks:
            arg_vals = [
                _eval_string_or_ident(a, ctx) if isinstance(a, (VarNode, LiteralNode)) and fn.startswith("Sites_Geometry_") else a.eval(ctx)
                for a in self.args
            ]
            return ctx.callbacks[fn](*arg_vals)

        if fn in (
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
        ):
            return 0.0

        if fn == "Pick":
            if len(self.args) < 2:
                raise ExprEvalError("Pick() requires at least 2 arguments", src, line)
            idx = int(self.args[0].eval_float(ctx))
            if 1 <= idx < len(self.args):
                return self.args[idx].eval(ctx)
            raise ExprEvalError(f"Pick() index {idx} out of range", src, line)

        # Evaluate numeric arguments for pure math built-ins
        vals = [a.eval(ctx) for a in self.args]

        if fn == "Min":
            if not vals:
                raise ExprEvalError("Min() requires at least 1 argument", src, line)
            return min(_require_num(v, fn, src, line) for v in vals)
        if fn == "Max":
            if not vals:
                raise ExprEvalError("Max() requires at least 1 argument", src, line)
            return max(_require_num(v, fn, src, line) for v in vals)
        if fn == "Rand":
            if len(vals) != 2:
                raise ExprEvalError("Rand() requires 2 arguments", src, line)
            return ctx.rng.uniform(_require_num(vals[0], fn, src, line), _require_num(vals[1], fn, src, line))
        if fn == "Rand_Normal":
            if len(vals) != 2:
                raise ExprEvalError("Rand_Normal() requires 2 arguments", src, line)
            return ctx.rng.gauss(_require_num(vals[0], fn, src, line), _require_num(vals[1], fn, src, line))
        if fn == "Mod":
            if len(vals) != 2:
                raise ExprEvalError("Mod() requires 2 arguments", src, line)
            a = _require_num(vals[0], fn, src, line)
            b = _require_num(vals[1], fn, src, line)
            if b == 0.0:
                raise ExprEvalError("Mod() divisor cannot be zero", src, line)
            return a % b
        if fn == "Pow":
            if len(vals) != 2:
                raise ExprEvalError("Pow() requires 2 arguments", src, line)
            a = _require_num(vals[0], fn, src, line)
            b = _require_num(vals[1], fn, src, line)
            try:
                return math.pow(a, b)
            except (ValueError, OverflowError) as exc:
                raise ExprEvalError(f"Pow({a}, {b}) error: {exc}", src, line) from exc
        if fn in ("ArcTan2", "Atan2"):
            if len(vals) != 2:
                raise ExprEvalError(f"{fn}() requires 2 arguments", src, line)
            return math.atan2(_require_num(vals[0], fn, src, line), _require_num(vals[1], fn, src, line))
        if fn in ("Gamma_P", "Gamma_Q"):
            if len(vals) != 2:
                raise ExprEvalError(f"{fn}() requires 2 arguments", src, line)
            a = _require_num(vals[0], fn, src, line)
            x = _require_num(vals[1], fn, src, line)
            if a <= 0.0 or x < 0.0:
                raise ExprEvalError(f"{fn}({a}, {x}) domain error (requires a > 0, x >= 0)", src, line)
            from scipy import special as _scipy_special  # type: ignore[import-untyped]

            res = float(_scipy_special.gammainc(a, x) if fn == "Gamma_P" else _scipy_special.gammaincc(a, x))
            if math.isnan(res):
                raise ExprEvalError(f"{fn}({a}, {x}) domain error", src, line)
            return res
        if fn == "PV_Lor_from_GL":
            if len(vals) != 2:
                raise ExprEvalError("PV_Lor_from_GL() requires 2 arguments", src, line)
            return _pv_lor_from_gl(_require_num(vals[0], fn, src, line), _require_num(vals[1], fn, src, line))
        if fn == "Voigt_FWHM_GL":
            if len(vals) != 2:
                raise ExprEvalError("Voigt_FWHM_GL() requires 2 arguments", src, line)
            return _voigt_fwhm_gl(_require_num(vals[0], fn, src, line), _require_num(vals[1], fn, src, line))
        if fn == "Voigt_Integral_Breadth_GL":
            if len(vals) != 2:
                raise ExprEvalError("Voigt_Integral_Breadth_GL() requires 2 arguments", src, line)
            return _voigt_integral_breadth_gl(_require_num(vals[0], fn, src, line), _require_num(vals[1], fn, src, line))
        if fn == "Ln_Normal_x_at_CD":
            if len(vals) != 4:
                raise ExprEvalError("Ln_Normal_x_at_CD() requires 4 arguments", src, line)
            u = _require_num(vals[0], fn, src, line)
            s = _require_num(vals[1], fn, src, line)
            cd = _require_num(vals[2], fn, src, line)
            if not (0.0 < cd < 1.0):
                raise ExprEvalError("Ln_Normal_x_at_CD() cd must be in (0, 1)", src, line)
            from scipy import special as _scipy_special  # type: ignore[import-untyped]

            return math.exp(u + s * math.sqrt(2.0) * float(_scipy_special.erfinv(2.0 * cd - 1.0)))

        # Single-arg math built-ins
        if fn not in BUILTIN_FUNCS:
            raise ExprEvalError(f"Unknown function {fn}()", src, line)
        if len(vals) != 1:
            raise ExprEvalError(f"{fn}() requires 1 argument, got {len(vals)}", src, line)
        x = _require_num(vals[0], fn, src, line)

        try:
            if fn == "Abs":
                return abs(x)
            if fn == "Sqrt":
                if x < 0.0:
                    raise ExprEvalError(f"Sqrt({x}) domain error: negative argument", src, line)
                return math.sqrt(x)
            if fn == "Sin":
                return math.sin(x)
            if fn in ("Cos", "Cos_Approx"):
                return math.cos(x)
            if fn == "Tan":
                return math.tan(x)
            if fn == "Sinh":
                return math.sinh(x)
            if fn == "Cosh":
                return math.cosh(x)
            if fn == "Tanh":
                return math.tanh(x)
            if fn in ("ArcSin", "Asin"):
                if not (-1.0 <= x <= 1.0):
                    raise ExprEvalError(f"{fn}({x}) domain error", src, line)
                return math.asin(x)
            if fn in ("ArcCos", "Acos"):
                if not (-1.0 <= x <= 1.0):
                    raise ExprEvalError(f"{fn}({x}) domain error", src, line)
                return math.acos(x)
            if fn in ("ArcTan", "Atan"):
                return math.atan(x)
            if fn == "Ln":
                if x <= 0.0:
                    raise ExprEvalError(f"Ln({x}) domain error: non-positive argument", src, line)
                return math.log(x)
            if fn in ("Log", "Log10"):
                if x <= 0.0:
                    raise ExprEvalError(f"{fn}({x}) domain error: non-positive argument", src, line)
                return math.log10(x)
            if fn == "Exp":
                return math.exp(x)
            if fn == "Erf_Approx":
                return math.erf(x)
            if fn == "Erfc_Approx":
                return math.erfc(x)
            if fn == "Gamma_Approx":
                return math.gamma(x)
            if fn == "Gamma_Ln_Approx":
                return math.lgamma(x)
            if fn == "Round":
                # TOPAS V6 verified half-away-from-zero
                return math.copysign(math.floor(abs(x) + 0.5), x) if x != 0.0 else 0.0
            if fn == "Floor":
                return float(math.floor(x))
            if fn == "Ceil":
                return float(math.ceil(x))
            if fn == "Int":
                return float(int(x))
            if fn == "Sign":
                return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)
            if fn == "AL_Cyl_Corr":
                return _cyl_corr_al(x)
            if fn == "AB_Cyl_Corr":
                return _cyl_corr_ab(x)
        except (ValueError, OverflowError) as exc:
            raise ExprEvalError(f"{fn}({x}) domain or overflow error: {exc}", src, line) from exc

        raise ExprEvalError(f"Unhandled built-in function {fn}()", src, line)

    def simplify(
        self,
        functions: dict[str, UserFunction] | None = None,
        inline_fns: bool = True,
        _inlining: frozenset[str] = frozenset(),
    ) -> ExprNode:
        s_args = [a.simplify(functions, inline_fns, _inlining) for a in self.args]

        if self.func == "If" and len(s_args) == 3 and isinstance(s_args[0], LiteralNode):
            return s_args[1] if _is_truthy(s_args[0].value) else s_args[2]

        # Inline non-noinline simple UserFunctions (respecting recursion guard)
        if (
            inline_fns
            and functions is not None
            and self.func in functions
            and self.func not in _inlining
        ):
            ufn = functions[self.func]
            if not ufn.noinline and len(s_args) == len(ufn.params):
                if not isinstance(ufn.body, BlockExprNode):
                    mapping = dict(zip(ufn.params, s_args))
                    inlined = ufn.body.substitute(mapping)
                    return inlined.simplify(functions, inline_fns, _inlining | {self.func})
                # Inline BlockExprNode consisting only of DefStmt(s) + final ReturnStmt (or any non-recursive block)
                if not ufn.body.local_functions and ufn.body.stmts:
                    all_def_or_ret = all(isinstance(st, (DefStmt, ReturnStmt)) for st in ufn.body.stmts[:-1])
                    if all_def_or_ret and isinstance(ufn.body.stmts[-1], ReturnStmt):
                        mapping = dict(zip(ufn.params, s_args))
                        inlined_block = ufn.body.substitute(mapping)
                        return inlined_block.simplify(functions, inline_fns, _inlining | {self.func})

        # Constant-fold pure single-arg math functions when deterministic
        if (
            self.func in {"Abs", "Sqrt", "Sin", "Cos", "Cos_Approx", "Tan", "Ln", "Exp", "Round", "Floor", "Ceil", "Sign"}
            and len(s_args) == 1
            and isinstance(s_args[0], LiteralNode)
            and isinstance(s_args[0].value, (int, float))
        ):
            try:
                val = CallNode(self.func, s_args, self.source_file, self.source_line).eval(EvalContext())
                if isinstance(val, (int, float)):
                    return LiteralNode(float(val))
            except ExprEvalError:
                pass

        return CallNode(self.func, s_args, self.source_file, self.source_line, self.is_percent_concat)

    def _diff_with_locals(
        self,
        var: str,
        local_derivs: dict[str, ExprNode],
        functions: dict[str, UserFunction] | None = None,
    ) -> ExprNode:
        fn = self.func
        if fn == "Get" and len(self.args) == 1:
            a0 = self.args[0]
            key = a0.value if isinstance(a0, LiteralNode) and isinstance(a0.value, str) else (a0.name if isinstance(a0, VarNode) else "")
            if key in local_derivs:
                return local_derivs[key]
            return LiteralNode(1.0 if key == var else 0.0)
        if fn == "If" and len(self.args) == 3:
            return CallNode(
                "If",
                [
                    self.args[0],
                    self.args[1]._diff_with_locals(var, local_derivs, functions),
                    self.args[2]._diff_with_locals(var, local_derivs, functions),
                ],
            ).simplify(functions, inline_fns=False)
        if fn in ("Pow",) and len(self.args) == 2:
            return BinaryOpNode("^", self.args[0], self.args[1])._diff_with_locals(var, local_derivs, functions)
        if functions and fn in functions and not functions[fn].noinline:
            ufn = functions[fn]
            if len(self.args) == len(ufn.params):
                if not isinstance(ufn.body, BlockExprNode):
                    inlined = ufn.body.substitute(dict(zip(ufn.params, self.args)))
                    return inlined._diff_with_locals(var, local_derivs, functions)
                if ufn.body.stmts:
                    if _block_assigns_any(ufn.body.stmts, set(ufn.params)):
                        inlined_stmts: list[ExprNode] = [
                            DefStmt([(p, a) for p, a in zip(ufn.params, self.args)], self.source_file, self.source_line),
                            *ufn.body.stmts,
                        ]
                        inlined_blk: ExprNode = BlockExprNode(
                            inlined_stmts,
                            dict(ufn.body.local_functions),
                            ufn.body.source_file,
                            ufn.body.source_line,
                            is_function_body=ufn.body.is_function_body,
                        )
                    else:
                        inlined_blk = ufn.body.substitute(dict(zip(ufn.params, self.args)))
                    return inlined_blk._diff_with_locals(var, local_derivs, functions)
        if len(self.args) != 1:
            return LiteralNode(0.0)
        u = self.args[0]
        du = u._diff_with_locals(var, local_derivs, functions)
        if isinstance(du, LiteralNode) and du.value == 0.0:
            return LiteralNode(0.0)
        if fn == "Sin":
            df_du: ExprNode = CallNode("Cos", [u])
        elif fn in ("Cos", "Cos_Approx"):
            df_du = UnaryOpNode("-", CallNode("Sin", [u]))
        elif fn == "Tan":
            df_du = BinaryOpNode("/", LiteralNode(1.0), BinaryOpNode("^", CallNode("Cos", [u]), LiteralNode(2.0)))
        elif fn == "Exp":
            df_du = CallNode("Exp", [u])
        elif fn == "Ln":
            df_du = BinaryOpNode("/", LiteralNode(1.0), u)
        elif fn in ("Log", "Log10"):
            df_du = BinaryOpNode("/", LiteralNode(1.0 / math.log(10.0)), u)
        elif fn == "Sqrt":
            df_du = BinaryOpNode("/", LiteralNode(0.5), CallNode("Sqrt", [u]))
        elif fn == "Abs":
            df_du = CallNode("Sign", [u])
        elif fn in ("ArcSin", "Asin"):
            df_du = BinaryOpNode("/", LiteralNode(1.0), CallNode("Sqrt", [BinaryOpNode("-", LiteralNode(1.0), BinaryOpNode("^", u, LiteralNode(2.0)))]))
        elif fn in ("ArcCos", "Acos"):
            df_du = BinaryOpNode("/", LiteralNode(-1.0), CallNode("Sqrt", [BinaryOpNode("-", LiteralNode(1.0), BinaryOpNode("^", u, LiteralNode(2.0)))]))
        elif fn in ("ArcTan", "Atan"):
            df_du = BinaryOpNode("/", LiteralNode(1.0), BinaryOpNode("+", LiteralNode(1.0), BinaryOpNode("^", u, LiteralNode(2.0))))
        elif fn == "Sinh":
            df_du = CallNode("Cosh", [u])
        elif fn == "Cosh":
            df_du = CallNode("Sinh", [u])
        elif fn == "Tanh":
            df_du = BinaryOpNode("/", LiteralNode(1.0), BinaryOpNode("^", CallNode("Cosh", [u]), LiteralNode(2.0)))
        elif fn == "Erf_Approx":
            df_du = BinaryOpNode("*", LiteralNode(2.0 / math.sqrt(math.pi)), CallNode("Exp", [UnaryOpNode("-", BinaryOpNode("^", u, LiteralNode(2.0)))]))
        elif fn == "Erfc_Approx":
            df_du = BinaryOpNode("*", LiteralNode(-2.0 / math.sqrt(math.pi)), CallNode("Exp", [UnaryOpNode("-", BinaryOpNode("^", u, LiteralNode(2.0)))]))
        else:
            return LiteralNode(0.0)
        return BinaryOpNode("*", df_du, du).simplify(functions, inline_fns=False)

    def _collect_refs(
        self,
        kind: str,
        functions: dict[str, UserFunction] | None,
        _visited: frozenset[str],
        _bound: frozenset[str],
    ) -> set[str]:
        fn = self.func
        out: set[str] = set()
        if fn == "Get" and len(self.args) >= 1:
            a0 = self.args[0]
            if isinstance(a0, VarNode):
                if a0.name not in _bound and (kind == "vars" or a0.name not in RESERVED_PARAM_NAMES):
                    out.add(a0.name)
            elif isinstance(a0, LiteralNode) and isinstance(a0.value, str):
                out.add(a0.value)
            elif isinstance(a0, CallNode):
                out |= (a0.referenced_vars if kind == "vars" else a0.referenced_params)(functions, _visited, _bound)
            return out
        if fn in ("Find_Child", "Get_From_String") and len(self.args) >= 1:
            a0 = self.args[0]
            if isinstance(a0, CallNode):
                out |= (a0.referenced_vars if kind == "vars" else a0.referenced_params)(functions, _visited, _bound)
            return out
        if fn in ("Get_Prm_Error", "Variable_Name_From_String", "To_Prm") and len(self.args) == 1:
            a0 = self.args[0]
            if isinstance(a0, VarNode):
                if a0.name not in _bound:
                    out.add(a0.name)
            elif isinstance(a0, LiteralNode) and isinstance(a0.value, str):
                out.add(a0.value)
            return out
        if fn in ("Prm_There", "Obj_There", "Concat"):
            # Inspect non-literal / nested calls only? Prm_There checks existence, does not create value cycle
            return out
        if fn == "Sum" and len(self.args) == 4:
            body, init_n, cond_n, step_n = self.args
            if isinstance(init_n, AssignNode):
                out |= (init_n.value.referenced_vars if kind == "vars" else init_n.value.referenced_params)(functions, _visited, _bound)
                new_bound = _bound | {init_n.name}
            else:
                new_bound = _bound
            for sub in (body, cond_n, step_n):
                out |= (sub.referenced_vars if kind == "vars" else sub.referenced_params)(functions, _visited, new_bound)
            return out
        if fn == "For" and len(self.args) >= 3:
            init_n, cond_n, step_n = self.args[0], self.args[1], self.args[2]
            body_nodes = self.args[3:]
            if isinstance(init_n, AssignNode):
                out |= (init_n.value.referenced_vars if kind == "vars" else init_n.value.referenced_params)(functions, _visited, _bound)
                new_bound = _bound | {init_n.name}
            else:
                out |= (init_n.referenced_vars if kind == "vars" else init_n.referenced_params)(functions, _visited, _bound)
                new_bound = _bound
            for sub in (cond_n, step_n, *body_nodes):
                out |= (sub.referenced_vars if kind == "vars" else sub.referenced_params)(functions, _visited, new_bound)
            return out

        for a in self.args:
            out |= (a.referenced_vars if kind == "vars" else a.referenced_params)(functions, _visited, _bound)

        if functions and fn in functions:
            ufn = functions[fn]
            if fn in _visited:
                return out
            cached = ufn._cached_var_refs if kind == "vars" else ufn._cached_param_refs
            if cached is not None:
                out |= (cached - _bound) if _bound else cached
                return out
            if not _visited:
                fn_refs = (ufn.body.referenced_vars if kind == "vars" else ufn.body.referenced_params)(
                    functions,
                    frozenset({fn}),
                    frozenset(ufn.params),
                )
                if kind == "vars":
                    ufn._cached_var_refs = set(fn_refs)
                else:
                    ufn._cached_param_refs = set(fn_refs)
                out |= (fn_refs - _bound) if _bound else fn_refs
            else:
                fn_bound = _bound | frozenset(ufn.params)
                fn_refs = (ufn.body.referenced_vars if kind == "vars" else ufn.body.referenced_params)(
                    functions,
                    _visited | {fn},
                    fn_bound,
                )
                out |= fn_refs
        return out

    def referenced_params(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        return self._collect_refs("params", functions, _visited, _bound)

    def referenced_vars(self, functions=None, _visited=frozenset(), _bound=frozenset()) -> set[str]:
        return self._collect_refs("vars", functions, _visited, _bound)

    def substitute(self, mapping: dict[str, ExprNode]) -> ExprNode:
        return CallNode(
            self.func,
            [a.substitute(mapping) for a in self.args],
            self.source_file,
            self.source_line,
            self.is_percent_concat,
        )


# ---------------------------------------------------------------------------
# CAS Expression Parser
# ---------------------------------------------------------------------------


_UNIQUE_NOT_REFINE_RE = re.compile(r"^m_\d+_\d+$")


_CMP_OPS = ("==", "!=", "<", "<=", ">", ">=")
_CMP_LOGIC_OPS = frozenset({"==", "!=", "<", "<=", ">", ">=", "&&", "||"})


class ExprParser:
    """Recursive-descent parser for Phase 2 CAS expressions and block bodies."""

    def __init__(
        self,
        tokens: list[Token],
        pos: int = 0,
        known_functions: set[str] | frozenset[str] | None = None,
        source_name: str = "<inline>",
        bang_fixed_names: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.tokens = tokens
        self.pos = pos
        self.known_functions: set[str] | frozenset[str] = (
            known_functions if known_functions is not None else frozenset()
        )
        self.source_name = source_name
        self.bang_fixed_names: set[str] | None = (
            set(bang_fixed_names) if bang_fixed_names is not None else None
        )
        self._bound_names: set[str] = set()

    def _is_bang_call_target(self) -> bool:
        """True if `!ident(...)` is a function call whose result is negated."""
        if self.peek().kind != TokenKind.IDENT:
            return False
        return self.peek(2).kind == TokenKind.LPAREN and self._is_call_paren(self.peek().lexeme, self.pos + 2)

    @property
    def cur(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def advance(self) -> Token:
        t = self.tokens[self.pos]
        self.pos += 1
        return t

    def _err(self, msg: str, tok: Token | None = None) -> InpParseError:
        t = tok or self.cur
        src_file = t.origin.source_file if t.origin else self.source_name
        src_line = t.origin.source_line if t.origin else t.line
        m_trace = t.origin.macro_trace if t.origin else ()
        return InpParseError(msg, source_file=src_file, source_line=src_line, col=t.col, macro_trace=m_trace)

    @staticmethod
    def _tok_loc(tok: Token, default_file: str) -> tuple[str, int]:
        if tok.origin is not None:
            return tok.origin.source_file, tok.origin.source_line
        return default_file, tok.line

    def _is_call_paren(self, name: str, lparen_pos: int) -> bool:
        """Disambiguate `fn(args)` vs implicit multiplication `var (expr)`."""
        if name in BUILTIN_FUNCS or name in self.known_functions:
            return True
        # Look ahead inside balanced (...) for empty () or top-level comma
        depth = 0
        j = lparen_pos
        n = len(self.tokens)
        has_comma = False
        inner_count = 0
        while j < n:
            tk = self.tokens[j]
            if tk.kind == TokenKind.LPAREN:
                depth += 1
            elif tk.kind == TokenKind.RPAREN:
                depth -= 1
                if depth == 0:
                    return inner_count == 0 or has_comma
            elif depth == 1 and tk.kind == TokenKind.COMMA:
                has_comma = True
            elif depth == 1:
                inner_count += 1
            if tk.kind == TokenKind.EOF:
                break
            j += 1
        return False

    def parse_expr(self) -> ExprNode:
        """Parse a single expression stopping before `;`, `,`, `)`, `{`, `}`, etc."""
        if self.cur.kind == TokenKind.EOF:
            raise self._err("Empty CAS expression")
        return self._parse_or()

    def parse_full_expr(self) -> ExprNode:
        """Parse an expression expecting EOF after it."""
        node = self.parse_expr()
        if self.cur.kind != TokenKind.EOF:
            raise self._err(f"Unexpected token {self.cur.lexeme!r} in expression")
        return node

    def _parse_or(self) -> ExprNode:
        tokens = self.tokens
        left = self._parse_add()
        tk = tokens[self.pos]
        if tk.kind != TokenKind.OP or tk.lexeme not in _CMP_LOGIC_OPS:
            return left
        while tk.kind == TokenKind.OP and tk.lexeme in _CMP_OPS:
            self.pos += 1
            right = self._parse_add()
            sf, sl = self._tok_loc(tk, self.source_name)
            left = BinaryOpNode(tk.lexeme, left, right, sf, sl)
            tk = tokens[self.pos]
        while tk.kind == TokenKind.OP and tk.lexeme == "&&":
            self.pos += 1
            right = self._parse_cmp()
            sf, sl = self._tok_loc(tk, self.source_name)
            left = BinaryOpNode("&&", left, right, sf, sl)
            tk = tokens[self.pos]
        while tk.kind == TokenKind.OP and tk.lexeme == "||":
            self.pos += 1
            right = self._parse_and()
            sf, sl = self._tok_loc(tk, self.source_name)
            left = BinaryOpNode("||", left, right, sf, sl)
            tk = tokens[self.pos]
        return left

    def _parse_and(self) -> ExprNode:
        tokens = self.tokens
        left = self._parse_cmp()
        while True:
            tk = tokens[self.pos]
            if tk.kind == TokenKind.OP and tk.lexeme == "&&":
                self.pos += 1
                right = self._parse_cmp()
                sf, sl = self._tok_loc(tk, self.source_name)
                left = BinaryOpNode("&&", left, right, sf, sl)
            else:
                return left

    def _parse_cmp(self) -> ExprNode:
        tokens = self.tokens
        left = self._parse_add()
        while True:
            tk = tokens[self.pos]
            if tk.kind == TokenKind.OP and tk.lexeme in ("==", "!=", "<", "<=", ">", ">="):
                self.pos += 1
                right = self._parse_add()
                sf, sl = self._tok_loc(tk, self.source_name)
                left = BinaryOpNode(tk.lexeme, left, right, sf, sl)
            else:
                return left

    def _parse_add(self) -> ExprNode:
        tokens = self.tokens
        left = self._parse_mul()
        while True:
            tk = tokens[self.pos]
            if tk.kind == TokenKind.OP and tk.lexeme in ("+", "-"):
                self.pos += 1
                right = self._parse_mul()
                sf, sl = self._tok_loc(tk, self.source_name)
                left = BinaryOpNode(tk.lexeme, left, right, sf, sl)
            else:
                return left

    def _parse_mul(self) -> ExprNode:
        tokens = self.tokens
        left = self._parse_unary()
        while True:
            tk = tokens[self.pos]
            k = tk.kind
            if k == TokenKind.OP and tk.lexeme in ("*", "/"):
                self.pos += 1
                right = self._parse_unary()
                sf, sl = self._tok_loc(tk, self.source_name)
                left = BinaryOpNode(tk.lexeme, left, right, sf, sl)
            elif k in (
                TokenKind.NUM,
                TokenKind.STR,
                TokenKind.IDENT,
                TokenKind.LPAREN,
                TokenKind.PERCENT,
                TokenKind.BANG,
            ):
                # Implicit multiplication: `2 x`, `2(3)`, `(a)(b)`, `c (Cos_d(al) - ...)`, `(a) !m_0_0`, `2 !flag`
                right = self._parse_unary()
                sf, sl = self._tok_loc(tk, self.source_name)
                left = BinaryOpNode("*", left, right, sf, sl)
            else:
                break
        return left

    def _parse_unary(self) -> ExprNode:
        tokens = self.tokens
        t0 = tokens[self.pos]
        k0 = t0.kind
        if k0 == TokenKind.BANG and self.peek().kind == TokenKind.IDENT and not self._is_bang_call_target():
            ident = self.peek().lexeme
            if ident not in self._bound_names:
                if _UNIQUE_NOT_REFINE_RE.match(ident) or (
                    self.bang_fixed_names is not None and ident in self.bang_fixed_names
                ):
                    # TOPAS `#m_unique_not_refine` / explicit fixed parameter reference
                    self.pos += 1
                    return self._parse_pow()
                if self.bang_fixed_names is None:
                    self.pos += 1
                    operand = self._parse_unary()
                    sf, sl = self._tok_loc(t0, self.source_name)
                    return UnaryOpNode("!", operand, sf, sl, bang_candidate_name=ident)
        if (k0 == TokenKind.OP and t0.lexeme in ("+", "-")) or k0 == TokenKind.BANG:
            self.pos += 1
            # Reject consecutive unary +/- without parens (`- -2` -> Invalid equation)
            nxt = tokens[self.pos]
            if t0.lexeme in ("+", "-") and nxt.kind == TokenKind.OP and nxt.lexeme in ("+", "-"):
                raise self._err(f"Invalid consecutive unary operators {t0.lexeme!r} and {nxt.lexeme!r}")
            operand = self._parse_unary()
            sf, sl = self._tok_loc(t0, self.source_name)
            return UnaryOpNode(t0.lexeme, operand, sf, sl)
        return self._parse_pow()

    def _parse_exponent(self) -> ExprNode:
        if self.cur.kind == TokenKind.BANG and self.peek().kind == TokenKind.IDENT and not self._is_bang_call_target():
            ident = self.peek().lexeme
            if ident not in self._bound_names:
                if _UNIQUE_NOT_REFINE_RE.match(ident) or (
                    self.bang_fixed_names is not None and ident in self.bang_fixed_names
                ):
                    # Consistent with _parse_unary for `#m_unique_not_refine` / `!param` fixed refs (`2^!m_0_0`)
                    self.advance()
                    return self._parse_primary()
                if self.bang_fixed_names is None:
                    op_tok = self.advance()
                    operand = self._parse_exponent()
                    sf, sl = self._tok_loc(op_tok, self.source_name)
                    return UnaryOpNode("!", operand, sf, sl, bang_candidate_name=ident)
        if (self.cur.kind == TokenKind.OP and self.cur.lexeme in ("+", "-")) or self.cur.kind == TokenKind.BANG:
            op_tok = self.advance()
            if op_tok.lexeme in ("+", "-") and self.cur.kind == TokenKind.OP and self.cur.lexeme in ("+", "-"):
                raise self._err(f"Invalid consecutive unary operators {op_tok.lexeme!r} and {self.cur.lexeme!r}")
            operand = self._parse_exponent()
            sf, sl = self._tok_loc(op_tok, self.source_name)
            return UnaryOpNode(op_tok.lexeme, operand, sf, sl)
        return self._parse_primary()

    def _parse_pow(self) -> ExprNode:
        tokens = self.tokens
        left = self._parse_primary()
        # Left-associative `^` per SCOPE.md, Technical_Reference.pdf §3 Table 3-1, pre_expr.py, and test_f03
        while True:
            tk = tokens[self.pos]
            if tk.kind == TokenKind.OP and tk.lexeme == "^":
                self.pos += 1
                right = self._parse_exponent()
                sf, sl = self._tok_loc(tk, self.source_name)
                left = BinaryOpNode("^", left, right, sf, sl)
            else:
                return left

    def _parse_arg_or_assign(self) -> ExprNode:
        """Inside Sum(...) / For(...), an argument can be `var = expr`."""
        tokens = self.tokens
        tk = tokens[self.pos]
        if (
            tk.kind == TokenKind.IDENT
            and self.peek().kind == TokenKind.OP
            and self.peek().lexeme in ("=", "+=", "-=", "*=", "/=", "^=")
        ):
            op_tok = tokens[self.pos + 1]
            self.pos += 2
            val = self.parse_expr()
            sf, sl = self._tok_loc(tk, self.source_name)
            return AssignNode(tk.lexeme, op_tok.lexeme, val, sf, sl)
        return self.parse_expr()

    def _parse_call_args(self, fn_name: str) -> list[ExprNode]:
        tokens = self.tokens
        self.pos += 1  # consume '('
        args: list[ExprNode] = []
        if tokens[self.pos].kind != TokenKind.RPAREN:
            if fn_name in ("Sum", "For"):
                args.append(self._parse_arg_or_assign())
                while tokens[self.pos].kind == TokenKind.COMMA:
                    self.pos += 1
                    if tokens[self.pos].kind == TokenKind.RPAREN:
                        break
                    args.append(self._parse_arg_or_assign())
            else:
                args.append(self.parse_expr())
                while tokens[self.pos].kind == TokenKind.COMMA:
                    self.pos += 1
                    if tokens[self.pos].kind == TokenKind.RPAREN:
                        break
                    args.append(self.parse_expr())
        if tokens[self.pos].kind != TokenKind.RPAREN:
            raise self._err(f"Missing ')' in call to {fn_name}()")
        self.pos += 1
        return args

    def _parse_primary(self) -> ExprNode:
        tokens = self.tokens
        t = tokens[self.pos]
        k = t.kind
        sf, sl = (t.origin.source_file, t.origin.source_line) if t.origin is not None else (self.source_name, t.line)

        if k == TokenKind.NUM:
            self.pos += 1
            assert t.num_value is not None
            return LiteralNode(t.num_value, sf, sl)

        if k == TokenKind.STR:
            self.pos += 1
            assert t.str_value is not None
            return LiteralNode(t.str_value, sf, sl)

        if k == TokenKind.LPAREN:
            self.pos += 1
            node = self.parse_expr()
            if tokens[self.pos].kind != TokenKind.RPAREN:
                raise self._err("Missing ')' in expression")
            self.pos += 1
            return node

        if k == TokenKind.PERCENT:
            self.pos += 1
            tk2 = tokens[self.pos]
            if tk2.kind != TokenKind.IDENT or tk2.lexeme != "Concat":
                raise self._err("Expected Concat(...) after '%'")
            self.pos += 1
            if tokens[self.pos].kind != TokenKind.LPAREN:
                raise self._err("Expected '(' after '%Concat'")
            args = self._parse_call_args("Concat")
            return CallNode("Concat", args, sf, sl, is_percent_concat=True)

        if k == TokenKind.IDENT:
            name = t.lexeme
            self.pos += 1
            nxt_k = tokens[self.pos].kind
            if name in ("Break", "Break_Cycle") and nxt_k != TokenKind.LPAREN:
                return CallNode(name, [], sf, sl)
            if nxt_k == TokenKind.LPAREN and self._is_call_paren(name, self.pos):
                args = self._parse_call_args(name)
                if name == "Constant":
                    if len(args) != 1:
                        raise self._err("Constant() requires 1 argument", t)
                    return ConstantNode(args[0], sf, sl)
                return CallNode(name, args, sf, sl)
            return VarNode(name, sf, sl)

        raise self._err(f"Unexpected token {t.lexeme!r} in CAS expression")

    def parse_fn_decl(self, is_nested: bool = False) -> UserFunction:
        """Parse `[noinline] fn name(arg1, ...) = expr;` OR `{ stmts... }`."""
        noinline = False
        if self.cur.kind == TokenKind.IDENT and self.cur.lexeme == "noinline":
            if is_nested:
                raise self._err("'noinline' is not allowed on nested fn declarations")
            noinline = True
            self.advance()
        if self.cur.kind != TokenKind.IDENT or self.cur.lexeme != "fn":
            raise self._err("Expected 'fn'")
        fn_tok = self.advance()
        sf, sl = self._tok_loc(fn_tok, self.source_name)

        if self.cur.kind != TokenKind.IDENT:
            raise self._err("Expected function name after 'fn'")
        fn_name = self.advance().lexeme
        if self.cur.kind != TokenKind.LPAREN:
            raise self._err(f"Expected '(' after fn {fn_name}")
        self.advance()

        params: list[str] = []
        if self.cur.kind != TokenKind.RPAREN:
            if self.cur.kind != TokenKind.IDENT:
                raise self._err(f"Expected parameter name in fn {fn_name}()")
            params.append(self.advance().lexeme)
            while self.cur.kind == TokenKind.COMMA:
                self.advance()
                if self.cur.kind != TokenKind.IDENT:
                    raise self._err(f"Expected parameter name after ',' in fn {fn_name}()")
                params.append(self.advance().lexeme)
        if self.cur.kind != TokenKind.RPAREN:
            raise self._err(f"Expected ')' in fn {fn_name}()")
        self.advance()

        # Register early so recursive fn calls itself!
        if not isinstance(self.known_functions, set):
            self.known_functions = set(self.known_functions)
        else:
            self.known_functions = set(self.known_functions)
        self.known_functions.add(fn_name)

        saved_bound = set(self._bound_names)
        self._bound_names.update(params)
        try:
            if self.cur.kind == TokenKind.OP and self.cur.lexeme == "=":
                self.advance()
                body = self.parse_expr()
                if self.cur.kind != TokenKind.SEMI:
                    raise self._err(f"Expected ';' at end of fn {fn_name} definition")
                self.advance()
                return UserFunction(fn_name, params, body, noinline=noinline, source_file=sf, source_line=sl)

            if self.cur.kind == TokenKind.LBRACE:
                body_block = self.parse_block_expr()
                return UserFunction(fn_name, params, body_block, noinline=noinline, source_file=sf, source_line=sl)
        finally:
            self._bound_names = saved_bound

        raise self._err(f"Expected '=' or '{{' after fn {fn_name}(...)")

    def _parse_block_stmt_list(self, local_fns: dict[str, UserFunction]) -> list[ExprNode]:
        saved_bound = set(self._bound_names)
        saved_known = set(self.known_functions)
        stmts: list[ExprNode] = []
        try:
            while self.cur.kind not in (TokenKind.RBRACE, TokenKind.EOF):
                t = self.cur
                sf, sl = self._tok_loc(t, self.source_name)

                if t.kind == TokenKind.SEMI:
                    self.advance()
                    continue

                if t.kind == TokenKind.LBRACE:
                    self.advance()
                    sub_fns: dict[str, UserFunction] = {}
                    inner = self._parse_block_stmt_list(sub_fns)
                    if self.cur.kind != TokenKind.RBRACE:
                        raise self._err("Unterminated nested '{' block")
                    self.advance()
                    stmts.append(BlockExprNode(inner, sub_fns, sf, sl))
                    continue

                if t.kind == TokenKind.IDENT and t.lexeme in ("fn", "noinline"):
                    fn_def = self.parse_fn_decl(is_nested=True)
                    local_fns[fn_def.name] = fn_def
                    stmts.append(LocalFnStmt(fn_def, sf, sl))
                    continue

                if t.kind == TokenKind.IDENT and t.lexeme == "def":
                    self.advance()
                    decls: list[tuple[str, ExprNode | None]] = []
                    while True:
                        if self.cur.kind != TokenKind.IDENT:
                            raise self._err("Expected variable name in 'def'")
                        vname = self.advance().lexeme
                        init_expr: ExprNode | None = None
                        if self.cur.kind == TokenKind.OP and self.cur.lexeme == "=":
                            self.advance()
                            init_expr = self.parse_expr()
                        decls.append((vname, init_expr))
                        self._bound_names.add(vname)
                        if self.cur.kind == TokenKind.COMMA:
                            self.advance()
                            continue
                        break
                    if self.cur.kind != TokenKind.SEMI:
                        raise self._err("Expected ';' after 'def' statement")
                    self.advance()
                    stmts.append(DefStmt(decls, sf, sl))
                    continue

                if t.kind == TokenKind.IDENT and t.lexeme == "return":
                    self.advance()
                    val = self.parse_expr()
                    if self.cur.kind != TokenKind.SEMI:
                        raise self._err("Expected ';' after 'return' expression")
                    self.advance()
                    stmts.append(ReturnStmt(val, sf, sl))
                    continue

                if t.kind == TokenKind.IDENT and t.lexeme == "if":
                    self.advance()
                    branches: list[tuple[ExprNode, list[ExprNode]]] = []
                    else_stmts: list[ExprNode] = []
                    cond = self.parse_expr()
                    if self.cur.kind != TokenKind.LBRACE:
                        raise self._err("Expected '{' after 'if' condition")
                    self.advance()
                    b_fns: dict[str, UserFunction] = {}
                    b_stmts = self._parse_block_stmt_list(b_fns)
                    if self.cur.kind != TokenKind.RBRACE:
                        raise self._err("Unterminated '{' in 'if' block")
                    self.advance()
                    branches.append((cond, b_stmts))
                    while self.cur.kind == TokenKind.IDENT and self.cur.lexeme == "else":
                        self.advance()
                        if self.cur.kind == TokenKind.IDENT and self.cur.lexeme == "if":
                            self.advance()
                            e_cond = self.parse_expr()
                            if self.cur.kind != TokenKind.LBRACE:
                                raise self._err("Expected '{' after 'else if' condition")
                            self.advance()
                            eb_fns: dict[str, UserFunction] = {}
                            eb_stmts = self._parse_block_stmt_list(eb_fns)
                            if self.cur.kind != TokenKind.RBRACE:
                                raise self._err("Unterminated '{' in 'else if' block")
                            self.advance()
                            branches.append((e_cond, eb_stmts))
                        elif self.cur.kind == TokenKind.LBRACE:
                            self.advance()
                            eb_fns = {}
                            else_stmts = self._parse_block_stmt_list(eb_fns)
                            if self.cur.kind != TokenKind.RBRACE:
                                raise self._err("Unterminated '{' in 'else' block")
                            self.advance()
                            break
                        else:
                            raise self._err("Expecting if or { after else")
                    stmts.append(IfBlockStmt(branches, else_stmts, sf, sl))
                    continue

                if (
                    t.kind == TokenKind.IDENT
                    and self.peek().kind == TokenKind.OP
                    and self.peek().lexeme in ("=", "+=", "-=", "*=", "/=", "^=")
                ):
                    vname = self.advance().lexeme
                    op_lex = self.advance().lexeme
                    val = self.parse_expr()
                    if self.cur.kind != TokenKind.SEMI:
                        raise self._err("Expected ';' after assignment")
                    self.advance()
                    stmts.append(AssignNode(vname, op_lex, val, sf, sl))
                    continue

                # Bare expression statement (e.g. Break; or function call;)
                expr = self.parse_expr()
                if self.cur.kind != TokenKind.SEMI:
                    raise self._err("Expected ';' after statement in block expression")
                self.advance()
                stmts.append(expr)
            return stmts
        finally:
            self._bound_names = saved_bound
            self.known_functions = saved_known

    def parse_block_expr(self, is_function_body: bool = True) -> BlockExprNode:
        """Parse `{ def ... fn ... return ...; }` starting at `{`."""
        if self.cur.kind != TokenKind.LBRACE:
            raise self._err("Expected '{' to begin block expression")
        open_tok = self.advance()
        sf, sl = self._tok_loc(open_tok, self.source_name)
        local_fns: dict[str, UserFunction] = {}
        stmts = self._parse_block_stmt_list(local_fns)
        if self.cur.kind != TokenKind.RBRACE:
            raise self._err("Unterminated '{' in block expression", open_tok)
        self.advance()
        return BlockExprNode(stmts, local_fns, sf, sl, is_function_body=is_function_body)


def parse_cas_expr(
    text: str,
    known_functions: set[str] | frozenset[str] | None = None,
    source_name: str = "<inline>",
) -> ExprNode:
    """Convenience helper to tokenize and parse a standalone CAS expression string."""
    toks, _ = tokenize_inp(text, source_name=source_name)
    return ExprParser(toks, 0, known_functions=known_functions, source_name=source_name).parse_full_expr()


VOLATILE_RESERVED: frozenset[str] = frozenset({
    "Th", "Xo", "2Th", "D_spacing", "H", "K", "L", "M", "Mi", "Mobs",
    "X", "Xi", "Yobs", "Ycalc", "SigmaYobs", "R", "Ri",
    "Val", "Change", "Iter", "Cycle", "Cycle_Iter", "T",
    "FT_K", "FT_Break", "current_peak", "current_peak_x", "source_len",
    "WPPM_L", "WPPM_Ln_k", "WPPM_dL",
    "Fcalc", "Fobs", "A01", "A11", "B01", "B11",
    "Iobs_no_scale_pks", "Iobs_no_scale_pks_err", "I_no_scale_pks", "I_after_scale_pks",
    "hkl_I_d2Th_dL", "__hkl_I_d2Th_dL_offset__",
    "cell_mass", "cell_volume", "weight_percent", "corrected_weight_percent",
    "weight_percent_amorphous", "phase_MAC", "mixture_MAC",
    "mixture_density_g_on_cm3", "Mixture_LAC_1_on_cm",
    "Phase_Density_g_on_cm3", "Phase_LAC_1_on_cm",
    "smv", "sum_smvs", "sum_smvs_minus_this",
    "generated_c", "Laue_Lam", "Peak_Calculation_Step",
})

_STATIC_RESERVED_VARS: frozenset[str] = frozenset({
    "Pi", "Deg", "Rad", "Lam", "Rs", "Rp", "X1", "X2",
    "a", "b", "c", "al", "be", "ga",
})

_IMPURE_CALL_FUNCS: frozenset[str] = frozenset({
    "Rand", "Rand_Normal", "Find_Child", "Get_From_String", "To_Prm",
    "Variable_Name_From_String", "Point_Current_Value",
    "Yobs_at", "Ycalc_at", "Yobs_Sigma_at", "Yobs_dx_at", "Yobs_dx_at_2",
    "Value_at_X", "Bkg_at",
    "Sites_Geometry_Distance", "Sites_Geometry_Angle", "Sites_Geometry_Dihedral_Angle",
    "AI_No_Self_Inter_Calc", "AI_Radius", "AI_Weight", "AI_R",
    "AI_Angle", "AI_Cos_Angle", "AI_Flatten",
    "Error", "Get_Prm_Error", "Get_Element_Weight", "Pick", "QUOT",
    "Break", "Break_Cycle",
})


class _VecReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


def eval_expr_vectorized(
    expr: ExprNode,
    doc: Any,
    *,
    scope_node: Any = None,
    state: Mapping[Any, Any] | None = None,
    array_vars: Mapping[str, Any] | None = None,
    scalar_reserved: Mapping[str, float] | None = None,
    callbacks: Mapping[str, Any] | None = None,
    eval_cache: dict[int, float] | None = None,
) -> Any | None:
    """Vectorized NumPy evaluation of ``expr`` over ``array_vars``; returns ``None`` to fall back to scalar."""
    if not array_vars:
        return None
    import numpy as np
    from crystra.inp.ast_nodes import ParamDef

    arr_map: dict[str, np.ndarray] = {}
    vec_len: int | None = None
    for k, v in array_vars.items():
        arr = v if (isinstance(v, np.ndarray) and v.dtype == np.float64) else np.asarray(v, dtype=np.float64)
        if arr.ndim != 1:
            return None
        sz = int(arr.size)
        if vec_len is None:
            vec_len = sz
        elif sz != vec_len:
            return None
        arr_map[k] = arr
    if vec_len is None:
        return None
    if vec_len == 0:
        return np.empty(0, dtype=np.float64)

    arr_keys = frozenset(arr_map.keys())
    scalar_res_f = {k: float(v) for k, v in scalar_reserved.items()} if scalar_reserved else {}
    scalar_ctx: EvalContext | None = None
    has_deps_fn = hasattr(doc, "collect_expr_volatile_deps")

    def _get_scalar_ctx(cur_scope: Any) -> EvalContext:
        nonlocal scalar_ctx
        if scalar_ctx is None:
            scalar_ctx = doc.make_eval_context(
                scope_node=cur_scope,
                state=dict(state) if state is not None else None,
                eval_cache=eval_cache,
            )
            if scalar_res_f:
                scalar_ctx.reserved.update(scalar_res_f)
            if callbacks:
                scalar_ctx.callbacks.update(callbacks)
            return scalar_ctx
        if getattr(scalar_ctx, "_scope_node", None) is cur_scope:
            return scalar_ctx
        c = doc.make_eval_context(
            scope_node=cur_scope,
            state=dict(state) if state is not None else None,
            eval_cache=eval_cache,
        )
        c.share_rng_from(scalar_ctx)
        if scalar_res_f:
            c.reserved.update(scalar_res_f)
        if callbacks:
            c.callbacks.update(callbacks)
        return c

    eff_scope = scope_node if scope_node is not None else doc.root
    if vec_len < 1024 and not callbacks:
        _out_fast = _try_eval_fast_vec(
            expr,
            doc,
            eff_scope,
            arr_map,
            scalar_res_f,
            VOLATILE_RESERVED,
            _get_scalar_ctx,
            has_deps_fn,
            arr_keys,
            state=state,
        )
        if _out_fast is not None:
            if isinstance(_out_fast, np.ndarray):
                _res_fast = _out_fast if _out_fast.dtype == np.float64 else np.asarray(_out_fast, dtype=np.float64)
                if _res_fast.shape == (vec_len,):
                    return _res_fast
                return None
            return np.full(vec_len, float(_out_fast), dtype=np.float64)

    from crystra.inp._vm_bridge import eval_expr_vectorized_native

    out = eval_expr_vectorized_native(
        expr,
        doc,
        scope_node=eff_scope,
        state=state,
        arr_map=arr_map,
        vec_len=vec_len,
        scalar_res_f=scalar_res_f,
        callbacks=callbacks,
    )
    if out is None and (vec_len >= 1024 or callbacks):
        out = _try_eval_fast_vec(
            expr,
            doc,
            eff_scope,
            arr_map,
            scalar_res_f,
            VOLATILE_RESERVED,
            _get_scalar_ctx,
            has_deps_fn,
            arr_keys,
            state=state,
        )
    if out is not None:
        if isinstance(out, np.ndarray):
            res_arr = out if out.dtype == np.float64 else np.asarray(out, dtype=np.float64)
            if res_arr.shape != (vec_len,) or not np.all(np.isfinite(res_arr)):
                return None
            return res_arr
        fval = float(out)
        if not math.isfinite(fval):
            return None
        return np.full(vec_len, fval, dtype=np.float64)

    extra_arr_keys = arr_keys - VOLATILE_RESERVED
    _wppm_ci_names = frozenset({"wppm_l", "wppm_ln_k", "wppm_dl"})
    wppm_arr_ci: dict[str, np.ndarray] = {
        k.lower(): v for k, v in arr_map.items() if k.lower() in _wppm_ci_names
    }
    wppm_scalar_ci: dict[str, float] = {
        k.lower(): v for k, v in scalar_res_f.items() if k.lower() in _wppm_ci_names
    }

    guard: set[int] = set()
    masked_depth: int = 0
    _const_pi = math.pi
    _const_deg = math.pi / 180.0
    _const_rad = 180.0 / math.pi

    def _lookup_local(
        locals_stack: list[dict[str, Any]] | None,
        name: str,
    ) -> tuple[bool, Any]:
        if locals_stack:
            for scope in reversed(locals_stack):
                if name in scope:
                    return True, scope[name]
        return False, None

    def _fn_mutates_outer(
        ufn: UserFunction,
        fns: Mapping[str, UserFunction],
        visiting: frozenset[int],
    ) -> bool:
        uid = id(ufn)
        if uid in visiting:
            return False
        return _expr_mutates_outer(ufn.body, set(ufn.params), fns, visiting | {uid})

    def _expr_mutates_outer(
        node: ExprNode,
        declared: set[str],
        fns: Mapping[str, UserFunction],
        visiting: frozenset[int] = frozenset(),
    ) -> bool:
        if isinstance(node, (LiteralNode, VarNode)):
            return False
        if isinstance(node, UnaryOpNode):
            return _expr_mutates_outer(node.operand, declared, fns, visiting)
        if isinstance(node, BinaryOpNode):
            return (
                _expr_mutates_outer(node.left, declared, fns, visiting)
                or _expr_mutates_outer(node.right, declared, fns, visiting)
            )
        if isinstance(node, (ConstantNode, ScopedExprNode)):
            return _expr_mutates_outer(node.inner, declared, fns, visiting)
        if isinstance(node, ReturnStmt):
            return _expr_mutates_outer(node.value, declared, fns, visiting)
        if isinstance(node, AssignNode):
            if _expr_mutates_outer(node.value, declared, fns, visiting):
                return True
            return node.name not in declared
        if isinstance(node, DefStmt):
            cur_decl = set(declared)
            for dn, init_e in node.declarations:
                if init_e is not None and _expr_mutates_outer(init_e, cur_decl, fns, visiting):
                    return True
                cur_decl.add(dn)
            return False
        if isinstance(node, LocalFnStmt):
            return False
        if isinstance(node, IfBlockStmt):
            for cond_e, bstmts in node.branches:
                if _expr_mutates_outer(cond_e, declared, fns, visiting):
                    return True
                if _stmts_mutate_outer(bstmts, declared, fns, visiting):
                    return True
            return _stmts_mutate_outer(node.else_stmts, declared, fns, visiting)
        if isinstance(node, BlockExprNode):
            sub_fns = dict(fns)
            if node.local_functions:
                sub_fns.update(node.local_functions)
            return _stmts_mutate_outer(node.stmts, declared, sub_fns, visiting)
        if isinstance(node, CallNode):
            for a in node.args:
                if _expr_mutates_outer(a, declared, fns, visiting):
                    return True
            if node.func in fns:
                return _fn_mutates_outer(fns[node.func], fns, visiting)
            return False
        return True

    def _stmts_mutate_outer(
        stmts: list[ExprNode],
        declared: set[str],
        fns: Mapping[str, UserFunction] = (),  # type: ignore[assignment]
        visiting: frozenset[int] = frozenset(),
    ) -> bool:
        cur_decl = set(declared)
        cur_local_fns = dict(fns)
        for st in stmts:
            if isinstance(st, DefStmt):
                for dn, init_e in st.declarations:
                    if init_e is not None and _expr_mutates_outer(init_e, cur_decl, cur_local_fns, visiting):
                        return True
                    cur_decl.add(dn)
            elif isinstance(st, LocalFnStmt):
                cur_local_fns[st.fn_def.name] = st.fn_def
            elif _expr_mutates_outer(st, cur_decl, cur_local_fns, visiting):
                return True
        return False

    def _eval_stmt_seq(
        stmts: list[ExprNode],
        cur_scope: Any,
        locals_stack: list[dict[str, Any]],
        cur_fns: dict[str, UserFunction],
        call_depth: int,
        fn_base_depth: int = 0,
    ) -> tuple[Any | None, bool, Any | None, np.ndarray | None, Any | None]:
        """Return ``(last_val, did_return, ret_val, pending_ret_mask, pending_ret_val)``; ``last_val=None`` bails."""
        last: Any = 0.0
        pending_mask: np.ndarray | None = None
        pending_val: Any = None
        for st in stmts:
            if pending_mask is not None and fn_base_depth > 0:
                safe_names = set().union(*locals_stack[fn_base_depth:])
                if _expr_mutates_outer(st, safe_names, cur_fns):
                    return None, False, None, None, None
            if isinstance(st, DefStmt):
                scope = locals_stack[-1]
                for dname, init_e in st.declarations:
                    if init_e is None:
                        scope[dname] = _UNINIT
                    else:
                        try:
                            dv = _eval_vec(init_e, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                        except _VecReturnSignal as sig:
                            comb = np.where(pending_mask, pending_val, sig.value) if pending_mask is not None else sig.value
                            return comb, True, comb, None, None
                        if dv is None:
                            return None, False, None, None, None
                        scope[dname] = dv
                        last = dv
                continue
            if isinstance(st, LocalFnStmt):
                cur_fns[st.fn_def.name] = st.fn_def
                last = 0.0
                continue
            if isinstance(st, ReturnStmt):
                try:
                    rv = _eval_vec(st.value, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                except _VecReturnSignal as sig:
                    comb = np.where(pending_mask, pending_val, sig.value) if pending_mask is not None else sig.value
                    return comb, True, comb, None, None
                if rv is None:
                    return None, False, None, None, None
                if pending_mask is not None:
                    rv = np.where(pending_mask, pending_val, rv)
                return rv, True, rv, None, None
            if isinstance(st, BlockExprNode) and not st.is_function_body:
                blk_fns = dict(cur_fns)
                if st.local_functions:
                    blk_fns.update(st.local_functions)
                locals_stack.append({})
                try:
                    blk_res = _eval_stmt_seq(st.stmts, cur_scope, locals_stack, blk_fns, call_depth, fn_base_depth)
                finally:
                    locals_stack.pop()
                blk_last, blk_ret, blk_rval, blk_pmask, blk_pval = blk_res
                if blk_last is None:
                    return None, False, None, None, None
                if blk_ret:
                    comb = np.where(pending_mask, pending_val, blk_rval) if pending_mask is not None else blk_rval
                    return comb, True, comb, None, None
                if blk_pmask is not None:
                    if pending_mask is None:
                        pending_mask = blk_pmask
                        pending_val = blk_pval
                    else:
                        pending_val = np.where(pending_mask, pending_val, blk_pval)
                        pending_mask = pending_mask | blk_pmask
                last = blk_last
                continue
            if isinstance(st, IfBlockStmt):
                try:
                    if_res = _eval_if_block(st, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                except _VecReturnSignal as sig:
                    comb = np.where(pending_mask, pending_val, sig.value) if pending_mask is not None else sig.value
                    return comb, True, comb, None, None
                if if_res is None:
                    return None, False, None, None, None
                if_last, if_ret, if_rval, if_pmask, if_pval = if_res
                if if_ret:
                    comb = np.where(pending_mask, pending_val, if_rval) if pending_mask is not None else if_rval
                    return comb, True, comb, None, None
                if if_pmask is not None:
                    if pending_mask is None:
                        pending_mask = if_pmask
                        pending_val = if_pval
                    else:
                        pending_val = np.where(pending_mask, pending_val, if_pval)
                        pending_mask = pending_mask | if_pmask
                last = if_last
                continue
            try:
                sv = _eval_vec(st, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
            except _VecReturnSignal as sig:
                comb = np.where(pending_mask, pending_val, sig.value) if pending_mask is not None else sig.value
                return comb, True, comb, None, None
            if sv is None:
                return None, False, None, None, None
            last = sv
        if pending_mask is not None:
            last = np.where(pending_mask, pending_val, last)
        return last, False, None, pending_mask, pending_val

    def _eval_if_block(
        st: IfBlockStmt,
        cur_scope: Any,
        locals_stack: list[dict[str, Any]],
        cur_fns: dict[str, UserFunction],
        call_depth: int,
        fn_base_depth: int = 0,
    ) -> tuple[Any | None, bool, Any | None, np.ndarray | None, Any | None] | None:
        n_br = len(st.branches)
        idx_arr = -1
        cond_vals: list[Any] = []
        for idx_b, (cond_e, bstmts) in enumerate(st.branches):
            cv = _eval_vec(cond_e, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
            if cv is None:
                return None
            if isinstance(cv, np.ndarray):
                idx_arr = idx_b
                cond_vals.append(cv)
                break
            if cv != 0.0:
                locals_stack.append({})
                try:
                    return _eval_stmt_seq(bstmts, cur_scope, locals_stack, dict(cur_fns), call_depth, fn_base_depth)
                finally:
                    locals_stack.pop()

        if idx_arr < 0:
            locals_stack.append({})
            try:
                return _eval_stmt_seq(st.else_stmts, cur_scope, locals_stack, dict(cur_fns), call_depth, fn_base_depth)
            finally:
                locals_stack.pop()

        # Vectorized branch selection for remaining branches starting at idx_arr
        rem_branches = st.branches[idx_arr:]
        for cond_e, _ in rem_branches[1:]:
            if _expr_mutates_outer(cond_e, set(), cur_fns):
                return None
        for _, bstmts in rem_branches:
            if _stmts_mutate_outer(bstmts, set(), cur_fns):
                return None
        if _stmts_mutate_outer(st.else_stmts, set(), cur_fns):
            return None

        for cond_e, _ in rem_branches[1:]:
            try:
                cv = _eval_vec(cond_e, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
            except _VecReturnSignal:
                return None
            if cv is None:
                return None
            cond_vals.append(cv)

        branch_outcomes: list[tuple[Any, bool, Any | None, np.ndarray | None, Any | None]] = []
        for _, bstmts in rem_branches:
            locals_stack.append({})
            try:
                res = _eval_stmt_seq(bstmts, cur_scope, locals_stack, dict(cur_fns), call_depth, fn_base_depth)
            finally:
                locals_stack.pop()
            if res[0] is None:
                return None
            branch_outcomes.append(res)  # type: ignore[arg-type]

        if st.else_stmts:
            locals_stack.append({})
            try:
                else_res = _eval_stmt_seq(st.else_stmts, cur_scope, locals_stack, dict(cur_fns), call_depth, fn_base_depth)
            finally:
                locals_stack.pop()
            if else_res[0] is None:
                return None
        else:
            else_res = (0.0, False, None, None, None)

        taken = np.zeros(vec_len, dtype=bool)
        out_fall = np.zeros(vec_len, dtype=np.float64)
        out_ret_mask = np.zeros(vec_len, dtype=bool)
        out_ret_val = np.zeros(vec_len, dtype=np.float64)

        for cv, (b_last, b_ret, b_rval, b_pmask, b_pval) in zip(cond_vals, branch_outcomes):
            cmask = (cv != 0.0) if isinstance(cv, np.ndarray) else np.full(vec_len, cv != 0.0, dtype=bool)
            active = (~taken) & cmask
            taken |= active
            if not np.any(active):
                continue
            if b_ret:
                out_ret_mask |= active
                out_ret_val = np.where(active, b_rval, out_ret_val)
            elif b_pmask is not None:
                part = active & b_pmask
                fall = active & (~b_pmask)
                out_ret_mask |= part
                out_ret_val = np.where(part, b_pval, out_ret_val)
                out_fall = np.where(fall, b_last, out_fall)
            else:
                out_fall = np.where(active, b_last, out_fall)

        rem_else = ~taken
        if np.any(rem_else):
            e_last, e_ret, e_rval, e_pmask, e_pval = else_res
            if e_ret:
                out_ret_mask |= rem_else
                out_ret_val = np.where(rem_else, e_rval, out_ret_val)
            elif e_pmask is not None:
                part = rem_else & e_pmask
                fall = rem_else & (~e_pmask)
                out_ret_mask |= part
                out_ret_val = np.where(part, e_pval, out_ret_val)
                out_fall = np.where(fall, e_last, out_fall)
            else:
                out_fall = np.where(rem_else, e_last, out_fall)

        if np.all(out_ret_mask):
            return out_ret_val, True, out_ret_val, None, None
        if not np.any(out_ret_mask):
            return out_fall, False, None, None, None
        return out_fall, False, None, out_ret_mask, out_ret_val

    def _eval_vec(
        node: ExprNode,
        cur_scope: Any,
        locals_stack: list[dict[str, Any]] | None,
        cur_fns: Mapping[str, UserFunction],
        call_depth: int = 0,
        fn_base_depth: int = 0,
    ) -> Any | None:
        nonlocal masked_depth
        if has_deps_fn and not locals_stack and not extra_arr_keys:
            vol_vars, has_impure = doc.collect_expr_volatile_deps(node, cur_scope)
            if has_impure:
                return None
            if not (vol_vars & arr_keys) and not any(v.lower() in wppm_arr_ci for v in vol_vars):
                # Safe to evaluate scalar once if no array vars and no missing dynamic keys
                missing = vol_vars - set(scalar_res_f.keys()) - (set(state.keys()) if state else set())
                if not missing:
                    try:
                        return float(node.eval_float(_get_scalar_ctx(cur_scope)))
                    except Exception:
                        return None

        if isinstance(node, LiteralNode):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            return None

        if isinstance(node, VarNode):
            nm = node.name
            found_loc, loc_val = _lookup_local(locals_stack, nm)
            if found_loc:
                if loc_val is _UNINIT:
                    return None
                return loc_val
            if nm in arr_map:
                return arr_map[nm]
            nm_low = nm.lower()
            if nm_low in wppm_arr_ci:
                return wppm_arr_ci[nm_low]
            if nm in scalar_res_f:
                return scalar_res_f[nm]
            if nm_low in wppm_scalar_ci:
                return wppm_scalar_ci[nm_low]
            if nm == "Pi":
                return _const_pi
            if nm == "Deg":
                return _const_deg
            if nm == "Rad":
                return _const_rad
            pdef = doc._lookup_param_in_scope(nm, cur_scope)
            if pdef is None:
                if state is not None and nm in state:
                    sv = state[nm]
                    if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                        return float(sv)
                return None
            if state is not None and pdef.id in state:
                sv = state[pdef.id]
                if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                    return float(sv)
                return None
            if (
                state is not None
                and pdef.name in state
                and (not pdef.is_local or pdef.name not in doc.params.globals_by_name)
            ):
                sv = state[pdef.name]
                if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                    return float(sv)
                return None
            if pdef.expr is None:
                return float(pdef.initial_value)
            if pdef.id in guard:
                return None
            guard.add(pdef.id)
            try:
                return _eval_vec(pdef.expr, pdef.owner_node or pdef.scope_node or cur_scope, None, doc.functions, call_depth, 0)
            except _VecReturnSignal:
                return None
            finally:
                guard.discard(pdef.id)

        if isinstance(node, ScopedExprNode):
            return _eval_vec(node.inner, node.scope_node or cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)

        if isinstance(node, ConstantNode):
            if has_deps_fn and not locals_stack:
                vol_vars, has_impure = doc.collect_expr_volatile_deps(node.inner, cur_scope)
                if not has_impure and not (vol_vars & arr_keys) and not any(v.lower() in wppm_arr_ci for v in vol_vars):
                    missing = vol_vars - set(scalar_res_f.keys()) - (set(state.keys()) if state else set())
                    if not missing:
                        try:
                            return float(node.eval_float(_get_scalar_ctx(cur_scope)))
                        except Exception:
                            return None
            inner_v = _eval_vec(node.inner, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
            if inner_v is not None and not isinstance(inner_v, np.ndarray):
                return float(inner_v)
            return None

        if isinstance(node, AssignNode):
            if not locals_stack:
                return None
            rhs = _eval_vec(node.value, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
            if rhs is None:
                return None
            if node.op == "=":
                for scope in reversed(locals_stack):
                    if node.name in scope:
                        scope[node.name] = rhs
                        return rhs
                nm_low = node.name.lower()
                if (
                    doc._lookup_param_in_scope(node.name, cur_scope) is not None
                    or node.name in VOLATILE_RESERVED
                    or node.name in _STATIC_RESERVED_VARS
                    or node.name in arr_map
                    or nm_low in wppm_arr_ci
                    or node.name in scalar_res_f
                    or nm_low in wppm_scalar_ci
                ):
                    return None
                locals_stack[-1][node.name] = rhs
                return rhs
            found_loc, cur_v = _lookup_local(locals_stack, node.name)
            if not found_loc or cur_v is _UNINIT:
                return None
            if node.op == "+=":
                res = cur_v + rhs
            elif node.op == "-=":
                res = cur_v - rhs
            elif node.op == "*=":
                res = cur_v * rhs
            elif node.op == "/=":
                if (isinstance(rhs, np.ndarray) and np.any(rhs == 0.0)) or (not isinstance(rhs, np.ndarray) and rhs == 0.0):
                    return None
                res = cur_v / rhs
            elif node.op == "^=":
                try:
                    with np.errstate(all="ignore"):
                        res = np.power(cur_v, rhs)
                    if isinstance(res, np.ndarray):
                        if not np.all(np.isfinite(res)):
                            return None
                    elif not math.isfinite(float(res)):
                        return None
                except Exception:
                    return None
            else:
                return None
            for scope in reversed(locals_stack):
                if node.name in scope:
                    scope[node.name] = res
                    return res
            return None

        if isinstance(node, ReturnStmt):
            rv = _eval_vec(node.value, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
            if rv is None:
                return None
            raise _VecReturnSignal(rv)

        if isinstance(node, BlockExprNode):
            stack = locals_stack if locals_stack is not None else []
            blk_fns = dict(cur_fns)
            if node.local_functions:
                blk_fns.update(node.local_functions)
            stack.append({})
            try:
                last_v, did_ret, ret_v, pmask, _ = _eval_stmt_seq(
                    node.stmts, cur_scope, stack, blk_fns, call_depth, fn_base_depth
                )
                if last_v is None:
                    return None
                if did_ret:
                    if node.is_function_body:
                        return ret_v
                    raise _VecReturnSignal(ret_v)
                if pmask is not None and not node.is_function_body:
                    return None
                return last_v
            except _VecReturnSignal as sig:
                if node.is_function_body:
                    return sig.value
                raise
            finally:
                stack.pop()

        if isinstance(node, IfBlockStmt):
            stack = locals_stack if locals_stack is not None else []
            if_res = _eval_if_block(node, cur_scope, stack, dict(cur_fns), call_depth, fn_base_depth)
            if if_res is None:
                return None
            if_last, if_ret, if_rval, if_pmask, _ = if_res
            if if_ret:
                raise _VecReturnSignal(if_rval)
            if if_pmask is not None:
                return None
            return if_last

        if isinstance(node, DefStmt):
            if not locals_stack:
                return None
            scope = locals_stack[-1]
            last_dv: Any = 0.0
            for dname, init_e in node.declarations:
                if init_e is None:
                    scope[dname] = _UNINIT
                else:
                    dv = _eval_vec(init_e, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                    if dv is None:
                        return None
                    scope[dname] = dv
                    last_dv = dv
            return last_dv

        if isinstance(node, LocalFnStmt):
            if isinstance(cur_fns, dict):
                cur_fns[node.fn_def.name] = node.fn_def
            return 0.0

        if isinstance(node, UnaryOpNode):
            v = _eval_vec(node.operand, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
            if v is None:
                return None
            if node.op == "-":
                return -v
            if node.op == "+":
                return +v
            if node.op == "!":
                if node.bang_candidate_name is not None:
                    found_loc, _ = _lookup_local(locals_stack, node.bang_candidate_name)
                    if not found_loc:
                        sc_p = doc._lookup_param_in_scope(node.bang_candidate_name, cur_scope)
                        if sc_p is not None and sc_p.is_fixed and sc_p.is_bang_fixed:
                            return v
                if isinstance(v, np.ndarray):
                    return np.where(v != 0.0, 0.0, 1.0)
                return 0.0 if v != 0.0 else 1.0
            return None

        if isinstance(node, BinaryOpNode):
            op = node.op
            lv = _eval_vec(node.left, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
            if lv is None:
                return None
            if op == "&&":
                if not isinstance(lv, np.ndarray):
                    if lv == 0.0:
                        return 0.0
                    rv = _eval_vec(node.right, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                    if rv is None:
                        return None
                    return np.where(rv != 0.0, 1.0, 0.0) if isinstance(rv, np.ndarray) else (1.0 if rv != 0.0 else 0.0)
                if _expr_mutates_outer(node.right, set(), cur_fns):
                    return None
                lmask = lv != 0.0
                if not np.any(lmask):
                    return 0.0
                try:
                    rv = _eval_vec(node.right, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                except _VecReturnSignal:
                    if not np.all(lmask):
                        return None
                    raise
                if rv is None:
                    return None
                return np.where(lmask & (rv != 0.0), 1.0, 0.0)
            if op == "||":
                if not isinstance(lv, np.ndarray):
                    if lv != 0.0:
                        return 1.0
                    rv = _eval_vec(node.right, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                    if rv is None:
                        return None
                    return np.where(rv != 0.0, 1.0, 0.0) if isinstance(rv, np.ndarray) else (1.0 if rv != 0.0 else 0.0)
                if _expr_mutates_outer(node.right, set(), cur_fns):
                    return None
                lmask = lv != 0.0
                if np.all(lmask):
                    return 1.0
                try:
                    rv = _eval_vec(node.right, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                except _VecReturnSignal:
                    if np.any(lmask):
                        return None
                    raise
                if rv is None:
                    return None
                return np.where(lmask | (rv != 0.0), 1.0, 0.0)

            rv = _eval_vec(node.right, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
            if rv is None:
                return None
            if op == "+":
                return lv + rv
            if op == "-":
                return lv - rv
            if op == "*":
                return lv * rv
            if op == "/":
                if masked_depth > 0:
                    with np.errstate(all="ignore"):
                        if isinstance(rv, np.ndarray) or isinstance(lv, np.ndarray):
                            return np.where(rv != 0.0, np.true_divide(lv, rv), np.nan)
                        return (lv / rv) if rv != 0.0 else float("nan")
                if isinstance(rv, np.ndarray):
                    if np.any(rv == 0.0):
                        return None
                elif rv == 0.0:
                    return None
                return lv / rv
            if op == "^":
                try:
                    with np.errstate(all="ignore"):
                        res = np.power(lv, rv)
                    if masked_depth > 0:
                        return res
                    if isinstance(res, np.ndarray):
                        if not np.all(np.isfinite(res)):
                            return None
                    elif not math.isfinite(float(res)):
                        return None
                    return res
                except Exception:
                    return None
            if op == "==":
                return np.where(lv == rv, 1.0, 0.0) if (isinstance(lv, np.ndarray) or isinstance(rv, np.ndarray)) else (1.0 if lv == rv else 0.0)
            if op == "!=":
                return np.where(lv != rv, 1.0, 0.0) if (isinstance(lv, np.ndarray) or isinstance(rv, np.ndarray)) else (1.0 if lv != rv else 0.0)
            if op == "<":
                return np.where(lv < rv, 1.0, 0.0) if (isinstance(lv, np.ndarray) or isinstance(rv, np.ndarray)) else (1.0 if lv < rv else 0.0)
            if op == "<=":
                return np.where(lv <= rv, 1.0, 0.0) if (isinstance(lv, np.ndarray) or isinstance(rv, np.ndarray)) else (1.0 if lv <= rv else 0.0)
            if op == ">":
                return np.where(lv > rv, 1.0, 0.0) if (isinstance(lv, np.ndarray) or isinstance(rv, np.ndarray)) else (1.0 if lv > rv else 0.0)
            if op == ">=":
                return np.where(lv >= rv, 1.0, 0.0) if (isinstance(lv, np.ndarray) or isinstance(rv, np.ndarray)) else (1.0 if lv >= rv else 0.0)
            return None

        if isinstance(node, CallNode):
            fn = node.func
            if callbacks and fn in callbacks and fn in (
                "Yobs_at", "Ycalc_at", "Yobs_Sigma_at", "Yobs_dx_at", "Yobs_dx_at_2", "Value_at_X", "Bkg_at"
            ):
                cb_args: list[float] = []
                ok_cb = True
                for a in node.args:
                    av = _eval_vec(a, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                    if av is None or isinstance(av, np.ndarray):
                        ok_cb = False
                        break
                    cb_args.append(float(av))
                if ok_cb:
                    try:
                        return float(callbacks[fn](*cb_args))
                    except Exception:
                        return None
                return None
            if fn in _IMPURE_CALL_FUNCS:
                return None
            if fn == "Load_Eval":
                if len(node.args) != 1:
                    return None
                return _eval_vec(node.args[0], cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
            if fn == "Prm_There":
                if len(node.args) != 1:
                    return None
                a0 = node.args[0]
                if isinstance(a0, LiteralNode) and isinstance(a0.value, str):
                    key = a0.value
                elif isinstance(a0, VarNode):
                    key = a0.name
                else:
                    return None
                return 1.0 if doc._lookup_param_in_scope(key, cur_scope) is not None else 0.0
            if fn == "Obj_There":
                if len(node.args) != 1:
                    return None
                a0 = node.args[0]
                if isinstance(a0, LiteralNode) and isinstance(a0.value, str):
                    key = a0.value
                elif isinstance(a0, VarNode):
                    key = a0.name
                else:
                    return None
                return 1.0 if doc.obj_there(key, cur_scope) else 0.0
            if fn == "Get":
                if len(node.args) == 2:
                    a0, a1 = node.args[0], node.args[1]
                    if isinstance(a0, LiteralNode) and isinstance(a0.value, str):
                        k0 = a0.value
                    elif isinstance(a0, VarNode):
                        k0 = a0.name
                    else:
                        return None
                    if isinstance(a1, LiteralNode) and isinstance(a1.value, str):
                        k1 = a1.value
                    elif isinstance(a1, VarNode):
                        k1 = a1.name
                    else:
                        return None
                    if k1 == "offset":
                        off_key = f"__{k0}_offset__"
                        if off_key in arr_map:
                            return arr_map[off_key]
                        if "__hkl_I_d2Th_dL_offset__" in arr_map:
                            return arr_map["__hkl_I_d2Th_dL_offset__"]
                    return None
                if len(node.args) != 1:
                    return None
                a0 = node.args[0]
                if isinstance(a0, LiteralNode) and isinstance(a0.value, str):
                    key = a0.value
                elif isinstance(a0, VarNode):
                    key = a0.name
                else:
                    return None
                if key in arr_map:
                    return arr_map[key]
                key_low = key.lower()
                if key_low in wppm_arr_ci:
                    return wppm_arr_ci[key_low]
                if key in scalar_res_f:
                    return scalar_res_f[key]
                if key_low in wppm_scalar_ci:
                    return wppm_scalar_ci[key_low]
                if key in VOLATILE_RESERVED:
                    if state is not None and key in state:
                        sv = state[key]
                        if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                            return float(sv)
                        return None
                    return None
                found = doc._find_attr_on_scope(key, cur_scope)
                if found is None and hasattr(doc, "_lookup_param_in_scope"):
                    found = doc._lookup_param_in_scope(key, cur_scope)
                if isinstance(found, ParamDef):
                    if state is not None and found.id in state:
                        sv = state[found.id]
                        if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                            return float(sv)
                        return None
                    if (
                        state is not None
                        and found.name in state
                        and (not found.is_local or found.name not in doc.params.globals_by_name)
                    ):
                        sv = state[found.name]
                        if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                            return float(sv)
                        return None
                    if found.expr is None:
                        return float(found.initial_value)
                    if found.id in guard:
                        return None
                    guard.add(found.id)
                    try:
                        return _eval_vec(found.expr, found.owner_node or found.scope_node or cur_scope, None, doc.functions, call_depth, 0)
                    except _VecReturnSignal:
                        return None
                    finally:
                        guard.discard(found.id)
                if isinstance(found, (int, float)) and not isinstance(found, bool):
                    return float(found)
                if found is None and state is not None and key in state:
                    sv = state[key]
                    if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                        return float(sv)
                if found is None:
                    if key in _STATIC_RESERVED_VARS:
                        return None
                    return 0.0
                return None

            if fn == "If":
                if len(node.args) != 3:
                    return None
                cv = _eval_vec(node.args[0], cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                if cv is None:
                    return None
                if not isinstance(cv, np.ndarray):
                    return _eval_vec(
                        node.args[1] if cv != 0.0 else node.args[2],
                        cur_scope,
                        locals_stack,
                        cur_fns,
                        call_depth,
                        fn_base_depth,
                    )
                if _expr_mutates_outer(node.args[1], set(), cur_fns) or _expr_mutates_outer(node.args[2], set(), cur_fns):
                    return None
                masked_depth += 1
                try:
                    tv = _eval_vec(node.args[1], cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                    if tv is None:
                        return None
                    fv = _eval_vec(node.args[2], cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                    if fv is None:
                        return None
                except _VecReturnSignal:
                    return None
                finally:
                    masked_depth -= 1
                return np.where(cv != 0.0, tv, fv)

            if fn == "And":
                if not node.args:
                    return None
                acc: Any = None
                for a in node.args:
                    if isinstance(acc, np.ndarray):
                        if _expr_mutates_outer(a, set(), cur_fns):
                            return None
                        if not np.any(acc):
                            return 0.0
                    try:
                        av = _eval_vec(a, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                    except _VecReturnSignal:
                        if isinstance(acc, np.ndarray) and not np.all(acc):
                            return None
                        raise
                    if av is None:
                        return None
                    cond = av != 0.0
                    if not isinstance(cond, np.ndarray):
                        if not cond:
                            return 0.0
                        if acc is None:
                            acc = True
                    else:
                        acc = cond if (acc is None or acc is True) else (acc & cond)
                return np.where(acc, 1.0, 0.0) if isinstance(acc, np.ndarray) else (1.0 if acc else 0.0)

            if fn == "Or":
                if not node.args:
                    return None
                acc = None
                for a in node.args:
                    if isinstance(acc, np.ndarray):
                        if _expr_mutates_outer(a, set(), cur_fns):
                            return None
                        if np.all(acc):
                            return 1.0
                    try:
                        av = _eval_vec(a, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                    except _VecReturnSignal:
                        if isinstance(acc, np.ndarray) and np.any(acc):
                            return None
                        raise
                    if av is None:
                        return None
                    cond = av != 0.0
                    if not isinstance(cond, np.ndarray):
                        if cond:
                            return 1.0
                        if acc is None:
                            acc = False
                    else:
                        acc = cond if (acc is None or acc is False) else (acc | cond)
                return np.where(acc, 1.0, 0.0) if isinstance(acc, np.ndarray) else (1.0 if acc else 0.0)

            if fn in ("Sum", "For", "Concat", "To_String", "String"):
                return None

            if fn in cur_fns:
                if call_depth >= 64:
                    return None
                ufn = cur_fns[fn]
                if len(node.args) != len(ufn.params):
                    return None
                arg_vals = []
                for a in node.args:
                    av = _eval_vec(a, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                    if av is None:
                        return None
                    arg_vals.append(av)
                frame = dict(zip(ufn.params, arg_vals))
                stack = locals_stack if locals_stack is not None else []
                stack.append(frame)
                new_base = len(stack) - 1
                try:
                    return _eval_vec(ufn.body, cur_scope, stack, dict(cur_fns), call_depth + 1, new_base)
                except _VecReturnSignal as sig:
                    return sig.value
                finally:
                    stack.pop()

            vals = []
            for a in node.args:
                av = _eval_vec(a, cur_scope, locals_stack, cur_fns, call_depth, fn_base_depth)
                if av is None:
                    return None
                vals.append(av)

            if fn == "Min" and vals:
                res = vals[0]
                for v in vals[1:]:
                    res = np.minimum(res, v)
                return res
            if fn == "Max" and vals:
                res = vals[0]
                for v in vals[1:]:
                    res = np.maximum(res, v)
                return res
            if fn == "Mod" and len(vals) == 2:
                if masked_depth > 0:
                    with np.errstate(all="ignore"):
                        return np.where(vals[1] != 0.0, np.mod(vals[0], vals[1]), np.nan)
                if (isinstance(vals[1], np.ndarray) and np.any(vals[1] == 0.0)) or (not isinstance(vals[1], np.ndarray) and vals[1] == 0.0):
                    return None
                return np.mod(vals[0], vals[1])
            if fn == "Pow" and len(vals) == 2:
                try:
                    with np.errstate(all="ignore"):
                        res = np.power(vals[0], vals[1])
                    if masked_depth > 0:
                        return res
                    if isinstance(res, np.ndarray):
                        if not np.all(np.isfinite(res)):
                            return None
                    elif not math.isfinite(float(res)):
                        return None
                    return res
                except Exception:
                    return None
            if fn in ("ArcTan2", "Atan2") and len(vals) == 2:
                return np.arctan2(vals[0], vals[1])

            if len(vals) != 1:
                return None
            x = vals[0]
            if fn == "Abs":
                return np.abs(x)
            if fn == "Sqrt":
                if masked_depth > 0:
                    with np.errstate(all="ignore"):
                        return np.sqrt(x)
                if (isinstance(x, np.ndarray) and np.any(x < 0.0)) or (not isinstance(x, np.ndarray) and x < 0.0):
                    return None
                return np.sqrt(x)
            if fn == "Sin":
                return np.sin(x)
            if fn in ("Cos", "Cos_Approx"):
                return np.cos(x)
            if fn == "Tan":
                with np.errstate(all="ignore"):
                    res = np.tan(x)
                if masked_depth > 0:
                    return res
                if (isinstance(res, np.ndarray) and not np.all(np.isfinite(res))) or (not isinstance(res, np.ndarray) and not math.isfinite(float(res))):
                    return None
                return res
            if fn == "Sinh":
                with np.errstate(all="ignore"):
                    res = np.sinh(x)
                if masked_depth > 0:
                    return res
                if (isinstance(res, np.ndarray) and not np.all(np.isfinite(res))) or (not isinstance(res, np.ndarray) and not math.isfinite(float(res))):
                    return None
                return res
            if fn == "Cosh":
                with np.errstate(all="ignore"):
                    res = np.cosh(x)
                if masked_depth > 0:
                    return res
                if (isinstance(res, np.ndarray) and not np.all(np.isfinite(res))) or (not isinstance(res, np.ndarray) and not math.isfinite(float(res))):
                    return None
                return res
            if fn == "Tanh":
                return np.tanh(x)
            if fn in ("ArcSin", "Asin"):
                if masked_depth > 0:
                    with np.errstate(all="ignore"):
                        return np.arcsin(x)
                if isinstance(x, np.ndarray):
                    if np.any((x < -1.0) | (x > 1.0)):
                        return None
                    return np.arcsin(x)
                if not (-1.0 <= x <= 1.0):
                    return None
                return math.asin(x)
            if fn in ("ArcCos", "Acos"):
                if masked_depth > 0:
                    with np.errstate(all="ignore"):
                        return np.arccos(x)
                if isinstance(x, np.ndarray):
                    if np.any((x < -1.0) | (x > 1.0)):
                        return None
                    return np.arccos(x)
                if not (-1.0 <= x <= 1.0):
                    return None
                return math.acos(x)
            if fn in ("ArcTan", "Atan"):
                return np.arctan(x)
            if fn == "Ln":
                if masked_depth > 0:
                    with np.errstate(all="ignore"):
                        return np.log(x)
                if (isinstance(x, np.ndarray) and np.any(x <= 0.0)) or (not isinstance(x, np.ndarray) and x <= 0.0):
                    return None
                return np.log(x)
            if fn in ("Log", "Log10"):
                if masked_depth > 0:
                    with np.errstate(all="ignore"):
                        return np.log10(x)
                if (isinstance(x, np.ndarray) and np.any(x <= 0.0)) or (not isinstance(x, np.ndarray) and x <= 0.0):
                    return None
                return np.log10(x)
            if fn == "Exp":
                with np.errstate(all="ignore"):
                    res = np.exp(x)
                if masked_depth > 0:
                    return res
                if (isinstance(res, np.ndarray) and not np.all(np.isfinite(res))) or (not isinstance(res, np.ndarray) and not math.isfinite(float(res))):
                    return None
                return res
            if fn == "Floor":
                return np.floor(x)
            if fn == "Ceil":
                return np.ceil(x)
            if fn == "Int":
                return np.trunc(x)
            if fn == "Round":
                if isinstance(x, np.ndarray):
                    return np.where(x != 0.0, np.copysign(np.floor(np.abs(x) + 0.5), x), 0.0)
                return math.copysign(math.floor(abs(x) + 0.5), x) if x != 0.0 else 0.0
            if fn == "Sign":
                return np.sign(x)
            if fn == "Erf_Approx":
                from scipy import special as _scipy_special  # type: ignore[import-untyped]
                return _scipy_special.erf(x)
            if fn == "Erfc_Approx":
                from scipy import special as _scipy_special  # type: ignore[import-untyped]
                return _scipy_special.erfc(x)
            return None

        return None

    try:
        out = _eval_vec(expr, scope_node, None, doc.functions)
    except _VecReturnSignal as sig:
        out = sig.value
    if out is None:
        return None
    if isinstance(out, np.ndarray):
        res_arr = np.asarray(out, dtype=np.float64)
        if res_arr.shape != (vec_len,) or not np.all(np.isfinite(res_arr)):
            return None
        return res_arr
    fval = float(out)
    if not math.isfinite(fval):
        return None
    return np.full(vec_len, fval, dtype=np.float64)


import ast as _py_ast

_FAST_SCALAR_CACHE: dict[tuple[Any, ...], tuple[weakref.ref[Any] | None, tuple[weakref.ref[Any], ...], tuple[Any, tuple[str, ...]] | None, Any | None]] = {}
_FAST_VEC_CACHE: dict[tuple[Any, ...], tuple[weakref.ref[Any] | None, tuple[weakref.ref[Any], ...], tuple[Any, tuple[str, ...]] | None, Any | None]] = {}
_FAST_VEC_META_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}
_FAST_CACHE_MAX = 16384
_EMPTY_DOC_FUNCTIONS: dict[str, Any] = {}


def clear_fast_expr_caches() -> None:
    """Clear bounded module-level fast expression caches at session boundaries."""
    _FAST_SCALAR_CACHE.clear()
    _FAST_VEC_CACHE.clear()
    _FAST_VEC_META_CACHE.clear()


def _fast_fns_cache_key(fns: Mapping[str, Any] | None) -> tuple[Any, ...]:
    if not fns:
        return ()
    return tuple((k, id(v)) for k, v in fns.items())

_SCALAR_PURE_FUNCS: dict[str, tuple[str, int | None]] = {
    "Abs": ("_abs", 1),
    "Sqrt": ("_sqrt", 1),
    "Exp": ("_exp", 1),
    "Ln": ("_log", 1),
    "Log": ("_log10", 1),
    "Log10": ("_log10", 1),
    "Sin": ("_sin", 1),
    "Cos": ("_cos", 1),
    "Tan": ("_tan", 1),
    "ArcSin": ("_asin", 1),
    "ArcCos": ("_acos", 1),
    "ArcTan": ("_atan", 1),
    "Sinh": ("_sinh", 1),
    "Cosh": ("_cosh", 1),
    "Tanh": ("_tanh", 1),
    "Floor": ("_floor", 1),
    "Ceil": ("_ceil", 1),
    "Round": ("_round", 1),
    "Min": ("_min", None),
    "Max": ("_max", None),
    "Pow": ("_pow", 2),
    "Mod": ("_mod", 2),
    "ArcTan2": ("_atan2", 2),
    "Atan2": ("_atan2", 2),
    "Sign": ("_sign", 1),
}

_VEC_PURE_FUNCS: dict[str, tuple[str, int | None]] = {
    "Abs": ("_np_abs", 1),
    "Sqrt": ("_np_sqrt", 1),
    "Exp": ("_np_exp", 1),
    "Ln": ("_np_log", 1),
    "Log": ("_np_log10", 1),
    "Log10": ("_np_log10", 1),
    "Sin": ("_np_sin", 1),
    "Cos": ("_np_cos", 1),
    "Tan": ("_np_tan", 1),
    "ArcSin": ("_np_arcsin", 1),
    "ArcCos": ("_np_arccos", 1),
    "ArcTan": ("_np_arctan", 1),
    "Sinh": ("_np_sinh", 1),
    "Cosh": ("_np_cosh", 1),
    "Tanh": ("_np_tanh", 1),
    "Floor": ("_np_floor", 1),
    "Ceil": ("_np_ceil", 1),
    "Round": ("_np_round", 1),
    "Min": ("_np_min", None),
    "Max": ("_np_max", None),
    "Pow": ("_np_pow", 2),
    "Mod": ("_np_mod", 2),
    "ArcTan2": ("_np_atan2", 2),
    "Atan2": ("_np_atan2", 2),
    "Sign": ("_np_sign", 1),
}


def _fast_mod(a: float, b: float) -> float:
    if b == 0.0:
        raise ZeroDivisionError("Mod() divisor cannot be zero")
    return a % b


def _fast_sign(x: float) -> float:
    return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)


def _fast_round(x: float) -> float:
    return math.copysign(math.floor(abs(x) + 0.5), x) if x != 0.0 else 0.0


def _fast_vec_round(x: Any) -> Any:
    import numpy as _np
    if isinstance(x, _np.ndarray):
        return _np.where(x != 0.0, _np.copysign(_np.floor(_np.abs(x) + 0.5), x), 0.0)
    return math.copysign(math.floor(abs(x) + 0.5), x) if x != 0.0 else 0.0


def _fast_vec_min(*args: Any) -> Any:
    import numpy as _np
    out = args[0]
    for a in args[1:]:
        out = _np.minimum(out, a)
    return out


def _fast_vec_max(*args: Any) -> Any:
    import numpy as _np
    out = args[0]
    for a in args[1:]:
        out = _np.maximum(out, a)
    return out


def _fast_vec_bool(cond: Any) -> Any:
    import numpy as _np
    if isinstance(cond, _np.ndarray):
        return _np.where(cond, 1.0, 0.0)
    return 1.0 if cond else 0.0


def _fast_vec_and(*args: Any) -> Any:
    import numpy as _np
    out = _np.asarray(args[0]) != 0.0
    for a in args[1:]:
        out = out & (_np.asarray(a) != 0.0)
    return _np.where(out, 1.0, 0.0) if isinstance(out, _np.ndarray) else (1.0 if out else 0.0)


def _fast_vec_or(*args: Any) -> Any:
    import numpy as _np
    out = _np.asarray(args[0]) != 0.0
    for a in args[1:]:
        out = out | (_np.asarray(a) != 0.0)
    return _np.where(out, 1.0, 0.0) if isinstance(out, _np.ndarray) else (1.0 if out else 0.0)


def _compile_fast_ast(
    expr: ExprNode,
    doc_functions: Mapping[str, UserFunction] | None,
    *,
    vectorized: bool,
) -> tuple[Any, tuple[str, ...]] | None:
    """Compile a pure numeric/UserFunction ExprNode into native Python bytecode via `ast`."""
    fns = doc_functions or {}
    fn_map = _VEC_PURE_FUNCS if vectorized else _SCALAR_PURE_FUNCS
    load = _py_ast.Load()
    store = _py_ast.Store()
    ext_idx_by_name: dict[str, int] = {}
    ext_names: list[str] = []
    ufn_py_name: dict[str, str] = {}
    ufn_defs: list[_py_ast.FunctionDef] = []
    compiling_fns: set[str] = set()
    loc_counter = [0]

    def _fresh(prefix: str = "_v") -> str:
        loc_counter[0] += 1
        return f"{prefix}_{loc_counter[0]}"

    def _get_ext_idx(name: str) -> int:
        idx = ext_idx_by_name.get(name)
        if idx is None:
            idx = len(ext_names)
            ext_names.append(name)
            ext_idx_by_name[name] = idx
        return idx

    def _emit_expr(
        node: ExprNode,
        loc_map: dict[str, str],
        stmts_out: list[_py_ast.stmt],
        used_ext: set[int],
    ) -> _py_ast.expr | None:
        if isinstance(node, LiteralNode):
            val = node.value
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return None
            return _py_ast.Constant(float(val))
        if isinstance(node, ConstantNode):
            return _emit_expr(node.inner, loc_map, stmts_out, used_ext)
        if isinstance(node, VarNode):
            if node.name in loc_map:
                return _py_ast.Name(id=loc_map[node.name], ctx=load)
            idx = _get_ext_idx(node.name)
            used_ext.add(idx)
            return _py_ast.Name(id=f"_e_{idx}", ctx=load)
        if isinstance(node, UnaryOpNode):
            if node.op not in ("+", "-"):
                return None
            sub = _emit_expr(node.operand, loc_map, stmts_out, used_ext)
            if sub is None:
                return None
            return _py_ast.UnaryOp(
                op=_py_ast.UAdd() if node.op == "+" else _py_ast.USub(),
                operand=sub,
            )
        if isinstance(node, BinaryOpNode):
            op = node.op
            lhs = _emit_expr(node.left, loc_map, stmts_out, used_ext)
            if lhs is None:
                return None
            rhs = _emit_expr(node.right, loc_map, stmts_out, used_ext)
            if rhs is None:
                return None
            if op == "+":
                return _py_ast.BinOp(left=lhs, op=_py_ast.Add(), right=rhs)
            if op == "-":
                return _py_ast.BinOp(left=lhs, op=_py_ast.Sub(), right=rhs)
            if op == "*":
                return _py_ast.BinOp(left=lhs, op=_py_ast.Mult(), right=rhs)
            if op == "/":
                return _py_ast.BinOp(left=lhs, op=_py_ast.Div(), right=rhs)
            if op == "^":
                if vectorized:
                    return _py_ast.Call(
                        func=_py_ast.Name(id="_np_pow", ctx=load),
                        args=[lhs, rhs],
                        keywords=[],
                    )
                return _py_ast.Call(
                    func=_py_ast.Name(id="_pow", ctx=load),
                    args=[lhs, rhs],
                    keywords=[],
                )
            if op == "%":
                if vectorized:
                    return _py_ast.Call(
                        func=_py_ast.Name(id="_np_mod", ctx=load),
                        args=[lhs, rhs],
                        keywords=[],
                    )
                return _py_ast.Call(
                    func=_py_ast.Name(id="_mod", ctx=load),
                    args=[lhs, rhs],
                    keywords=[],
                )
            cmp_map = {
                "<": _py_ast.Lt(),
                "<=": _py_ast.LtE(),
                ">": _py_ast.Gt(),
                ">=": _py_ast.GtE(),
                "==": _py_ast.Eq(),
                "!=": _py_ast.NotEq(),
            }
            if op in cmp_map:
                cmp_node = _py_ast.Compare(left=lhs, ops=[cmp_map[op]], comparators=[rhs])
                if vectorized:
                    return _py_ast.Call(
                        func=_py_ast.Name(id="_vbool", ctx=load),
                        args=[cmp_node],
                        keywords=[],
                    )
                return _py_ast.IfExp(
                    test=cmp_node,
                    body=_py_ast.Constant(1.0),
                    orelse=_py_ast.Constant(0.0),
                )
            return None
        if isinstance(node, CallNode):
            fn = node.func
            if fn in fns:
                ufn = fns[fn]
                if len(node.args) != len(ufn.params):
                    return None
                py_fn = ufn_py_name.get(fn)
                if py_fn is None:
                    if fn in compiling_fns:
                        return None
                    compiling_fns.add(fn)
                    py_fn = _fresh(f"_ufn_{len(ufn_defs)}")
                    ufn_loc: dict[str, str] = {}
                    py_params: list[_py_ast.arg] = []
                    for pname in ufn.params:
                        ploc = _fresh("_arg")
                        ufn_loc[pname] = ploc
                        py_params.append(_py_ast.arg(arg=ploc))
                    py_params.append(_py_ast.arg(arg="_ext"))
                    fn_stmts: list[_py_ast.stmt] = []
                    fn_used_ext: set[int] = set()
                    if isinstance(ufn.body, BlockExprNode):
                        if not _emit_block_stmts(ufn.body, ufn_loc, fn_stmts, fn_used_ext, is_fn_body=True):
                            compiling_fns.discard(fn)
                            return None
                    else:
                        body_e = _emit_expr(ufn.body, ufn_loc, fn_stmts, fn_used_ext)
                        if body_e is None:
                            compiling_fns.discard(fn)
                            return None
                        fn_stmts.append(_py_ast.Return(value=body_e))
                    preamble: list[_py_ast.stmt] = [
                        _py_ast.Assign(
                            targets=[_py_ast.Name(id=f"_e_{ei}", ctx=store)],
                            value=_py_ast.Subscript(
                                value=_py_ast.Name(id="_ext", ctx=load),
                                slice=_py_ast.Constant(ei),
                                ctx=load,
                            ),
                        )
                        for ei in sorted(fn_used_ext)
                    ]
                    ufn_defs.append(
                        _py_ast.FunctionDef(
                            name=py_fn,
                            args=_py_ast.arguments(
                                posonlyargs=[], args=py_params, kwonlyargs=[], kw_defaults=[], defaults=[]
                            ),
                            body=preamble + fn_stmts,
                            decorator_list=[],
                        )
                    )
                    ufn_py_name[fn] = py_fn
                    compiling_fns.discard(fn)
                c_args: list[_py_ast.expr] = []
                for a in node.args:
                    ae = _emit_expr(a, loc_map, stmts_out, used_ext)
                    if ae is None:
                        return None
                    c_args.append(ae)
                c_args.append(_py_ast.Name(id="_ext", ctx=load))
                return _py_ast.Call(func=_py_ast.Name(id=py_fn, ctx=load), args=c_args, keywords=[])
            if fn == "If":
                if len(node.args) != 3:
                    return None
                c_e = _emit_expr(node.args[0], loc_map, stmts_out, used_ext)
                t_e = _emit_expr(node.args[1], loc_map, stmts_out, used_ext)
                e_e = _emit_expr(node.args[2], loc_map, stmts_out, used_ext)
                if c_e is None or t_e is None or e_e is None:
                    return None
                cmp_nz = _py_ast.Compare(left=c_e, ops=[_py_ast.NotEq()], comparators=[_py_ast.Constant(0.0)])
                if vectorized:
                    return _py_ast.Call(
                        func=_py_ast.Name(id="_np_where", ctx=load),
                        args=[cmp_nz, t_e, e_e],
                        keywords=[],
                    )
                return _py_ast.IfExp(
                    test=cmp_nz,
                    body=t_e,
                    orelse=e_e,
                )
            if fn in ("And", "Or"):
                if not node.args:
                    return None
                args_e = [_emit_expr(a, loc_map, stmts_out, used_ext) for a in node.args]
                if any(a is None for a in args_e):
                    return None
                if vectorized:
                    return _py_ast.Call(
                        func=_py_ast.Name(id="_np_and" if fn == "And" else "_np_or", ctx=load),
                        args=args_e,  # type: ignore[arg-type]
                        keywords=[],
                    )
                b_op: _py_ast.boolop = _py_ast.And() if fn == "And" else _py_ast.Or()
                cmps = [
                    _py_ast.Compare(left=a, ops=[_py_ast.NotEq()], comparators=[_py_ast.Constant(0.0)])
                    for a in args_e if a is not None
                ]
                return _py_ast.IfExp(
                    test=_py_ast.BoolOp(op=b_op, values=cmps),
                    body=_py_ast.Constant(1.0),
                    orelse=_py_ast.Constant(0.0),
                )
            if fn == "Not":
                if len(node.args) != 1:
                    return None
                ae = _emit_expr(node.args[0], loc_map, stmts_out, used_ext)
                if ae is None:
                    return None
                cmp_z = _py_ast.Compare(left=ae, ops=[_py_ast.Eq()], comparators=[_py_ast.Constant(0.0)])
                if vectorized:
                    return _py_ast.Call(
                        func=_py_ast.Name(id="_vbool", ctx=load),
                        args=[cmp_z],
                        keywords=[],
                    )
                return _py_ast.IfExp(test=cmp_z, body=_py_ast.Constant(1.0), orelse=_py_ast.Constant(0.0))
            spec = fn_map.get(fn)
            if spec is None:
                return None
            py_helper, expected_n = spec
            if expected_n is not None and len(node.args) != expected_n:
                return None
            if expected_n is None and not node.args:
                return None
            c_args2: list[_py_ast.expr] = []
            for a in node.args:
                ae = _emit_expr(a, loc_map, stmts_out, used_ext)
                if ae is None:
                    return None
                c_args2.append(ae)
            return _py_ast.Call(func=_py_ast.Name(id=py_helper, ctx=load), args=c_args2, keywords=[])
        if isinstance(node, BlockExprNode):
            if node.local_functions or not node.stmts:
                return None
            res_var = _fresh("_blk")
            blk_loc = dict(loc_map)
            for idx_st, st in enumerate(node.stmts):
                is_last = idx_st == len(node.stmts) - 1
                if isinstance(st, DefStmt):
                    for dname, init_e in st.declarations:
                        if init_e is None:
                            return None
                        dv = _emit_expr(init_e, blk_loc, stmts_out, used_ext)
                        if dv is None:
                            return None
                        ploc = _fresh("_loc")
                        blk_loc[dname] = ploc
                        stmts_out.append(_py_ast.Assign(targets=[_py_ast.Name(id=ploc, ctx=store)], value=dv))
                        if is_last:
                            stmts_out.append(
                                _py_ast.Assign(
                                    targets=[_py_ast.Name(id=res_var, ctx=store)],
                                    value=_py_ast.Name(id=ploc, ctx=load),
                                )
                            )
                elif isinstance(st, AssignNode):
                    if st.op != "=" or st.name not in blk_loc:
                        return None
                    rv = _emit_expr(st.value, blk_loc, stmts_out, used_ext)
                    if rv is None:
                        return None
                    stmts_out.append(_py_ast.Assign(targets=[_py_ast.Name(id=blk_loc[st.name], ctx=store)], value=rv))
                    if is_last:
                        stmts_out.append(
                            _py_ast.Assign(
                                targets=[_py_ast.Name(id=res_var, ctx=store)],
                                value=_py_ast.Name(id=blk_loc[st.name], ctx=load),
                            )
                        )
                elif isinstance(st, ReturnStmt):
                    if not is_last:
                        return None
                    rv = _emit_expr(st.value, blk_loc, stmts_out, used_ext) if st.value is not None else _py_ast.Constant(0.0)
                    if rv is None:
                        return None
                    stmts_out.append(_py_ast.Assign(targets=[_py_ast.Name(id=res_var, ctx=store)], value=rv))
                else:
                    ev = _emit_expr(st, blk_loc, stmts_out, used_ext)
                    if ev is None:
                        return None
                    if is_last:
                        stmts_out.append(_py_ast.Assign(targets=[_py_ast.Name(id=res_var, ctx=store)], value=ev))
                    else:
                        stmts_out.append(_py_ast.Expr(value=ev))
            return _py_ast.Name(id=res_var, ctx=load)
        return None

    def _emit_block_stmts(
        blk: BlockExprNode,
        loc_map: dict[str, str],
        stmts_out: list[_py_ast.stmt],
        used_ext: set[int],
        *,
        is_fn_body: bool,
    ) -> bool:
        if blk.local_functions or not blk.stmts:
            return False
        blk_loc = dict(loc_map)
        for idx_st, st in enumerate(blk.stmts):
            is_last = idx_st == len(blk.stmts) - 1
            if isinstance(st, DefStmt):
                for dname, init_e in st.declarations:
                    if init_e is None:
                        return False
                    dv = _emit_expr(init_e, blk_loc, stmts_out, used_ext)
                    if dv is None:
                        return False
                    ploc = _fresh("_loc")
                    blk_loc[dname] = ploc
                    stmts_out.append(_py_ast.Assign(targets=[_py_ast.Name(id=ploc, ctx=store)], value=dv))
                    if is_last and is_fn_body:
                        stmts_out.append(_py_ast.Return(value=_py_ast.Name(id=ploc, ctx=load)))
            elif isinstance(st, AssignNode):
                if st.op != "=" or st.name not in blk_loc:
                    return False
                rv = _emit_expr(st.value, blk_loc, stmts_out, used_ext)
                if rv is None:
                    return False
                stmts_out.append(_py_ast.Assign(targets=[_py_ast.Name(id=blk_loc[st.name], ctx=store)], value=rv))
                if is_last and is_fn_body:
                    stmts_out.append(_py_ast.Return(value=_py_ast.Name(id=blk_loc[st.name], ctx=load)))
            elif isinstance(st, ReturnStmt):
                if not is_fn_body:
                    return False
                rv = _emit_expr(st.value, blk_loc, stmts_out, used_ext) if st.value is not None else _py_ast.Constant(0.0)
                if rv is None:
                    return False
                stmts_out.append(_py_ast.Return(value=rv))
            else:
                ev = _emit_expr(st, blk_loc, stmts_out, used_ext)
                if ev is None:
                    return False
                if is_last and is_fn_body:
                    stmts_out.append(_py_ast.Return(value=ev))
                else:
                    stmts_out.append(_py_ast.Expr(value=ev))
        return True

    entry_stmts: list[_py_ast.stmt] = []
    entry_used_ext: set[int] = set()
    if isinstance(expr, BlockExprNode):
        if not _emit_block_stmts(expr, {}, entry_stmts, entry_used_ext, is_fn_body=True):
            return None
    else:
        entry_expr = _emit_expr(expr, {}, entry_stmts, entry_used_ext)
        if entry_expr is None:
            return None
        entry_stmts.append(_py_ast.Return(value=entry_expr))

    entry_preamble: list[_py_ast.stmt] = [
        _py_ast.Assign(
            targets=[_py_ast.Name(id=f"_e_{ei}", ctx=store)],
            value=_py_ast.Subscript(
                value=_py_ast.Name(id="_ext", ctx=load),
                slice=_py_ast.Constant(ei),
                ctx=load,
            ),
        )
        for ei in sorted(entry_used_ext)
    ]
    entry_def = _py_ast.FunctionDef(
        name="_entry",
        args=_py_ast.arguments(
            posonlyargs=[], args=[_py_ast.arg(arg="_ext")], kwonlyargs=[], kw_defaults=[], defaults=[]
        ),
        body=entry_preamble + entry_stmts,
        decorator_list=[],
    )
    mod = _py_ast.Module(body=ufn_defs + [entry_def], type_ignores=[])
    _py_ast.fix_missing_locations(mod)
    code_obj = compile(mod, "<newtopas_fast_expr>", "exec")
    ns: dict[str, Any]
    if vectorized:
        import numpy as _np
        ns = {
            "_np_abs": _np.abs,
            "_np_sqrt": _np.sqrt,
            "_np_exp": _np.exp,
            "_np_log": _np.log,
            "_np_log10": _np.log10,
            "_np_sin": _np.sin,
            "_np_cos": _np.cos,
            "_np_tan": _np.tan,
            "_np_arcsin": _np.arcsin,
            "_np_arccos": _np.arccos,
            "_np_arctan": _np.arctan,
            "_np_sinh": _np.sinh,
            "_np_cosh": _np.cosh,
            "_np_tanh": _np.tanh,
            "_np_floor": _np.floor,
            "_np_ceil": _np.ceil,
            "_np_round": _fast_vec_round,
            "_np_min": _fast_vec_min,
            "_np_max": _fast_vec_max,
            "_np_pow": _np.power,
            "_np_mod": _np.mod,
            "_np_atan2": _np.arctan2,
            "_np_sign": _np.sign,
            "_np_where": _np.where,
            "_np_and": _fast_vec_and,
            "_np_or": _fast_vec_or,
            "_vbool": _fast_vec_bool,
        }
    else:
        ns = {
            "_abs": abs,
            "_sqrt": math.sqrt,
            "_exp": math.exp,
            "_log": math.log,
            "_log10": math.log10,
            "_sin": math.sin,
            "_cos": math.cos,
            "_tan": math.tan,
            "_asin": math.asin,
            "_acos": math.acos,
            "_atan": math.atan,
            "_sinh": math.sinh,
            "_cosh": math.cosh,
            "_tanh": math.tanh,
            "_floor": math.floor,
            "_ceil": math.ceil,
            "_round": _fast_round,
            "_min": min,
            "_max": max,
            "_pow": math.pow,
            "_mod": _fast_mod,
            "_atan2": math.atan2,
            "_sign": _fast_sign,
        }
    exec(code_obj, ns)
    return ns["_entry"], tuple(ext_names)


def _fn_weakrefs(fns: Mapping[str, Any]) -> tuple[weakref.ref[Any], ...]:
    if not fns:
        return ()
    refs: list[weakref.ref[Any]] = []
    for v in fns.values():
        try:
            refs.append(weakref.ref(v))
        except TypeError:
            pass
    return tuple(refs)


def _store_fast_compiled(
    cache: dict[tuple[Any, ...], tuple[weakref.ref[Any] | None, tuple[weakref.ref[Any], ...], tuple[Any, tuple[str, ...]] | None, ExprNode | None]],
    key: tuple[Any, ...],
    expr: ExprNode,
    fns: Mapping[str, Any],
    res: tuple[Any, tuple[str, ...]] | None,
) -> None:
    if len(cache) >= _FAST_CACHE_MAX:
        cache.pop(next(iter(cache)), None)
    try:
        expr_ref: weakref.ref[Any] | None = weakref.ref(expr)
        weakref.finalize(expr, cache.pop, key, None)
        expr_strong: ExprNode | None = None
    except TypeError:
        expr_ref = None
        expr_strong = expr
    cache[key] = (expr_ref, _fn_weakrefs(fns), res, expr_strong)


def compile_fast_scalar_eval(
    expr: ExprNode,
    doc_functions: Mapping[str, UserFunction] | None,
) -> tuple[Any, tuple[str, ...]] | None:
    fns = doc_functions if doc_functions else _EMPTY_DOC_FUNCTIONS
    key = (id(expr), _fast_fns_cache_key(fns))
    entry = _FAST_SCALAR_CACHE.get(key)
    if entry is not None and (entry[0]() if entry[0] is not None else entry[3]) is expr:
        return entry[2]
    res = _compile_fast_ast(expr, fns, vectorized=False)
    _store_fast_compiled(_FAST_SCALAR_CACHE, key, expr, fns, res)
    return res


def compile_fast_vec_eval(
    expr: ExprNode,
    doc_functions: Mapping[str, UserFunction] | None,
) -> tuple[Any, tuple[str, ...]] | None:
    fns = doc_functions if doc_functions else _EMPTY_DOC_FUNCTIONS
    key = (id(expr), _fast_fns_cache_key(fns))
    entry = _FAST_VEC_CACHE.get(key)
    if entry is not None and (entry[0]() if entry[0] is not None else entry[3]) is expr:
        return entry[2]
    res = _compile_fast_ast(expr, fns, vectorized=True)
    _store_fast_compiled(_FAST_VEC_CACHE, key, expr, fns, res)
    return res


def _try_eval_fast_vec(
    expr: ExprNode,
    doc: Any,
    cur_scope: Any,
    arr_map: dict[str, Any],
    scalar_res_f: dict[str, float],
    volatile_reserved: frozenset[str],
    get_scalar_ctx: Any,
    has_deps_fn: bool,
    arr_keys: frozenset[str],
    *,
    state: Mapping[Any, Any] | None = None,
    pdef_memo: dict[tuple[int, int], Any] | None = None,
    seen_pids: frozenset[int] = frozenset(),
) -> Any | None:
    raw_fns = getattr(doc, "functions", None)
    fns = raw_fns if raw_fns else _EMPTY_DOC_FUNCTIONS
    key = (id(expr), _fast_fns_cache_key(fns))
    entry = _FAST_VEC_CACHE.get(key)
    if entry is not None and (entry[0]() if entry[0] is not None else entry[3]) is expr:
        compiled = entry[2]
    else:
        compiled = _compile_fast_ast(expr, fns, vectorized=True)
        _store_fast_compiled(_FAST_VEC_CACHE, key, expr, fns, compiled)
    if compiled is None:
        return None
    fn, ext_names = compiled
    ext_vals: list[Any] = []
    sctx: EvalContext | None = None
    if pdef_memo is None:
        pdef_memo = {}
    globals_by_name = doc.params.globals_by_name
    non_arr_volatile = volatile_reserved - arr_keys - scalar_res_f.keys()
    meta_cache = getattr(doc, "_fast_vec_meta_cache", None)
    if meta_cache is None:
        meta_cache = {}
        try:
            setattr(doc, "_fast_vec_meta_cache", meta_cache)
        except Exception:
            meta_cache = None
    meta_key = (id(expr), id(cur_scope), arr_keys, frozenset(scalar_res_f.keys()), _fast_fns_cache_key(fns))
    meta_entry = meta_cache.get(meta_key) if meta_cache is not None else None
    if meta_entry is not None and meta_entry[0] is expr and meta_entry[1] is cur_scope:
        resolved_specs = meta_entry[2]
    else:
        specs_tmp: list[tuple[int, Any, Any, Any, Any]] = []
        ok_meta = True
        for nm in ext_names:
            if nm in arr_map:
                specs_tmp.append((0, nm, None, None, None))
            elif nm in scalar_res_f:
                specs_tmp.append((1, nm, None, None, None))
            elif nm in volatile_reserved:
                ok_meta = False
                break
            else:
                pdef = doc._lookup_param_in_scope(nm, cur_scope)
                if pdef is None:
                    specs_tmp.append((2, nm, None, None, None))
                elif pdef.expr is None:
                    specs_tmp.append((3, nm, pdef, not pdef.is_local or nm not in globals_by_name, None))
                else:
                    pdef_sc = pdef.owner_node or pdef.scope_node or cur_scope
                    if has_deps_fn:
                        v_deps, has_imp = doc.collect_expr_volatile_deps(pdef.expr, pdef_sc)
                        if has_imp or (v_deps & non_arr_volatile):
                            ok_meta = False
                            break
                        is_arr_dep = bool(v_deps & arr_keys)
                    else:
                        r_deps = pdef.expr.referenced_vars(fns)
                        if r_deps & non_arr_volatile:
                            ok_meta = False
                            break
                        is_arr_dep = bool(r_deps & arr_keys)
                    specs_tmp.append((4 if is_arr_dep else 5, nm, pdef, not pdef.is_local or nm not in globals_by_name, pdef_sc))
        if not ok_meta:
            return None
        resolved_specs = tuple(specs_tmp)
        if meta_cache is not None:
            if len(meta_cache) >= _FAST_CACHE_MAX:
                meta_cache.clear()
            meta_cache[meta_key] = (expr, cur_scope, resolved_specs)

    for kind_m, nm, pdef, allow_st, pdef_sc in resolved_specs:
        if kind_m == 0:
            ext_vals.append(arr_map[nm])
        elif kind_m == 1:
            if nm not in scalar_res_f:
                return None
            ext_vals.append(scalar_res_f[nm])
        elif kind_m == 2:
            if state is not None and nm in state:
                sv = state[nm]
                if isinstance(sv, bool) or not isinstance(sv, (int, float)):
                    return None
                fv = float(sv)
                if not math.isfinite(fv):
                    return None
                ext_vals.append(fv)
            else:
                return None
        elif kind_m == 3:
            if state is not None and pdef.id in state:
                sv = state[pdef.id]
                if isinstance(sv, bool) or not isinstance(sv, (int, float)):
                    return None
                fv = float(sv)
                if not math.isfinite(fv):
                    return None
                ext_vals.append(fv)
            elif state is not None and nm in state and allow_st:
                sv = state[nm]
                if isinstance(sv, bool) or not isinstance(sv, (int, float)):
                    return None
                fv = float(sv)
                if not math.isfinite(fv):
                    return None
                ext_vals.append(fv)
            else:
                fv = float(pdef.initial_value)
                if not math.isfinite(fv):
                    return None
                ext_vals.append(fv)
        elif kind_m == 4:
            if state is not None and pdef.id in state:
                sv = state[pdef.id]
                if isinstance(sv, bool) or not isinstance(sv, (int, float)):
                    return None
                fv = float(sv)
                if not math.isfinite(fv):
                    return None
                ext_vals.append(fv)
            elif state is not None and nm in state and allow_st:
                sv = state[nm]
                if isinstance(sv, bool) or not isinstance(sv, (int, float)):
                    return None
                fv = float(sv)
                if not math.isfinite(fv):
                    return None
                ext_vals.append(fv)
            elif pdef.id in seen_pids:
                return None
            else:
                mkey = (pdef.id, id(pdef_sc))
                if mkey in pdef_memo:
                    ext_vals.append(pdef_memo[mkey])
                else:
                    sub_v = _try_eval_fast_vec(
                        pdef.expr,
                        doc,
                        pdef_sc,
                        arr_map,
                        scalar_res_f,
                        volatile_reserved,
                        get_scalar_ctx,
                        has_deps_fn,
                        arr_keys,
                        state=state,
                        pdef_memo=pdef_memo,
                        seen_pids=seen_pids | {pdef.id},
                    )
                    if sub_v is None:
                        return None
                    pdef_memo[mkey] = sub_v
                    ext_vals.append(sub_v)
        else:  # kind_m == 5
            if state is not None and pdef.id in state:
                sv = state[pdef.id]
                if isinstance(sv, bool) or not isinstance(sv, (int, float)):
                    return None
                fv = float(sv)
                if not math.isfinite(fv):
                    return None
                ext_vals.append(fv)
            elif state is not None and nm in state and allow_st:
                sv = state[nm]
                if isinstance(sv, bool) or not isinstance(sv, (int, float)):
                    return None
                fv = float(sv)
                if not math.isfinite(fv):
                    return None
                ext_vals.append(fv)
            else:
                if sctx is None:
                    sctx = get_scalar_ctx(cur_scope)
                v = sctx.lookup_var(nm, expr.source_file, expr.source_line)
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    return None
                fv = float(v)
                if not math.isfinite(fv):
                    return None
                ext_vals.append(fv)
    try:
        import numpy as _np
        with _np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            res_v = fn(tuple(ext_vals))
        if isinstance(res_v, _np.ndarray):
            if not _np.all(_np.isfinite(res_v)):
                return None
        elif not math.isfinite(float(res_v)):
            return None
        return res_v
    except Exception:
        return None


__all__ = [
    "BUILTIN_FUNCS",
    "BinaryOpNode",
    "BlockExprNode",
    "CallNode",
    "ConstantNode",
    "DefStmt",
    "EvalContext",
    "ExprEvalError",
    "ExprNode",
    "ExprParser",
    "ExprValue",
    "IfBlockStmt",
    "LiteralNode",
    "LocalFnStmt",
    "MAX_CALL_DEPTH",
    "MAX_LOOP_ITERS",
    "RESERVED_PARAM_NAMES",
    "ReturnStmt",
    "ScopedExprNode",
    "UnaryOpNode",
    "UserFunction",
    "VarNode",
    "parse_cas_expr",
]
