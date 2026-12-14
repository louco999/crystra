"""Background models (Chebyshev, One_on_X, Bkg_Diffuse, Bkg_Straight_Line, user_y, fit_obj)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from crystra.crystal import io_formats
from crystra.inp.ast_nodes import (
    AstNode,
    BinaryOpNode,
    BkgNode,
    CallNode,
    DirectiveNode,
    ExprNode,
    FitObjNode,
    InpDocument,
    LamNode,
    ParamDef,
    VarNode,
    XddNode,
)
from crystra.inp.expr import ExprEvalError, eval_expr_vectorized
from crystra.physics.emission import EmissionProfile


def _eval_param_safe(
    param: ParamDef,
    doc: InpDocument,
    *,
    scope_node: AstNode | None,
    state: Mapping[str, Any] | None = None,
    extra_reserved: Mapping[str, float] | None = None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
) -> float:
    if (
        state is not None
        and param.name in state
        and (not param.is_local or param.name not in doc.params.globals_by_name)
    ):
        return float(state[param.name])
    if param.expr is not None:
        return _eval_expr_safe(
            param.expr,
            doc,
            scope_node=param.owner_node or param.scope_node or scope_node,
            state=state,
            extra_reserved=extra_reserved,
            callbacks=callbacks,
        )
    return float(param.initial_value)


def _eval_expr_safe(
    expr: ExprNode,
    doc: InpDocument,
    *,
    scope_node: AstNode | None,
    state: Mapping[str, Any] | None = None,
    extra_reserved: Mapping[str, float] | None = None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    eval_cache: dict[int, float] | None = None,
    shared_eval_cache: bool = False,
) -> float:
    eval_state = dict(state) if state is not None else {}
    if extra_reserved:
        for k, v in extra_reserved.items():
            eval_state[k] = float(v)

    ctx = doc.make_eval_context(
        scope_node=scope_node,
        state=eval_state,
        eval_cache=eval_cache,
        shared_eval_cache=shared_eval_cache,
    )
    if extra_reserved:
        for k, v in extra_reserved.items():
            ctx.reserved[k] = float(v)
    if callbacks:
        ctx.callbacks.update(callbacks)

    base_get_attr = ctx.get_attr

    def _wrapped_get_attr(*args: Any) -> Any:
        if args and isinstance(args[0], str):
            key = args[0]
            if extra_reserved and key in extra_reserved:
                return float(extra_reserved[key])
            if key in eval_state:
                val = base_get_attr(*args)
                if val == 0.0 and key in eval_state:
                    return float(eval_state[key])
                return val
        return base_get_attr(*args)

    ctx.get_attr = _wrapped_get_attr
    return float(expr.eval_float(ctx))


def _expr_uses_x(expr: ExprNode | None) -> bool:
    if expr is None:
        return False
    if isinstance(expr, VarNode):
        return expr.name in ("X", "Th", "Xo", "2Th")
    if isinstance(expr, CallNode):
        return any(_expr_uses_x(a) for a in expr.args)
    for attr in ("left", "right", "operand", "cond", "true_expr", "false_expr", "expr"):
        child = getattr(expr, attr, None)
        if isinstance(child, ExprNode) and _expr_uses_x(child):
            return True
    args = getattr(expr, "args", None)
    if isinstance(args, (list, tuple)):
        return any(_expr_uses_x(a) for a in args if isinstance(a, ExprNode))
    return False


def _resolve_lam_from_xdd(
    doc: InpDocument,
    xdd_node: AstNode | None,
    state: Mapping[str, Any] | None = None,
) -> float:
    if state is not None and "Lam" in state:
        return float(state["Lam"])
    nodes: list[AstNode] = []
    if xdd_node is not None:
        nodes.append(xdd_node)
        for ch in xdd_node.children:
            if isinstance(ch, FitObjNode):
                nodes.append(ch)
    if doc.root is not xdd_node:
        nodes.append(doc.root)
    for node in nodes:
        for ch in node.children:
            if isinstance(ch, LamNode):
                try:
                    eff = EmissionProfile.from_lam_node(
                        ch,
                        doc,
                        xdd_node=xdd_node if isinstance(xdd_node, XddNode) else None,
                        state=dict(state) if state is not None else None,
                    ).effective_wavelength()
                    if math.isfinite(eff) and eff > 0.0:
                        return float(eff)
                except Exception:
                    pass
                if ch.lines:
                    lo_item = ch.lines[0].get("lo")
                    if isinstance(lo_item, ParamDef):
                        return _eval_param_safe(lo_item, doc, scope_node=ch, state=state)
                    if isinstance(lo_item, (int, float)):
                        return float(lo_item)
    return 1.540596


# ---------------------------------------------------------------------------
# Chebyshev & Analytical Background Functions
# ---------------------------------------------------------------------------


_CHEB_BASIS_CACHE: OrderedDict[tuple[int, float, float, float, float, float, int], tuple[np.ndarray, np.ndarray]] = OrderedDict()


def evaluate_chebyshev_bkg(
    x: np.ndarray | Sequence[float] | float,
    coeffs: Sequence[float] | np.ndarray,
    *,
    x_min: float | None = None,
    x_max: float | None = None,
) -> np.ndarray:
    """Evaluate Chebyshev background ``sum_k c_k T_k(u)`` with ``u = (2*x - (hi+lo))/(hi-lo)``.

    An empty ``coeffs`` sequence returns zeros matching ``x``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    c_arr = np.asarray(coeffs, dtype=np.float64)
    if c_arr.size == 0:
        return np.zeros_like(x_arr, dtype=np.float64)
    if x_arr.size == 0:
        return np.empty_like(x_arr, dtype=np.float64)

    lo = float(np.min(x_arr)) if x_min is None else float(x_min)
    hi = float(np.max(x_arr)) if x_max is None else float(x_max)
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise ValueError(f"Chebyshev domain bounds must be finite (got x_min={lo}, x_max={hi}).")

    if x_arr.ndim == 1 and x_arr.size >= 32 and 1 <= c_arr.size <= 64:
        n_c = int(c_arr.size)
        ckey = (x_arr.size, float(x_arr[0]), float(x_arr[x_arr.size // 2]), float(x_arr[-1]), lo, hi, n_c)
        hit = _CHEB_BASIS_CACHE.get(ckey)
        if hit is not None and np.array_equal(hit[0], x_arr):
            _CHEB_BASIS_CACHE.move_to_end(ckey)
            return hit[1] @ c_arr
        if hi == lo:
            u = np.zeros_like(x_arr, dtype=np.float64)
        else:
            u = (2.0 * x_arr - (hi + lo)) / (hi - lo)
        v_mat = np.ascontiguousarray(np.polynomial.chebyshev.chebvander(u, n_c - 1), dtype=np.float64)
        if len(_CHEB_BASIS_CACHE) >= 64:
            _CHEB_BASIS_CACHE.popitem(last=False)
        _CHEB_BASIS_CACHE[ckey] = (x_arr.copy(), v_mat)
        return v_mat @ c_arr

    if hi == lo:
        u = np.zeros_like(x_arr, dtype=np.float64)
    else:
        u = (2.0 * x_arr - (hi + lo)) / (hi - lo)
    val = np.polynomial.chebyshev.chebval(u, c_arr)
    return np.asarray(val, dtype=np.float64).reshape(x_arr.shape)


def evaluate_one_on_x(
    x: np.ndarray | Sequence[float] | float,
    coeff: float,
) -> np.ndarray:
    """Evaluate ``One_on_X`` air-scattering background ``coeff / x``."""
    x_arr = np.asarray(x, dtype=np.float64)
    if np.any(x_arr == 0.0):
        raise ValueError("One_on_X background cannot be evaluated at x == 0.")
    return float(coeff) / x_arr


def evaluate_bkg_diffuse(
    x: np.ndarray | Sequence[float] | float,
    b: float,
    bb: float,
    lam_a: float = 1.540596,
) -> np.ndarray:
    """Evaluate Debye diffuse background ``b * sin(bb * Q) / Q`` where ``Q = 4*pi*sin(x/2)/lam``."""
    lam = float(lam_a)
    if not math.isfinite(lam) or lam <= 0.0:
        raise ValueError(f"lam_a must be finite and > 0 (got {lam_a!r}).")
    x_arr = np.asarray(x, dtype=np.float64)
    q = 4.0 * math.pi * np.sin(np.radians(0.5 * x_arr)) / lam
    b_val = float(b)
    bb_val = float(bb)
    out = np.empty_like(x_arr, dtype=np.float64)
    small = np.abs(q) < 1e-12
    out[small] = b_val * bb_val
    out[~small] = b_val * np.sin(bb_val * q[~small]) / q[~small]
    return out


def evaluate_bkg_straight_line(
    x: np.ndarray | Sequence[float] | float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    clamp_segment: bool = True,
) -> np.ndarray:
    """Evaluate a linear background segment between ``(x1, y1)`` and ``(x2, y2)``."""
    x1_f, y1_f, x2_f, y2_f = float(x1), float(y1), float(x2), float(y2)
    if x2_f == x1_f:
        raise ValueError(f"Bkg_Straight_Line segment cannot have x1 == x2 ({x1_f}).")
    x_arr = np.asarray(x, dtype=np.float64)
    vals = (x_arr - x1_f) * ((y2_f - y1_f) / (x2_f - x1_f)) + y1_f
    if not clamp_segment:
        return vals
    lo = min(x1_f, x2_f)
    hi = max(x1_f, x2_f)
    return np.where((x_arr >= lo) & (x_arr <= hi), vals, 0.0)


# ---------------------------------------------------------------------------
# user_y Tabulated Curves
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UserYCurve:
    """Empirical tabulated ``user_y`` intensity curve."""

    name: str
    x: np.ndarray
    y: np.ndarray
    source: str = ""

    def __post_init__(self) -> None:
        x_arr = np.asarray(self.x, dtype=np.float64)
        y_arr = np.asarray(self.y, dtype=np.float64)
        if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.shape != y_arr.shape:
            raise ValueError("UserYCurve x and y must be 1D arrays of equal length.")
        if x_arr.size < 2:
            raise ValueError(f"UserYCurve '{self.name}' must have at least 2 points (got {x_arr.size}).")
        if not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(y_arr)):
            raise ValueError(f"UserYCurve '{self.name}' contains non-finite values.")
        if np.any(np.diff(x_arr) < 0.0):
            order = np.argsort(x_arr)
            x_arr = x_arr[order]
            y_arr = y_arr[order]
        object.__setattr__(self, "x", x_arr)
        object.__setattr__(self, "y", y_arr)


def _strip_inline_comments(text: str) -> str:
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line
        if "'" in line:
            line = line.split("'", 1)[0]
        if "!" in line:
            line = line.split("!", 1)[0]
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _parse_inline_user_y_text(text: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    stripped = _strip_inline_comments(text).strip()
    if not stripped:
        raise ValueError(f"Inline user_y '{name}' block is empty.")

    tokens = stripped.split()
    first_low = tokens[0].lower()
    if first_low == "_x1_dx":
        if len(tokens) > 3:
            # Normalize single-line "_x1_dx x1 dx y0 y1 ..." into two lines for _parse_uxd_text
            uxd_text = f"{tokens[0]} {tokens[1]} {tokens[2]}\n" + " ".join(tokens[3:])
        else:
            uxd_text = stripped
        pat = io_formats._parse_uxd_text(uxd_text, range_idx=None, context=f"user_y '{name}'")
        return pat.x, pat.y
    if first_low.startswith(("_counts", "_2thetacounts", "_start", "_stepsize")):
        pat = io_formats._parse_uxd_text(stripped, range_idx=None, context=f"user_y '{name}'")
        return pat.x, pat.y

    # Try line-by-line 2/3-column XY(E) or flat x0 y0 x1 y1 ... pairs
    rows_x: list[float] = []
    rows_y: list[float] = []
    non_empty_lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(non_empty_lines) >= 2 and all(len(ln.split()) in (2, 3) for ln in non_empty_lines):
        for ln in non_empty_lines:
            parts = ln.split()
            rows_x.append(float(parts[0]))
            rows_y.append(float(parts[1]))
    else:
        nums = [float(tok) for tok in tokens]
        if len(nums) < 4 or len(nums) % 2 != 0:
            raise ValueError(
                f"Inline user_y '{name}' expects '_x1_dx x1 dx y...' or (x, y) pairs (got {len(nums)} tokens)."
            )
        rows_x = nums[0::2]
        rows_y = nums[1::2]

    return np.asarray(rows_x, dtype=np.float64), np.asarray(rows_y, dtype=np.float64)


def load_user_y_data(
    source: str | Path,
    *,
    base_dir: Path | None = None,
    is_inline: bool = False,
    name: str = "user_y",
) -> UserYCurve:
    """Load a ``user_y`` curve from a file path (``.xy``, ``.uxd``, ``_x1_dx``, etc.) or inline text."""
    if is_inline:
        x_arr, y_arr = _parse_inline_user_y_text(str(source), name=name)
        return UserYCurve(name=name, x=x_arr, y=y_arr, source="<inline>")

    path = Path(str(source).strip().strip('"').strip("'"))
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    if not path.is_file():
        raise FileNotFoundError(f"user_y data file not found: {path}")

    # Check if file starts with _x1_dx or UXD headers vs generic xdd
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    first_nonempty = next((ln.strip() for ln in raw_text.splitlines() if ln.strip()), "")
    if first_nonempty.lower().startswith("_x1_dx"):
        pat = io_formats._parse_uxd_text(raw_text, range_idx=None, context=str(path))
    else:
        pat = io_formats.read_xdd(path)
    return UserYCurve(name=name, x=pat.x, y=pat.y, source=str(path))


_USER_Y_INTERP_CACHE: OrderedDict[tuple[Any, ...], tuple[UserYCurve | tuple[np.ndarray, np.ndarray], np.ndarray, np.ndarray]] = OrderedDict()


def evaluate_user_y(
    x_query: np.ndarray | Sequence[float] | float,
    curve: UserYCurve | tuple[np.ndarray, np.ndarray],
    *,
    outside_value: float = 0.0,
) -> np.ndarray:
    """Linearly interpolate ``user_y`` curve inside ``[x_min, x_max]`` and return ``outside_value`` outside."""
    xq = np.asarray(x_query, dtype=np.float64)
    n_q = int(xq.size)
    ckey = (
        id(curve),
        xq.shape,
        float(xq.flat[0]) if n_q > 0 else 0.0,
        float(xq.flat[-1]) if n_q > 0 else 0.0,
        float(outside_value),
    )
    hit = _USER_Y_INTERP_CACHE.get(ckey)
    if hit is not None and hit[0] is curve and np.array_equal(hit[1], xq):
        _USER_Y_INTERP_CACHE.move_to_end(ckey)
        return hit[2].copy()

    if isinstance(curve, UserYCurve):
        cx, cy = curve.x, curve.y
    else:
        cx = np.asarray(curve[0], dtype=np.float64)
        cy = np.asarray(curve[1], dtype=np.float64)
        if np.any(np.diff(cx) < 0.0):
            order = np.argsort(cx)
            cx = cx[order]
            cy = cy[order]

    out = np.interp(xq, cx, cy, left=float(outside_value), right=float(outside_value))
    res = np.asarray(out, dtype=np.float64).reshape(xq.shape)
    _USER_Y_INTERP_CACHE[ckey] = (curve, xq.copy(), res.copy())
    if len(_USER_Y_INTERP_CACHE) > 16:
        _USER_Y_INTERP_CACHE.popitem(last=False)
    return res


# ---------------------------------------------------------------------------
# AST Extraction & Unified Background Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FitObjSpec:
    """AST-extracted ``fit_obj`` specification."""

    name: str | None
    eqn: ExprNode | None
    min_x_op: str | None = None
    min_x_val: float | None = None
    max_x_op: str | None = None
    max_x_val: float | None = None
    fo_transform_x: ParamDef | None = None
    fit_obj_phase: int = 1
    owner_node: AstNode | None = None
    is_phase_level: bool = False
    min_x_expr: ExprNode | None = None
    max_x_expr: ExprNode | None = None


@dataclass(frozen=True)
class UserYContext:
    """Collection of named ``user_y`` curves available in an ``xdd`` scope."""

    curves: dict[str, UserYCurve] = field(default_factory=dict)


@dataclass(frozen=True)
class BkgContext:
    """Complete background specification for an ``xdd`` dataset."""

    chebyshev_coeffs: tuple[float, ...] = ()
    x_min: float | None = None
    x_max: float | None = None
    bkg_expr_nodes: tuple[ParamDef, ...] = ()
    fit_objs: tuple[FitObjSpec, ...] = ()
    gui_add_bkg: int = 1
    lam_a: float = 1.540596
    doc: InpDocument | None = None
    xdd_node: AstNode | None = None
    state: Mapping[str, Any] = field(default_factory=dict)


def _looks_like_inline_user_y(arg_text: str) -> bool:
    stripped = arg_text.strip()
    if "\n" in stripped or "\r" in stripped:
        return True
    low = stripped.lower()
    if low.startswith(("_x1_dx", "_counts", "_2thetacounts", "_start", "_stepsize")):
        return True
    toks = stripped.split()
    if len(toks) >= 2:
        try:
            for tok in toks:
                float(tok)
            return True
        except ValueError:
            return False
    return False


def _collect_user_y_directives(node: AstNode) -> list[DirectiveNode]:
    found: list[DirectiveNode] = []
    for ch in node.children:
        if isinstance(ch, DirectiveNode) and ch.keyword == "user_y":
            found.append(ch)
        elif ch.children:
            found.extend(_collect_user_y_directives(ch))
    return found


_PHASE_NODE_TYPES = frozenset({"str", "hkl_Is", "xo_Is", "d_Is"})


def _collect_bkg_nodes(target_xdd: AstNode) -> list[BkgNode]:
    """Collect ``BkgNode``s under ``target_xdd`` (including nested under ``FitObjNode`` siblings)."""
    found: list[BkgNode] = []
    for ch in target_xdd.children:
        if isinstance(ch, BkgNode):
            found.append(ch)
            if ch.children:
                found.extend(_collect_bkg_nodes(ch))
        elif getattr(ch, "node_type", "") not in _PHASE_NODE_TYPES and ch.children:
            found.extend(_collect_bkg_nodes(ch))
    return found


def _extract_fit_obj_spec(
    fnode: FitObjNode,
    doc: InpDocument,
    *,
    state: Mapping[str, Any] | None,
    extra_reserved: Mapping[str, float] | None = None,
    is_phase_level: bool,
) -> FitObjSpec:
    has_x_bounds = extra_reserved is not None and "X1" in extra_reserved and "X2" in extra_reserved
    min_val: float | None = None
    if fnode.min_x_expr is not None:
        try:
            min_val = _eval_expr_safe(
                fnode.min_x_expr,
                doc,
                scope_node=fnode,
                state=state,
                extra_reserved=extra_reserved,
            )
        except ExprEvalError:
            if has_x_bounds:
                raise
            min_val = None

    max_val: float | None = None
    if fnode.max_x_expr is not None:
        try:
            max_val = _eval_expr_safe(
                fnode.max_x_expr,
                doc,
                scope_node=fnode,
                state=state,
                extra_reserved=extra_reserved,
            )
        except ExprEvalError:
            if has_x_bounds:
                raise
            max_val = None

    fo_tx = fnode.node_params.get("fo_transform_X")
    if not isinstance(fo_tx, ParamDef):
        fo_tx = None

    fop_p = fnode.node_params.get("fit_obj_phase")
    fop_val = (
        int(round(_eval_param_safe(fop_p, doc, scope_node=fnode, state=state, extra_reserved=extra_reserved)))
        if isinstance(fop_p, ParamDef)
        else 1
    )

    return FitObjSpec(
        name=fnode.fit_obj_name,
        eqn=fnode.eqn,
        min_x_op=fnode.min_x_op,
        min_x_val=min_val,
        max_x_op=fnode.max_x_op,
        max_x_val=max_val,
        fo_transform_x=fo_tx,
        fit_obj_phase=fop_val,
        owner_node=fnode,
        is_phase_level=is_phase_level,
        min_x_expr=fnode.min_x_expr,
        max_x_expr=fnode.max_x_expr,
    )


def extract_background_from_ast(
    doc: InpDocument,
    *,
    xdd_node: AstNode | None = None,
    x_obs: Sequence[float] | np.ndarray | None = None,
    state: Mapping[str, Any] | None = None,
    base_dir: Path | None = None,
    include_phase_fit_objs: bool = False,
) -> tuple[BkgContext, UserYContext]:
    """Extract Chebyshev ``bkg``, ``user_y`` curves, and ``fit_obj`` specs from ``InpDocument``."""
    target_xdd = xdd_node
    if target_xdd is None:
        target_xdd = next((ch for ch in doc.root.children if isinstance(ch, XddNode)), doc.root)

    resolved_base_dir = base_dir
    if resolved_base_dir is None and doc.source_name:
        src_p = Path(doc.source_name)
        if src_p.parent.exists():
            resolved_base_dir = src_p.parent

    # Include xdd-level FitObjNode siblings when looking up xdd-scoped directives
    # (macros like One_on_X leave the parser cursor on FitObjNode for subsequent lines).
    xdd_fit_objs = [ch for ch in target_xdd.children if isinstance(ch, FitObjNode)]
    xdd_lookup_nodes: list[AstNode] = [*reversed(xdd_fit_objs), target_xdd]
    if doc.root is not target_xdd:
        xdd_lookup_nodes.append(doc.root)

    def _get_xdd_param(kw: str) -> float | None:
        for node in xdd_lookup_nodes:
            p = node.node_params.get(kw)
            if isinstance(p, ParamDef):
                return _eval_param_safe(p, doc, scope_node=node, state=state)
        return None

    x_min = _get_xdd_param("start_X")
    x_max = _get_xdd_param("finish_X")

    if x_obs is not None:
        x_arr = np.asarray(x_obs, dtype=np.float64)
        if x_arr.size > 0:
            if x_min is None:
                x_min = float(np.min(x_arr))
            if x_max is None:
                x_max = float(np.max(x_arr))

    lam_a = _resolve_lam_from_xdd(doc, target_xdd, state=state)

    x_bounds_reserved: dict[str, float] = {"Lam": lam_a}
    if state is not None and "X1" in state:
        x_bounds_reserved["X1"] = float(state["X1"])
    elif x_min is not None:
        x_bounds_reserved["X1"] = float(x_min)
    if state is not None and "X2" in state:
        x_bounds_reserved["X2"] = float(state["X2"])
    elif x_max is not None:
        x_bounds_reserved["X2"] = float(x_max)

    # Concatenate multiple BkgNode blocks in order (including nested under FitObjNode siblings)
    cheb_coeffs: list[float] = []
    bkg_expr_nodes: list[ParamDef] = []
    for ch in _collect_bkg_nodes(target_xdd):
        for pdef in ch.coeffs:
            if pdef.keyword == "bkg" and pdef.expr is not None and _expr_uses_x(pdef.expr):
                bkg_expr_nodes.append(pdef)
            else:
                cheb_coeffs.append(
                    _eval_param_safe(
                        pdef,
                        doc,
                        scope_node=ch,
                        state=state,
                        extra_reserved=x_bounds_reserved,
                    )
                )

    # Load all user_y curves in xdd subtree (including inside phase nodes)
    curves: dict[str, UserYCurve] = {}
    for u_node in _collect_user_y_directives(target_xdd):
        uy_name = str(u_node.name or "user_y")
        arg_str = str(u_node.args[0]) if u_node.args else ""
        is_inline = _looks_like_inline_user_y(arg_str)
        curves[uy_name] = load_user_y_data(
            arg_str,
            base_dir=resolved_base_dir,
            is_inline=is_inline,
            name=uy_name,
        )

    # Collect FitObjNodes
    fit_objs: list[FitObjSpec] = []
    for ch in target_xdd.children:
        if isinstance(ch, FitObjNode):
            fit_objs.append(
                _extract_fit_obj_spec(
                    ch,
                    doc,
                    state=state,
                    extra_reserved=x_bounds_reserved,
                    is_phase_level=False,
                )
            )
        elif include_phase_fit_objs and ch.children:
            for sub in ch.children:
                if isinstance(sub, FitObjNode):
                    fit_objs.append(
                        _extract_fit_obj_spec(
                            sub,
                            doc,
                            state=state,
                            extra_reserved=x_bounds_reserved,
                            is_phase_level=True,
                        )
                    )

    gui_add_val_f = _get_xdd_param("gui_add_bkg")
    gui_add_val = int(round(gui_add_val_f)) if gui_add_val_f is not None else 1

    bkg_ctx = BkgContext(
        chebyshev_coeffs=tuple(cheb_coeffs),
        x_min=x_min,
        x_max=x_max,
        bkg_expr_nodes=tuple(bkg_expr_nodes),
        fit_objs=tuple(fit_objs),
        gui_add_bkg=gui_add_val,
        lam_a=lam_a,
        doc=doc,
        xdd_node=target_xdd,
        state=dict(state) if state is not None else {},
    )
    user_y_ctx = UserYContext(curves=curves)
    return bkg_ctx, user_y_ctx


_BOUND_TOL = 1e-12


def _apply_bound_op(x_arr: np.ndarray, op: str | None, bound: float | None, is_min: bool) -> np.ndarray:
    if op is None or bound is None:
        return np.ones(x_arr.shape, dtype=bool)
    if op == "=":
        return (x_arr >= bound - _BOUND_TOL) if is_min else (x_arr <= bound + _BOUND_TOL)
    if op == ">=":
        return x_arr >= bound - _BOUND_TOL
    if op == ">":
        return x_arr > bound
    if op == "<=":
        return x_arr <= bound + _BOUND_TOL
    if op == "<":
        return x_arr < bound
    return np.ones(x_arr.shape, dtype=bool)


def _expr_has_sin_call(expr: ExprNode | None) -> bool:
    if expr is None:
        return False
    if isinstance(expr, CallNode):
        if expr.func == "Sin":
            return True
        return any(_expr_has_sin_call(a) for a in expr.args)
    for attr in ("left", "right", "operand", "cond", "true_expr", "false_expr", "expr", "inner"):
        child = getattr(expr, attr, None)
        if isinstance(child, ExprNode) and _expr_has_sin_call(child):
            return True
    args = getattr(expr, "args", None)
    if isinstance(args, (list, tuple)):
        return any(_expr_has_sin_call(a) for a in args if isinstance(a, ExprNode))
    return False


def _is_sinc_like_expr(expr: ExprNode | None) -> bool:
    """Detect ``Bkg_Diffuse``-style ``Sin(...) / (... Sin(...) ...)`` removable singularity at X=0."""
    if expr is None:
        return False
    if isinstance(expr, BinaryOpNode) and expr.op == "/":
        if _expr_has_sin_call(expr.left) and _expr_has_sin_call(expr.right):
            return True
    for attr in ("left", "right", "operand", "cond", "true_expr", "false_expr", "expr", "inner"):
        child = getattr(expr, attr, None)
        if isinstance(child, ExprNode) and _is_sinc_like_expr(child):
            return True
    return False


def evaluate_background(
    x_grid: np.ndarray | Sequence[float] | float,
    bkg_ctx: BkgContext,
    user_y_ctx: UserYContext | None = None,
) -> np.ndarray:
    """Evaluate total background (Chebyshev ``bkg`` + ``fit_obj`` + ``user_y``) on ``x_grid``."""
    x_arr = np.asarray(x_grid, dtype=np.float64)
    is_scalar = x_arr.ndim == 0
    x_1d = np.atleast_1d(x_arr)
    if x_1d.size == 0:
        return np.empty_like(x_arr, dtype=np.float64)

    total = evaluate_chebyshev_bkg(
        x_1d,
        bkg_ctx.chebyshev_coeffs,
        x_min=bkg_ctx.x_min,
        x_max=bkg_ctx.x_max,
    )

    doc = bkg_ctx.doc
    curves = user_y_ctx.curves if user_y_ctx is not None else {}

    eff_x1 = (
        float(bkg_ctx.state["X1"])
        if "X1" in bkg_ctx.state
        else (float(bkg_ctx.x_min) if bkg_ctx.x_min is not None else float(np.min(x_1d)))
    )
    eff_x2 = (
        float(bkg_ctx.state["X2"])
        if "X2" in bkg_ctx.state
        else (float(bkg_ctx.x_max) if bkg_ctx.x_max is not None else float(np.max(x_1d)))
    )

    if doc is not None and (bkg_ctx.bkg_expr_nodes or bkg_ctx.fit_objs):
        bkg_eval_cache: dict[int, float] = {}
        base_scalar_res = {
            "Lam": bkg_ctx.lam_a,
            "X1": eff_x1,
            "X2": eff_x2,
        }
        x1_arr_vars: dict[str, np.ndarray] | None = None

        if bkg_ctx.bkg_expr_nodes:
            x1_arr_vars = {
                "X": x_1d,
                "Xo": x_1d,
                "Th": np.radians(0.5 * x_1d),
                "2Th": x_1d,
            }
            for pdef in bkg_ctx.bkg_expr_nodes:
                if pdef.expr is None:
                    continue
                p_scope = pdef.owner_node or bkg_ctx.xdd_node
                vec_vals = eval_expr_vectorized(
                    pdef.expr,
                    doc,
                    scope_node=p_scope,
                    state=bkg_ctx.state,
                    array_vars=x1_arr_vars,
                    scalar_reserved=base_scalar_res,
                    eval_cache=bkg_eval_cache,
                )
                if vec_vals is not None:
                    total += vec_vals
                else:
                    for idx, xv in enumerate(x_1d):
                        xf = float(xv)
                        total[idx] += _eval_expr_safe(
                            pdef.expr,
                            doc,
                            scope_node=p_scope,
                            state=bkg_ctx.state,
                            extra_reserved={
                                "X": xf,
                                "Xo": xf,
                                "Th": math.radians(0.5 * xf),
                                "2Th": xf,
                                "Lam": bkg_ctx.lam_a,
                                "X1": eff_x1,
                                "X2": eff_x2,
                            },
                            eval_cache=bkg_eval_cache,
                            shared_eval_cache=True,
                        )

        if bkg_ctx.fit_objs:
            bounds_reserved = base_scalar_res
            for fspec in bkg_ctx.fit_objs:
                if fspec.eqn is None:
                    continue
                scope_n = fspec.owner_node or bkg_ctx.xdd_node
                min_bound = fspec.min_x_val
                if min_bound is None and fspec.min_x_expr is not None:
                    min_bound = _eval_expr_safe(
                        fspec.min_x_expr,
                        doc,
                        scope_node=scope_n,
                        state=bkg_ctx.state,
                        extra_reserved=bounds_reserved,
                        eval_cache=bkg_eval_cache,
                        shared_eval_cache=True,
                    )
                max_bound = fspec.max_x_val
                if max_bound is None and fspec.max_x_expr is not None:
                    max_bound = _eval_expr_safe(
                        fspec.max_x_expr,
                        doc,
                        scope_node=scope_n,
                        state=bkg_ctx.state,
                        extra_reserved=bounds_reserved,
                        eval_cache=bkg_eval_cache,
                        shared_eval_cache=True,
                    )
                mask = _apply_bound_op(x_1d, fspec.min_x_op, min_bound, True) & _apply_bound_op(
                    x_1d, fspec.max_x_op, max_bound, False
                )
                active_idx = np.flatnonzero(mask)
                if active_idx.size == 0:
                    continue

                x_act = x_1d[active_idx]
                th_act = np.radians(0.5 * x_act)
                act_arr_vars = {
                    "X": x_act,
                    "Xo": x_act,
                    "Th": th_act,
                    "2Th": x_act,
                }
                if fspec.fo_transform_x is not None and fspec.fo_transform_x.expr is not None:
                    vec_q = eval_expr_vectorized(
                        fspec.fo_transform_x.expr,
                        doc,
                        scope_node=scope_n,
                        state=bkg_ctx.state,
                        array_vars=act_arr_vars,
                        scalar_reserved=base_scalar_res,
                        eval_cache=bkg_eval_cache,
                    )
                    if vec_q is not None:
                        x_query = vec_q
                    else:
                        x_query = np.array(
                            [
                                _eval_expr_safe(
                                    fspec.fo_transform_x.expr,
                                    doc,
                                    scope_node=scope_n,
                                    state=bkg_ctx.state,
                                    extra_reserved={
                                        "X": float(xv),
                                        "Xo": float(xv),
                                        "Th": math.radians(0.5 * float(xv)),
                                        "2Th": float(xv),
                                        "Lam": bkg_ctx.lam_a,
                                        "X1": eff_x1,
                                        "X2": eff_x2,
                                    },
                                    eval_cache=bkg_eval_cache,
                                    shared_eval_cache=True,
                                )
                                for xv in x_act
                            ],
                            dtype=np.float64,
                        )
                else:
                    x_query = x_act

                uy_evals: dict[str, np.ndarray] = {
                    cname: evaluate_user_y(x_query, curve, outside_value=0.0)
                    for cname, curve in curves.items()
                }

                eqn_arr_vars = dict(act_arr_vars)
                if uy_evals:
                    eqn_arr_vars.update(uy_evals)
                vec_eqn = eval_expr_vectorized(
                    fspec.eqn,
                    doc,
                    scope_node=scope_n,
                    state=bkg_ctx.state,
                    array_vars=eqn_arr_vars,
                    scalar_reserved=base_scalar_res,
                    eval_cache=None if uy_evals else bkg_eval_cache,
                )
                if vec_eqn is not None:
                    total[active_idx] += vec_eqn
                    continue

                for loc_i, grid_i in enumerate(active_idx):
                    xf = float(x_1d[grid_i])
                    extra: dict[str, float] = {
                        "X": xf,
                        "Xo": xf,
                        "Th": math.radians(0.5 * xf),
                        "2Th": xf,
                        "Lam": bkg_ctx.lam_a,
                        "X1": eff_x1,
                        "X2": eff_x2,
                    }
                    for cname, arr_vals in uy_evals.items():
                        extra[cname] = float(arr_vals[loc_i])
                    try:
                        total[grid_i] += _eval_expr_safe(
                            fspec.eqn,
                            doc,
                            scope_node=scope_n,
                            state=bkg_ctx.state,
                            extra_reserved=extra,
                            eval_cache=None if uy_evals else bkg_eval_cache,
                            shared_eval_cache=not uy_evals,
                        )
                    except ExprEvalError as exc:
                        if (
                            abs(xf) < 1e-12
                            and "division by zero" in str(exc).lower()
                            and _is_sinc_like_expr(fspec.eqn)
                        ):
                            eps = 1e-6
                            extra_pos = dict(extra)
                            extra_pos.update({"X": eps, "Xo": eps, "Th": math.radians(0.5 * eps), "2Th": eps})
                            extra_neg = dict(extra)
                            extra_neg.update({"X": -eps, "Xo": -eps, "Th": math.radians(-0.5 * eps), "2Th": -eps})
                            v_pos = _eval_expr_safe(
                                fspec.eqn, doc, scope_node=scope_n, state=bkg_ctx.state, extra_reserved=extra_pos
                            )
                            v_neg = _eval_expr_safe(
                                fspec.eqn, doc, scope_node=scope_n, state=bkg_ctx.state, extra_reserved=extra_neg
                            )
                            total[grid_i] += 0.5 * (v_pos + v_neg)
                        else:
                            raise

    if is_scalar:
        return total.reshape(())
    return total.reshape(x_arr.shape)


def make_bkg_at_callback(
    bkg_ctx: BkgContext,
    user_y_ctx: UserYContext | None = None,
) -> Callable[[float], float]:
    """Create a scalar ``Bkg_at(x)`` callback compatible with ``EvalContext.callbacks``."""

    def _bkg_at(x_val: float) -> float:
        res = evaluate_background(np.array([float(x_val)], dtype=np.float64), bkg_ctx, user_y_ctx)
        return float(res[0])

    return _bkg_at


__all__ = [
    "BkgContext",
    "FitObjSpec",
    "UserYContext",
    "UserYCurve",
    "evaluate_background",
    "evaluate_bkg_diffuse",
    "evaluate_bkg_straight_line",
    "evaluate_chebyshev_bkg",
    "evaluate_one_on_x",
    "evaluate_user_y",
    "extract_background_from_ast",
    "load_user_y_data",
    "make_bkg_at_callback",
]
