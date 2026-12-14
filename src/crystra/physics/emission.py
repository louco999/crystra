"""Emission profile (`lam`) synthesis, Bragg projection, and absorption edge correction."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Literal, Sequence

import numpy as np

from crystra.data.registry import DataRegistry, get_default_registry
from crystra.inp.ast_nodes import (
    AstNode,
    BinaryOpNode,
    CallNode,
    ConvNode,
    FitObjNode,
    InpDocument,
    LamNode,
    ParamDef,
    UnaryOpNode,
    XddNode,
)
from crystra.inp.expr import (
    BlockExprNode,
    DefStmt,
    ExprNode,
    IfBlockStmt,
    LiteralNode,
    LocalFnStmt,
    VarNode,
    eval_expr_vectorized,
)
from crystra.inp.parser import parse_inp
from crystra.inp.preprocessor import preprocess_inp, strip_comments

_RAD_TO_DEG = 180.0 / math.pi
_TWO_RAD_TO_DEG = 360.0 / math.pi
_MA_TO_A = 1e-3
_SQRT_LN2_PI = 2.0 * math.sqrt(math.log(2.0) / math.pi)
_FOUR_LN2 = 4.0 * math.log(2.0)
_TWO_OVER_PI = 2.0 / math.pi

_LEGACY_EDGE_RE = re.compile(
    r"\bEP_Absorption_Edge_Correction\s*\((.*?)\)",
    re.IGNORECASE | re.DOTALL,
)
_LO_REF_RE = re.compile(r"\blo_ref\b")
_XDD_WORD_RE = re.compile(r"\bxdd\b")


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))  # pragma: no cover


def _eval_param_value(
    param: ParamDef,
    doc: InpDocument,
    *,
    scope_node: AstNode | None = None,
    state: dict[str, Any] | None = None,
    th_rad: float | None = None,
) -> float:
    """Evaluate a ParamDef taking optional solver state and Bragg angle Th into account."""
    if (
        state is not None
        and param.name in state
        and (not param.is_local or param.name not in doc.params.globals_by_name)
    ):
        return float(state[param.name])
    if param.expr is not None:
        eval_state = dict(state) if state is not None else {}
        if th_rad is not None:
            eval_state["Th"] = float(th_rad)
            eval_state["Xo"] = 2.0 * math.degrees(float(th_rad))
        ctx = doc.make_eval_context(
            scope_node=param.owner_node or param.scope_node or scope_node,
            state=eval_state or None,
        )
        if th_rad is not None:
            ctx.reserved["Th"] = float(th_rad)
            ctx.reserved["Xo"] = 2.0 * math.degrees(float(th_rad))
        return float(param.expr.eval_float(ctx))
    return float(param.initial_value)


def _eval_cas_numeric(
    expr: ExprNode,
    doc: InpDocument,
    *,
    scope_node: AstNode | None = None,
    state: dict[str, Any] | None = None,
    th_rad: float | None = None,
) -> float | None:
    try:
        eval_state = dict(state) if state is not None else {}
        if th_rad is not None:
            eval_state["Th"] = float(th_rad)
            eval_state["Xo"] = 2.0 * math.degrees(float(th_rad))
        ctx = doc.make_eval_context(scope_node=scope_node, state=eval_state or None)
        if th_rad is not None:
            ctx.reserved["Th"] = float(th_rad)
            ctx.reserved["Xo"] = 2.0 * math.degrees(float(th_rad))
        return float(expr.eval_float(ctx))
    except Exception:
        return None


def _parse_legacy_ep_edge(raw_text: str) -> tuple[str, AbsorptionEdgeSpec | None]:
    """Strip legacy EP_Absorption_Edge_Correction(...) if present and extract its spec."""
    cleaned = strip_comments(raw_text)
    m = _LEGACY_EDGE_RE.search(cleaned)
    if m is None:
        return raw_text, None

    args_text = m.group(1)
    # Remove the call from cleaned text (which has line structure preserved)
    stripped_text = cleaned[: m.start()] + cleaned[m.end() :]

    raw_args = [part.strip() for part in args_text.split(",")]
    nums: list[float | None] = []
    for item in raw_args:
        tok = item.lstrip("@! \t\r\n")
        if not tok:
            nums.append(None)
            continue
        # Handle optional parameter name before value if present
        parts = tok.split()
        val: float | None = None
        for p in reversed(parts):
            try:
                val = float(p)
                break
            except ValueError:
                continue
        nums.append(val)

    # Legacy argument order: min_lam, max_lam, [c_edge,] edge, [c_erf,] a_erf, ...
    # Filter numeric values in order of appearance
    numeric_vals = [v for v in nums if v is not None]
    spec: AbsorptionEdgeSpec | None = None
    if len(numeric_vals) >= 9:
        spec = AbsorptionEdgeSpec(
            min_lam=numeric_vals[0],
            max_lam=numeric_vals[1],
            edge=numeric_vals[2],
            a_erf=numeric_vals[3],
            a_white=numeric_vals[5],
            b_white=numeric_vals[6],
            edge_extra=numeric_vals[8],
        )
    elif len(numeric_vals) >= 6:
        spec = AbsorptionEdgeSpec(
            min_lam=numeric_vals[0],
            max_lam=numeric_vals[1],
            edge=numeric_vals[2],
            a_erf=numeric_vals[3],
            a_white=numeric_vals[4],
            b_white=numeric_vals[5],
            edge_extra=numeric_vals[6] if len(numeric_vals) > 6 else 0.0,
        )
    return stripped_text, spec


@dataclass(frozen=True)
class EmissionLine:
    """Single discrete emission component in wavelength space."""

    la: float
    lo: float
    lh: float = 0.0
    lg: float = 0.0
    is_lo_ref: bool = False


@dataclass(frozen=True)
class AbsorptionEdgeSpec:
    """Absorption edge attenuation and white-line emission modifier."""

    edge: float
    a_white: float = 0.0
    b_white: float = 0.0
    a_erf: float = 300.0
    edge_extra: float = 0.0
    max_lam: float | None = None
    min_lam: float | None = None
    modify_peak_expr: ExprNode | None = None
    scope_node: Any = field(default=None, repr=False, compare=False)
    reference_lam: float | None = None
    is_analytical: bool = False
    source_expr: ExprNode | None = field(default=None, repr=False, compare=False)

    def _active_mask(self, wavelengths_a: np.ndarray) -> np.ndarray:
        mask = np.ones(wavelengths_a.shape, dtype=bool)
        if self.min_lam is not None:
            mask &= wavelengths_a >= self.min_lam
        if self.max_lam is not None:
            mask &= wavelengths_a <= self.max_lam
        return mask

    def _resolve_reference_lam(
        self,
        lam: np.ndarray,
        peak: np.ndarray,
        *,
        reference_lam: float | None = None,
        doc: InpDocument | None = None,
        state: dict[str, Any] | None = None,
        th_rad: float | None = None,
    ) -> float:
        if reference_lam is not None and float(reference_lam) > 0.0:
            return float(reference_lam)
        if self.reference_lam is not None and float(self.reference_lam) > 0.0:
            return float(self.reference_lam)
        if doc is not None:
            lam_nodes = [n for n in doc.all_nodes("lam") if isinstance(n, LamNode)]
            target_lam: LamNode | None = None
            if self.scope_node is not None:
                for ln in lam_nodes:
                    if ln.parent is self.scope_node:
                        target_lam = ln
                        break
                if target_lam is None and isinstance(self.scope_node, AstNode):
                    for ln in lam_nodes:
                        if ln.parent is self.scope_node.parent:
                            target_lam = ln
                            break
            if target_lam is None and len(lam_nodes) == 1:
                target_lam = lam_nodes[0]
            if target_lam is not None:
                lam_p = target_lam.node_params.get("Lam") or target_lam.attrs.get("Lam")
                if isinstance(lam_p, ParamDef):
                    val = _eval_param_value(lam_p, doc, scope_node=target_lam, state=state, th_rad=th_rad)
                    if val > 0.0:
                        return val
                elif isinstance(lam_p, (int, float)) and float(lam_p) > 0.0:
                    return float(lam_p)
                best_la = -1.0
                best_lo: float | None = None
                for p_idx, p in enumerate(doc.params.all_params):
                    if p.owner_node is target_lam and p.keyword == "lo":
                        lo_v = _eval_param_value(p, doc, scope_node=target_lam, state=state, th_rad=th_rad)
                        la_v = 1.0
                        if p_idx > 0 and doc.params.all_params[p_idx - 1].keyword == "la":
                            la_v = _eval_param_value(
                                doc.params.all_params[p_idx - 1],
                                doc,
                                scope_node=target_lam,
                                state=state,
                                th_rad=th_rad,
                            )
                        if la_v > best_la and lo_v > 0.0:
                            best_la = la_v
                            best_lo = lo_v
                if best_lo is not None:
                    return best_lo
        if peak.size > 0 and float(np.max(np.abs(peak))) > 0.0:
            peak_lam = float(lam.ravel()[int(np.argmax(np.abs(peak)))])
            if peak_lam > 0.0:
                return peak_lam
        return float(np.mean(lam))

    def edge_step(self, wavelengths_a: np.ndarray) -> np.ndarray:
        """Evaluate the multiplicative transmission step factor across wavelength(s)."""
        lam = np.asarray(wavelengths_a, dtype=float)
        step = np.ones_like(lam, dtype=float)
        mask = self._active_mask(lam)
        if np.any(mask):
            from crystra.physics._native_bridge import get_native_physics

            if get_native_physics() is not None:
                lam_m = lam[mask]
                erf_vals = np.fromiter(
                    (math.erf(self.a_erf * (float(lv) - self.edge)) for lv in lam_m.flat),
                    dtype=np.float64,
                    count=lam_m.size,
                ).reshape(lam_m.shape)
                step[mask] = self.edge_extra + 0.5 * (1.0 + erf_vals)
            else:
                from scipy import special as _scipy_special  # type: ignore[import-untyped]

                step[mask] = self.edge_extra + 0.5 * (
                    1.0 + _scipy_special.erf(self.a_erf * (lam[mask] - self.edge))
                )
        return step

    def white_line(
        self,
        wavelengths_a: np.ndarray,
        th_rad: float | np.ndarray = math.pi / 4.0,
    ) -> np.ndarray:
        """Evaluate the additive white-line fluorescence term near the edge."""
        lam = np.asarray(wavelengths_a, dtype=float)
        out = np.zeros_like(lam, dtype=float)
        if self.a_white == 0.0:
            return out
        tan_th = np.tan(th_rad)
        safe_tan = np.where(np.abs(tan_th) > 1e-12, tan_th, 1e-12)
        mask = self._active_mask(lam)
        if np.any(mask):
            out[mask] = (
                self.a_white
                * np.exp(-self.b_white * (lam[mask] - self.edge) ** 2)
                / safe_tan
            )
        return out

    def apply(
        self,
        wavelengths_a: np.ndarray,
        current_peak: np.ndarray,
        *,
        th_rad: float = math.pi / 4.0,
        renormalize: bool = True,
        two_theta_deg: np.ndarray | None = None,
        integration_x: np.ndarray | None = None,
        reference_lam: float | None = None,
        integration_space: Literal["2theta", "lambda"] = "2theta",
        doc: InpDocument | None = None,
        state: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Apply absorption edge modification to a peak profile.

        When ``renormalize=True``, total integrated area is preserved equal to
        the pre-modification peak area over ``integration_space`` (``"2theta"``
        by default, using ``two_theta_deg`` / ``integration_x`` if provided or
        projected from ``wavelengths_a`` via ``2*asin(clip(lam*sin(th)/Lam, -1, 1))``).
        """
        if integration_space not in ("2theta", "lambda"):
            raise ValueError(f"Unsupported integration_space {integration_space!r}; expected '2theta' or 'lambda'")
        lam = np.asarray(wavelengths_a, dtype=float)
        peak = np.asarray(current_peak, dtype=float)
        if lam.shape != peak.shape:
            raise ValueError(
                f"wavelengths_a shape {lam.shape} does not match current_peak shape {peak.shape}"
            )
        if lam.size == 0:
            return peak.copy()

        ref_lam = self._resolve_reference_lam(
            lam,
            peak,
            reference_lam=reference_lam,
            doc=doc,
            state=state,
            th_rad=th_rad,
        )

        mask = self._active_mask(lam)
        out = peak.copy()

        if self.modify_peak_expr is not None and doc is not None:
            eval_state = dict(state) if state is not None else {}
            th_f = float(th_rad)
            xo_f = 2.0 * math.degrees(th_f)
            eval_state["Th"] = th_f
            eval_state["Xo"] = xo_f
            eval_state["Lam"] = ref_lam
            indices = np.flatnonzero(mask)
            if indices.size > 0:
                flat_out = out.ravel()
                flat_peak = peak.ravel()
                flat_lam = lam.ravel()
                vec_mod = eval_expr_vectorized(
                    self.modify_peak_expr,
                    doc,
                    scope_node=self.scope_node,
                    state=eval_state,
                    array_vars={
                        "current_peak": flat_peak[indices],
                        "current_peak_x": flat_lam[indices],
                    },
                    scalar_reserved={
                        "Th": th_f,
                        "Xo": xo_f,
                        "Lam": ref_lam,
                    },
                )
                if vec_mod is not None:
                    flat_out[indices] = vec_mod
                else:
                    ctx = doc.make_eval_context(scope_node=self.scope_node, state=eval_state)
                    ctx.reserved["Th"] = th_f
                    ctx.reserved["Xo"] = xo_f
                    ctx.reserved["Lam"] = ref_lam
                    cur_val = 0.0
                    cur_x = 0.0
                    orig_get_attr = ctx.get_attr

                    def _get_cb(*args: Any) -> Any:
                        if args and args[0] == "current_peak":
                            return cur_val
                        if args and args[0] == "current_peak_x":
                            return cur_x
                        return orig_get_attr(*args)

                    ctx.get_attr = _get_cb
                    for idx in indices:
                        cur_val = float(flat_peak[idx])
                        cur_x = float(flat_lam[idx])
                        flat_out[idx] = float(self.modify_peak_expr.eval_float(ctx))
        else:
            step = self.edge_step(lam)
            white = self.white_line(lam, th_rad=th_rad)
            out[mask] = (peak[mask] + white[mask]) * step[mask]

        if renormalize and lam.size >= 2:
            if integration_space == "lambda":
                int_x = lam
            elif two_theta_deg is not None:
                int_x = np.asarray(two_theta_deg, dtype=float)
                if int_x.shape != peak.shape:
                    raise ValueError(
                        f"two_theta_deg shape {int_x.shape} does not match current_peak shape {peak.shape}"
                    )
            elif integration_x is not None:
                int_x = np.asarray(integration_x, dtype=float)
                if int_x.shape != peak.shape:
                    raise ValueError(
                        f"integration_x shape {int_x.shape} does not match current_peak shape {peak.shape}"
                    )
            else:
                sin_th = math.sin(float(th_rad))
                if ref_lam > 0.0 and abs(sin_th) > 1e-12:
                    u = np.clip((lam * sin_th) / ref_lam, -1.0, 1.0)
                    int_x = 2.0 * _RAD_TO_DEG * np.arcsin(u)
                else:
                    int_x = lam

            area_before = abs(_trapz(peak, int_x))
            area_after = abs(_trapz(out, int_x))
            if area_before > 0.0 and area_after > 0.0:
                out = out * (area_before / area_after)
        return out


@dataclass(frozen=True)
class EmissionComponent2Th:
    """Emission profile components projected into 2-theta (degrees)."""

    two_theta_deg: np.ndarray
    weights: np.ndarray
    fwhm_lor_deg: np.ndarray
    fwhm_gauss_deg: np.ndarray
    wavelengths_a: np.ndarray


def apply_absorption_edge(
    wavelengths_a: np.ndarray,
    current_peak: np.ndarray,
    spec: AbsorptionEdgeSpec,
    *,
    th_rad: float = math.pi / 4.0,
    renormalize: bool = True,
    two_theta_deg: np.ndarray | None = None,
    integration_x: np.ndarray | None = None,
    reference_lam: float | None = None,
    integration_space: Literal["2theta", "lambda"] = "2theta",
    doc: InpDocument | None = None,
    state: dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply an AbsorptionEdgeSpec to ``current_peak`` over ``wavelengths_a``."""
    return spec.apply(
        wavelengths_a,
        current_peak,
        th_rad=th_rad,
        renormalize=renormalize,
        two_theta_deg=two_theta_deg,
        integration_x=integration_x,
        reference_lam=reference_lam,
        integration_space=integration_space,
        doc=doc,
        state=state,
    )


def _extract_edge_params_from_expr(
    expr: ExprNode,
    doc: InpDocument,
    *,
    scope_node: AstNode | None,
    state: dict[str, Any] | None,
    th_rad: float | None,
) -> dict[str, float] | None:
    """Attempt to recover (edge, a_white, b_white, a_erf, edge_extra) from modify_peak_eqn AST."""
    if not isinstance(expr, BinaryOpNode) or expr.op != "*":
        return None

    left_expr, right_expr = expr.left, expr.right
    # Identify which factor contains Erf_Approx
    def _contains_erf(node: ExprNode) -> CallNode | None:
        if isinstance(node, CallNode):
            if node.func == "Erf_Approx":
                return node
            for a in node.args:
                hit = _contains_erf(a)
                if hit is not None:
                    return hit
        elif isinstance(node, BinaryOpNode):
            return _contains_erf(node.left) or _contains_erf(node.right)
        elif isinstance(node, UnaryOpNode):
            return _contains_erf(node.operand)
        return None

    erf_call = _contains_erf(right_expr)
    peak_side, step_side = left_expr, right_expr
    if erf_call is None:
        erf_call = _contains_erf(left_expr)
        peak_side, step_side = right_expr, left_expr
    if erf_call is None or len(erf_call.args) != 1:
        return None

    # Inside Erf_Approx(a_erf * (Get(current_peak_x) - edge))
    erf_arg = erf_call.args[0]
    a_erf_val = 300.0
    edge_val = 0.0
    if isinstance(erf_arg, BinaryOpNode) and erf_arg.op == "*":
        a_val = _eval_cas_numeric(erf_arg.left, doc, scope_node=scope_node, state=state, th_rad=th_rad)
        diff_node = erf_arg.right
        if a_val is None:
            a_val = _eval_cas_numeric(erf_arg.right, doc, scope_node=scope_node, state=state, th_rad=th_rad)
            diff_node = erf_arg.left
        if a_val is not None:
            a_erf_val = float(a_val)
        if isinstance(diff_node, BinaryOpNode) and diff_node.op == "-":
            ev = _eval_cas_numeric(diff_node.right, doc, scope_node=scope_node, state=state, th_rad=th_rad)
            if ev is not None:
                edge_val = float(ev)

    # edge_extra from step_side = edge_extra + 0.5 * (1 + Erf_Approx(...))
    edge_extra_val = 0.0
    if isinstance(step_side, BinaryOpNode) and step_side.op == "+":
        if _contains_erf(step_side.right) is not None:
            ev = _eval_cas_numeric(step_side.left, doc, scope_node=scope_node, state=state, th_rad=th_rad)
            if ev is not None:
                edge_extra_val = float(ev)
        elif _contains_erf(step_side.left) is not None:
            ev = _eval_cas_numeric(step_side.right, doc, scope_node=scope_node, state=state, th_rad=th_rad)
            if ev is not None:
                edge_extra_val = float(ev)

    # White line from peak_side = Get(current_peak) + a_white * Exp(-b_white * (...)^2) / Tan(Th)
    a_white_val = 0.0
    b_white_val = 0.0

    def _find_exp(node: ExprNode) -> CallNode | None:
        if isinstance(node, CallNode):
            if node.func == "Exp":
                return node
            for a in node.args:
                hit = _find_exp(a)
                if hit is not None:
                    return hit
        elif isinstance(node, BinaryOpNode):
            return _find_exp(node.left) or _find_exp(node.right)
        elif isinstance(node, UnaryOpNode):
            return _find_exp(node.operand)
        return None

    if isinstance(peak_side, BinaryOpNode) and peak_side.op == "+":
        white_term = peak_side.right
        if isinstance(white_term, BinaryOpNode) and white_term.op == "/":
            num = white_term.left
            if isinstance(num, BinaryOpNode) and num.op == "*":
                if _find_exp(num.right) is not None:
                    av = _eval_cas_numeric(num.left, doc, scope_node=scope_node, state=state, th_rad=th_rad)
                    if av is not None:
                        a_white_val = float(av)
                elif _find_exp(num.left) is not None:
                    av = _eval_cas_numeric(num.right, doc, scope_node=scope_node, state=state, th_rad=th_rad)
                    if av is not None:
                        a_white_val = float(av)
        exp_node = _find_exp(white_term)
        if exp_node is not None and len(exp_node.args) == 1:
            exp_arg = exp_node.args[0]
            # -b_white * (...)^2 or -(b_white * (...)^2)
            if isinstance(exp_arg, UnaryOpNode) and exp_arg.op == "-":
                inner = exp_arg.operand
                if isinstance(inner, BinaryOpNode) and inner.op == "*":
                    bv = _eval_cas_numeric(inner.left, doc, scope_node=scope_node, state=state, th_rad=th_rad)
                    if bv is not None:
                        b_white_val = float(bv)
            elif isinstance(exp_arg, BinaryOpNode) and exp_arg.op == "*":
                bv = _eval_cas_numeric(exp_arg.left, doc, scope_node=scope_node, state=state, th_rad=th_rad)
                if bv is not None:
                    b_white_val = abs(float(bv))

    return {
        "edge": edge_val,
        "a_white": a_white_val,
        "b_white": b_white_val,
        "a_erf": a_erf_val,
        "edge_extra": edge_extra_val,
    }


def _extract_absorption_edge(
    scope_nodes: AstNode | Sequence[AstNode] | None,
    doc: InpDocument,
    *,
    state: dict[str, Any] | None = None,
    th_rad: float | None = None,
) -> AbsorptionEdgeSpec | None:
    """Extract AbsorptionEdgeSpec from prioritized AST scope nodes and their modify_peak/FitObj children."""
    if scope_nodes is None:
        return None

    roots: list[AstNode] = (
        [scope_nodes] if isinstance(scope_nodes, AstNode) else list(scope_nodes)
    )
    if not roots:
        return None

    candidate_nodes: list[AstNode] = []
    seen_node_ids: set[int] = set()

    def _add_candidate(node: AstNode | None) -> None:
        if node is None or id(node) in seen_node_ids:
            return
        seen_node_ids.add(id(node))
        candidate_nodes.append(node)

    def _add_with_modify_peak(node: AstNode | None) -> None:
        if node is None:
            return
        for ch in node.children:
            if isinstance(ch, ConvNode) and ch.conv_kind == "modify_peak":
                _add_candidate(ch)
        _add_candidate(node)

    for root in roots:
        _add_with_modify_peak(root)
    for root in roots:
        for ch in root.children:
            if isinstance(ch, FitObjNode):
                _add_with_modify_peak(ch)

    mod_param: ParamDef | None = None
    max_x_param: ParamDef | None = None
    min_x_param: ParamDef | None = None
    owner_scope: AstNode | None = None

    for node in candidate_nodes:
        if mod_param is None and "modify_peak_eqn" in node.node_params:
            mod_param = node.node_params["modify_peak_eqn"]
            owner_scope = node
        if max_x_param is None and "current_peak_max_x" in node.node_params:
            max_x_param = node.node_params["current_peak_max_x"]
        if min_x_param is None and "current_peak_min_x" in node.node_params:
            min_x_param = node.node_params["current_peak_min_x"]

    if mod_param is None or mod_param.expr is None:
        return None

    max_lam = (
        _eval_param_value(max_x_param, doc, scope_node=owner_scope, state=state, th_rad=th_rad)
        if max_x_param is not None
        else None
    )
    min_lam = (
        _eval_param_value(min_x_param, doc, scope_node=owner_scope, state=state, th_rad=th_rad)
        if min_x_param is not None
        else None
    )

    extracted = _extract_edge_params_from_expr(
        mod_param.expr,
        doc,
        scope_node=owner_scope,
        state=state,
        th_rad=th_rad,
    )
    if extracted is not None:
        return AbsorptionEdgeSpec(
            edge=extracted["edge"],
            a_white=extracted["a_white"],
            b_white=extracted["b_white"],
            a_erf=extracted["a_erf"],
            edge_extra=extracted["edge_extra"],
            max_lam=max_lam,
            min_lam=min_lam,
            modify_peak_expr=mod_param.expr,
            scope_node=owner_scope,
            is_analytical=True,
            source_expr=mod_param.expr,
        )

    return AbsorptionEdgeSpec(
        edge=0.0,
        max_lam=max_lam,
        min_lam=min_lam,
        modify_peak_expr=mod_param.expr,
        scope_node=owner_scope,
    )


def _voigt_unit_area_scalar(dx: float, g_fwhm: float, l_fwhm: float) -> float:
    """Scalar unit-area Voigt profile for calculate_Lam peak search."""
    if g_fwhm <= 0.0 and l_fwhm <= 0.0:
        return 0.0
    if g_fwhm <= 0.0:
        return (_TWO_OVER_PI / l_fwhm) / (1.0 + 4.0 * (dx / l_fwhm) ** 2)
    if l_fwhm <= 0.0:
        return (_SQRT_LN2_PI / g_fwhm) * math.exp(-_FOUR_LN2 * (dx / g_fwhm) ** 2)
    sigma = g_fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    gamma = 0.5 * l_fwhm
    inv_s2 = 1.0 / (sigma * math.sqrt(2.0))
    from crystra.physics._native_bridge import get_native_physics

    phys = get_native_physics()
    if phys is not None:
        re_w = float(
            phys.faddeeva_re(
                np.array([dx * inv_s2], dtype=np.float64),
                np.array([gamma * inv_s2], dtype=np.float64),
            )[0]
        )
        return re_w / (sigma * math.sqrt(2.0 * math.pi))
    z = complex(dx, gamma) * inv_s2
    from scipy import special as _scipy_special  # type: ignore[import-untyped]

    return float(_scipy_special.wofz(z).real) / (sigma * math.sqrt(2.0 * math.pi))


def _expr_uses_th(
    expr: ExprNode | None,
    doc: InpDocument,
    scope_node: AstNode | None,
    seen: set[str] | None = None,
    state: dict[str, Any] | None = None,
    zero_prune: bool = False,
) -> bool:
    """Return True if ``expr`` directly or transitively depends on ``Th``."""
    if expr is None:
        return False
    visited = set() if seen is None else seen

    def _walk(node: Any) -> bool:
        if node is None:
            return False
        if isinstance(node, VarNode):
            if node.name in ("Th", "Xo", "2Th"):
                return True
            if node.name not in visited:
                visited.add(node.name)
                sub_p = doc._lookup_param_in_scope(node.name, scope_node)
                if sub_p is not None and sub_p.expr is not None:
                    if _expr_uses_th(
                        sub_p.expr,
                        doc,
                        sub_p.owner_node or sub_p.scope_node or scope_node,
                        visited,
                        state=state,
                        zero_prune=zero_prune,
                    ):
                        return True
            return False
        if isinstance(node, CallNode):
            if node.func in doc.functions and node.func not in visited:
                visited.add(node.func)
                if _walk(doc.functions[node.func].body):
                    return True
            return any(_walk(a) for a in node.args)
        if isinstance(node, BinaryOpNode):
            if zero_prune:
                if node.op == "*":
                    l_th = _walk(node.left)
                    if not l_th and _eval_cas_numeric(node.left, doc, scope_node=scope_node, state=state) == 0.0:
                        return False
                    r_th = _walk(node.right)
                    if not r_th and _eval_cas_numeric(node.right, doc, scope_node=scope_node, state=state) == 0.0:
                        return False
                    return l_th or r_th
                if node.op == "/":
                    l_th = _walk(node.left)
                    if not l_th and _eval_cas_numeric(node.left, doc, scope_node=scope_node, state=state) == 0.0:
                        return False
                    return l_th or _walk(node.right)
                if node.op == "^":
                    r_th = _walk(node.right)
                    if not r_th and _eval_cas_numeric(node.right, doc, scope_node=scope_node, state=state) == 0.0:
                        return False
                    l_th = _walk(node.left)
                    if not l_th and _eval_cas_numeric(node.left, doc, scope_node=scope_node, state=state) in (0.0, 1.0):
                        return False
                    return l_th or r_th
            return _walk(node.left) or _walk(node.right)
        if isinstance(node, UnaryOpNode):
            return _walk(node.operand)
        if isinstance(node, BlockExprNode):
            return any(_walk(st) for st in node.stmts)
        if isinstance(node, DefStmt):
            return any(_walk(e) for _n, e in node.declarations)
        if isinstance(node, LocalFnStmt):
            return _walk(node.fn_def.body)
        if isinstance(node, IfBlockStmt):
            return any(_walk(c) or any(_walk(st) for st in sts) for c, sts in node.branches) or any(
                _walk(st) for st in node.else_stmts
            )
        for attr in ("operand", "left", "right", "inner", "value"):
            sub = getattr(node, attr, None)
            if sub is not None and _walk(sub):
                return True
        return False

    return _walk(expr)


def collect_lam_rows_with_siblings(
    lam_node: LamNode,
    doc: InpDocument,
) -> tuple[list[dict[str, ParamDef]], int | None]:
    """Collect ``la/lo/lh/lg`` rows from ``lam_node`` and trailing siblings on ``lam_node.parent``."""
    raw_rows: list[dict[str, ParamDef]] = []
    seen_ids: set[int] = set()

    for row in lam_node.lines:
        clean_row: dict[str, ParamDef] = {}
        for k, p in row.items():
            if isinstance(p, ParamDef):
                clean_row[k] = p
                seen_ids.add(id(p))
        if clean_row:
            raw_rows.append(clean_row)

    all_params = doc.params.all_params
    last_lam_idx: int | None = None
    current_row: dict[str, ParamDef] = {}
    for idx_p in doc.params.param_indices_by_owner(lam_node):
        p = all_params[idx_p]
        last_lam_idx = idx_p
        if p.keyword not in ("la", "lo", "lh", "lg"):
            continue
        if id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if (p.keyword == "la" and current_row) or (p.keyword in current_row):
            raw_rows.append(current_row)
            current_row = {}
        current_row[p.keyword] = p

    # Recover contiguous la/lo/lh/lg ParamDefs attached to lam_node.parent when
    # inline `prm`/`local`/`prm_with_error` inside `lam` closed LamNode early.
    after_lam_stop_pos: int | None = None
    parent_node = lam_node.parent
    next_sibling_line: int | None = None
    if parent_node is not None:
        found_self = False
        for ch in parent_node.children:
            if ch is lam_node:
                found_self = True
                continue
            if found_self and ch.source_line is not None:
                next_sibling_line = ch.source_line
                break

    scan_start: int | None = None
    if last_lam_idx is not None:
        scan_start = last_lam_idx + 1
    elif parent_node is not None and lam_node.source_line is not None:
        for idx_p in doc.params.param_indices_by_owner(parent_node):
            p = all_params[idx_p]
            if (p.source_line or 0) >= lam_node.source_line:
                scan_start = idx_p
                break

    if scan_start is not None and parent_node is not None:
        for p in all_params[scan_start:]:
            if p.owner_node is lam_node:
                continue
            if p.owner_node is not parent_node:
                for sp in (p.value_span, p.eq_span):
                    if sp is not None:
                        after_lam_stop_pos = sp[0]
                        break
                break
            if (
                next_sibling_line is not None
                and p.source_line is not None
                and p.source_line >= next_sibling_line
            ):
                for sp in (p.value_span, p.eq_span):
                    if sp is not None:
                        after_lam_stop_pos = sp[0]
                        break
                break
            if p.keyword in ("prm", "local", "prm_with_error"):
                continue
            if p.keyword in ("la", "lo", "lh", "lg"):
                if id(p) in seen_ids:
                    continue
                seen_ids.add(id(p))
                if (p.keyword == "la" and current_row) or (p.keyword in current_row):
                    raw_rows.append(current_row)
                    current_row = {}
                current_row[p.keyword] = p
            else:
                for sp in (p.value_span, p.eq_span):
                    if sp is not None:
                        after_lam_stop_pos = sp[0]
                        break
                break

    if current_row:
        raw_rows.append(current_row)
    return raw_rows, after_lam_stop_pos


@dataclass(frozen=True)
class EmissionProfile:
    """Multi-component X-ray/TOF emission profile."""

    lines: tuple[EmissionLine, ...]
    ymin_on_ymax: float = 0.001
    no_th_dependence: bool = False
    calculate_lam: bool = False
    explicit_lam: float | None = None
    lam_seed: float | None = None
    absorption_edge: AbsorptionEdgeSpec | None = None
    lo_th_evals: tuple[Callable[[float], float] | None, ...] | None = field(
        default=None, repr=False, compare=False
    )
    _lo_arr: np.ndarray = field(init=False, repr=False, compare=False)
    _la_arr: np.ndarray = field(init=False, repr=False, compare=False)
    _lh_arr: np.ndarray = field(init=False, repr=False, compare=False)
    _lg_arr: np.ndarray = field(init=False, repr=False, compare=False)
    _ref_line: EmissionLine = field(init=False, repr=False, compare=False)
    _effective_lam: float | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.lines:
            raise ValueError("EmissionProfile requires at least one EmissionLine")
        if self.ymin_on_ymax <= 0.0:
            raise ValueError("ymin_on_ymax must be > 0")
        lo_arr = np.array([ln.lo for ln in self.lines], dtype=np.float64)
        la_arr = np.array([ln.la for ln in self.lines], dtype=np.float64)
        lh_arr = np.array([ln.lh for ln in self.lines], dtype=np.float64)
        lg_arr = np.array([ln.lg for ln in self.lines], dtype=np.float64)
        if not np.all(np.isfinite(la_arr)) or float(np.sum(la_arr)) <= 0.0:
            raise ValueError("EmissionProfile requires finite line intensities with sum(la) > 0")
        ref_line = next((ln for ln in self.lines if ln.is_lo_ref), None)
        if ref_line is None:
            ref_line = max(self.lines, key=lambda ln: ln.la)
        object.__setattr__(self, "_lo_arr", lo_arr)
        object.__setattr__(self, "_la_arr", la_arr)
        object.__setattr__(self, "_lh_arr", lh_arr)
        object.__setattr__(self, "_lg_arr", lg_arr)
        object.__setattr__(self, "_ref_line", ref_line)
        if self.explicit_lam is not None:
            eff: float | None = float(self.explicit_lam)
        elif ref_line.is_lo_ref:
            eff = float(ref_line.lo)
        elif not self.calculate_lam:
            eff = float(ref_line.lo)
        else:
            eff = None
        object.__setattr__(self, "_effective_lam", eff)

    @classmethod
    def from_lines(
        cls,
        lines: Sequence[EmissionLine | tuple[float, float, float] | tuple[float, float, float, float]],
        *,
        ymin_on_ymax: float = 0.001,
        no_th_dependence: bool = False,
        calculate_lam: bool = False,
        explicit_lam: float | None = None,
        lam_seed: float | None = None,
        absorption_edge: AbsorptionEdgeSpec | None = None,
    ) -> EmissionProfile:
        parsed: list[EmissionLine] = []
        for item in lines:
            if isinstance(item, EmissionLine):
                parsed.append(item)
            elif len(item) == 3:
                la, lo, lh = item
                parsed.append(EmissionLine(la=float(la), lo=float(lo), lh=float(lh)))
            elif len(item) == 4:
                la, lo, lh, lg = item
                parsed.append(EmissionLine(la=float(la), lo=float(lo), lh=float(lh), lg=float(lg)))
            else:
                raise ValueError(f"Unsupported line tuple length: {len(item)}")
        return cls(
            lines=tuple(parsed),
            ymin_on_ymax=float(ymin_on_ymax),
            no_th_dependence=bool(no_th_dependence),
            calculate_lam=bool(calculate_lam),
            explicit_lam=float(explicit_lam) if explicit_lam is not None else None,
            lam_seed=float(lam_seed) if lam_seed is not None else None,
            absorption_edge=absorption_edge,
        )

    @classmethod
    def from_lam_name(
        cls,
        name: str,
        ymin_on_ymax: float | None = None,
        data_reg: DataRegistry | None = None,
    ) -> EmissionProfile:
        reg = data_reg if data_reg is not None else get_default_registry()
        raw_text = reg.get_lam_profile(name)
        return cls.from_lam_text(raw_text, ymin_on_ymax=ymin_on_ymax, data_reg=reg)

    @classmethod
    def from_lam_text(
        cls,
        text: str,
        ymin_on_ymax: float | None = None,
        data_reg: DataRegistry | None = None,
    ) -> EmissionProfile:
        del data_reg  # preprocess_inp uses bundled standard macros cleanly
        cleaned_text, legacy_edge = _parse_legacy_ep_edge(text)
        wrapped = cleaned_text if _XDD_WORD_RE.search(cleaned_text) else f"xdd _\n{cleaned_text}"
        prep = preprocess_inp("", text_override=wrapped)
        doc = parse_inp(prep, source_name="<lam>")
        lam_nodes = [n for n in doc.all_nodes("lam") if isinstance(n, LamNode)]
        if not lam_nodes:
            raise ValueError("No `lam` block found in emission text")
        lam_node = lam_nodes[0]
        xdd_node = lam_node.parent if isinstance(lam_node.parent, XddNode) else None
        prof = cls.from_lam_node(lam_node, doc, xdd_node=xdd_node)
        overrides: dict[str, Any] = {}
        if ymin_on_ymax is not None:
            overrides["ymin_on_ymax"] = float(ymin_on_ymax)
        if legacy_edge is not None and prof.absorption_edge is None:
            overrides["absorption_edge"] = replace(
                legacy_edge,
                reference_lam=prof.effective_wavelength(),
            )
        return replace(prof, **overrides) if overrides else prof

    @classmethod
    def from_lam_node(
        cls,
        lam_node: LamNode,
        doc: InpDocument,
        *,
        xdd_node: XddNode | None = None,
        state: dict[str, Any] | None = None,
        th_rad: float | None = None,
    ) -> EmissionProfile:
        raw_rows, after_lam_stop_pos = collect_lam_rows_with_siblings(lam_node, doc)
        parent_node = lam_node.parent

        if not raw_rows:
            raise ValueError("LamNode contains no emission lines")

        # Locate `lo_ref` marker via source_text spans across rows
        lo_ref_idx: int | None = None
        has_lo_ref = bool(
            lam_node.attrs.get("lo_ref")
            or (parent_node is not None and parent_node.attrs.get("lo_ref"))
        )
        if has_lo_ref:
            row_spans: list[tuple[int, int] | None] = []
            for row in raw_rows:
                starts: list[int] = []
                ends: list[int] = []
                for p in row.values():
                    for sp in (p.value_span, p.eq_span):
                        if sp is not None:
                            starts.append(sp[0])
                            ends.append(sp[1])
                row_spans.append((min(starts), max(ends)) if starts else None)

            src = doc.source_text
            for idx, sp in enumerate(row_spans):
                if sp is None:
                    continue
                start_pos = sp[0]
                next_pos = len(src)
                for j in range(idx + 1, len(row_spans)):
                    nsp = row_spans[j]
                    if nsp is not None:
                        next_pos = nsp[0]
                        break
                if next_pos == len(src):
                    next_pos = min(len(src), sp[1] + 256)
                    if after_lam_stop_pos is not None and after_lam_stop_pos > start_pos:
                        next_pos = min(next_pos, after_lam_stop_pos)
                window = src[start_pos:next_pos]
                if _LO_REF_RE.search(window):
                    lo_ref_idx = idx
                    break

        lines: list[EmissionLine] = []
        lo_th_fns: list[Callable[[float], float] | None] = []
        state_copy = dict(state) if state is not None else None
        for idx, row in enumerate(raw_rows):
            la_val = (
                _eval_param_value(row["la"], doc, scope_node=lam_node, state=state, th_rad=th_rad)
                if "la" in row
                else 1.0
            )
            lo_p = row.get("lo")
            lo_uses_th = (
                lo_p is not None
                and lo_p.expr is not None
                and _expr_uses_th(
                    lo_p.expr,
                    doc,
                    lo_p.owner_node or lo_p.scope_node or lam_node,
                    state=state,
                    zero_prune=True,
                )
            )
            eff_th_init = 0.5 if (th_rad is None and lo_uses_th) else th_rad
            lo_val = (
                _eval_param_value(lo_p, doc, scope_node=lam_node, state=state, th_rad=eff_th_init)
                if lo_p is not None
                else 0.0
            )
            lo_fn: Callable[[float], float] | None = None
            if lo_uses_th and lo_p is not None:
                def _make_lo_fn(
                    p_lo: ParamDef = lo_p,
                    st_lo: dict[str, Any] | None = state_copy,
                    sc_lo: LamNode = lam_node,
                ) -> Callable[[float], float]:
                    def _eval_lo_at_th(th_r: float) -> float:
                        return _eval_param_value(p_lo, doc, scope_node=sc_lo, state=st_lo, th_rad=th_r)
                    return _eval_lo_at_th

                lo_fn = _make_lo_fn()
            lo_th_fns.append(lo_fn)
            lh_val = (
                _eval_param_value(row["lh"], doc, scope_node=lam_node, state=state, th_rad=th_rad)
                if "lh" in row
                else 0.0
            )
            lg_val = (
                _eval_param_value(row["lg"], doc, scope_node=lam_node, state=state, th_rad=th_rad)
                if "lg" in row
                else 0.0
            )
            lines.append(
                EmissionLine(
                    la=la_val,
                    lo=lo_val,
                    lh=lh_val,
                    lg=lg_val,
                    is_lo_ref=(lo_ref_idx == idx),
                )
            )

        ymin_val = 0.001
        ymin_p = lam_node.node_params.get("ymin_on_ymax") or lam_node.attrs.get("ymin_on_ymax")
        if isinstance(ymin_p, ParamDef):
            ymin_val = _eval_param_value(ymin_p, doc, scope_node=lam_node, state=state, th_rad=th_rad)
        elif isinstance(ymin_p, (int, float)):
            ymin_val = float(ymin_p)

        no_th = bool(lam_node.attrs.get("no_th_dependence", False))
        calc_lam = bool(lam_node.attrs.get("calculate_Lam", False))

        lam_val: float | None = None
        lam_p = lam_node.node_params.get("Lam") or lam_node.attrs.get("Lam")
        if isinstance(lam_p, ParamDef):
            lam_val = _eval_param_value(lam_p, doc, scope_node=lam_node, state=state, th_rad=th_rad)
        elif isinstance(lam_p, (int, float)):
            lam_val = float(lam_p)

        explicit_lam = None if calc_lam else lam_val
        lam_seed = lam_val if calc_lam else None

        edge_scopes: list[AstNode] = []
        if lam_node.parent is not None:
            edge_scopes.append(lam_node.parent)
        if xdd_node is not None and xdd_node is not lam_node.parent:
            edge_scopes.append(xdd_node)
        elif (
            xdd_node is None
            and lam_node.parent is not None
            and lam_node.parent.parent is not None
            and isinstance(lam_node.parent.parent, XddNode)
        ):
            edge_scopes.append(lam_node.parent.parent)
        edge_scopes.append(lam_node)
        edge_spec = _extract_absorption_edge(edge_scopes, doc, state=state, th_rad=th_rad)

        prof_base = cls(
            lines=tuple(lines),
            ymin_on_ymax=ymin_val,
            no_th_dependence=no_th,
            calculate_lam=calc_lam,
            explicit_lam=explicit_lam,
            lam_seed=lam_seed,
            absorption_edge=None,
            lo_th_evals=tuple(lo_th_fns) if any(fn is not None for fn in lo_th_fns) else None,
        )
        if edge_spec is not None and edge_spec.reference_lam is None:
            edge_spec = replace(edge_spec, reference_lam=prof_base.effective_wavelength())
        return replace(prof_base, absorption_edge=edge_spec) if edge_spec is not None else prof_base

    def reference_line(self) -> EmissionLine:
        """Return the `lo_ref` component if marked, otherwise the component with largest `la`."""
        return self._ref_line

    def _compute_calculated_lam(self, seed: float | None = None) -> float:
        """Locate local maximum near seed of unweighted sum of component profiles (lh/lg in A)."""
        seed_val = float(seed if seed is not None else (
            self.lam_seed if self.lam_seed is not None else self.reference_line().lo
        ))
        widths = [max(ln.lh, ln.lg) for ln in self.lines if ln.lh > 0.0 or ln.lg > 0.0]
        if not widths:
            return seed_val
        min_w = min(widths)

        def _obj(lam_x: float) -> float:
            return sum(
                _voigt_unit_area_scalar(lam_x - ln.lo, ln.lg, ln.lh)
                for ln in self.lines
                if ln.lh > 0.0 or ln.lg > 0.0
            )

        # Hill-climb from seed to bracket the local maximum nearest seed
        step = max(1e-6, min(min_w * 0.02, 5e-4))
        f0 = _obj(seed_val)
        f_plus = _obj(seed_val + 1e-8)
        f_minus = _obj(seed_val - 1e-8)
        if f_plus > f0:
            direction = 1.0
        elif f_minus > f0:
            direction = -1.0
        else:
            return seed_val

        x_prev = seed_val
        f_prev = f0
        x_curr = seed_val + direction * step
        f_curr = _obj(x_curr)
        for _ in range(5000):
            if f_curr <= f_prev:
                break
            x_prev, f_prev = x_curr, f_curr
            x_curr = x_curr + direction * step
            f_curr = _obj(x_curr)

        lo_b = min(seed_val, x_curr)
        hi_b = max(seed_val, x_curr)
        from scipy import optimize as _scipy_opt  # type: ignore[import-untyped]

        res = _scipy_opt.minimize_scalar(
            lambda x: -_obj(x),
            bounds=(lo_b, hi_b),
            method="bounded",
            options={"xatol": 1e-12},
        )
        return float(res.x)

    def effective_wavelength(self) -> float:
        """Return reference wavelength `Lam` (explicit_lam > lo_ref > calculate_lam > max-la)."""
        if self._effective_lam is not None:
            return self._effective_lam
        val = self._compute_calculated_lam()
        object.__setattr__(self, "_effective_lam", val)
        return val

    def component_widths_2th(
        self,
        th_rad: float | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project milli-Angstrom (`lh`, `lg`) FWHM into 2-theta degrees for each line."""
        lam_ref = self.effective_wavelength()
        if lam_ref == 0.0:
            raise ValueError("Reference wavelength Lam cannot be zero for 2theta width projection")
        tan_th = np.tan(th_rad)
        lh_arr = self._lh_arr
        lg_arr = self._lg_arr
        scale = (_MA_TO_A / lam_ref) * tan_th * _TWO_RAD_TO_DEG
        if np.ndim(th_rad) == 0:
            return lh_arr * float(scale), lg_arr * float(scale)
        return lh_arr[..., None] * scale, lg_arr[..., None] * scale

    def scale_empirical_widths(self, ref_width: float | np.ndarray) -> np.ndarray:
        """Scale an empirical `peak_type` width (`pv_fwhm`, `h1`, `h2`) across emission lines by `lh_k / lh_ref`."""
        lh_ref = self._ref_line.lh
        if lh_ref == 0.0:
            raise ValueError("Reference emission line has lh == 0; cannot scale empirical peak width")
        ratios = self._lh_arr / lh_ref
        if np.ndim(ref_width) == 0:
            return float(ref_width) * ratios
        return ratios[..., None] * np.asarray(ref_width, dtype=float)

    def _resolve_lo_for_d(self, d_spacing: float) -> np.ndarray:
        """Return component wavelengths ``lo`` evaluated at reflection ``d_spacing``."""
        if self.lo_th_evals is None:
            return self._lo_arr
        lo_arr = self._lo_arr.copy()
        lam_ref = self.effective_wavelength()
        th_base = (
            math.asin(lam_ref / (2.0 * d_spacing))
            if (lam_ref != 0.0 and abs(lam_ref / (2.0 * d_spacing)) <= 1.0)
            else 0.5
        )
        for k_idx, fn in enumerate(self.lo_th_evals):
            if fn is None:
                continue
            th_k = th_base
            if not self.no_th_dependence:
                r0 = lo_arr[k_idx] / (2.0 * d_spacing)
                if abs(r0) <= 1.0:
                    th_k = math.asin(r0)
            lo_val = float(fn(th_k))
            if not self.no_th_dependence:
                r1 = lo_val / (2.0 * d_spacing)
                if abs(r1) <= 1.0:
                    lo_val = float(fn(math.asin(r1)))
            lo_arr[k_idx] = lo_val
        return lo_arr

    def _resolve_lo_for_d_batch(self, d_vec: np.ndarray) -> np.ndarray:
        """Return ``(N, K)`` component wavelengths ``lo`` for ``d_vec[N]``."""
        n = int(d_vec.shape[0])
        k = int(self._lo_arr.shape[0])
        lo_mat = np.broadcast_to(self._lo_arr[None, :], (n, k)).copy()
        if self.lo_th_evals is None:
            return lo_mat
        lam_ref = self.effective_wavelength()
        if lam_ref != 0.0:
            r_ref = lam_ref / (2.0 * d_vec)
            valid_ref = np.abs(r_ref) <= 1.0
            th_base = np.where(valid_ref, np.arcsin(np.where(valid_ref, r_ref, 0.0)), 0.5)
        else:
            th_base = np.full(n, 0.5, dtype=np.float64)
        for k_idx, fn in enumerate(self.lo_th_evals):
            if fn is None:
                continue
            if self.no_th_dependence:
                lo_mat[:, k_idx] = np.fromiter((float(fn(float(t))) for t in th_base), dtype=np.float64, count=n)
            else:
                r0 = self._lo_arr[k_idx] / (2.0 * d_vec)
                v0 = np.abs(r0) <= 1.0
                th_k = np.where(v0, np.arcsin(np.where(v0, r0, 0.0)), th_base)
                vals = np.fromiter((float(fn(float(t))) for t in th_k), dtype=np.float64, count=n)
                r1 = vals / (2.0 * d_vec)
                v1 = np.abs(r1) <= 1.0
                th_k1 = np.where(v1, np.arcsin(np.where(v1, r1, 0.0)), th_k)
                lo_mat[:, k_idx] = np.fromiter((float(fn(float(t))) for t in th_k1), dtype=np.float64, count=n)
        return lo_mat

    def _resolve_lo_for_th_batch(self, th_rad_vec: np.ndarray) -> np.ndarray:
        """Return ``(N, K)`` component wavelengths ``lo`` at ``th_rad_vec[N]``."""
        n = int(th_rad_vec.shape[0])
        k = int(self._lo_arr.shape[0])
        lo_mat = np.broadcast_to(self._lo_arr[None, :], (n, k)).copy()
        if self.lo_th_evals is None:
            return lo_mat
        for k_idx, fn in enumerate(self.lo_th_evals):
            if fn is None:
                continue
            lo_mat[:, k_idx] = np.fromiter((float(fn(float(t))) for t in th_rad_vec), dtype=np.float64, count=n)
        return lo_mat

    def project_d_spacing(self, d_spacing: float) -> EmissionComponent2Th:
        """Project emission lines into 2-theta for a reflection with spacing ``d_spacing`` (A)."""
        if d_spacing <= 0.0:
            raise ValueError("d_spacing must be > 0")
        lam_ref = self.effective_wavelength()
        lo_arr = self._resolve_lo_for_d(d_spacing)
        la_arr = self._la_arr

        if self.no_th_dependence:
            if lam_ref != 0.0:
                ratio_ref = lam_ref / (2.0 * d_spacing)
                if abs(ratio_ref) <= 1.0:
                    th_ref = math.asin(ratio_ref)
                    two_th_ref = 2.0 * math.degrees(th_ref)
                else:
                    th_ref = math.nan
                    two_th_ref = math.nan
            else:
                th_ref = 0.0
                two_th_ref = 0.0
            two_th = two_th_ref + lo_arr
            if lam_ref != 0.0 and not math.isnan(th_ref):
                fw_l, fw_g = self.component_widths_2th(th_ref)
            else:
                fw_l = np.zeros_like(lo_arr)
                fw_g = np.zeros_like(lo_arr)
            return EmissionComponent2Th(
                two_theta_deg=two_th,
                weights=la_arr,
                fwhm_lor_deg=fw_l,
                fwhm_gauss_deg=fw_g,
                wavelengths_a=lo_arr,
            )

        ratios = lo_arr / (2.0 * d_spacing)
        valid = np.abs(ratios) <= 1.0
        two_th = np.full(lo_arr.shape, np.nan, dtype=float)
        two_th[valid] = np.degrees(2.0 * np.arcsin(ratios[valid]))

        if lam_ref != 0.0 and abs(lam_ref / (2.0 * d_spacing)) <= 1.0:
            th_ref = math.asin(lam_ref / (2.0 * d_spacing))
            fw_l, fw_g = self.component_widths_2th(th_ref)
        else:
            # Fallback to per-line Bragg angle when reference line is beyond 2d
            th_lines = np.where(valid, np.radians(0.5 * two_th), np.nan)
            denom = lam_ref if lam_ref != 0.0 else 1.0
            fw_l = np.where(valid, (_MA_TO_A * self._lh_arr / denom) * np.tan(th_lines) * _TWO_RAD_TO_DEG, np.nan)
            fw_g = np.where(valid, (_MA_TO_A * self._lg_arr / denom) * np.tan(th_lines) * _TWO_RAD_TO_DEG, np.nan)

        return EmissionComponent2Th(
            two_theta_deg=two_th,
            weights=la_arr,
            fwhm_lor_deg=fw_l,
            fwhm_gauss_deg=fw_g,
            wavelengths_a=lo_arr,
        )

    def project_two_theta(self, two_theta_deg: float) -> EmissionComponent2Th:
        """Project emission lines around a reference Bragg position ``two_theta_deg``."""
        th_rad = math.radians(0.5 * two_theta_deg)
        lam_ref = self.effective_wavelength()
        if self.lo_th_evals is not None:
            lo_arr = self._lo_arr.copy()
            for k_idx, fn in enumerate(self.lo_th_evals):
                if fn is not None:
                    lo_arr[k_idx] = float(fn(th_rad))
        else:
            lo_arr = self._lo_arr
        la_arr = self._la_arr

        if self.no_th_dependence:
            two_th = two_theta_deg + lo_arr
            if lam_ref != 0.0:
                fw_l, fw_g = self.component_widths_2th(th_rad)
            else:
                fw_l = np.zeros_like(lo_arr)
                fw_g = np.zeros_like(lo_arr)
            return EmissionComponent2Th(
                two_theta_deg=two_th,
                weights=la_arr,
                fwhm_lor_deg=fw_l,
                fwhm_gauss_deg=fw_g,
                wavelengths_a=lo_arr,
            )

        if lam_ref == 0.0:
            raise ValueError("Reference wavelength Lam cannot be zero in Bragg dispersion mode")
        ratios = (lo_arr / lam_ref) * math.sin(th_rad)
        valid = np.abs(ratios) <= 1.0
        two_th = np.full(lo_arr.shape, np.nan, dtype=float)
        two_th[valid] = np.degrees(2.0 * np.arcsin(ratios[valid]))
        fw_l, fw_g = self.component_widths_2th(th_rad)
        return EmissionComponent2Th(
            two_theta_deg=two_th,
            weights=la_arr,
            fwhm_lor_deg=fw_l,
            fwhm_gauss_deg=fw_g,
            wavelengths_a=lo_arr,
        )

    def project_d_spacings_batch(
        self, d_arr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized batch projection over ``d_arr[N]`` -> ``(th2[N,K], weights[K], fw_l[N,K], fw_g[N,K])``."""
        d_vec = np.asarray(d_arr, dtype=np.float64)
        n = int(d_vec.shape[0])
        k = int(self._lo_arr.shape[0])
        if n == 0:
            empty = np.empty((0, k), dtype=np.float64)
            return empty, self._la_arr, empty, empty
        if np.any(d_vec <= 0.0):
            raise ValueError("d_spacing must be > 0")
        lam_ref = self.effective_wavelength()
        _pd_cache = getattr(self, "_proj_d_cache", None)
        if _pd_cache is None:
            _pd_cache = []
            try:
                object.__setattr__(self, "_proj_d_cache", _pd_cache)
            except Exception:
                _pd_cache = None
        if _pd_cache is not None and n >= 16:
            for _pd_i, (_ck_n, _ck_lam, _ck_d, _ck_t, _ck_l, _ck_g) in enumerate(_pd_cache):
                if _ck_n == n and _ck_lam == lam_ref and (_ck_d is d_vec or np.array_equal(_ck_d, d_vec)):
                    if _pd_i > 0:
                        _pd_cache.insert(0, _pd_cache.pop(_pd_i))
                    return _ck_t.copy(), self._la_arr, _ck_l.copy(), _ck_g.copy()
        if self.lo_th_evals is None and n >= 16:
            from crystra.physics._native_bridge import get_native_physics

            phys = get_native_physics()
            if phys is not None:
                two_th, fw_l, fw_g = phys.project_emission_d_spacings(
                    np.ascontiguousarray(d_vec, dtype=np.float64),
                    np.ascontiguousarray(self._lo_arr, dtype=np.float64),
                    np.ascontiguousarray(self._lh_arr, dtype=np.float64),
                    np.ascontiguousarray(self._lg_arr, dtype=np.float64),
                    float(lam_ref),
                    bool(self.no_th_dependence),
                )
                if _pd_cache is not None:
                    _pd_cache.insert(0, (n, lam_ref, d_vec.copy(), two_th.copy(), fw_l.copy(), fw_g.copy()))
                    if len(_pd_cache) > 4:
                        _pd_cache.pop()
                return two_th, self._la_arr, fw_l, fw_g
        lo_row = self._resolve_lo_for_d_batch(d_vec) if self.lo_th_evals is not None else self._lo_arr[None, :]
        lh_row = self._lh_arr[None, :]
        lg_row = self._lg_arr[None, :]

        if self.no_th_dependence:
            if lam_ref != 0.0:
                ratio_ref = lam_ref / (2.0 * d_vec)
                valid_ref = np.abs(ratio_ref) <= 1.0
                th_ref = np.where(valid_ref, np.arcsin(np.where(valid_ref, ratio_ref, 0.0)), np.nan)
                two_th_ref = np.degrees(2.0 * th_ref)
                scale = np.where(valid_ref, (_MA_TO_A / lam_ref) * np.tan(th_ref) * _TWO_RAD_TO_DEG, 0.0)
            else:
                two_th_ref = np.zeros(n, dtype=np.float64)
                scale = np.zeros(n, dtype=np.float64)
            two_th = two_th_ref[:, None] + lo_row
            fw_l = scale[:, None] * lh_row
            fw_g = scale[:, None] * lg_row
            return two_th, self._la_arr, fw_l, fw_g

        ratios = lo_row / (2.0 * d_vec[:, None])
        valid = np.abs(ratios) <= 1.0
        two_th = np.where(valid, np.degrees(2.0 * np.arcsin(np.where(valid, ratios, 0.0))), np.nan)

        denom = lam_ref if lam_ref != 0.0 else 1.0
        if lam_ref != 0.0:
            ratio_ref = lam_ref / (2.0 * d_vec)
            ref_ok = np.abs(ratio_ref) <= 1.0
        else:
            ratio_ref = np.zeros(n, dtype=np.float64)
            ref_ok = np.zeros(n, dtype=bool)

        if np.all(ref_ok):
            th_ref = np.arcsin(ratio_ref)
            scale = (_MA_TO_A / lam_ref) * np.tan(th_ref) * _TWO_RAD_TO_DEG
            fw_l = scale[:, None] * lh_row
            fw_g = scale[:, None] * lg_row
        else:
            th_ref = np.where(ref_ok, np.arcsin(np.where(ref_ok, ratio_ref, 0.0)), np.nan)
            scale_ref = (_MA_TO_A / denom) * np.tan(th_ref) * _TWO_RAD_TO_DEG
            th_lines = np.where(valid, np.radians(0.5 * two_th), np.nan)
            scale_lines = (_MA_TO_A / denom) * np.tan(th_lines) * _TWO_RAD_TO_DEG
            eff_scale = np.where(ref_ok[:, None], scale_ref[:, None], np.where(valid, scale_lines, np.nan))
            fw_l = eff_scale * lh_row
            fw_g = eff_scale * lg_row

        return two_th, self._la_arr, fw_l, fw_g

    def project_two_thetas_batch(
        self, th2_arr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized batch projection over ``th2_arr[N]`` -> ``(th2[N,K], weights[K], fw_l[N,K], fw_g[N,K])``."""
        th2_vec = np.asarray(th2_arr, dtype=np.float64)
        n = int(th2_vec.shape[0])
        k = int(self._lo_arr.shape[0])
        if n == 0:
            empty = np.empty((0, k), dtype=np.float64)
            return empty, self._la_arr, empty, empty
        lam_ref = self.effective_wavelength()
        if (
            n == 1
            and k == 1
            and self.lo_th_evals is None
            and not self.no_th_dependence
            and lam_ref != 0.0
            and abs(float(self._lo_arr[0]) - lam_ref) <= 1e-15
        ):
            th2_0 = float(th2_vec[0])
            th_r = math.radians(0.5 * th2_0)
            scale0 = (_MA_TO_A / lam_ref) * math.tan(th_r) * _TWO_RAD_TO_DEG
            return (
                np.array([[th2_0]], dtype=np.float64),
                self._la_arr,
                np.array([[scale0 * float(self._lh_arr[0])]], dtype=np.float64),
                np.array([[scale0 * float(self._lg_arr[0])]], dtype=np.float64),
            )
        if self.lo_th_evals is None and n >= 16 and (self.no_th_dependence or lam_ref != 0.0):
            from crystra.physics._native_bridge import get_native_physics

            phys = get_native_physics()
            if phys is not None:
                two_th, fw_l, fw_g = phys.project_emission_two_thetas(
                    np.ascontiguousarray(th2_vec, dtype=np.float64),
                    np.ascontiguousarray(self._lo_arr, dtype=np.float64),
                    np.ascontiguousarray(self._lh_arr, dtype=np.float64),
                    np.ascontiguousarray(self._lg_arr, dtype=np.float64),
                    float(lam_ref),
                    bool(self.no_th_dependence),
                )
                return two_th, self._la_arr, fw_l, fw_g
        th_rad = np.radians(0.5 * th2_vec)
        lo_row = self._resolve_lo_for_th_batch(th_rad) if self.lo_th_evals is not None else self._lo_arr[None, :]
        lh_row = self._lh_arr[None, :]
        lg_row = self._lg_arr[None, :]

        if self.no_th_dependence:
            two_th = th2_vec[:, None] + lo_row
            if lam_ref != 0.0:
                scale = (_MA_TO_A / lam_ref) * np.tan(th_rad) * _TWO_RAD_TO_DEG
                fw_l = scale[:, None] * lh_row
                fw_g = scale[:, None] * lg_row
            else:
                fw_l = np.zeros((n, k), dtype=np.float64)
                fw_g = np.zeros((n, k), dtype=np.float64)
            return two_th, self._la_arr, fw_l, fw_g

        if lam_ref == 0.0:
            raise ValueError("Reference wavelength Lam cannot be zero in Bragg dispersion mode")
        ratios = (lo_row / lam_ref) * np.sin(th_rad)[:, None]
        valid = np.abs(ratios) <= 1.0
        two_th = np.where(valid, np.degrees(2.0 * np.arcsin(np.where(valid, ratios, 0.0))), np.nan)
        scale = (_MA_TO_A / lam_ref) * np.tan(th_rad) * _TWO_RAD_TO_DEG
        fw_l = scale[:, None] * lh_row
        fw_g = scale[:, None] * lg_row
        return two_th, self._la_arr, fw_l, fw_g

    def truncation_halfwidth(
        self,
        fwhm_lor: float,
        fwhm_gauss: float,
        line_weight: float,
        ref_peak_max: float,
    ) -> float:
        """Compute half-width ``dx > 0`` where ``line_weight * V(dx) == ymin_on_ymax * ref_peak_max``.

        No renormalization is performed on truncated tails.
        """
        thresh = self.ymin_on_ymax * ref_peak_max
        p0 = line_weight * _voigt_unit_area_scalar(0.0, fwhm_gauss, fwhm_lor)
        if p0 <= thresh or p0 <= 0.0:
            return 0.0
        if fwhm_gauss <= 0.0 and fwhm_lor > 0.0:
            return 0.5 * fwhm_lor * math.sqrt(p0 / thresh - 1.0)
        if fwhm_lor <= 0.0 and fwhm_gauss > 0.0:
            return (0.5 * fwhm_gauss / math.sqrt(math.log(2.0))) * math.sqrt(math.log(p0 / thresh))

        hi = max(fwhm_lor, fwhm_gauss, 1e-6)
        while line_weight * _voigt_unit_area_scalar(hi, fwhm_gauss, fwhm_lor) > thresh:
            hi *= 2.0
            if hi > 1e6:
                break
        from scipy import optimize as _scipy_opt  # type: ignore[import-untyped]

        return float(
            _scipy_opt.brentq(
                lambda dx: line_weight * _voigt_unit_area_scalar(dx, fwhm_gauss, fwhm_lor) - thresh,
                0.0,
                hi,
                xtol=1e-12,
            )
        )

    def edge_attenuation(
        self,
        wavelengths_a: np.ndarray,
        th_rad: float | np.ndarray = math.pi / 4.0,
    ) -> np.ndarray:
        """Evaluate the absorption edge transmission multiplier (or 1.0 if none)."""
        del th_rad
        lam = np.asarray(wavelengths_a, dtype=float)
        if self.absorption_edge is None:
            return np.ones_like(lam, dtype=float)
        return self.absorption_edge.edge_step(lam)

    def synthesize_wavelength_spectrum(
        self,
        lam_grid: np.ndarray | None = None,
        n_points: int = 1024,
        th_rad: float = math.pi / 4.0,
        *,
        normalize: bool = True,
        apply_truncation: bool = False,
        doc: InpDocument | None = None,
        state: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Synthesize continuous emission profile in Angstrom space."""
        if lam_grid is None:
            los = [ln.lo for ln in self.lines]
            widths_a = [max(ln.lh, ln.lg) * _MA_TO_A for ln in self.lines]
            pad = max(0.02, 20.0 * max(widths_a, default=1e-3))
            lo_min = min(los) - pad
            lo_max = max(los) + pad
            if self.absorption_edge is not None:
                lo_min = min(lo_min, self.absorption_edge.edge - 0.05)
                if self.absorption_edge.max_lam is not None:
                    lo_max = max(lo_max, min(self.absorption_edge.max_lam, max(los) + pad))
            grid = np.linspace(lo_min, lo_max, n_points, dtype=float)
        else:
            grid = np.asarray(lam_grid, dtype=float)

        ref_line = self.reference_line()
        ref_g = max(ref_line.lg * _MA_TO_A, 1e-6 if ref_line.lh <= 0.0 else 0.0)
        ref_l = ref_line.lh * _MA_TO_A
        ref_peak_max = ref_line.la * _voigt_unit_area_scalar(0.0, ref_g, ref_l)

        intensity = np.zeros_like(grid, dtype=float)
        for ln in self.lines:
            g_a = ln.lg * _MA_TO_A
            l_a = ln.lh * _MA_TO_A
            if g_a <= 0.0 and l_a <= 0.0:
                g_a = 1e-6
            dx = grid - ln.lo
            if g_a <= 0.0:
                comp = ln.la * (_TWO_OVER_PI / l_a) / (1.0 + 4.0 * (dx / l_a) ** 2)
            elif l_a <= 0.0:
                comp = ln.la * (_SQRT_LN2_PI / g_a) * np.exp(-_FOUR_LN2 * (dx / g_a) ** 2)
            else:
                sigma = g_a / (2.0 * math.sqrt(2.0 * math.log(2.0)))
                gamma = 0.5 * l_a
                inv_s2 = 1.0 / (sigma * math.sqrt(2.0))
                from crystra.physics._native_bridge import get_native_physics

                phys = get_native_physics()
                if phys is not None:
                    dx_c = np.ascontiguousarray(dx.ravel(), dtype=np.float64) * inv_s2
                    im_c = np.full(dx_c.shape, gamma * inv_s2, dtype=np.float64)
                    re_w = phys.faddeeva_re(dx_c, im_c).reshape(dx.shape)
                    comp = ln.la * (re_w / (sigma * math.sqrt(2.0 * math.pi)))
                else:
                    z = (dx + 1j * gamma) * inv_s2
                    from scipy import special as _scipy_special  # type: ignore[import-untyped]

                    comp = ln.la * (_scipy_special.wofz(z).real / (sigma * math.sqrt(2.0 * math.pi)))

            if apply_truncation:
                hw = self.truncation_halfwidth(l_a, g_a, ln.la, ref_peak_max)
                if hw <= 0.0:
                    comp = np.zeros_like(comp)
                else:
                    comp = np.where(np.abs(dx) <= hw, comp, 0.0)
            intensity += comp

        if self.absorption_edge is not None:
            lam_ref = self.effective_wavelength()
            intensity = self.absorption_edge.apply(
                grid,
                intensity,
                th_rad=th_rad,
                renormalize=True,
                reference_lam=lam_ref if lam_ref > 0.0 else None,
                integration_space="lambda" if self.no_th_dependence else "2theta",
                doc=doc,
                state=state,
            )

        if normalize and grid.size >= 2:
            area = _trapz(intensity, grid)
            if area > 0.0:
                intensity = intensity / area

        return grid, intensity


__all__ = [
    "AbsorptionEdgeSpec",
    "EmissionComponent2Th",
    "EmissionLine",
    "EmissionProfile",
    "apply_absorption_edge",
]
