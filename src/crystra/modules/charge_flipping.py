"""Ab initio 3D FFT Oszlanyi-Suto Charge Flipping module (#16)."""

from __future__ import annotations

from dataclasses import dataclass, field
import fnmatch
import functools
import math
from pathlib import Path
import random
import re
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from scipy import special as _scipy_special
from scipy.ndimage import maximum_filter

from crystra.crystal.hkl import (
    UnitCell,
    _canonical_hkl_key,
    _filter_systematic_absences,
    generate_hkls,
)
from crystra.crystal.io_formats import read_scr
from crystra.crystal.scattering import ScatteringFactorProvider
from crystra.crystal.symmetry import SpaceGroup
from crystra.data.registry import DataRegistry, get_default_registry
from crystra.modules._native_bridge import get_native_domain
from crystra.inp.ast_nodes import (
    AstNode,
    ChargeFlippingNode,
    DirectiveNode,
    ExprNode,
    InpDocument,
    LamNode,
    ParamDef,
    RestraintNode,
    RigidNode,
)
from crystra.inp.expr import (
    BinaryOpNode,
    CallNode,
    ConstantNode,
    EvalContext,
    ExprEvalError,
    LiteralNode,
    ScopedExprNode,
    UnaryOpNode,
    VarNode,
)
from crystra.solver.problem import (
    IterationSnapshot,
    ParamResult,
    SolverConfig,
    SolverError,
    build_scoped_eval_context,
)
from crystra.solver.runner import (
    RefinementResult,
    SessionContext,
    StructureResult,
    emit_feature_warning,
    register_mode,
)
from crystra.solver.sparse_a import read_a_matrix_file


class ChargeFlippingError(SolverError):
    """Domain, validation, or I/O error in Charge Flipping."""


@dataclass(frozen=True)
class PickAtomsConfig:
    """Configuration extracted from `pick_atoms` and `Pick` / `Pick_Best` directives."""

    pattern: str = "*"
    pick_when_expr: ExprNode | ParamDef | None = None
    activate_expr: ExprNode | ParamDef | None = None
    insert_expr: ExprNode | ParamDef | None = None
    omit_expr: ExprNode | ParamDef | None = None
    choose_to: float | None = None
    choose_from: float | None = None
    min_d: float = 0.8
    on_best_rewind: bool = False
    pick_best: bool = False


@dataclass(frozen=True)
class TangentConfig:
    """Karle-Hauptman tangent phase refinement configuration."""

    num_h_read_expr: ExprNode | ParamDef | None = None
    num_h_keep_expr: ExprNode | ParamDef | None = None
    num_k_read_expr: ExprNode | ParamDef | None = None
    min_triplets_per_h: int = 1
    max_triplets_per_h: int = 30
    scale_difference_expr: ExprNode | ParamDef | None = None


@dataclass(frozen=True)
class CfConfig:
    """Resolved Charge Flipping run configuration."""

    space_group: SpaceGroup
    cell: UnitCell
    source_kind: Literal["hkl", "a_matrix", "use_fc"]
    source_path: Path | None
    use_fc_path: Path | None
    is_neutron: bool
    flip_neutron: bool
    min_grid_spacing: float = 0.3
    frac_to_flip: float = 0.75
    user_threshold: float | None = None
    flip_regime: int = 1
    flip_regime_expr: ExprNode | ParamDef | None = None
    flip_equation_expr: ExprNode | ParamDef | None = None
    frac_weak: float = 0.0
    frac_weak_expr: ExprNode | ParamDef | None = None
    weak_phase_add_expr: ExprNode | ParamDef | None = None
    scale_weak_expr: ExprNode | ParamDef | None = None
    delete_obs_expr: ExprNode | ParamDef | None = None
    min_d_expr: ExprNode | ParamDef | None = None
    extend_sphere_d: float | None = None
    scale_aij: float = 1.0
    scale_f000: float = 0.0
    normalize_fcs: bool = True
    correct_for_f0: bool = True
    correct_for_temp: bool = True
    apply_exp_scale: bool = False
    apply_exp_scale_val: float | None = None
    no_f11: bool = False
    symmetry_obey_expr: ExprNode | ParamDef | None = None
    find_origin: bool = False
    randomize_initial_deg: float = 180.0
    randomize_new_cycle_expr: ExprNode | ParamDef | None = None
    break_cycle_expr: ExprNode | ParamDef | None = None
    tangent: TangentConfig | None = None
    pick_atoms: PickAtomsConfig | None = None
    atom_composition: dict[str, float] = field(default_factory=dict)
    out_fc_path: Path | None = None
    mirror_data_fc_path: Path | None = None
    iters: int = 100
    seed: int = 12345
    ewald_sphere_d: float | None = None
    scale_density_below_expr: ExprNode | ParamDef | None = None
    histogram_match_expr: ExprNode | ParamDef | None = None
    hm_size_limit: float = 1.0
    hm_covalent_fwhm: float = 1.0


@dataclass(frozen=True)
class CfAtomPeak:
    """Candidate atomic site extracted from Charge Flipping density map."""

    label: str
    element: str
    x: float
    y: float
    z: float
    height: float
    multiplicity: int = 1
    occ: float = 1.0
    beq: float = 0.5


@dataclass
class ChargeFlippingResult:
    """Complete Charge Flipping output state, phased structure factors, and picked sites."""

    r_factor: float
    r_factor_1: float
    r_factor_2: float
    iters_run: int
    cycles_run: int
    iters_since_last_best: int
    n_obs_above_d_min: int
    n_total_merged: int
    tangent_num_h_read: int
    ewald_sphere_d: float
    grid_shape: tuple[int, int, int]
    converged: bool
    hkls: np.ndarray
    f_obs: np.ndarray
    f_real: np.ndarray
    f_imag: np.ndarray
    density_grid: np.ndarray
    picked_sites: tuple[CfAtomPeak, ...] = ()
    fc_path: Path | None = None
    mirror_fc_path: Path | None = None
    history: list[dict[str, float]] = field(default_factory=list)
    tangent_num_h_keep: int = 0
    tangent_num_k_read: int = 0


# ---------------------------------------------------------------------------
# `.Fc` File I/O
# ---------------------------------------------------------------------------


def read_fc_file(path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read an ASCII `.Fc` file (`h k l Re Im`) into `(hkls, f_real, f_imag)`."""
    p = Path(path)
    if not p.is_file():
        raise ChargeFlippingError(f".Fc file not found: {p}")
    text = p.read_text(encoding="utf-8", errors="replace")
    hs: list[int] = []
    ks: list[int] = []
    ls: list[int] = []
    f_re: list[float] = []
    f_im: list[float] = []

    for lineno, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith(("'", "#")):
            continue
        parts = s.split()
        if len(parts) < 5:
            raise ChargeFlippingError(f"Malformed .Fc row at {p}:{lineno}: {line!r}")
        try:
            h = int(parts[0])
            k = int(parts[1])
            l = int(parts[2])
            re_v = float(parts[3])
            im_v = float(parts[4])
        except ValueError as exc:
            raise ChargeFlippingError(f"Corrupt .Fc numeric value at {p}:{lineno}: {line!r}") from exc
        if not (math.isfinite(re_v) and math.isfinite(im_v)):
            raise ChargeFlippingError(f"Non-finite .Fc value at {p}:{lineno}: {line!r}")
        hs.append(h)
        ks.append(k)
        ls.append(l)
        f_re.append(re_v)
        f_im.append(im_v)

    if not hs:
        raise ChargeFlippingError(f".Fc file contains no reflections: {p}")

    hkls = np.column_stack([np.asarray(hs, dtype=np.int64), np.asarray(ks, dtype=np.int64), np.asarray(ls, dtype=np.int64)])
    return hkls, np.asarray(f_re, dtype=np.float64), np.asarray(f_im, dtype=np.float64)


def write_fc_file(
    path: Path | str,
    hkls: np.ndarray,
    f_real: np.ndarray,
    f_imag: np.ndarray,
) -> Path:
    """Write an ASCII `.Fc` file (`h k l Re Im`)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    h_arr = np.asarray(hkls, dtype=np.int64)
    re_arr = np.asarray(f_real, dtype=np.float64)
    im_arr = np.asarray(f_imag, dtype=np.float64)
    lines = [
        f"{int(h_arr[i, 0]):5d} {int(h_arr[i, 1]):5d} {int(h_arr[i, 2]):5d} "
        f"{float(re_arr[i]):14.6f} {float(im_arr[i]):14.6f}"
        for i in range(h_arr.shape[0])
    ]
    p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# AST / Expression Helpers
# ---------------------------------------------------------------------------


_A_MAT_HKL_RE = re.compile(r"_([pm]\d+)_([pm]\d+)_([pm]\d+)$")


def _parse_hkl_from_a_name(name: str) -> tuple[int, int, int] | None:
    m = _A_MAT_HKL_RE.search(name.strip())
    if m is None:
        return None

    def _dec(tok: str) -> int:
        val = int(tok[1:])
        return -val if tok[0] == "m" else val

    return (_dec(m.group(1)), _dec(m.group(2)), _dec(m.group(3)))


def _eval_cf_val(
    raw: Any,
    doc: InpDocument,
    node: AstNode,
    ctx: EvalContext | None = None,
) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, ExprNode):
        ev_ctx = ctx or doc.make_eval_context(scope_node=node)
        return float(raw.eval_float(ev_ctx))
    if isinstance(raw, ParamDef):
        if raw.expr is None:
            return float(raw.initial_value)
        ev_ctx = ctx or doc.make_eval_context(scope_node=raw.owner_node or node)
        return float(raw.expr.eval_float(ev_ctx))
    return None


def _eval_cf_flag(
    raw: Any,
    doc: InpDocument,
    node: AstNode,
    ctx: EvalContext | None = None,
    *,
    default: bool = False,
) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    val = _eval_cf_val(raw, doc, node, ctx)
    if val is None:
        return default
    return abs(val) > 1e-12


def _contains_random_call(expr: ExprNode) -> bool:
    if isinstance(expr, CallNode):
        if expr.func in ("Rand", "Rand_Normal", "Break", "Break_Cycle"):
            return True
        return any(_contains_random_call(a) for a in expr.args)
    if isinstance(expr, BinaryOpNode):
        return _contains_random_call(expr.left) or _contains_random_call(expr.right)
    if isinstance(expr, UnaryOpNode):
        return _contains_random_call(expr.operand)
    if isinstance(expr, (ConstantNode, ScopedExprNode)):
        return _contains_random_call(expr.inner)
    return False


def _resolve_cf_wavelength(doc: InpDocument, cf_node: AstNode) -> float | None:
    for scope in (cf_node, doc.root):
        for ch in scope.children:
            if isinstance(ch, LamNode):
                lo_p = ch.node_params.get("lo", ch.attrs.get("lo"))
                v = _eval_cf_val(lo_p, doc, ch)
                if v is not None and math.isfinite(v) and v > 0.0:
                    return float(v)
        lo_p = scope.node_params.get("lo", scope.attrs.get("lo"))
        v = _eval_cf_val(lo_p, doc, scope)
        if v is not None and math.isfinite(v) and v > 0.0:
            return float(v)
    return None


def _eval_expr_vectorized(
    node: ExprNode,
    ctx: EvalContext,
    val_arr: np.ndarray,
) -> np.ndarray | None:
    """Fast vectorized numpy evaluation of CAS expressions referencing `Val`."""
    if isinstance(node, LiteralNode) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return np.full_like(val_arr, float(node.value), dtype=np.float64)
    if isinstance(node, ConstantNode):
        if "Val" in node.referenced_vars(ctx.functions):
            return None
        return np.full_like(val_arr, float(node.eval_float(ctx)), dtype=np.float64)
    if isinstance(node, VarNode):
        if node.name == "Val":
            return np.asarray(val_arr, dtype=np.float64)
        return np.full_like(val_arr, float(node.eval_float(ctx)), dtype=np.float64)
    if isinstance(node, ScopedExprNode):
        if node.scope_node is not None:
            return None
        return _eval_expr_vectorized(node.inner, ctx, val_arr)
    if isinstance(node, UnaryOpNode) and node.bang_candidate_name is None:
        sub = _eval_expr_vectorized(node.operand, ctx, val_arr)
        if sub is None:
            return None
        if node.op == "-":
            return -sub
        if node.op == "+":
            return sub
        if node.op == "!":
            return np.where(sub != 0.0, 0.0, 1.0)
        return None
    if isinstance(node, BinaryOpNode):
        lv = _eval_expr_vectorized(node.left, ctx, val_arr)
        rv = _eval_expr_vectorized(node.right, ctx, val_arr)
        if lv is None or rv is None:
            return None
        op = node.op
        if op == "+":
            return lv + rv
        if op == "-":
            return lv - rv
        if op == "*":
            return lv * rv
        if op == "/":
            return np.where(np.abs(rv) > 1e-15, lv / np.where(np.abs(rv) > 1e-15, rv, 1.0), 0.0)
        if op == "^":
            return np.power(lv, rv)
        if op == "<":
            return np.where(lv < rv, 1.0, 0.0)
        if op == "<=":
            return np.where(lv <= rv, 1.0, 0.0)
        if op == ">":
            return np.where(lv > rv, 1.0, 0.0)
        if op == ">=":
            return np.where(lv >= rv, 1.0, 0.0)
        if op == "==":
            return np.where(lv == rv, 1.0, 0.0)
        if op == "!=":
            return np.where(lv != rv, 1.0, 0.0)
        if op == "&&":
            return np.where((lv != 0.0) & (rv != 0.0), 1.0, 0.0)
        if op == "||":
            return np.where((lv != 0.0) | (rv != 0.0), 1.0, 0.0)
        return None
    if isinstance(node, CallNode):
        fn = node.func
        args = node.args
        if "Val" not in node.referenced_vars(ctx.functions) and not _contains_random_call(node):
            return np.full_like(val_arr, float(node.eval_float(ctx)), dtype=np.float64)
        if fn == "If" and len(args) == 3:
            c = _eval_expr_vectorized(args[0], ctx, val_arr)
            t = _eval_expr_vectorized(args[1], ctx, val_arr)
            f = _eval_expr_vectorized(args[2], ctx, val_arr)
            if c is None or t is None or f is None:
                return None
            return np.where(c != 0.0, t, f)
        if fn == "And" and len(args) >= 1:
            eval_a = [_eval_expr_vectorized(a, ctx, val_arr) for a in args]
            if any(a is None for a in eval_a):
                return None
            acc = np.ones_like(val_arr, dtype=bool)
            for a in eval_a:
                assert a is not None
                acc &= (a != 0.0)
            return np.where(acc, 1.0, 0.0)
        if fn == "Or" and len(args) >= 1:
            eval_o = [_eval_expr_vectorized(a, ctx, val_arr) for a in args]
            if any(a is None for a in eval_o):
                return None
            acc = np.zeros_like(val_arr, dtype=bool)
            for a in eval_o:
                assert a is not None
                acc |= (a != 0.0)
            return np.where(acc, 1.0, 0.0)
        eval_args = [_eval_expr_vectorized(a, ctx, val_arr) for a in args]
        if any(a is None for a in eval_args):
            return None
        arrs = [a for a in eval_args if a is not None]
        if fn == "Abs" and len(arrs) == 1:
            return np.abs(arrs[0])
        if fn == "Sign" and len(arrs) == 1:
            return np.sign(arrs[0])
        if fn == "Sqrt" and len(arrs) == 1:
            return np.sqrt(np.maximum(0.0, arrs[0]))
        if fn == "Exp" and len(arrs) == 1:
            return np.exp(np.clip(arrs[0], -50.0, 50.0))
        if fn == "Ln" and len(arrs) == 1:
            return np.log(np.maximum(arrs[0], 1e-15))
        if fn in ("Log", "Log10") and len(arrs) == 1:
            return np.log10(np.maximum(arrs[0], 1e-15))
        if fn == "Sin" and len(arrs) == 1:
            return np.sin(arrs[0])
        if fn in ("Cos", "Cos_Approx") and len(arrs) == 1:
            return np.cos(arrs[0])
        if fn == "Tan" and len(arrs) == 1:
            return np.tan(arrs[0])
        if fn == "Sinh" and len(arrs) == 1:
            return np.sinh(arrs[0])
        if fn == "Cosh" and len(arrs) == 1:
            return np.cosh(arrs[0])
        if fn == "Tanh" and len(arrs) == 1:
            return np.tanh(arrs[0])
        if fn in ("ArcSin", "Asin") and len(arrs) == 1:
            return np.arcsin(np.clip(arrs[0], -1.0, 1.0))
        if fn in ("ArcCos", "Acos") and len(arrs) == 1:
            return np.arccos(np.clip(arrs[0], -1.0, 1.0))
        if fn in ("ArcTan", "Atan") and len(arrs) == 1:
            return np.arctan(arrs[0])
        if fn in ("ArcTan2", "Atan2") and len(arrs) == 2:
            return np.arctan2(arrs[0], arrs[1])
        if fn == "Floor" and len(arrs) == 1:
            return np.floor(arrs[0])
        if fn == "Ceil" and len(arrs) == 1:
            return np.ceil(arrs[0])
        if fn == "Int" and len(arrs) == 1:
            return np.trunc(arrs[0])
        if fn == "Round" and len(arrs) == 1:
            return np.where(arrs[0] != 0.0, np.copysign(np.floor(np.abs(arrs[0]) + 0.5), arrs[0]), 0.0)
        if fn == "Erf_Approx" and len(arrs) == 1:
            return _scipy_special.erf(arrs[0])
        if fn == "Erfc_Approx" and len(arrs) == 1:
            return _scipy_special.erfc(arrs[0])
        if fn == "Min" and len(arrs) >= 1:
            return functools.reduce(np.minimum, arrs)
        if fn == "Max" and len(arrs) >= 1:
            return functools.reduce(np.maximum, arrs)
        if fn == "Pow" and len(arrs) == 2:
            return np.power(arrs[0], arrs[1])
        if fn == "Mod" and len(arrs) == 2:
            return np.mod(arrs[0], np.where(np.abs(arrs[1]) > 1e-15, arrs[1], 1.0))
        return None
    return None


def _eval_flip_equation(
    raw_eq: Any,
    vals_below: np.ndarray,
    doc: InpDocument,
    node: AstNode,
    ctx: EvalContext,
) -> np.ndarray:
    """Evaluate `flip_equation` on below-threshold density voxels `vals_below`."""
    if isinstance(raw_eq, (int, float)):
        return np.full_like(vals_below, float(raw_eq), dtype=np.float64)
    expr: ExprNode | None = None
    if isinstance(raw_eq, ParamDef):
        if raw_eq.expr is None:
            return np.full_like(vals_below, float(raw_eq.initial_value), dtype=np.float64)
        expr = raw_eq.expr
    elif isinstance(raw_eq, ExprNode):
        expr = raw_eq
    if expr is None:
        return -vals_below

    refs = expr.referenced_vars(doc.functions)
    if "Val" not in refs:
        scalar = float(expr.eval_float(ctx))
        return np.full_like(vals_below, scalar, dtype=np.float64)

    vec = _eval_expr_vectorized(expr, ctx, vals_below)
    if vec is not None:
        return vec

    out = np.empty_like(vals_below, dtype=np.float64)
    prev_val = ctx.reserved.get("Val")
    try:
        for i in range(vals_below.size):
            ctx.reserved["Val"] = float(vals_below[i])
            out[i] = float(expr.eval_float(ctx))
    finally:
        if prev_val is None:
            ctx.reserved.pop("Val", None)
        else:
            ctx.reserved["Val"] = prev_val
    return out


def _resolve_file(raw: str, base_dir: Path | None) -> Path:
    p = Path(str(raw).strip().strip('"'))
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return p


def _find_cf_node(doc: InpDocument) -> ChargeFlippingNode | None:
    for node in doc.root.iter_subtree():
        if isinstance(node, ChargeFlippingNode) or node.node_type == "charge_flipping":
            return node  # type: ignore[return-value]
    return None


def _extract_pick_atoms_config(cf_node: ChargeFlippingNode, doc: InpDocument) -> PickAtomsConfig | None:
    pick_dir: DirectiveNode | None = None
    for ch in cf_node.children:
        if isinstance(ch, DirectiveNode) and ch.keyword == "pick_atoms":
            pick_dir = ch
            break

    # Resolve pick_atoms_when between pick_dir and cf_node by source order (highest ParamDef.id)
    pick_when_dir = (
        pick_dir.node_params.get("pick_atoms_when", pick_dir.attrs.get("pick_atoms_when"))
        if pick_dir is not None
        else None
    )
    pick_when_cf = cf_node.node_params.get("pick_atoms_when", cf_node.attrs.get("pick_atoms_when"))
    if pick_when_dir is not None and pick_when_cf is not None:
        id_dir = pick_when_dir.id if isinstance(pick_when_dir, ParamDef) else -1
        id_cf = pick_when_cf.id if isinstance(pick_when_cf, ParamDef) else -1
        pick_when = pick_when_dir if id_dir >= id_cf else pick_when_cf
    else:
        pick_when = pick_when_dir if pick_when_dir is not None else pick_when_cf

    pick_best = bool(cf_node.attrs.get("on_best_rewind")) or (
        pick_dir is not None and bool(pick_dir.attrs.get("on_best_rewind"))
    )
    if pick_dir is None and pick_when is None and not pick_best:
        return None

    pat = "*"
    if pick_dir is not None:
        if pick_dir.args:
            pat = str(pick_dir.args[0])
        elif pick_dir.name:
            pat = str(pick_dir.name)

    def _get(k: str) -> Any:
        if pick_dir is not None and (k in pick_dir.node_params or k in pick_dir.attrs):
            return pick_dir.node_params.get(k, pick_dir.attrs.get(k))
        return cf_node.node_params.get(k, cf_node.attrs.get(k))

    min_d_v = _eval_cf_val(_get("min_d"), doc, pick_dir or cf_node)
    ct_v = _eval_cf_val(_get("choose_to"), doc, pick_dir or cf_node)
    cf_v = _eval_cf_val(_get("choose_from"), doc, pick_dir or cf_node)

    return PickAtomsConfig(
        pattern=pat,
        pick_when_expr=pick_when,
        activate_expr=_get("activate"),
        insert_expr=_get("insert"),
        omit_expr=_get("omit"),
        choose_to=ct_v,
        choose_from=cf_v,
        min_d=float(min_d_v) if (min_d_v is not None and min_d_v > 0.0) else 0.8,
        on_best_rewind=pick_best,
        pick_best=pick_best,
    )


def _extract_tangent_config(cf_node: ChargeFlippingNode, doc: InpDocument) -> TangentConfig | None:
    keys = (
        "tangent_num_h_read",
        "tangent_num_h_keep",
        "tangent_num_k_read",
        "tangent_min_triplets_per_h",
        "tangent_max_triplets_per_h",
        "tangent_scale_difference_by",
    )
    if not any(k in cf_node.node_params or k in cf_node.attrs for k in keys):
        return None

    def _get(k: str) -> Any:
        return cf_node.node_params.get(k, cf_node.attrs.get(k))

    min_t = _eval_cf_val(_get("tangent_min_triplets_per_h"), doc, cf_node)
    max_t = _eval_cf_val(_get("tangent_max_triplets_per_h"), doc, cf_node)
    return TangentConfig(
        num_h_read_expr=_get("tangent_num_h_read"),
        num_h_keep_expr=_get("tangent_num_h_keep"),
        num_k_read_expr=_get("tangent_num_k_read"),
        min_triplets_per_h=max(1, int(round(min_t))) if min_t is not None else 1,
        max_triplets_per_h=max(1, int(round(max_t))) if max_t is not None else 30,
        scale_difference_expr=_get("tangent_scale_difference_by"),
    )


def _extract_atom_composition(cf_node: ChargeFlippingNode, doc: InpDocument) -> dict[str, float]:
    comp: dict[str, float] = {}
    ctx = doc.make_eval_context(scope_node=cf_node)
    for sym, qty_raw in cf_node.attrs.get("f_atom_type", ()) or ():
        qty = _eval_cf_val(qty_raw, doc, cf_node, ctx)
        if qty is not None and math.isfinite(qty) and qty > 0.0:
            s_clean = str(sym).strip().strip('"')
            comp[s_clean] = comp.get(s_clean, 0.0) + float(qty)
    return comp


def _build_cf_config(
    doc: InpDocument,
    *,
    base_dir: Path | None = None,
    data_reg: DataRegistry | None = None,
    iters_override: int | None = None,
) -> CfConfig:
    reg = data_reg or get_default_registry()
    cf_node = _find_cf_node(doc)
    if cf_node is None:
        raise ChargeFlippingError("Document does not contain a charge_flipping block.")

    cf_hkl = cf_node.attrs.get("cf_hkl_file")
    cf_a = cf_node.attrs.get("cf_in_A_matrix")
    use_fc_raw = cf_node.attrs.get("use_Fc")

    if cf_hkl and cf_a:
        raise ChargeFlippingError("Cannot define both cf_in_A_matrix and cf_hkl_file in charge_flipping.")
    if not cf_hkl and not cf_a and not use_fc_raw:
        raise ChargeFlippingError("charge_flipping requires cf_hkl_file, cf_in_A_matrix, or use_Fc.")

    eff_base = base_dir
    if eff_base is None and doc.source_name and not doc.source_name.startswith("<"):
        eff_base = Path(doc.source_name).parent

    inp_stem = (
        Path(doc.source_name).stem
        if (doc.source_name and not doc.source_name.startswith("<"))
        else "charge_flipping"
    )

    source_kind: Literal["hkl", "a_matrix", "use_fc"]
    source_path: Path | None = None
    data_stem: str | None = None
    if cf_hkl:
        source_kind = "hkl"
        source_path = _resolve_file(str(cf_hkl), eff_base)
        data_stem = source_path.stem
    elif cf_a:
        source_kind = "a_matrix"
        source_path = _resolve_file(str(cf_a), eff_base)
        data_stem = source_path.stem
    else:
        source_kind = "use_fc"

    use_fc_path: Path | None = None
    if isinstance(use_fc_raw, str) and use_fc_raw.strip():
        use_fc_path = _resolve_file(use_fc_raw, eff_base)
    elif use_fc_raw is True:
        cand_inp = (eff_base or Path(".")) / f"{inp_stem}.Fc"
        cand_data = ((eff_base or Path(".")) / f"{data_stem}.Fc") if data_stem else None
        if cand_inp.is_file():
            use_fc_path = cand_inp
        elif cand_data is not None and cand_data.is_file():
            use_fc_path = cand_data
        else:
            use_fc_path = cand_inp

    if source_kind == "use_fc":
        source_path = use_fc_path

    # Space group & unit cell
    sg_sym = str(cf_node.attrs.get("space_group") or "P1").strip()
    sg = SpaceGroup.from_symbol(sg_sym, data_reg=reg)
    ctx_sc = doc.make_eval_context(scope_node=cf_node)
    ctx_sc.reserved.update({
        "Iter": 0.0,
        "Cycle": 0.0,
        "Cycle_Iter": 0.0,
        "r_factor": 0.5,
        "r_factor_1": 0.5,
        "r_factor_2": 0.5,
        "iters_since_last_best": 0.0,
        "num_observed_reflections_above_d_min": 100.0,
        "tangent_num_h_read": 0.0,
        "tangent_num_h_keep": 0.0,
        "tangent_num_k_read": 0.0,
    })
    lc = sg.lattice_constraints()
    cell_map: dict[str, float] = {}
    for cname in ("a", "b", "c", "al", "be", "ga"):
        raw_c = cf_node.node_params.get(cname, cf_node.attrs.get(cname))
        cv = _eval_cf_val(raw_c, doc, cf_node, ctx_sc)
        if cv is not None:
            if cname in ("a", "b", "c") and (not math.isfinite(cv) or cv <= 0.0):
                raise ChargeFlippingError(f"charge_flipping lattice parameter {cname!r} must be > 0, got {cv!r}.")
            if cname in ("al", "be", "ga") and (not math.isfinite(cv) or cv <= 0.0 or cv >= 180.0):
                raise ChargeFlippingError(f"charge_flipping lattice angle {cname!r} must be in (0, 180), got {cv!r}.")
            cell_map[cname] = cv
    if "a" not in cell_map:
        cell_map["a"] = 10.0
    for cname in ("b", "c"):
        if cname not in cell_map and cname not in lc.tied_lengths:
            cell_map[cname] = 10.0
    try:
        cell = UnitCell.from_space_group(sg, cell_map, use_system_angles=True)
    except ValueError as exc:
        raise ChargeFlippingError(f"Invalid unit cell for charge_flipping: {exc}") from exc

    # Scalar / expression options
    def _get_cf(k: str) -> Any:
        return cf_node.node_params.get(k, cf_node.attrs.get(k))

    mgs = _eval_cf_val(_get_cf("min_grid_spacing"), doc, cf_node, ctx_sc)
    min_grid_spacing = 0.3 if mgs is None else float(mgs)
    if not math.isfinite(min_grid_spacing) or min_grid_spacing <= 0.0:
        raise ChargeFlippingError(f"charge_flipping min_grid_spacing must be > 0, got {min_grid_spacing!r}.")

    fdf = _eval_cf_val(_get_cf("fraction_density_to_flip"), doc, cf_node, ctx_sc)
    frac_to_flip = 0.75 if fdf is None else float(fdf)
    if not math.isfinite(frac_to_flip) or frac_to_flip <= 0.0 or frac_to_flip > 1.0:
        raise ChargeFlippingError(
            f"charge_flipping fraction_density_to_flip must be in (0, 1], got {frac_to_flip!r}."
        )

    fw_raw = _get_cf("fraction_reflections_weak")
    fw = _eval_cf_val(fw_raw, doc, cf_node, ctx_sc)
    frac_weak = 0.0 if fw is None else float(fw)
    if not math.isfinite(frac_weak) or frac_weak < 0.0 or frac_weak > 1.0:
        raise ChargeFlippingError(
            f"charge_flipping fraction_reflections_weak must be in [0, 1], got {frac_weak!r}."
        )

    saij = _eval_cf_val(_get_cf("scale_Aij"), doc, cf_node, ctx_sc)
    scale_aij = 1.0 if saij is None else float(saij)
    if not math.isfinite(scale_aij) or scale_aij <= 0.0:
        raise ChargeFlippingError(f"charge_flipping scale_Aij must be > 0, got {scale_aij!r}.")

    uth = _eval_cf_val(_get_cf("user_threshold"), doc, cf_node, ctx_sc)
    ext_d = _eval_cf_val(_get_cf("extend_calculated_sphere_to"), doc, cf_node, ctx_sc)
    if ext_d is not None and (not math.isfinite(ext_d) or ext_d <= 0.0):
        raise ChargeFlippingError(f"extend_calculated_sphere_to must be > 0, got {ext_d!r}.")
    ewald_d = _eval_cf_val(_get_cf("ewald_sphere_d"), doc, cf_node, ctx_sc)
    sf000 = _eval_cf_val(_get_cf("scale_F000"), doc, cf_node, ctx_sc) or 0.0
    rand_init = _eval_cf_val(_get_cf("randomize_initial_phases_by"), doc, cf_node, ctx_sc)
    if rand_init is None:
        rand_init = 180.0

    has_r2 = "flip_regime_2" in cf_node.attrs or "flip_regime_2" in cf_node.node_params
    has_r3 = "flip_regime_3" in cf_node.attrs or "flip_regime_3" in cf_node.node_params
    has_eq = "flip_equation" in cf_node.attrs or "flip_equation" in cf_node.node_params
    if int(has_r2) + int(has_r3) + int(has_eq) > 1:
        raise ChargeFlippingError(
            "Can only define one of flip_regime_2, flip_regime_3, or flip_equation in charge_flipping."
        )
    flip_regime = 2 if has_r2 else (3 if has_r3 else 1)
    flip_regime_expr = _get_cf("flip_regime_2") if has_r2 else (_get_cf("flip_regime_3") if has_r3 else None)

    tangent_cfg = _extract_tangent_config(cf_node, doc)
    atom_comp = _extract_atom_composition(cf_node, doc)
    if tangent_cfg is not None and not atom_comp:
        raise ChargeFlippingError(
            "Tangent phase refinement requires non-empty load f_atom_type f_atom_quantity."
        )

    is_neutron = bool(cf_node.attrs.get("neutron_data")) or bool(doc.root.attrs.get("neutron_data"))
    flip_neutron = bool(cf_node.attrs.get("flip_neutron")) or is_neutron

    # Normalization/correction flags: default True unless explicitly disabled (0)
    norm_fcs = _eval_cf_flag(_get_cf("normalize_FCs"), doc, cf_node, ctx_sc, default=True)
    corr_f0 = _eval_cf_flag(
        _get_cf("correct_for_atomic_scattering_factors"), doc, cf_node, ctx_sc, default=True
    )
    corr_temp = _eval_cf_flag(
        _get_cf("correct_for_temperature_factors"), doc, cf_node, ctx_sc, default=True
    )
    apply_exp_raw = _get_cf("apply_exp_scale")
    apply_exp = _eval_cf_flag(apply_exp_raw, doc, cf_node, ctx_sc, default=False)
    apply_exp_val = _eval_cf_val(apply_exp_raw, doc, cf_node, ctx_sc)
    no_f11 = _eval_cf_flag(_get_cf("no_f11"), doc, cf_node, ctx_sc, default=False)

    sym_obey_raw = _get_cf("symmetry_obey_0_to_1")
    has_find_origin = "find_origin" in cf_node.attrs or "find_origin" in cf_node.node_params
    if has_find_origin:
        find_origin = _eval_cf_flag(_get_cf("find_origin"), doc, cf_node, ctx_sc, default=False)
    else:
        find_origin = sym_obey_raw is not None

    hm_lim_v = _eval_cf_val(_get_cf("hm_size_limit_in_fwhm"), doc, cf_node, ctx_sc)
    hm_size_limit = float(hm_lim_v) if (hm_lim_v is not None and math.isfinite(hm_lim_v) and hm_lim_v > 0.0) else 1.0
    hm_cov_v = _eval_cf_val(_get_cf("hm_covalent_fwhm"), doc, cf_node, ctx_sc)
    hm_covalent_fwhm = float(hm_cov_v) if (hm_cov_v is not None and math.isfinite(hm_cov_v) and hm_cov_v > 0.0) else 1.0

    # Iterations & seed
    solver_cfg = SolverConfig.from_inp(doc)
    iters_val = int(iters_override) if iters_override is not None else int(solver_cfg.iters)
    if iters_val <= 0:
        iters_val = 1
    run_idx = int(getattr(doc, "_run_idx", 0) or 0)
    if solver_cfg.seed is not None:
        seed_val = int(solver_cfg.seed)
    else:
        seed_val = 12345 + run_idx

    # Output .Fc paths
    out_dir = eff_base or Path(".")
    best_fc_name = cf_node.attrs.get("file_name_for_best_solutions") or doc.root.attrs.get("file_name_for_best_solutions")
    if isinstance(best_fc_name, str) and best_fc_name.strip():
        out_fc_path = _resolve_file(best_fc_name.strip(), out_dir)
    else:
        out_fc_path = out_dir / f"{inp_stem}.Fc"

    mirror_fc: Path | None = None
    if data_stem and data_stem != inp_stem:
        cand_mirror = out_dir / f"{data_stem}.Fc"
        if cand_mirror != out_fc_path and cand_mirror != use_fc_path:
            mirror_fc = cand_mirror

    return CfConfig(
        space_group=sg,
        cell=cell,
        source_kind=source_kind,
        source_path=source_path,
        use_fc_path=use_fc_path,
        is_neutron=is_neutron,
        flip_neutron=flip_neutron,
        min_grid_spacing=min_grid_spacing,
        frac_to_flip=frac_to_flip,
        user_threshold=uth,
        flip_regime=flip_regime,
        flip_regime_expr=flip_regime_expr,
        flip_equation_expr=_get_cf("flip_equation"),
        frac_weak=frac_weak,
        frac_weak_expr=fw_raw,
        weak_phase_add_expr=_get_cf("add_to_phases_of_weak_reflections"),
        scale_weak_expr=_get_cf("scale_weak_reflections"),
        delete_obs_expr=_get_cf("delete_observed_reflections"),
        min_d_expr=_get_cf("min_d"),
        extend_sphere_d=ext_d,
        scale_aij=scale_aij,
        scale_f000=float(sf000),
        normalize_fcs=norm_fcs,
        correct_for_f0=corr_f0,
        correct_for_temp=corr_temp,
        apply_exp_scale=apply_exp,
        apply_exp_scale_val=apply_exp_val,
        no_f11=no_f11,
        symmetry_obey_expr=sym_obey_raw,
        find_origin=find_origin,
        randomize_initial_deg=float(rand_init),
        randomize_new_cycle_expr=_get_cf("randomize_phases_on_new_cycle_by"),
        break_cycle_expr=_get_cf("break_cycle_if_true"),
        tangent=tangent_cfg,
        pick_atoms=_extract_pick_atoms_config(cf_node, doc),
        atom_composition=atom_comp,
        out_fc_path=out_fc_path,
        mirror_data_fc_path=mirror_fc,
        iters=iters_val,
        seed=seed_val,
        ewald_sphere_d=ewald_d,
        scale_density_below_expr=_get_cf("scale_density_below_threshold"),
        histogram_match_expr=_get_cf("histogram_match_scale_fwhm"),
        hm_size_limit=hm_size_limit,
        hm_covalent_fwhm=hm_covalent_fwhm,
    )


# ---------------------------------------------------------------------------
# Reflection Loading, Normalization & Symmetry Grid Mapping
# ---------------------------------------------------------------------------


def _smooth_grid_dim(n_min: int, div: int = 2) -> int:
    n = max(12, int(n_min))
    if n % div != 0:
        n += div - (n % div)
    while True:
        v = n
        for p in (2, 3, 5):
            while v % p == 0:
                v //= p
        if v == 1 and (n % div == 0):
            return n
        n += div


def _laue_mats(sg: SpaceGroup) -> np.ndarray:
    rot_map: dict[tuple[int, ...], np.ndarray] = {}
    for op in sg.ops:
        rt = op.R.T
        k1 = tuple(int(v) for v in rt.ravel())
        if k1 not in rot_map:
            rot_map[k1] = rt
        rt_neg = -rt
        k2 = tuple(int(v) for v in rt_neg.ravel())
        if k2 not in rot_map:
            rot_map[k2] = rt_neg
    return np.stack(list(rot_map.values()), axis=0)


def _point_orbits_with_phases(
    hkl: tuple[int, int, int],
    sg: SpaceGroup,
) -> tuple[np.ndarray, np.ndarray]:
    """Return unique transformed `(h', k', l')` under `sg.ops` and their `exp(-2j*pi * h.t)` phase factors."""
    h_vec = np.array(hkl, dtype=np.int64)
    seen: dict[tuple[int, int, int], complex] = {}
    for op in sg.ops:
        hp = op.R.T @ h_vec
        key = (int(hp[0]), int(hp[1]), int(hp[2]))
        if key not in seen:
            ph = -2.0 * math.pi * float(np.dot(h_vec, op.t))
            seen[key] = complex(math.cos(ph), math.sin(ph))
    arr = np.array(list(seen.keys()), dtype=np.int64)
    phs = np.array(list(seen.values()), dtype=np.complex128)
    return arr, phs


# ---------------------------------------------------------------------------
# Charge Flipping Engine
# ---------------------------------------------------------------------------


class ChargeFlippingEngine:
    """3D FFT Oszlanyi-Suto Charge Flipping engine with powder A-matrix & Tangent support."""

    def __init__(self, doc: InpDocument, cfg: CfConfig) -> None:
        self.doc = doc
        self.cfg = cfg

    @classmethod
    def from_doc(
        cls,
        doc: InpDocument,
        *,
        base_dir: Path | None = None,
        iters_override: int | None = None,
        data_reg: DataRegistry | None = None,
    ) -> ChargeFlippingEngine:
        cfg = _build_cf_config(
            doc,
            base_dir=base_dir,
            data_reg=data_reg,
            iters_override=iters_override,
        )
        return cls(doc, cfg)

    def _load_reflections(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        dict[tuple[int, int, int], complex],
    ]:
        """Load & preprocess observed (+ extended) reflections and optional `.a` matrix."""
        cfg = self.cfg
        sg = cfg.space_group
        cell = cfg.cell
        G_star = cell.reciprocal_metric_tensor

        init_fc_phases: dict[tuple[int, int, int], complex] = {}
        if cfg.use_fc_path is not None:
            fc_h, fc_re, fc_im = read_fc_file(cfg.use_fc_path)
            for i in range(fc_h.shape[0]):
                key = (int(fc_h[i, 0]), int(fc_h[i, 1]), int(fc_h[i, 2]))
                cval = complex(float(fc_re[i]), float(fc_im[i]))
                init_fc_phases[key] = cval
                init_fc_phases[(-key[0], -key[1], -key[2])] = cval.conjugate()

        a_mat: np.ndarray | None = None
        i_obs_raw: np.ndarray | None = None
        raw_hkl_export: list[tuple[int, int, int, int, complex]] | None = None

        if cfg.source_kind == "hkl":
            assert cfg.source_path is not None
            if not cfg.source_path.is_file():
                raise ChargeFlippingError(f"cf_hkl_file not found: {cfg.source_path}")
            scr = read_scr(cfg.source_path)
            h_raw = np.column_stack([scr.h, scr.k, scr.l]).astype(np.int64)
            f2_raw = np.maximum(0.0, np.asarray(scr.fo2, dtype=np.float64))
            # Filter (0, 0, 0) and space-group systematic absences, then vectorize Laue orbit canonicalization
            laue = _laue_mats(sg)
            allowed_hkls = _filter_systematic_absences(h_raw, sg)
            allowed_set = {(int(r[0]), int(r[1]), int(r[2])) for r in allowed_hkls}
            keep_mask = np.array(
                [
                    (int(r[0]), int(r[1]), int(r[2])) != (0, 0, 0)
                    and (int(r[0]), int(r[1]), int(r[2])) in allowed_set
                    for r in h_raw
                ],
                dtype=bool,
            )
            h_kept = h_raw[keep_mask]
            f2_kept = f2_raw[keep_mask]
            if h_kept.shape[0] == 0:
                hkls_obs = np.empty((0, 3), dtype=np.int64)
                f_obs = np.empty(0, dtype=np.float64)
                mult_obs = np.empty(0, dtype=np.int64)
                raw_hkl_export = []
            else:
                all_orb = np.einsum("gij,nj->ngi", laue, h_kept)
                oh = all_orb[:, :, 0]
                ok = all_orb[:, :, 1]
                ol = all_orb[:, :, 2]
                max_idx_orb = int(np.max(np.abs(all_orb)))
                if max_idx_orb < 1000:
                    base_p = 2048
                    neg_c = (oh < 0).astype(np.int64) + (ok < 0).astype(np.int64) + (ol < 0).astype(np.int64)
                    pos_c = (oh > 0).astype(np.int64) + (ok > 0).astype(np.int64) + (ol > 0).astype(np.int64)
                    scores = (((neg_c * 8 + (3 - pos_c)) * base_p + (1024 - oh)) * base_p + (1024 - ok)) * base_p + (1024 - ol)
                    best_g = np.argmin(scores, axis=1)
                    canon_arr = all_orb[np.arange(h_kept.shape[0]), best_g]
                    s_sorted = np.sort(scores, axis=1)
                    row_mults = 1 + np.sum(s_sorted[:, 1:] != s_sorted[:, :-1], axis=1)
                else:
                    canon_rows: list[tuple[int, int, int]] = []
                    mult_rows: list[int] = []
                    for n_i in range(all_orb.shape[0]):
                        oset = {(int(r[0]), int(r[1]), int(r[2])) for r in all_orb[n_i]}
                        canon_rows.append(min(oset, key=_canonical_hkl_key))
                        mult_rows.append(len(oset))
                    canon_arr = np.asarray(canon_rows, dtype=np.int64)
                    row_mults = np.asarray(mult_rows, dtype=np.int64)

                # Group by canonical reflection while preserving first-seen order
                _, first_idx, inv_u = np.unique(canon_arr, axis=0, return_index=True, return_inverse=True)
                order_first = np.argsort(first_idx)
                inv_remap = np.empty_like(order_first)
                inv_remap[order_first] = np.arange(order_first.size)
                u_ids = inv_remap[inv_u]
                n_u = order_first.size
                hkls_obs = canon_arr[first_idx[order_first]]
                f2_sums = np.bincount(u_ids, weights=f2_kept, minlength=n_u)
                f2_cnts = np.bincount(u_ids, minlength=n_u)
                f_obs = np.sqrt(f2_sums / np.maximum(1, f2_cnts))
                mult_obs = row_mults[first_idx[order_first]]

                # Vectorized mapping from canon -> raw hkl (pos or conj) under sg.ops
                all_r = np.stack([op.R.T for op in sg.ops], axis=0)
                all_t = np.stack([op.t for op in sg.ops], axis=0)
                c_for_raw = canon_arr
                hp_all = np.einsum("gij,nj->ngi", all_r, c_for_raw)  # (N_kept, G_sg, 3)
                m_pos = np.all(hp_all == h_kept[:, None, :], axis=2)
                m_neg = np.all(hp_all == -h_kept[:, None, :], axis=2)
                has_pos = np.any(m_pos, axis=1)
                has_neg = (~has_pos) & np.any(m_neg, axis=1)
                g_pos = np.argmax(m_pos, axis=1)
                g_neg = np.argmax(m_neg, axis=1)
                g_sel = np.where(has_pos, g_pos, g_neg)
                is_conj_arr = has_neg
                t_sel = all_t[g_sel]  # (N_kept, 3)
                ph_arr = -2.0 * math.pi * np.sum(c_for_raw.astype(np.float64) * t_sel, axis=1)
                matched_phases = np.where(has_pos | has_neg, np.cos(ph_arr) + 1j * np.sin(ph_arr), 1.0 + 0j)
                raw_hkl_export = [
                    (
                        int(h_kept[i, 0]),
                        int(h_kept[i, 1]),
                        int(h_kept[i, 2]),
                        int(u_ids[i]),
                        complex(matched_phases[i]),
                        bool(is_conj_arr[i]),
                    )
                    for i in range(h_kept.shape[0])
                ]

        elif cfg.source_kind == "a_matrix":
            assert cfg.source_path is not None
            if not cfg.source_path.is_file():
                raise ChargeFlippingError(f"cf_in_A_matrix file not found: {cfg.source_path}")
            names, values, a_loaded = read_a_matrix_file(cfg.source_path)
            parsed_hkls: list[tuple[int, int, int]] = []
            keep_idx: list[int] = []
            for j, nm in enumerate(names):
                ht = _parse_hkl_from_a_name(nm)
                if ht is not None and ht != (0, 0, 0):
                    parsed_hkls.append(ht)
                    keep_idx.append(j)
            if not keep_idx:
                raise ChargeFlippingError(f"No HKL parameters found in .a matrix {cfg.source_path}")
            sel = np.asarray(keep_idx, dtype=np.int64)
            hkls_obs = np.array(parsed_hkls, dtype=np.int64)
            i_obs_raw = np.maximum(0.0, np.asarray(values[sel], dtype=np.float64))
            a_mat = np.asarray(a_loaded[np.ix_(sel, sel)], dtype=np.float64)
            laue = _laue_mats(sg)
            mults: list[int] = []
            for row in hkls_obs:
                orb = np.einsum("gij,j->gi", laue, row)
                mults.append(len({(int(r[0]), int(r[1]), int(r[2])) for r in orb}))
            mult_obs = np.asarray(mults, dtype=np.int64)
            f_obs = np.sqrt(i_obs_raw / np.maximum(1.0, mult_obs.astype(np.float64)))

        else:
            # use_Fc standalone source
            assert cfg.use_fc_path is not None
            fc_h, fc_re, fc_im = read_fc_file(cfg.use_fc_path)
            nz = np.any(fc_h != 0, axis=1)
            fc_h_nz = fc_h[nz]
            allowed_fc = _filter_systematic_absences(fc_h_nz, sg)
            allowed_fc_set = {(int(r[0]), int(r[1]), int(r[2])) for r in allowed_fc}
            keep_fc = np.array(
                [(int(r[0]), int(r[1]), int(r[2])) in allowed_fc_set for r in fc_h_nz],
                dtype=bool,
            )
            hkls_obs = fc_h_nz[keep_fc]
            f_obs = np.hypot(fc_re[nz][keep_fc], fc_im[nz][keep_fc])
            laue = _laue_mats(sg)
            mults = []
            for row in hkls_obs:
                orb = np.einsum("gij,j->gi", laue, row)
                mults.append(len({(int(r[0]), int(r[1]), int(r[2])) for r in orb}))
            mult_obs = np.asarray(mults, dtype=np.int64)

        if hkls_obs.shape[0] == 0:
            raise ChargeFlippingError("No observed reflections loaded for charge flipping.")

        inv_d2 = np.einsum("ni,ij,nj->n", hkls_obs.astype(np.float64), G_star, hkls_obs.astype(np.float64))
        d_obs = 1.0 / np.sqrt(np.maximum(inv_d2, 1e-12))

        # Apply delete_observed_reflections expression
        if cfg.delete_obs_expr is not None:
            cf_node = _find_cf_node(self.doc) or self.doc.root
            id_vals = {p.id: float(p.initial_value) for p in self.doc.params.all_params if p.expr is None}
            keep_mask = np.ones(hkls_obs.shape[0], dtype=bool)
            for idx in range(hkls_obs.shape[0]):
                ev_ctx = build_scoped_eval_context(
                    self.doc,
                    id_vals,
                    scope_node=cf_node,
                    reserved={
                        "H": float(hkls_obs[idx, 0]),
                        "K": float(hkls_obs[idx, 1]),
                        "L": float(hkls_obs[idx, 2]),
                        "M": float(mult_obs[idx]),
                        "D_spacing": float(d_obs[idx]),
                        "Val": float(f_obs[idx]),
                        "Cycle": 0.0,
                        "Cycle_Iter": 0.0,
                        "Iter": 0.0,
                    },
                )
                del_val = _eval_cf_val(cfg.delete_obs_expr, self.doc, cf_node, ev_ctx)
                if del_val is not None and abs(del_val) > 1e-12:
                    keep_mask[idx] = False
            hkls_obs = hkls_obs[keep_mask]
            f_obs = f_obs[keep_mask]
            d_obs = d_obs[keep_mask]
            mult_obs = mult_obs[keep_mask]
            if a_mat is not None and i_obs_raw is not None:
                i_obs_raw = i_obs_raw[keep_mask]
                a_mat = a_mat[np.ix_(keep_mask, keep_mask)]
            if raw_hkl_export is not None:
                kept_old_to_new: dict[int, int] = {}
                new_idx = 0
                for old_i, k_flag in enumerate(keep_mask):
                    if k_flag:
                        kept_old_to_new[old_i] = new_idx
                        new_idx += 1
                raw_hkl_export = [
                    (rh, rk, rl, kept_old_to_new[u_i], mph, icj)
                    for rh, rk, rl, u_i, mph, icj in raw_hkl_export
                    if u_i in kept_old_to_new
                ]

        if hkls_obs.shape[0] == 0:
            raise ChargeFlippingError("All observed reflections were deleted (empty reflection list).")

        is_obs = np.ones(hkls_obs.shape[0], dtype=bool)
        hkls_all = hkls_obs
        f_all = f_obs
        d_all = d_obs
        mult_all = mult_obs

        # Extend calculated sphere if requested
        if cfg.extend_sphere_d is not None and cfg.extend_sphere_d > 0.0:
            tab_ext = generate_hkls(sg, cell, d_min=cfg.extend_sphere_d, merge_friedel=True)
            laue = _laue_mats(sg)
            obs_canons: set[tuple[int, int, int]] = set()
            for row in hkls_obs:
                orb = np.einsum("gij,j->gi", laue, row)
                obs_canons.add(min({(int(r[0]), int(r[1]), int(r[2])) for r in orb}, key=_canonical_hkl_key))
            ext_hkls: list[tuple[int, int, int]] = []
            ext_ds: list[float] = []
            ext_ms: list[int] = []
            for j in range(len(tab_ext)):
                h_t = (int(tab_ext.h[j]), int(tab_ext.k[j]), int(tab_ext.l[j]))
                orb = np.einsum("gij,j->gi", laue, np.array(h_t, dtype=np.int64))
                canon = min({(int(r[0]), int(r[1]), int(r[2])) for r in orb}, key=_canonical_hkl_key)
                if canon not in obs_canons:
                    obs_canons.add(canon)
                    ext_hkls.append(h_t)
                    ext_ds.append(float(tab_ext.d_spacing[j]))
                    ext_ms.append(int(tab_ext.mult[j]))
            if ext_hkls:
                hkls_all = np.vstack([hkls_obs, np.array(ext_hkls, dtype=np.int64)])
                f_all = np.concatenate([f_obs, np.zeros(len(ext_hkls), dtype=np.float64)])
                d_all = np.concatenate([d_obs, np.asarray(ext_ds, dtype=np.float64)])
                mult_all = np.concatenate([mult_obs, np.asarray(ext_ms, dtype=np.int64)])
                is_obs = np.concatenate([is_obs, np.zeros(len(ext_hkls), dtype=bool)])

        return hkls_all, f_all, d_all, mult_all, is_obs, i_obs_raw, a_mat, init_fc_phases, raw_hkl_export

    def _compute_normalization_weights(
        self,
        d_all: np.ndarray,
        f_obs: np.ndarray,
        is_obs: np.ndarray,
        data_reg: DataRegistry,
    ) -> np.ndarray:
        """Compute per-reflection E-normalization factors `E = F / scale_E`."""
        cfg = self.cfg
        n = d_all.size
        if not cfg.normalize_fcs:
            return np.ones(n, dtype=np.float64)

        s_arr = 0.5 / np.maximum(d_all, 1e-6)
        s2 = s_arr * s_arr

        sigma_s = np.ones(n, dtype=np.float64)
        if cfg.correct_for_f0 and cfg.atom_composition:
            sf_provider = ScatteringFactorProvider(data_reg)
            cf_node = _find_cf_node(self.doc) or self.doc.root
            use_neutron = cfg.is_neutron or cfg.flip_neutron
            lam_val = None if use_neutron else _resolve_cf_wavelength(self.doc, cf_node)
            rad_arg = "neutron" if use_neutron else "CuKa1"
            sigma_s = np.zeros(n, dtype=np.float64)
            for elem, qty in cfg.atom_composition.items():
                try:
                    f_re, f_im = sf_provider.resolve_atom_scattering(
                        elem,
                        s_arr,
                        radiation=rad_arg,
                        wavelength=lam_val,
                        no_f11=cfg.no_f11,
                    )
                    sigma_s += qty * (f_re * f_re + f_im * f_im)
                except KeyError:
                    sigma_s += qty * (25.0 if use_neutron else 36.0)
            sigma_s = np.maximum(sigma_s, 1e-8)

        # Estimate Wilson B factor from observed reflections
        b_wilson = 0.0
        obs_idx = np.flatnonzero(is_obs & (f_obs > 1e-12))
        if (cfg.correct_for_temp or cfg.apply_exp_scale) and obs_idx.size >= 12:
            x_w = s2[obs_idx]
            y_w = np.log(np.maximum((f_obs[obs_idx] ** 2) / sigma_s[obs_idx], 1e-12))
            x_mean = float(np.mean(x_w))
            denom = float(np.sum((x_w - x_mean) ** 2))
            if denom > 1e-8:
                slope = float(np.sum((x_w - x_mean) * (y_w - float(np.mean(y_w)))) / denom)
                # ln(I/Sigma) = const - 2*B*s^2
                b_wilson = float(np.clip(-0.5 * slope, 0.0, 25.0))

        exp_b_eff = b_wilson
        if cfg.apply_exp_scale:
            b_add = float(cfg.apply_exp_scale_val) if cfg.apply_exp_scale_val is not None else 0.75
            exp_b_eff += b_add
        env = np.sqrt(sigma_s * np.exp(-2.0 * exp_b_eff * s2))
        # Normalize overall scale so mean(E_obs^2) == 1.0
        if obs_idx.size > 0:
            e2_mean = float(np.mean((f_obs[obs_idx] / np.maximum(env[obs_idx], 1e-12)) ** 2))
            if math.isfinite(e2_mean) and e2_mean > 1e-12:
                env *= math.sqrt(e2_mean)
        return np.maximum(env, 1e-8)

    @staticmethod
    def _partition_a_matrix(
        i_calc: np.ndarray,
        i_obs: np.ndarray,
        a_mat: np.ndarray,
        *,
        scale_aij: float = 1.0,
        n_sweeps: int = 4,
    ) -> np.ndarray:
        """Damped Gauss-Seidel A-matrix intensity projection with `scale_Aij` off-diagonal coupling."""
        n = i_obs.size
        if n == 0:
            return i_calc
        sum_calc = float(np.sum(i_calc))
        sum_obs = float(np.sum(i_obs))
        scale = (sum_obs / sum_calc) if sum_calc > 1e-12 else 1.0
        i_cur = np.maximum(0.0, i_calc * scale)
        diag = np.diag(a_mat)
        # If matrix is near-diagonal, return exact observation directly for isolated lines
        off_mat = a_mat - np.diag(diag)
        off_norm = float(np.sum(np.abs(off_mat)))
        if off_norm <= 1e-12 * max(float(np.sum(np.abs(diag))), 1.0):
            return i_obs.copy()

        # Scale symmetric correlation coupling by scale_Aij and damp by per-row Gershgorin bound
        ds = np.sqrt(np.maximum(np.abs(diag), 1e-14))
        c_off = off_mat / np.outer(ds, ds)
        c_eff = np.eye(n, dtype=np.float64) + float(scale_aij) * c_off
        denom = np.maximum(1.0, 0.65 * np.sum(np.abs(c_eff), axis=1))
        omega = 0.75
        for _ in range(n_sweeps):
            diff = i_cur - i_obs
            grad = c_eff @ diff
            i_cur = np.maximum(0.0, i_cur - omega * (grad / denom))
        return i_cur

    @staticmethod
    def _find_best_origin_shift(
        f_p1_vals: np.ndarray,
        p1_hkls: np.ndarray,
        sym_targets: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        grid_shape: tuple[int, int, int],
        sg: SpaceGroup,
        precomputed_pairs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[float, float, float]:
        """Find continuous fractional origin shift minimizing space-group symmetry phase discrepancy."""
        if len(sg.ops) <= 1:
            return (0.0, 0.0, 0.0)
        nh, nk, nl = grid_shape
        if precomputed_pairs is not None:
            dom = get_native_domain()
            if dom is not None:
                p_i0, p_ij, p_conj0, p_conjj, p_phs_j, dh_arr = precomputed_pairs
                return dom.find_best_origin_shift_native(
                    np.ascontiguousarray(f_p1_vals, dtype=np.complex128),
                    np.ascontiguousarray(p_i0, dtype=np.int64),
                    np.ascontiguousarray(p_ij, dtype=np.int64),
                    np.ascontiguousarray(p_conj0, dtype=np.uint8),
                    np.ascontiguousarray(p_conjj, dtype=np.uint8),
                    np.ascontiguousarray(p_phs_j, dtype=np.complex128),
                    np.ascontiguousarray(dh_arr, dtype=np.int64),
                    int(nh),
                    int(nk),
                    int(nl),
                )
        corr_grid = np.zeros(grid_shape, dtype=np.complex128)
        if precomputed_pairs is not None:
            p_i0, p_ij, p_conj0, p_conjj, p_phs_j, dh_arr = precomputed_pairs
            if p_i0.size > 0:
                f0_arr = np.where(p_conj0, np.conj(f_p1_vals[p_i0]), f_p1_vals[p_i0])
                fj_arr = np.where(p_conjj, np.conj(f_p1_vals[p_ij]), f_p1_vals[p_ij])
                term_arr = np.conj(f0_arr * p_phs_j) * fj_arr
                np.add.at(corr_grid, (dh_arr[:, 0] % nh, dh_arr[:, 1] % nk, dh_arr[:, 2] % nl), term_arr)
                nz_mask = np.abs(term_arr) > 1e-12
                dh_nz = dh_arr[nz_mask].astype(np.float64)
                c_nz = term_arr[nz_mask]
            else:
                dh_nz = np.empty((0, 3), dtype=np.float64)
                c_nz = np.empty(0, dtype=np.complex128)
        else:
            dh_list: list[np.ndarray] = []
            c_list: list[complex] = []
            for orb_idx, orb_phs, orb_conj in sym_targets:
                if orb_idx.size <= 1:
                    continue
                f0 = f_p1_vals[orb_idx[0]].conjugate() if orb_conj[0] else f_p1_vals[orb_idx[0]]
                h0 = -p1_hkls[orb_idx[0]] if orb_conj[0] else p1_hkls[orb_idx[0]]
                for j in range(1, orb_idx.size):
                    fj = f_p1_vals[orb_idx[j]].conjugate() if orb_conj[j] else f_p1_vals[orb_idx[j]]
                    hj = -p1_hkls[orb_idx[j]] if orb_conj[j] else p1_hkls[orb_idx[j]]
                    dh = hj - h0
                    term = (f0 * orb_phs[j]).conjugate() * fj
                    corr_grid[int(dh[0]) % nh, int(dh[1]) % nk, int(dh[2]) % nl] += term
                    if abs(term) > 1e-12:
                        dh_list.append(dh)
                        c_list.append(term)
            if dh_list:
                dh_nz = np.asarray(dh_list, dtype=np.float64)
                c_nz = np.asarray(c_list, dtype=np.complex128)
            else:
                dh_nz = np.empty((0, 3), dtype=np.float64)
                c_nz = np.empty(0, dtype=np.complex128)

        score_map = np.fft.fftn(corr_grid).real
        best_flat = int(np.argmax(score_map))
        sx, sy, sz = np.unravel_index(best_flat, grid_shape)
        shift_frac = np.array([sx / nh, sy / nk, sz / nl], dtype=np.float64)

        # Sub-voxel continuous origin refinement (2 damped Newton phase-least-squares steps)
        if dh_nz.shape[0] > 0:
            w_arr = np.sqrt(np.maximum(np.abs(c_nz), 1e-12))
            A_ls = (2.0 * math.pi) * dh_nz * w_arr[:, None]
            max_step = np.array([0.55 / nh, 0.55 / nk, 0.55 / nl], dtype=np.float64)
            for _ in range(2):
                res_ang = np.angle(c_nz * np.exp(-2j * math.pi * (dh_nz @ shift_frac)))
                try:
                    d_sh, *_ = np.linalg.lstsq(A_ls, res_ang * w_arr, rcond=1e-6)
                except np.linalg.LinAlgError:
                    break
                if np.all(np.isfinite(d_sh)):
                    d_sh = np.clip(d_sh, -max_step, max_step)
                    shift_frac = (shift_frac + d_sh) % 1.0

        return (float(shift_frac[0]), float(shift_frac[1]), float(shift_frac[2]))

    def _extract_picked_sites(
        self,
        rho: np.ndarray,
        *,
        max_peaks: int = 24,
        eval_ctx: EvalContext | None = None,
        data_reg: DataRegistry | None = None,
    ) -> tuple[CfAtomPeak, ...]:
        """Extract unique symmetry-reduced atomic peaks from 3D density map."""
        cfg = self.cfg
        pick_cfg = cfg.pick_atoms
        if pick_cfg is not None and pick_cfg.choose_to is not None and pick_cfg.choose_to <= 0.0:
            return ()

        sg = cfg.space_group
        cell = cfg.cell
        nx, ny, nz = rho.shape
        metric_g = cell.metric_tensor
        ops_r = [op.R for op in sg.ops]
        ops_t = [op.t for op in sg.ops]

        def _min_dist(fa: np.ndarray, fb: np.ndarray) -> float:
            d = (fa - fb) % 1.0
            d = np.where(d > 0.5, d - 1.0, d)
            return float(math.sqrt(max(0.0, float(d @ metric_g @ d))))

        def _is_equiv(fa: np.ndarray, fb: np.ndarray, tol_a: float) -> bool:
            for r_m, t_v in zip(ops_r, ops_t):
                img = (r_m @ fb + t_v) % 1.0
                if _min_dist(fa, img) <= tol_a:
                    return True
            return False

        # Assign element labels from atom_composition filtered by pattern and choose_from/choose_to
        reg = data_reg or get_default_registry()
        sf_provider = ScatteringFactorProvider(reg)
        cf_node_sc = _find_cf_node(self.doc) or self.doc.root
        use_neutron = cfg.is_neutron or cfg.flip_neutron
        lam_sc = None if use_neutron else _resolve_cf_wavelength(self.doc, cf_node_sc)
        rad_sc = "neutron" if use_neutron else "CuKa1"
        s_zero = np.array([0.0], dtype=np.float64)
        elem_weights: list[tuple[str, float, float]] = []
        pat = pick_cfg.pattern.strip() if pick_cfg is not None else "*"
        for el, qty in cfg.atom_composition.items():
            if pat and pat != "*" and not fnmatch.fnmatch(el.lower(), pat.lower()):
                continue
            try:
                f_re_0, _ = sf_provider.resolve_atom_scattering(
                    el,
                    s_zero,
                    radiation=rad_sc,
                    wavelength=lam_sc,
                    no_f11=cfg.no_f11,
                )
                sc = float(f_re_0[0])
            except KeyError:
                sc = 5.0 if use_neutron else 6.0
            elem_weights.append((el, sc, qty))

        if cfg.atom_composition and not elem_weights:
            return ()

        eff_max_peaks = max_peaks
        if pick_cfg is not None:
            if elem_weights and (pick_cfg.choose_from is not None or pick_cfg.choose_to is not None):
                start_i = max(0, int(round(pick_cfg.choose_from)) - 1) if pick_cfg.choose_from is not None else 0
                stop_i = max(0, int(round(pick_cfg.choose_to))) if pick_cfg.choose_to is not None else len(elem_weights)
                elem_weights = elem_weights[start_i:stop_i]
                if not elem_weights:
                    return ()
            elif not elem_weights and pick_cfg.choose_to is not None:
                eff_max_peaks = min(eff_max_peaks, max(0, int(round(pick_cfg.choose_to))))
                if eff_max_peaks <= 0:
                    return ()

        # For neutron CF, collect both positive and negative extrema
        polarities = (True, False) if cfg.flip_neutron else (True,)
        cands: list[tuple[float, float, float, float, float]] = []
        for pos in polarities:
            arr = rho if pos else (-rho)
            loc_max = maximum_filter(arr, size=3, mode="wrap")
            coords = np.argwhere((arr == loc_max) & (arr > 1e-8))
            for ix, iy, iz in coords:
                v0 = float(arr[ix, iy, iz])
                shifts = []
                h_corr = v0
                for axis, idx_val, dim in ((0, ix, nx), (1, iy, ny), (2, iz, nz)):
                    if axis == 0:
                        vm, vp = float(arr[(ix - 1) % nx, iy, iz]), float(arr[(ix + 1) % nx, iy, iz])
                    elif axis == 1:
                        vm, vp = float(arr[ix, (iy - 1) % ny, iz]), float(arr[ix, (iy + 1) % ny, iz])
                    else:
                        vm, vp = float(arr[ix, iy, (iz - 1) % nz]), float(arr[ix, iy, (iz + 1) % nz])
                    denom = 2.0 * (vm - 2.0 * v0 + vp)
                    sh = float(np.clip((vm - vp) / denom, -0.5, 0.5)) if denom < -1e-12 else 0.0
                    if denom < -1e-12:
                        h_corr += -0.125 * ((vm - vp) ** 2) / denom
                    shifts.append(((idx_val + sh) / float(dim)) % 1.0)
                signed_h = h_corr if pos else (-h_corr)
                cands.append((abs(h_corr), signed_h, shifts[0], shifts[1], shifts[2]))

        cands.sort(key=lambda item: item[0], reverse=True)
        min_d_sep = pick_cfg.min_d if pick_cfg is not None else 0.8

        cf_node = _find_cf_node(self.doc) or self.doc.root
        omit_ctx = eval_ctx or self.doc.make_eval_context(scope_node=cf_node)
        max_cand_mag = cands[0][0] if cands else 1.0

        selected: list[tuple[np.ndarray, float]] = []
        for mag_h, signed_h, fx, fy, fz in cands:
            pvec = np.array([fx, fy, fz], dtype=np.float64)
            if any(_is_equiv(pvec, prev, min_d_sep) for prev, _ in selected):
                continue
            if pick_cfg is not None and pick_cfg.omit_expr is not None:
                prev_val = omit_ctx.reserved.get("Val")
                omit_ctx.reserved["Val"] = float(mag_h / max(max_cand_mag, 1e-12))
                try:
                    om_v = _eval_cf_val(pick_cfg.omit_expr, self.doc, cf_node, omit_ctx)
                finally:
                    if prev_val is None:
                        omit_ctx.reserved.pop("Val", None)
                    else:
                        omit_ctx.reserved["Val"] = prev_val
                if om_v is not None and om_v > 0.0:
                    continue
            selected.append((pvec, signed_h))
            if len(selected) >= eff_max_peaks:
                break

        pos_elems = sorted([e for e in elem_weights if e[1] >= 0], key=lambda x: -x[1])
        neg_elems = sorted([e for e in elem_weights if e[1] < 0], key=lambda x: x[1])
        fallback_el = pos_elems[0][0] if pos_elems else (neg_elems[0][0] if neg_elems else "C")

        # Track remaining stoichiometry counts to label peaks sensibly
        rem_qty = {el: qty for el, _sc, qty in elem_weights}
        peaks_out: list[CfAtomPeak] = []
        elem_counters: dict[str, int] = {}

        for pvec, signed_h in selected:
            imgs: list[np.ndarray] = []
            for r_m, t_v in zip(ops_r, ops_t):
                im = (r_m @ pvec + t_v) % 1.0
                if not any(_min_dist(im, prev) < 0.05 for prev in imgs):
                    imgs.append(im)
            mult = max(1, len(imgs))

            chosen_el = fallback_el
            if signed_h < 0.0 and neg_elems:
                for el, _sc, _q in neg_elems:
                    if rem_qty.get(el, 0.0) > 0.1:
                        chosen_el = el
                        rem_qty[el] = max(0.0, rem_qty[el] - mult)
                        break
                else:
                    chosen_el = neg_elems[0][0]
            elif pos_elems:
                for el, _sc, _q in pos_elems:
                    if rem_qty.get(el, 0.0) > 0.1:
                        chosen_el = el
                        rem_qty[el] = max(0.0, rem_qty[el] - mult)
                        break
                else:
                    chosen_el = pos_elems[0][0]

            elem_counters[chosen_el] = elem_counters.get(chosen_el, 0) + 1
            lbl = f"{chosen_el}{elem_counters[chosen_el]}"
            peaks_out.append(
                CfAtomPeak(
                    label=lbl,
                    element=chosen_el,
                    x=float(pvec[0]),
                    y=float(pvec[1]),
                    z=float(pvec[2]),
                    height=float(signed_h),
                    multiplicity=mult,
                    occ=1.0,
                    beq=0.5,
                )
            )
        return tuple(peaks_out)

    def run(
        self,
        data_reg: DataRegistry | None = None,
        *,
        control_token: Any = None,
        on_iteration: Any = None,
    ) -> ChargeFlippingResult:
        reg = data_reg or get_default_registry()
        cfg = self.cfg
        sg = cfg.space_group
        cell = cfg.cell
        rng = np.random.default_rng(cfg.seed)

        hkls_u, f_obs_u, d_u, mult_u, is_obs_u, i_obs_a, a_mat, init_fc_phases, raw_hkl_export = self._load_reflections()
        n_total = hkls_u.shape[0]
        obs_mask = is_obs_u
        n_obs = int(np.sum(obs_mask))

        norm_env = self._compute_normalization_weights(d_u, f_obs_u, is_obs_u, reg)
        e_obs_u = np.where(is_obs_u, f_obs_u / norm_env, 0.0)

        # Build P1 expansion mapping unique u -> P1 hemisphere reflections
        p1_hkls_list: list[tuple[int, int, int]] = []
        p1_to_u_list: list[int] = []
        p1_sym_phase_list: list[complex] = []
        sym_targets: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        p1_hkl_map: dict[tuple[int, int, int], int] = {}

        for u_idx in range(n_total):
            ht = (int(hkls_u[u_idx, 0]), int(hkls_u[u_idx, 1]), int(hkls_u[u_idx, 2]))
            orb_arr, orb_phs = _point_orbits_with_phases(ht, sg)
            # Group Friedel pairs into hemisphere while tracking conjugation for -I / Friedel mates
            u_p1_indices: list[int] = []
            u_p1_phases: list[complex] = []
            u_p1_conj: list[bool] = []
            for j in range(orb_arr.shape[0]):
                hj = (int(orb_arr[j, 0]), int(orb_arr[j, 1]), int(orb_arr[j, 2]))
                neg_hj = (-hj[0], -hj[1], -hj[2])
                if hj in p1_hkl_map:
                    u_p1_indices.append(p1_hkl_map[hj])
                    u_p1_phases.append(orb_phs[j])
                    u_p1_conj.append(False)
                elif neg_hj in p1_hkl_map:
                    u_p1_indices.append(p1_hkl_map[neg_hj])
                    u_p1_phases.append(orb_phs[j])
                    u_p1_conj.append(True)
                else:
                    p_idx = len(p1_hkls_list)
                    p1_hkl_map[hj] = p_idx
                    p1_hkls_list.append(hj)
                    p1_to_u_list.append(u_idx)
                    p1_sym_phase_list.append(orb_phs[j])
                    u_p1_indices.append(p_idx)
                    u_p1_phases.append(orb_phs[j])
                    u_p1_conj.append(False)
            sym_targets.append(
                (
                    np.asarray(u_p1_indices, dtype=np.int64),
                    np.asarray(u_p1_phases, dtype=np.complex128),
                    np.asarray(u_p1_conj, dtype=bool),
                )
            )

        p1_hkls = np.asarray(p1_hkls_list, dtype=np.int64)
        p1_to_u = np.asarray(p1_to_u_list, dtype=np.int64)
        p1_sym_phs = np.asarray(p1_sym_phase_list, dtype=np.complex128)
        p1_is_obs = is_obs_u[p1_to_u]
        p1_e_obs = e_obs_u[p1_to_u]
        p1_d = d_u[p1_to_u]
        n_p1 = p1_hkls.shape[0]

        # Grid dimensions divisible by screw/glide denominators (2/4/3/6 -> up to 12 if needed, else 2)
        div_req = 2
        for op in sg.ops:
            if op.t_twelfths is not None:
                for t12 in op.t_twelfths:
                    if t12 % 12 != 0:
                        g_d = math.gcd(abs(t12), 12)
                        step_d = 12 // g_d
                        div_req = math.lcm(div_req, step_d)
        div_req = min(div_req, 12)

        max_h = int(np.max(np.abs(p1_hkls[:, 0])))
        max_k = int(np.max(np.abs(p1_hkls[:, 1])))
        max_l = int(np.max(np.abs(p1_hkls[:, 2])))
        nh = _smooth_grid_dim(max(2 * max_h + 2, int(math.ceil(cell.a / cfg.min_grid_spacing))), div=div_req)
        nk = _smooth_grid_dim(max(2 * max_k + 2, int(math.ceil(cell.b / cfg.min_grid_spacing))), div=div_req)
        nl = _smooth_grid_dim(max(2 * max_l + 2, int(math.ceil(cell.c / cfg.min_grid_spacing))), div=div_req)
        grid_shape = (nh, nk, nl)
        n_vox = nh * nk * nl

        ih_pos = p1_hkls[:, 0] % nh
        ik_pos = p1_hkls[:, 1] % nk
        il_pos = p1_hkls[:, 2] % nl
        ih_neg = (-p1_hkls[:, 0]) % nh
        ik_neg = (-p1_hkls[:, 1]) % nk
        il_neg = (-p1_hkls[:, 2]) % nl

        # Centrosymmetric -I translational phase constraint: F(-h) = F(h) * exp(-2pi i h . t_inv)
        # => F(h) * exp(-pi i h . t_inv) is real
        t_inv_vec: np.ndarray | None = None
        if sg.is_centrosymmetric:
            inv_t: np.ndarray | None = None
            for op in sg.ops:
                if np.array_equal(op.R, -np.eye(3, dtype=np.int64)):
                    inv_t = np.asarray(op.t, dtype=np.float64)
                    break
            if inv_t is None and sg.inversion_center is not None:
                inv_t = 2.0 * np.asarray(sg.inversion_center, dtype=np.float64)
            if inv_t is not None:
                t_inv_vec = inv_t
        centro_rot_phs = (
            np.exp(-1j * math.pi * (p1_hkls @ t_inv_vec))
            if t_inv_vec is not None
            else None
        )

        # Weak reflections mask on unique & P1 reflections (targeting P1-hemisphere fraction)
        obs_indices = np.flatnonzero(is_obs_u)
        order_obs = obs_indices[np.argsort(e_obs_u[obs_indices], kind="mergesort")]
        p1_mult_u = np.bincount(p1_to_u, minlength=n_total)
        n_p1_obs = int(np.sum(p1_is_obs))
        cum_p1_obs = np.cumsum(p1_mult_u[order_obs])

        def _compute_weak_masks(frac_w: float) -> tuple[np.ndarray, np.ndarray]:
            w_u = np.zeros(n_total, dtype=bool)
            fw_clamped = float(np.clip(frac_w, 0.0, 1.0))
            if fw_clamped > 0.0 and order_obs.size > 0 and n_p1_obs > 0:
                target_p1 = int(fw_clamped * float(n_p1_obs))
                if target_p1 > 0:
                    k_cut = int(np.searchsorted(cum_p1_obs, target_p1, side="right"))
                    if k_cut > 0:
                        w_u[order_obs[:k_cut]] = True
            return w_u, w_u[p1_to_u]

        weak_u, p1_is_weak = _compute_weak_masks(cfg.frac_weak)

        # Initialize phases
        phases_p1 = rng.uniform(-math.pi, math.pi, size=n_p1)
        if init_fc_phases:
            pert_rad = math.radians(cfg.randomize_initial_deg)
            for p_i in range(n_p1):
                ht = (int(p1_hkls[p_i, 0]), int(p1_hkls[p_i, 1]), int(p1_hkls[p_i, 2]))
                c_init = init_fc_phases.get(ht)
                if c_init is not None and abs(c_init) > 1e-12:
                    base_phi = math.atan2(c_init.imag, c_init.real)
                    if pert_rad > 1e-9:
                        base_phi += float(rng.uniform(-pert_rad, pert_rad))
                    phases_p1[p_i] = base_phi

        e_work_p1 = p1_e_obs * np.exp(1j * phases_p1)

        # Precompute flat vectorized orbit tables for inner CF loop (a_matrix mean, symmetry_obey, origin shift)
        if sym_targets:
            flat_orb_idx = np.concatenate([t[0] for t in sym_targets])
            flat_orb_phs = np.concatenate([t[1] for t in sym_targets])
            flat_orb_conj = np.concatenate([t[2] for t in sym_targets])
            orb_lens = np.array([t[0].size for t in sym_targets], dtype=np.int64)
            flat_orb_u = np.repeat(np.arange(len(sym_targets), dtype=np.int64), orb_lens)
            inv_orb_len = 1.0 / np.maximum(1.0, orb_lens.astype(np.float64))
            orb_starts = np.zeros(len(sym_targets), dtype=np.int64)
            if len(sym_targets) > 1:
                np.cumsum(orb_lens[:-1], out=orb_starts[1:])

            p_i0_l: list[np.ndarray] = []
            p_ij_l: list[np.ndarray] = []
            p_c0_l: list[np.ndarray] = []
            p_cj_l: list[np.ndarray] = []
            p_pj_l: list[np.ndarray] = []
            p_dh_l: list[np.ndarray] = []
            for orb_idx, orb_phs, orb_conj in sym_targets:
                if orb_idx.size <= 1:
                    continue
                k_m = orb_idx.size - 1
                p_i0_l.append(np.full(k_m, orb_idx[0], dtype=np.int64))
                p_ij_l.append(orb_idx[1:])
                p_c0_l.append(np.full(k_m, bool(orb_conj[0]), dtype=bool))
                p_cj_l.append(orb_conj[1:])
                p_pj_l.append(orb_phs[1:])
                h0_v = -p1_hkls[orb_idx[0]] if orb_conj[0] else p1_hkls[orb_idx[0]]
                hj_v = np.where(orb_conj[1:, None], -p1_hkls[orb_idx[1:]], p1_hkls[orb_idx[1:]])
                p_dh_l.append(hj_v - h0_v[None, :])
            if p_i0_l:
                origin_pairs = (
                    np.concatenate(p_i0_l),
                    np.concatenate(p_ij_l),
                    np.concatenate(p_c0_l),
                    np.concatenate(p_cj_l),
                    np.concatenate(p_pj_l),
                    np.vstack(p_dh_l),
                )
            else:
                origin_pairs = (
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=bool),
                    np.empty(0, dtype=bool),
                    np.empty(0, dtype=np.complex128),
                    np.empty((0, 3), dtype=np.int64),
                )
        else:
            flat_orb_idx = np.empty(0, dtype=np.int64)
            flat_orb_phs = np.empty(0, dtype=np.complex128)
            flat_orb_conj = np.empty(0, dtype=bool)
            flat_orb_u = np.empty(0, dtype=np.int64)
            orb_lens = np.empty(0, dtype=np.int64)
            inv_orb_len = np.empty(0, dtype=np.float64)
            orb_starts = np.empty(0, dtype=np.int64)
            origin_pairs = None

        # Precompute Tangent triplet table if configured
        n_h_read_val = 0
        n_h_keep_val = 0
        n_k_read_val = 0
        cf_node = _find_cf_node(self.doc) or self.doc.root
        id_vals = {p.id: float(p.initial_value) for p in self.doc.params.all_params if p.expr is None}
        d_min_obs = float(np.min(d_u[obs_mask]))
        ewald_d = float(cfg.ewald_sphere_d) if cfg.ewald_sphere_d is not None else d_min_obs
        py_rng = random.Random(cfg.seed)

        def _make_ctx(
            it: int,
            cyc: int,
            cyc_it: int,
            rf: float,
            rf1: float,
            rf2: float,
            is_best: int,
            n_above: int,
            n_h_r: int,
            n_k_r: int = 0,
        ) -> EvalContext:
            return build_scoped_eval_context(
                self.doc,
                id_vals,
                scope_node=cf_node,
                rng=py_rng,
                reserved={
                    "Iter": float(it),
                    "Cycle": float(cyc),
                    "Cycle_Iter": float(cyc_it),
                    "r_factor": float(rf),
                    "r_factor_1": float(rf1),
                    "r_factor_2": float(rf2),
                    "iters_since_last_best": float(is_best),
                    "num_observed_reflections_above_d_min": float(n_above),
                    "tangent_num_h_read": float(n_h_r),
                    "tangent_num_h_keep": float(n_h_keep_val),
                    "tangent_num_k_read": float(n_k_r if n_k_r > 0 else n_h_r),
                    "ewald_sphere_d": float(ewald_d),
                    "min_d": float(d_min_obs),
                },
            )

        if cfg.tangent is not None:
            init_ctx = _make_ctx(0, 0, 0, 0.5, 0.5, 0.5, 0, n_obs, 0, 0)
            nhr = _eval_cf_val(cfg.tangent.num_h_read_expr, self.doc, cf_node, init_ctx)
            n_h_read_val = max(1, min(n_obs, int(round(nhr)) if nhr is not None else max(10, int(0.3 * n_obs))))
            init_ctx.reserved["tangent_num_h_read"] = float(n_h_read_val)
            nhk = _eval_cf_val(cfg.tangent.num_h_keep_expr, self.doc, cf_node, init_ctx)
            n_h_keep_val = max(1, min(n_h_read_val, int(round(nhk)) if nhk is not None else n_h_read_val))
            nkr = _eval_cf_val(cfg.tangent.num_k_read_expr, self.doc, cf_node, init_ctx)
            n_k_read_val = max(1, min(n_obs, int(round(nkr)) if nkr is not None else n_h_read_val))

            # Build full P1 lookup including -h -> (idx, sign=-1)
            full_lookup: dict[tuple[int, int, int], tuple[int, int]] = {}
            for p_i in range(n_p1):
                ht = (int(p1_hkls[p_i, 0]), int(p1_hkls[p_i, 1]), int(p1_hkls[p_i, 2]))
                full_lookup[ht] = (p_i, 1)
                full_lookup[(-ht[0], -ht[1], -ht[2])] = (p_i, -1)

            # Sort P1 observed reflections by |E| descending
            p1_obs_idx = np.flatnonzero(p1_is_obs)
            p1_sorted = p1_obs_idx[np.argsort(-p1_e_obs[p1_obs_idx])]
            h_targets = p1_sorted[: min(n_p1, max(n_h_keep_val * 2, 100))]
            k_pool = p1_sorted[: min(p1_sorted.size, max(120, min(350, n_k_read_val * 2)))]
            n_atoms_eff = max(1.0, float(sum(cfg.atom_composition.values())))
            prefac = 2.0 / math.sqrt(n_atoms_eff)

            # Build k vectors +/-
            k_vecs: list[tuple[int, int, int, int, int, float]] = []
            for kp in k_pool:
                hk = (int(p1_hkls[kp, 0]), int(p1_hkls[kp, 1]), int(p1_hkls[kp, 2]))
                ek = float(p1_e_obs[kp])
                k_vecs.append((hk[0], hk[1], hk[2], int(kp), 1, ek))
                k_vecs.append((-hk[0], -hk[1], -hk[2], int(kp), -1, ek))

            max_trip = cfg.tangent.max_triplets_per_h
            triplets_full: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            for hp in h_targets[: min(len(h_targets), 450)]:
                hh = (int(p1_hkls[hp, 0]), int(p1_hkls[hp, 1]), int(p1_hkls[hp, 2]))
                eh = float(p1_e_obs[hp])
                found: list[tuple[float, int, int, int, int]] = []
                for kx, ky, kz, k_idx, k_sgn, ek in k_vecs:
                    if k_idx == hp:
                        continue
                    m_res = full_lookup.get((hh[0] - kx, hh[1] - ky, hh[2] - kz))
                    if m_res is None:
                        continue
                    m_idx, m_sgn = m_res
                    if m_idx == hp or m_idx == k_idx:
                        continue
                    w_trip = prefac * eh * ek * float(p1_e_obs[m_idx])
                    if w_trip > 1e-6:
                        found.append((w_trip, k_idx, k_sgn, m_idx, m_sgn))
                if len(found) >= cfg.tangent.min_triplets_per_h:
                    found.sort(key=lambda x: -x[0])
                    found = found[:max_trip]
                    triplets_full.append(
                        (
                            int(hp),
                            np.array([f[0] for f in found], dtype=np.float64),
                            np.array([f[1] for f in found], dtype=np.int64),
                            np.array([f[2] for f in found], dtype=np.int64),
                            np.array([f[3] for f in found], dtype=np.int64),
                            np.array([f[4] for f in found], dtype=np.int64),
                        )
                    )
        else:
            triplets_full = []

        # Run Charge Flipping loop
        f_grid = np.zeros(grid_shape, dtype=np.complex128)
        best_r1 = math.inf
        best_e_p1 = e_work_p1.copy()
        best_e_obs_p1 = p1_e_obs.copy()
        best_rho = np.zeros(grid_shape, dtype=np.float64)
        rf1 = 0.5
        rf2 = 0.5
        r_hist: list[float] = []
        history: list[dict[str, float]] = []
        cycle = 0
        cycle_iter = 0
        iters_since_best = 0
        n_above = n_obs
        vol = cell.volume
        norm_to_u = norm_env
        pick_triggered = False
        last_pick_ctx: EvalContext | None = None
        hm_cache: dict[tuple[float, float, float], np.ndarray] = {}
        hm_grid_buf = np.zeros(grid_shape, dtype=np.complex128)
        hm_metric_g = cell.metric_tensor

        def _get_hm_ref_sorted(hm_scale_v: float) -> np.ndarray:
            key_hm = (round(hm_scale_v, 6), round(cfg.hm_covalent_fwhm, 6), round(cfg.hm_size_limit, 6))
            cached_hm = hm_cache.get(key_hm)
            if cached_hm is not None:
                return cached_hm
            hm_rng = np.random.default_rng(cfg.seed + 7919)
            fwhm_eff = max(0.25, cfg.hm_covalent_fwhm * d_min_obs * hm_scale_v)
            sigma_hm = fwhm_eff / 2.354820045
            min_sep = max(0.5, cfg.hm_size_limit * fwhm_eff)
            atom_w_list: list[float] = []
            if cfg.atom_composition:
                raw_atoms: list[float] = []
                for el, qty in cfg.atom_composition.items():
                    cnt = max(1, int(round(qty)))
                    if cfg.is_neutron or cfg.flip_neutron:
                        try:
                            w_el = abs(float(reg.get_neutron_b(el).b_coh))
                        except KeyError:
                            w_el = 5.0
                    else:
                        try:
                            w_el = float(reg.get_xray_f0(el).evaluate(0.0))
                        except KeyError:
                            w_el = 6.0
                    raw_atoms.extend([w_el] * cnt)
                if len(raw_atoms) > 120:
                    step_a = len(raw_atoms) / 120.0
                    atom_w_list = [raw_atoms[int(i * step_a)] for i in range(120)]
                else:
                    atom_w_list = raw_atoms
            else:
                n_est = max(6, min(64, int(round(vol / 25.0))))
                atom_w_list = [6.0] * n_est

            placed: list[np.ndarray] = []
            for _ in range(len(atom_w_list)):
                cand_pos = hm_rng.random(3)
                for _try in range(20):
                    p_try = hm_rng.random(3)
                    ok_sep = True
                    for prev_p in placed:
                        df = (p_try - prev_p) % 1.0
                        df = np.where(df > 0.5, df - 1.0, df)
                        if math.sqrt(max(0.0, float(df @ hm_metric_g @ df))) < min_sep:
                            ok_sep = False
                            break
                    if ok_sep:
                        cand_pos = p_try
                        break
                placed.append(cand_pos)

            coords_arr = np.asarray(placed, dtype=np.float64)
            w_arr = np.asarray(atom_w_list, dtype=np.float64)
            ang = (2.0 * math.pi) * (p1_hkls @ coords_arr.T)
            env_g = np.exp(-2.0 * (math.pi * sigma_hm / np.maximum(p1_d, 1e-6)) ** 2)
            f_hm_p1 = ((np.cos(ang) + 1j * np.sin(ang)) @ w_arr) * env_g
            hm_grid_buf.fill(0.0)
            hm_grid_buf[ih_pos, ik_pos, il_pos] = f_hm_p1
            hm_grid_buf[ih_neg, ik_neg, il_neg] = np.conj(f_hm_p1)
            rho_ref = np.fft.ifftn(hm_grid_buf).real * (float(n_vox) / vol)
            ref_sorted = np.sort(rho_ref.ravel())
            ref_mean = float(np.mean(ref_sorted))
            ref_std = max(float(np.std(ref_sorted)), 1e-12)
            ref_norm = (ref_sorted - ref_mean) / ref_std
            hm_cache[key_hm] = ref_norm
            return ref_norm

        # Native fast-path preparation (reusable ctx, CSR triplets, static options, A-matrix precomp)
        dom_cf = get_native_domain()
        has_val_sb = False
        if cfg.scale_density_below_expr is not None:
            raw_sb_chk = cfg.scale_density_below_expr
            sb_e_chk = (
                raw_sb_chk.expr
                if isinstance(raw_sb_chk, ParamDef)
                else (raw_sb_chk if isinstance(raw_sb_chk, ExprNode) else None)
            )
            if sb_e_chk is not None and "Val" in sb_e_chk.referenced_vars(self.doc.functions):
                has_val_sb = True
        use_native_cf = bool(
            dom_cf is not None
            and cfg.flip_equation_expr is None
            and not has_val_sb
        )
        if use_native_cf:
            _dyn_vars = frozenset({
                "Iter", "Cycle", "Cycle_Iter", "r_factor", "r_factor_1", "r_factor_2",
                "iters_since_last_best", "num_observed_reflections_above_d_min", "Val",
            })

            def _is_dynamic_expr(raw: Any) -> bool:
                if raw is None or isinstance(raw, (bool, int, float)):
                    return False
                ex = raw.expr if isinstance(raw, ParamDef) else (raw if isinstance(raw, ExprNode) else None)
                if ex is None:
                    return False
                if _contains_random_call(ex):
                    return True
                vdeps, himp = self.doc.collect_expr_volatile_deps(ex, cf_node)
                return bool(himp or (vdeps & _dyn_vars))

            reuse_ctx = _make_ctx(0, 0, 0, rf1, rf1, rf2, 0, n_above, n_h_read_val, n_k_read_val)

            def _make_opt_eval(raw: Any) -> tuple[bool, float | None]:
                if raw is None:
                    return False, None
                if _is_dynamic_expr(raw):
                    return True, None
                return False, _eval_cf_val(raw, self.doc, cf_node, reuse_ctx)

            min_d_dyn, min_d_static = _make_opt_eval(cfg.min_d_expr)
            hm_dyn, hm_static = _make_opt_eval(cfg.histogram_match_expr)
            freg_dyn, freg_static = _make_opt_eval(cfg.flip_regime_expr)
            sb_dyn, sb_static = _make_opt_eval(cfg.scale_density_below_expr)
            act_dyn, act_static = _make_opt_eval(cfg.pick_atoms.activate_expr if cfg.pick_atoms is not None else None)
            ins_dyn, ins_static = _make_opt_eval(cfg.pick_atoms.insert_expr if cfg.pick_atoms is not None else None)
            pw_dyn, pw_static = _make_opt_eval(cfg.pick_atoms.pick_when_expr if cfg.pick_atoms is not None else None)
            ts_dyn, ts_static = _make_opt_eval(cfg.tangent.scale_difference_expr if cfg.tangent is not None else None)
            fw_dyn, fw_static = _make_opt_eval(cfg.frac_weak_expr)
            wp_dyn, wp_static = _make_opt_eval(cfg.weak_phase_add_expr)
            sw_dyn, sw_static = _make_opt_eval(cfg.scale_weak_expr)
            sym_dyn, sym_static = _make_opt_eval(cfg.symmetry_obey_expr)
            bc_dyn, bc_static = _make_opt_eval(cfg.break_cycle_expr)
            rnc_dyn, rnc_static = _make_opt_eval(cfg.randomize_new_cycle_expr)

            # CSR flatten triplets_full
            if triplets_full:
                trip_hp_arr = np.array([t[0] for t in triplets_full], dtype=np.int64)
                trip_lens = np.array([t[1].size for t in triplets_full], dtype=np.int64)
                trip_offsets_arr = np.zeros(len(triplets_full) + 1, dtype=np.int64)
                np.cumsum(trip_lens, out=trip_offsets_arr[1:])
                trip_w_arr = np.ascontiguousarray(np.concatenate([t[1] for t in triplets_full]), dtype=np.float64)
                trip_k_idx_arr = np.ascontiguousarray(np.concatenate([t[2] for t in triplets_full]), dtype=np.int64)
                trip_k_sgn_arr = np.ascontiguousarray(np.concatenate([t[3] for t in triplets_full]), dtype=np.int64)
                trip_m_idx_arr = np.ascontiguousarray(np.concatenate([t[4] for t in triplets_full]), dtype=np.int64)
                trip_m_sgn_arr = np.ascontiguousarray(np.concatenate([t[5] for t in triplets_full]), dtype=np.int64)
            else:
                trip_hp_arr = np.empty(0, dtype=np.int64)
                trip_offsets_arr = np.zeros(1, dtype=np.int64)
                trip_w_arr = np.empty(0, dtype=np.float64)
                trip_k_idx_arr = np.empty(0, dtype=np.int64)
                trip_k_sgn_arr = np.empty(0, dtype=np.int64)
                trip_m_idx_arr = np.empty(0, dtype=np.int64)
                trip_m_sgn_arr = np.empty(0, dtype=np.int64)

            # Precompute A-matrix coupling arrays
            if cfg.source_kind == "a_matrix" and a_mat is not None and i_obs_a is not None and i_obs_a.size > 0:
                obs_u_idx_arr = np.ascontiguousarray(np.flatnonzero(obs_mask), dtype=np.int64)
                mult_u_obs_arr = np.ascontiguousarray(mult_u[obs_mask], dtype=np.float64)
                i_obs_a_arr = np.ascontiguousarray(i_obs_a, dtype=np.float64)
                diag_a = np.diag(a_mat)
                off_a = a_mat - np.diag(diag_a)
                off_norm_a = float(np.sum(np.abs(off_a)))
                a_near_diag_flag = bool(off_norm_a <= 1e-12 * max(float(np.sum(np.abs(diag_a))), 1.0))
                if a_near_diag_flag:
                    a_c_eff_arr = np.empty((0, 0), dtype=np.float64)
                    a_denom_arr = np.empty(0, dtype=np.float64)
                else:
                    ds_a = np.sqrt(np.maximum(np.abs(diag_a), 1e-14))
                    c_off_a = off_a / np.outer(ds_a, ds_a)
                    a_c_eff_arr = np.ascontiguousarray(
                        np.eye(i_obs_a.size, dtype=np.float64) + float(cfg.scale_aij) * c_off_a,
                        dtype=np.float64,
                    )
                    a_denom_arr = np.ascontiguousarray(np.maximum(1.0, 0.65 * np.sum(np.abs(a_c_eff_arr), axis=1)), dtype=np.float64)
            else:
                obs_u_idx_arr = np.empty(0, dtype=np.int64)
                mult_u_obs_arr = np.empty(0, dtype=np.float64)
                i_obs_a_arr = np.empty(0, dtype=np.float64)
                a_c_eff_arr = np.empty((0, 0), dtype=np.float64)
                a_denom_arr = np.empty(0, dtype=np.float64)
                a_near_diag_flag = True

            # Precast static P1 & orbit arrays for C++
            p1_e_obs = np.ascontiguousarray(p1_e_obs, dtype=np.float64)
            p1_is_obs_u8 = np.ascontiguousarray(p1_is_obs, dtype=np.uint8)
            ih_pos_i64 = np.ascontiguousarray(ih_pos, dtype=np.int64)
            ik_pos_i64 = np.ascontiguousarray(ik_pos, dtype=np.int64)
            il_pos_i64 = np.ascontiguousarray(il_pos, dtype=np.int64)
            ih_neg_i64 = np.ascontiguousarray(ih_neg, dtype=np.int64)
            ik_neg_i64 = np.ascontiguousarray(ik_neg, dtype=np.int64)
            il_neg_i64 = np.ascontiguousarray(il_neg, dtype=np.int64)
            p1_hkls_i64 = np.ascontiguousarray(p1_hkls, dtype=np.int64)
            rho_buf = np.zeros(grid_shape, dtype=np.float64)
            empty_hm_arr = np.empty(0, dtype=np.float64)
            centro_arr = (
                np.ascontiguousarray(centro_rot_phs, dtype=np.complex128)
                if centro_rot_phs is not None
                else np.empty(0, dtype=np.complex128)
            )
            has_centro_flag = centro_rot_phs is not None
            flat_orb_idx_i64 = np.ascontiguousarray(flat_orb_idx, dtype=np.int64)
            flat_orb_phs_c128 = np.ascontiguousarray(flat_orb_phs, dtype=np.complex128)
            flat_orb_conj_u8 = np.ascontiguousarray(flat_orb_conj, dtype=np.uint8)
            flat_orb_u_i64 = np.ascontiguousarray(flat_orb_u, dtype=np.int64)
            orb_starts_i64 = np.ascontiguousarray(orb_starts, dtype=np.int64)
            orb_lens_i64 = np.ascontiguousarray(orb_lens, dtype=np.int64)
            inv_orb_len_f64 = np.ascontiguousarray(inv_orb_len, dtype=np.float64)
            norm_to_u_f64 = np.ascontiguousarray(norm_to_u, dtype=np.float64)
            p1_to_u_i64 = np.ascontiguousarray(p1_to_u, dtype=np.int64)
            if origin_pairs is not None:
                op_i0, op_ij, op_c0, op_cj, op_pj, op_dh = origin_pairs
                op_i0_i64 = np.ascontiguousarray(op_i0, dtype=np.int64)
                op_ij_i64 = np.ascontiguousarray(op_ij, dtype=np.int64)
                op_c0_u8 = np.ascontiguousarray(op_c0, dtype=np.uint8)
                op_cj_u8 = np.ascontiguousarray(op_cj, dtype=np.uint8)
                op_pj_c128 = np.ascontiguousarray(op_pj, dtype=np.complex128)
                op_dh_i64 = np.ascontiguousarray(op_dh, dtype=np.int64)
            else:
                op_i0_i64 = np.empty(0, dtype=np.int64)
                op_ij_i64 = np.empty(0, dtype=np.int64)
                op_c0_u8 = np.empty(0, dtype=np.uint8)
                op_cj_u8 = np.empty(0, dtype=np.uint8)
                op_pj_c128 = np.empty(0, dtype=np.complex128)
                op_dh_i64 = np.empty((0, 3), dtype=np.int64)

            p1_is_weak_u8 = np.ascontiguousarray(p1_is_weak, dtype=np.uint8)
            all_ones_u8 = np.ones(n_p1, dtype=np.uint8)

        for it in range(cfg.iters):
            if control_token is not None:
                if getattr(control_token, "is_stopped", False):
                    break
                if on_iteration is None and hasattr(control_token, "wait_if_paused_and_check_continue"):
                    if not control_token.wait_if_paused_and_check_continue():
                        break

            if use_native_cf and dom_cf is not None:
                reuse_ctx.reserved["Iter"] = float(it)
                reuse_ctx.reserved["Cycle"] = float(cycle)
                reuse_ctx.reserved["Cycle_Iter"] = float(cycle_iter)
                reuse_ctx.reserved["r_factor"] = float(rf1)
                reuse_ctx.reserved["r_factor_1"] = float(rf1)
                reuse_ctx.reserved["r_factor_2"] = float(rf2)
                reuse_ctx.reserved["iters_since_last_best"] = float(iters_since_best)
                reuse_ctx.reserved["num_observed_reflections_above_d_min"] = float(n_above)

                md_v = _eval_cf_val(cfg.min_d_expr, self.doc, cf_node, reuse_ctx) if min_d_dyn else min_d_static
                if md_v is not None and md_v > 0.0:
                    active_p1_u8 = np.ascontiguousarray(p1_d >= md_v, dtype=np.uint8)
                    n_above = int(np.sum((d_u >= md_v) & is_obs_u))
                else:
                    active_p1_u8 = all_ones_u8

                hm_sc_v = _eval_cf_val(cfg.histogram_match_expr, self.doc, cf_node, reuse_ctx) if hm_dyn else hm_static
                if hm_sc_v is not None and math.isfinite(hm_sc_v) and hm_sc_v > 1e-12:
                    hm_ref_arr = np.ascontiguousarray(_get_hm_ref_sorted(float(hm_sc_v)), dtype=np.float64)
                else:
                    hm_ref_arr = empty_hm_arr

                freg_w = 0.0
                if cfg.flip_regime in (2, 3):
                    w_raw = _eval_cf_val(cfg.flip_regime_expr, self.doc, cf_node, reuse_ctx) if freg_dyn else freg_static
                    default_w = 0.5 if cfg.flip_regime == 2 else 0.3
                    freg_w = float(np.clip(w_raw if w_raw is not None else default_w, 0.0, 1.0))

                has_sc_sb = cfg.scale_density_below_expr is not None
                sc_sb_val = -1.0
                if has_sc_sb:
                    sb_v = _eval_cf_val(cfg.scale_density_below_expr, self.doc, cf_node, reuse_ctx) if sb_dyn else sb_static
                    sc_sb_val = float(sb_v) if sb_v is not None else -1.0

                has_ins_flag = False
                ins_val = 0.0
                if cfg.pick_atoms is not None and cfg.pick_atoms.insert_expr is not None:
                    act_ok = True
                    if cfg.pick_atoms.activate_expr is not None:
                        act_v = _eval_cf_val(cfg.pick_atoms.activate_expr, self.doc, cf_node, reuse_ctx) if act_dyn else act_static
                        act_ok = act_v is not None and abs(act_v) > 1e-12
                    if act_ok:
                        iv = _eval_cf_val(cfg.pick_atoms.insert_expr, self.doc, cf_node, reuse_ctx) if ins_dyn else ins_static
                        if iv is not None and iv > 0.0:
                            has_ins_flag = True
                            ins_val = float(iv)

                t_scale = 1.0
                if triplets_full and cfg.tangent is not None and cfg.tangent.scale_difference_expr is not None:
                    ts_v = _eval_cf_val(cfg.tangent.scale_difference_expr, self.doc, cf_node, reuse_ctx) if ts_dyn else ts_static
                    if ts_v is not None:
                        t_scale = float(np.clip(ts_v, 0.0, 1.0))

                if cfg.frac_weak_expr is not None:
                    fw_it = _eval_cf_val(cfg.frac_weak_expr, self.doc, cf_node, reuse_ctx) if fw_dyn else fw_static
                    if fw_it is not None:
                        weak_u, p1_is_weak = _compute_weak_masks(float(fw_it))
                        p1_is_weak_u8 = np.ascontiguousarray(p1_is_weak, dtype=np.uint8)

                wp_rad = 0.0
                if cfg.weak_phase_add_expr is not None and np.any(p1_is_weak):
                    wp_deg = _eval_cf_val(cfg.weak_phase_add_expr, self.doc, cf_node, reuse_ctx) if wp_dyn else wp_static
                    if wp_deg is not None and abs(wp_deg) > 1e-9:
                        wp_rad = math.radians(wp_deg)

                sw_val = 1.0
                if cfg.scale_weak_expr is not None and np.any(p1_is_weak):
                    sw_r = _eval_cf_val(cfg.scale_weak_expr, self.doc, cf_node, reuse_ctx) if sw_dyn else sw_static
                    if sw_r is not None:
                        sw_val = float(sw_r)

                w_sym_val = 0.0
                if cfg.symmetry_obey_expr is not None and (len(sg.ops) > 1 or has_centro_flag):
                    ws_r = _eval_cf_val(cfg.symmetry_obey_expr, self.doc, cf_node, reuse_ctx) if sym_dyn else sym_static
                    w_sym_val = float(np.clip(ws_r if ws_r is not None else 0.0, 0.0, 1.0))

                prev_e_obs_p1 = p1_e_obs.copy() if cfg.source_kind == "a_matrix" else p1_e_obs
                e_next_p1, r1_cur, delta = dom_cf.cf_step_native(
                    np.ascontiguousarray(e_work_p1, dtype=np.complex128),
                    p1_e_obs,
                    active_p1_u8,
                    p1_is_obs_u8,
                    p1_is_weak_u8,
                    ih_pos_i64,
                    ik_pos_i64,
                    il_pos_i64,
                    ih_neg_i64,
                    ik_neg_i64,
                    il_neg_i64,
                    p1_hkls_i64,
                    rho_buf,
                    float(vol),
                    float(cfg.scale_f000),
                    float(cfg.frac_to_flip),
                    float(cfg.user_threshold) if cfg.user_threshold is not None else 0.0,
                    bool(cfg.user_threshold is not None),
                    bool(cfg.flip_neutron),
                    int(cfg.flip_regime),
                    float(freg_w),
                    bool(has_sc_sb),
                    float(sc_sb_val),
                    bool(has_ins_flag),
                    float(ins_val),
                    hm_ref_arr,
                    trip_hp_arr,
                    trip_offsets_arr,
                    trip_w_arr,
                    trip_k_idx_arr,
                    trip_k_sgn_arr,
                    trip_m_idx_arr,
                    trip_m_sgn_arr,
                    float(t_scale),
                    float(wp_rad),
                    float(sw_val),
                    i_obs_a_arr,
                    a_c_eff_arr,
                    a_denom_arr,
                    norm_to_u_f64,
                    mult_u_obs_arr,
                    obs_u_idx_arr,
                    p1_to_u_i64,
                    bool(a_near_diag_flag),
                    float(w_sym_val),
                    bool(cfg.find_origin),
                    bool(has_centro_flag),
                    centro_arr,
                    flat_orb_idx_i64,
                    flat_orb_phs_c128,
                    flat_orb_conj_u8,
                    flat_orb_u_i64,
                    orb_starts_i64,
                    orb_lens_i64,
                    inv_orb_len_f64,
                    op_i0_i64,
                    op_ij_i64,
                    op_c0_u8,
                    op_cj_u8,
                    op_pj_c128,
                    op_dh_i64,
                )

                r_hist.append(r1_cur)
                rf1 = r1_cur
                rf2 = float(np.mean(r_hist[-10:]))

                if r1_cur < best_r1:
                    best_r1 = r1_cur
                    best_e_p1 = e_work_p1.copy()
                    if cfg.source_kind == "a_matrix":
                        best_e_obs_p1 = prev_e_obs_p1.copy()
                    best_rho = rho_buf.copy()
                    iters_since_best = 0
                else:
                    iters_since_best += 1

                reuse_ctx.reserved["r_factor"] = float(rf1)
                reuse_ctx.reserved["r_factor_1"] = float(rf1)
                reuse_ctx.reserved["r_factor_2"] = float(rf2)
                reuse_ctx.reserved["iters_since_last_best"] = float(iters_since_best)
                reuse_ctx.reserved["num_observed_reflections_above_d_min"] = float(n_above)

                if cfg.pick_atoms is not None and cfg.pick_atoms.pick_when_expr is not None:
                    pw_v = _eval_cf_val(cfg.pick_atoms.pick_when_expr, self.doc, cf_node, reuse_ctx) if pw_dyn else pw_static
                    if pw_v is not None and abs(pw_v) > 1e-12:
                        pick_triggered = True
                        last_pick_ctx = _make_ctx(it, cycle, cycle_iter, rf1, rf1, rf2, iters_since_best, n_above, n_h_read_val, n_k_read_val)
                elif cfg.pick_atoms is not None and cfg.pick_atoms.on_best_rewind and iters_since_best == 0:
                    pick_triggered = True
                    last_pick_ctx = _make_ctx(it, cycle, cycle_iter, rf1, rf1, rf2, iters_since_best, n_above, n_h_read_val, n_k_read_val)

                history.append({"iter": float(it), "cycle": float(cycle), "r_factor": r1_cur, "best_r_factor": best_r1})
                if on_iteration is not None:
                    if on_iteration(history[-1]) is False:
                        break

                break_cyc = False
                if cfg.break_cycle_expr is not None:
                    bc_v = _eval_cf_val(cfg.break_cycle_expr, self.doc, cf_node, reuse_ctx) if bc_dyn else bc_static
                    if bc_v is not None and abs(bc_v) > 1e-12:
                        break_cyc = True
                if control_token is not None and hasattr(control_token, "consume_break_cycle"):
                    if control_token.consume_break_cycle():
                        break_cyc = True
                if break_cyc:
                    cycle += 1
                    cycle_iter = 0
                    iters_since_best = 0
                    if cfg.pick_atoms is not None and cfg.pick_atoms.on_best_rewind:
                        e_next_p1 = best_e_p1.copy()
                    if cfg.randomize_new_cycle_expr is not None:
                        raw_rnc = cfg.randomize_new_cycle_expr
                        rnc_expr = (
                            raw_rnc.expr
                            if isinstance(raw_rnc, ParamDef)
                            else (raw_rnc if isinstance(raw_rnc, ExprNode) else None)
                        )
                        if rnc_expr is not None and _contains_random_call(rnc_expr):
                            dphi = np.array(
                                [
                                    math.radians(
                                        float(_eval_cf_val(raw_rnc, self.doc, cf_node, reuse_ctx) or 0.0)
                                    )
                                    for _ in range(n_p1)
                                ],
                                dtype=np.float64,
                            )
                        else:
                            rnc = _eval_cf_val(raw_rnc, self.doc, cf_node, reuse_ctx) if rnc_dyn else rnc_static
                            deg_r = float(rnc) if rnc is not None else 180.0
                            dphi = rng.uniform(-math.radians(deg_r), math.radians(deg_r), size=n_p1)
                        e_next_p1 = np.abs(e_next_p1) * np.exp(1j * (np.angle(e_next_p1) + dphi))
                else:
                    cycle_iter += 1

                e_work_p1 = e_next_p1
                continue

            ev_ctx = _make_ctx(it, cycle, cycle_iter, rf1, rf1, rf2, iters_since_best, n_above, n_h_read_val, n_k_read_val)

            # Dynamic min_d filter
            active_p1 = np.ones(n_p1, dtype=bool)
            if cfg.min_d_expr is not None:
                md_v = _eval_cf_val(cfg.min_d_expr, self.doc, cf_node, ev_ctx)
                if md_v is not None and md_v > 0.0:
                    active_p1 = p1_d >= md_v
                    n_above = int(np.sum((d_u >= md_v) & is_obs_u))

            # 1. Place current E_work on 3D grid and inverse FFT to direct space
            f_grid.fill(0.0)
            f_grid[0, 0, 0] = cfg.scale_f000
            ew_act = np.where(active_p1, e_work_p1, 0.0)
            f_grid[ih_pos, ik_pos, il_pos] = ew_act
            f_grid[ih_neg, ik_neg, il_neg] = np.conj(ew_act)

            rho = np.fft.ifftn(f_grid).real * (float(n_vox) / vol)

            # Optional histogram matching (`histogram_match_scale_fwhm` + `hm_*`)
            if cfg.histogram_match_expr is not None:
                hm_sc_v = _eval_cf_val(cfg.histogram_match_expr, self.doc, cf_node, ev_ctx)
                if hm_sc_v is not None and math.isfinite(hm_sc_v) and hm_sc_v > 1e-12:
                    rho_flat = rho.ravel()
                    rho_std = float(np.std(rho_flat))
                    if rho_std > 1e-12:
                        ref_norm = _get_hm_ref_sorted(float(hm_sc_v))
                        rho_mean = float(np.mean(rho_flat))
                        order_rho = np.argsort(rho_flat)
                        matched_flat = np.empty_like(rho_flat)
                        matched_flat[order_rho] = rho_mean + rho_std * ref_norm
                        rho = matched_flat.reshape(grid_shape)

            # 2. Compute threshold delta and flip density
            if cfg.user_threshold is not None:
                delta = float(cfg.user_threshold)
            elif cfg.flip_neutron:
                delta = float(np.quantile(np.abs(rho), cfg.frac_to_flip))
            else:
                delta = float(np.quantile(rho, cfg.frac_to_flip))

            mask_keep = (np.abs(rho) >= delta) if cfg.flip_neutron else (rho >= delta)
            if cfg.flip_regime == 2:
                w2 = _eval_cf_val(cfg.flip_regime_expr, self.doc, cf_node, ev_ctx)
                w2_f = float(np.clip(w2 if w2 is not None else 0.5, 0.0, 1.0))
                rho_flip = np.where(mask_keep, rho, (w2_f - 1.0) * rho)
            elif cfg.flip_regime == 3:
                w3 = _eval_cf_val(cfg.flip_regime_expr, self.doc, cf_node, ev_ctx)
                w3_f = float(np.clip(w3 if w3 is not None else 0.3, 0.0, 1.0))
                rho_flip = np.where(mask_keep, rho * (1.0 + 0.25 * w3_f), -(1.0 - 0.5 * w3_f) * rho)
            elif cfg.flip_equation_expr is not None:
                rho_flip = rho.copy()
                below_mask = ~mask_keep
                if np.any(below_mask):
                    rho_flip[below_mask] = _eval_flip_equation(
                        cfg.flip_equation_expr,
                        rho[below_mask],
                        self.doc,
                        cf_node,
                        ev_ctx,
                    )
            elif cfg.scale_density_below_expr is not None:
                raw_sb = cfg.scale_density_below_expr
                sb_expr = (
                    raw_sb.expr
                    if isinstance(raw_sb, ParamDef)
                    else (raw_sb if isinstance(raw_sb, ExprNode) else None)
                )
                if sb_expr is not None and "Val" in sb_expr.referenced_vars(self.doc.functions):
                    rho_flip = rho.copy()
                    below_mask = ~mask_keep
                    if np.any(below_mask):
                        sb_arr = _eval_flip_equation(
                            raw_sb,
                            rho[below_mask],
                            self.doc,
                            cf_node,
                            ev_ctx,
                        )
                        rho_flip[below_mask] = sb_arr * rho[below_mask]
                else:
                    sb_v = _eval_cf_val(raw_sb, self.doc, cf_node, ev_ctx)
                    sb_f = float(sb_v) if sb_v is not None else -1.0
                    rho_flip = np.where(mask_keep, rho, sb_f * rho)
            else:
                rho_flip = np.where(mask_keep, rho, -rho)

            # Optional in-loop pick_atoms density insertion (`activate` + `insert`)
            if cfg.pick_atoms is not None and cfg.pick_atoms.insert_expr is not None:
                act_ok = True
                if cfg.pick_atoms.activate_expr is not None:
                    act_v = _eval_cf_val(cfg.pick_atoms.activate_expr, self.doc, cf_node, ev_ctx)
                    act_ok = act_v is not None and abs(act_v) > 1e-12
                if act_ok:
                    ins_v = _eval_cf_val(cfg.pick_atoms.insert_expr, self.doc, cf_node, ev_ctx)
                    if ins_v is not None and ins_v > 0.0:
                        rho_max = max(float(np.max(rho)), 1e-12)
                        rho_flip = np.where(mask_keep & (rho >= ins_v * rho_max), rho_flip * (1.0 + 0.1 * min(ins_v, 1.0)), rho_flip)

            # 3. Forward FFT of flipped density (for phase evolution) and positive map (for R-factor)
            f_new_grid = np.fft.fftn(rho_flip) * (vol / float(n_vox))
            e_calc_p1 = f_new_grid[ih_pos, ik_pos, il_pos]

            # 4. Evaluate R-factor on thresholded positive crystal density before overwriting amplitudes
            rho_pos = np.where(mask_keep, rho, 0.0)
            f_pos_grid = np.fft.fftn(rho_pos) * (vol / float(n_vox))
            e_pos_p1 = f_pos_grid[ih_pos, ik_pos, il_pos]
            e_calc_obs = np.abs(e_pos_p1[p1_is_obs & active_p1])
            e_ref_obs = p1_e_obs[p1_is_obs & active_p1]
            denom_k = float(np.sum(e_calc_obs * e_calc_obs))
            if denom_k > 1e-14 and e_ref_obs.size > 0:
                k_sc = float(np.sum(e_ref_obs * e_calc_obs)) / denom_k
                r1_cur = float(np.sum(np.abs(e_ref_obs - k_sc * e_calc_obs)) / max(float(np.sum(e_ref_obs)), 1e-12))
            else:
                r1_cur = 1.0

            r_hist.append(r1_cur)
            rf1 = r1_cur
            rf2 = float(np.mean(r_hist[-10:]))

            if r1_cur < best_r1:
                best_r1 = r1_cur
                best_e_p1 = e_work_p1.copy()
                if cfg.source_kind == "a_matrix":
                    best_e_obs_p1 = p1_e_obs.copy()
                best_rho = rho.copy()
                iters_since_best = 0
            else:
                iters_since_best += 1

            ev_ctx_post = _make_ctx(it, cycle, cycle_iter, rf1, rf1, rf2, iters_since_best, n_above, n_h_read_val, n_k_read_val)
            if cfg.pick_atoms is not None and cfg.pick_atoms.pick_when_expr is not None:
                pw_v = _eval_cf_val(cfg.pick_atoms.pick_when_expr, self.doc, cf_node, ev_ctx_post)
                if pw_v is not None and abs(pw_v) > 1e-12:
                    pick_triggered = True
                    last_pick_ctx = ev_ctx_post
            elif cfg.pick_atoms is not None and cfg.pick_atoms.on_best_rewind and iters_since_best == 0:
                pick_triggered = True
                last_pick_ctx = ev_ctx_post

            history.append({"iter": float(it), "cycle": float(cycle), "r_factor": r1_cur, "best_r_factor": best_r1})
            if on_iteration is not None:
                if on_iteration(history[-1]) is False:
                    break

            # 5. Extract new phases (+ optional weak-reflection phase shift & Tangent formula)
            phi_new = np.angle(e_calc_p1)

            if triplets_full:
                t_scale = 1.0
                if cfg.tangent is not None and cfg.tangent.scale_difference_expr is not None:
                    ts_v = _eval_cf_val(cfg.tangent.scale_difference_expr, self.doc, cf_node, ev_ctx)
                    if ts_v is not None:
                        t_scale = float(np.clip(ts_v, 0.0, 1.0))
                if t_scale > 1e-6:
                    for hp, w_t, k_idx, k_sgn, m_idx, m_sgn in triplets_full:
                        ang_sum = k_sgn * phi_new[k_idx] + m_sgn * phi_new[m_idx]
                        s_v = float(np.sum(w_t * np.sin(ang_sum)))
                        c_v = float(np.sum(w_t * np.cos(ang_sum)))
                        if abs(s_v) + abs(c_v) > 1e-12:
                            phi_tan = math.atan2(s_v, c_v)
                            d_phi = (phi_tan - phi_new[hp] + math.pi) % (2.0 * math.pi) - math.pi
                            phi_new[hp] += t_scale * d_phi

            if cfg.frac_weak_expr is not None:
                fw_it = _eval_cf_val(cfg.frac_weak_expr, self.doc, cf_node, ev_ctx)
                if fw_it is not None:
                    weak_u, p1_is_weak = _compute_weak_masks(float(fw_it))

            if cfg.weak_phase_add_expr is not None and np.any(p1_is_weak):
                wp_deg = _eval_cf_val(cfg.weak_phase_add_expr, self.doc, cf_node, ev_ctx)
                if wp_deg is not None and abs(wp_deg) > 1e-9:
                    phi_new[p1_is_weak] += math.radians(wp_deg)

            # 6. Powder A-matrix partitioning or single-crystal amplitude replacement
            if cfg.source_kind == "a_matrix" and a_mat is not None and i_obs_a is not None:
                if flat_orb_idx.size > 0:
                    f_calc_u = (
                        np.add.reduceat(np.abs(e_calc_p1[flat_orb_idx]), orb_starts) * inv_orb_len * norm_to_u
                    )
                else:
                    f_calc_u = np.zeros(n_total, dtype=np.float64)
                i_calc_obs = mult_u[obs_mask].astype(np.float64) * (f_calc_u[obs_mask] ** 2)
                i_part = self._partition_a_matrix(i_calc_obs, i_obs_a, a_mat, scale_aij=cfg.scale_aij)
                f_part_obs = np.sqrt(i_part / np.maximum(1.0, mult_u[obs_mask].astype(np.float64)))
                e_obs_u[obs_mask] = f_part_obs / norm_to_u[obs_mask]
                p1_e_obs = e_obs_u[p1_to_u]

            amp_new = np.where(p1_is_obs, p1_e_obs, np.abs(e_calc_p1))
            if cfg.scale_weak_expr is not None and np.any(p1_is_weak):
                sw = _eval_cf_val(cfg.scale_weak_expr, self.doc, cf_node, ev_ctx)
                if sw is not None:
                    amp_new[p1_is_weak] *= float(sw)

            e_next_p1 = amp_new * np.exp(1j * phi_new)

            # 7. Symmetry obey projection (`symmetry_obey_0_to_1`) + centrosymmetric -I phase constraint
            if cfg.symmetry_obey_expr is not None and (len(sg.ops) > 1 or centro_rot_phs is not None):
                w_sym_raw = _eval_cf_val(cfg.symmetry_obey_expr, self.doc, cf_node, ev_ctx)
                w_sym = float(np.clip(w_sym_raw if w_sym_raw is not None else 0.0, 0.0, 1.0))
                if w_sym > 1e-6:
                    if cfg.find_origin:
                        sx, sy, sz = self._find_best_origin_shift(
                            e_next_p1, p1_hkls, sym_targets, grid_shape, sg, precomputed_pairs=origin_pairs
                        )
                    else:
                        sx, sy, sz = (0.0, 0.0, 0.0)
                    shift_frac = np.array([sx, sy, sz], dtype=np.float64)
                    shift_phs = np.exp(-2j * math.pi * (p1_hkls @ shift_frac))
                    e_shifted = e_next_p1 * shift_phs
                    e_sym_p1 = e_shifted.copy()
                    if flat_orb_idx.size > 0:
                        vals_j = np.where(flat_orb_conj, np.conj(e_shifted[flat_orb_idx]), e_shifted[flat_orb_idx])
                        prod_j = vals_j * np.conj(flat_orb_phs)
                        f_u_all = (
                            np.add.reduceat(prod_j.real, orb_starts)
                            + 1j * np.add.reduceat(prod_j.imag, orb_starts)
                        ) * inv_orb_len
                        recon = f_u_all[flat_orb_u] * flat_orb_phs
                        e_sym_p1[flat_orb_idx] = np.where(flat_orb_conj, np.conj(recon), recon)
                    # Centrosymmetric -I translational phase constraint at aligned SG origin
                    if centro_rot_phs is not None:
                        w_c = e_sym_p1 * centro_rot_phs
                        e_sym_p1 = (np.abs(w_c) * np.where(w_c.real >= 0.0, 1.0, -1.0)) * np.conj(centro_rot_phs)
                    e_sym_back = e_sym_p1 * np.conj(shift_phs)
                    e_next_p1 = (1.0 - w_sym) * e_next_p1 + w_sym * e_sym_back
                    e_next_p1 = np.where(p1_is_obs, p1_e_obs * np.exp(1j * np.angle(e_next_p1)), e_next_p1)

            # 8. Break cycle / on_best_rewind / randomize phases on new cycle
            break_cyc = False
            if cfg.break_cycle_expr is not None:
                bc_v = _eval_cf_val(cfg.break_cycle_expr, self.doc, cf_node, ev_ctx_post)
                if bc_v is not None and abs(bc_v) > 1e-12:
                    break_cyc = True
            if control_token is not None and hasattr(control_token, "consume_break_cycle"):
                if control_token.consume_break_cycle():
                    break_cyc = True
            if break_cyc:
                cycle += 1
                cycle_iter = 0
                iters_since_best = 0
                if cfg.pick_atoms is not None and cfg.pick_atoms.on_best_rewind:
                    e_next_p1 = best_e_p1.copy()
                if cfg.randomize_new_cycle_expr is not None:
                    raw_rnc = cfg.randomize_new_cycle_expr
                    rnc_expr = (
                        raw_rnc.expr
                        if isinstance(raw_rnc, ParamDef)
                        else (raw_rnc if isinstance(raw_rnc, ExprNode) else None)
                    )
                    if rnc_expr is not None and _contains_random_call(rnc_expr):
                        dphi = np.array(
                            [
                                math.radians(
                                    float(_eval_cf_val(raw_rnc, self.doc, cf_node, ev_ctx_post) or 0.0)
                                )
                                for _ in range(n_p1)
                            ],
                            dtype=np.float64,
                        )
                    else:
                        rnc = _eval_cf_val(raw_rnc, self.doc, cf_node, ev_ctx_post)
                        deg_r = float(rnc) if rnc is not None else 180.0
                        dphi = rng.uniform(-math.radians(deg_r), math.radians(deg_r), size=n_p1)
                    e_next_p1 = np.abs(e_next_p1) * np.exp(1j * (np.angle(e_next_p1) + dphi))
            else:
                cycle_iter += 1

            e_work_p1 = e_next_p1

        # Finalize best solution: align origin to space group, compute F_calc & R1, and extract picked sites
        sx, sy, sz = self._find_best_origin_shift(
            best_e_p1, p1_hkls, sym_targets, grid_shape, sg, precomputed_pairs=origin_pairs
        )
        shift_frac = np.array([sx, sy, sz], dtype=np.float64)
        best_aligned_p1 = best_e_p1 * np.exp(-2j * math.pi * (p1_hkls @ shift_frac))

        # Compute symmetry-averaged unique F_calc (scaled back from E to F)
        if flat_orb_idx.size > 0:
            vals_j = np.where(flat_orb_conj, np.conj(best_aligned_p1[flat_orb_idx]), best_aligned_p1[flat_orb_idx])
            if len(sg.ops) > 1:
                prod_j = vals_j * np.conj(flat_orb_phs)
                e_u_avg = (
                    np.add.reduceat(prod_j.real, orb_starts)
                    + 1j * np.add.reduceat(prod_j.imag, orb_starts)
                ) * inv_orb_len
                mag_avg = np.abs(e_u_avg)
                mag_mean = np.add.reduceat(np.abs(vals_j), orb_starts) * inv_orb_len
                e_u = np.where(
                    mag_avg > 1e-14,
                    mag_mean * (e_u_avg / np.where(mag_avg > 1e-14, mag_avg, 1.0)),
                    e_u_avg,
                )
            else:
                e_u = vals_j[orb_starts]
            f_calc_u = e_u * norm_to_u
        else:
            f_calc_u = np.zeros(n_total, dtype=np.complex128)

        if (
            cfg.source_kind == "a_matrix"
            and flat_orb_idx.size > 0
            and best_e_obs_p1.size == n_p1
        ):
            e_obs_u_best = np.add.reduceat(best_e_obs_p1[flat_orb_idx], orb_starts) * inv_orb_len
            f_obs_u[obs_mask] = e_obs_u_best[obs_mask] * norm_to_u[obs_mask]

        # Scale f_calc_u to match observed amplitude scale
        f_obs_obs = f_obs_u[obs_mask]
        f_calc_obs_mag = np.abs(f_calc_u[obs_mask])
        denom_fc = float(np.sum(f_calc_obs_mag * f_calc_obs_mag))
        if denom_fc > 1e-14 and f_obs_obs.size > 0:
            k_final = float(np.sum(f_obs_obs * f_calc_obs_mag)) / denom_fc
            f_calc_u *= k_final
            final_r1 = float(
                np.sum(np.abs(f_obs_obs - np.abs(f_calc_u[obs_mask])))
                / max(float(np.sum(f_obs_obs)), 1e-12)
            )
        else:
            final_r1 = best_r1 if math.isfinite(best_r1) else 1.0

        # Build symmetry-averaged 3D density map at best origin for peak picking
        f_best_grid = np.zeros(grid_shape, dtype=np.complex128)
        if flat_orb_idx.size > 0:
            e_u_vals = f_calc_u / np.maximum(norm_to_u, 1e-12)
            raw_v = e_u_vals[flat_orb_u] * flat_orb_phs if len(sg.ops) > 1 else e_u_vals[flat_orb_u]
            val_arr = np.where(flat_orb_conj, np.conj(raw_v), raw_v)
            f_best_grid[ih_pos[flat_orb_idx], ik_pos[flat_orb_idx], il_pos[flat_orb_idx]] = val_arr
            f_best_grid[ih_neg[flat_orb_idx], ik_neg[flat_orb_idx], il_neg[flat_orb_idx]] = np.conj(val_arr)
        rho_final = np.fft.ifftn(f_best_grid).real * (float(n_vox) / vol)

        # Pick sites if Pick / Pick_Best / pick_atoms configured and triggered (or no pick_when gate)
        picked_sites: tuple[CfAtomPeak, ...] = ()
        if cfg.pick_atoms is not None:
            should_pick = cfg.pick_atoms.pick_when_expr is None or pick_triggered
            if should_pick:
                n_max_pick = max(8, int(round(sum(cfg.atom_composition.values()))) if cfg.atom_composition else 16)
                picked_sites = self._extract_picked_sites(
                    rho_final,
                    max_peaks=min(30, n_max_pick),
                    eval_ctx=last_pick_ctx,
                    data_reg=reg,
                )

        # Observed non-weak P1-hemisphere reflections for .Fc export (excluding weak & extended reflections)
        f_calc_p1 = np.zeros(n_p1, dtype=np.complex128)
        if flat_orb_idx.size > 0:
            raw_v_p = f_calc_u[flat_orb_u] * flat_orb_phs if len(sg.ops) > 1 else f_calc_u[flat_orb_u]
            f_calc_p1[flat_orb_idx] = np.where(flat_orb_conj, np.conj(raw_v_p), raw_v_p)
        p1_export_mask = p1_is_obs & (~p1_is_weak)
        hkls_out = p1_hkls[p1_export_mask]
        f_obs_out = f_obs_u[p1_to_u[p1_export_mask]]
        f_calc_export = f_calc_p1[p1_export_mask]
        f_re_out = np.real(f_calc_export)
        f_im_out = np.imag(f_calc_export)

        out_r1 = final_r1 if final_r1 > 1e-6 else (best_r1 if math.isfinite(best_r1) else final_r1)
        return ChargeFlippingResult(
            r_factor=out_r1,
            r_factor_1=out_r1,
            r_factor_2=rf2,
            iters_run=len(history),
            cycles_run=cycle + 1,
            iters_since_last_best=iters_since_best,
            n_obs_above_d_min=n_above,
            n_total_merged=n_total,
            tangent_num_h_read=n_h_read_val,
            ewald_sphere_d=ewald_d,
            grid_shape=grid_shape,
            converged=out_r1 < 0.35,
            hkls=hkls_out,
            f_obs=f_obs_out,
            f_real=f_re_out,
            f_imag=f_im_out,
            density_grid=rho_final,
            picked_sites=picked_sites,
            history=history,
            tangent_num_h_keep=n_h_keep_val,
            tangent_num_k_read=n_k_read_val,
        )


# ---------------------------------------------------------------------------
# Validation & Session Handler
# ---------------------------------------------------------------------------


def validate_charge_flipping_inp(
    doc: InpDocument,
    *,
    base_dir: Path | None = None,
    data_reg: DataRegistry | None = None,
) -> None:
    """Validate all `charge_flipping` directives, files, bounds, and `.Fc` inputs."""
    cf_node = _find_cf_node(doc)
    if cf_node is None:
        return
    cfg = _build_cf_config(doc, base_dir=base_dir, data_reg=data_reg)
    if cfg.source_kind in ("hkl", "a_matrix"):
        assert cfg.source_path is not None
        if not cfg.source_path.is_file():
            raise ChargeFlippingError(f"charge_flipping input file not found: {cfg.source_path}")
    if cfg.use_fc_path is not None:
        if not cfg.use_fc_path.is_file():
            raise ChargeFlippingError(f"charge_flipping use_Fc file not found: {cfg.use_fc_path}")
        read_fc_file(cfg.use_fc_path)


def handle_charge_flipping(session_ctx: SessionContext) -> RefinementResult:
    """Registered mode handler for standalone `charge_flipping` execution."""
    cf_warnings: list[str] = []
    doc = session_ctx.doc
    cfg_s = session_ctx.config
    if (
        cfg_s.temperature_schedule
        or cfg_s.temperature is not None
        or cfg_s.auto_t
        or cfg_s.continue_after_convergence
    ):
        emit_feature_warning(
            cf_warnings,
            "Simulated annealing / continue_after_convergence directives are unsupported in ChargeFlipping and were ignored.",
        )
    if any(isinstance(n, RigidNode) for n in doc.root.iter_subtree()):
        emit_feature_warning(
            cf_warnings,
            "Rigid body (rigid) directives are unsupported in ChargeFlipping and were ignored.",
        )
    if any(isinstance(n, RestraintNode) for n in doc.root.iter_subtree()):
        emit_feature_warning(
            cf_warnings,
            "Restraints / AI_Anti_Bump / Grs directives are unsupported in ChargeFlipping and were ignored.",
        )
    if cfg_s.do_errors or cfg_s.bootstrap_errors:
        emit_feature_warning(
            cf_warnings,
            "Error estimation (do_errors/bootstrap_errors) is unsupported in ChargeFlipping and was ignored.",
        )
    if (
        cfg_s.seed is not None
        and cfg_s.num_runs is not None
        and int(cfg_s.num_runs) > 1
        and int(getattr(doc, "_run_idx", 0) or 0) == 0
    ):
        emit_feature_warning(
            cf_warnings,
            "Explicit fixed seed with num_runs > 1 repeats identical ChargeFlipping trajectories across runs.",
        )

    validate_charge_flipping_inp(
        session_ctx.doc,
        base_dir=session_ctx.base_dir,
        data_reg=session_ctx.data_reg,
    )
    engine = ChargeFlippingEngine.from_doc(
        session_ctx.doc,
        base_dir=session_ctx.base_dir,
        iters_override=session_ctx.config.iters,
        data_reg=session_ctx.data_reg,
    )

    def _on_cf_iter(entry: dict[str, float]) -> Any:
        if session_ctx.on_iteration_snapshot is None:
            return None
        snap = IterationSnapshot(
            cycle=int(entry.get("cycle", 0)),
            iter=int(entry.get("iter", 0)),
            chi2=float(entry.get("r_factor", 0.0)),
            r_wp=float(entry.get("r_factor", 0.0)) * 100.0,
            r_p=float(entry.get("r_factor", 0.0)) * 100.0,
            r_exp=0.0,
            gof=1.0,
            marquardt_lambda=0.0,
            step_norm=0.0,
            accepted=True,
            temperature=None,
            theta=np.zeros(0, dtype=np.float64),
            params={},
        )
        return session_ctx.on_iteration_snapshot(snap)

    cf_res = engine.run(
        session_ctx.data_reg,
        control_token=session_ctx.control_token,
        on_iteration=_on_cf_iter,
    )

    cf_reserved: dict[str, Any] = {
        "r_factor": cf_res.r_factor,
        "r_factor_1": cf_res.r_factor_1,
        "r_factor_2": cf_res.r_factor_2,
        "iters_since_last_best": float(cf_res.iters_since_last_best),
        "num_observed_reflections_above_d_min": float(cf_res.n_obs_above_d_min),
        "tangent_num_h_read": float(cf_res.tangent_num_h_read),
        "tangent_num_h_keep": float(cf_res.tangent_num_h_keep),
        "tangent_num_k_read": float(cf_res.tangent_num_k_read),
        "ewald_sphere_d": float(cf_res.ewald_sphere_d),
    }

    id_vals: dict[int, float] = {
        p.id: float(p.initial_value) for p in session_ctx.doc.params.all_params
    }
    params_out: dict[int | str, ParamResult] = {}
    for p in session_ctx.doc.params.all_params:
        val = float(p.initial_value)
        if p.expr is not None:
            try:
                ctx = build_scoped_eval_context(
                    session_ctx.doc,
                    id_vals,
                    scope_node=p.scope_node,
                    reserved=cf_reserved,
                )
                val = float(p.expr.eval_float(ctx))
                id_vals[p.id] = val
            except Exception:
                pass
        pr = ParamResult(
            name=p.name,
            value=val,
            esd=None,
            refined=False,
            param_id=p.id,
        )
        params_out[p.id] = pr
        if p.name and not p.name.startswith("@"):
            params_out[p.name] = pr

    site_dicts = [
        {
            "site": pk.label,
            "site_name": pk.label,
            "name": pk.label,
            "element": pk.element,
            "num_posns": pk.multiplicity,
            "x": pk.x,
            "y": pk.y,
            "z": pk.z,
            "occ": pk.occ,
            "beq": pk.beq,
            "height": pk.height,
        }
        for pk in cf_res.picked_sites
    ]
    st_res = StructureResult(
        phase_idx=0,
        phase_name="charge_flipping",
        phase_type="charge_flipping",
        a=engine.cfg.cell.a,
        b=engine.cfg.cell.b,
        c=engine.cfg.cell.c,
        al=engine.cfg.cell.al,
        be=engine.cfg.cell.be,
        ga=engine.cfg.cell.ga,
        cell_volume=engine.cfg.cell.volume,
        sp_grp_char=engine.cfg.space_group.hm_symbol,
        atoms=site_dicts,
        cell_obj=engine.cfg.cell,
        sg_obj=engine.cfg.space_group,
    )

    extra_state: dict[str, Any] = {
        "cf_result": cf_res,
        **cf_reserved,
    }

    return RefinementResult(
        converged=cf_res.converged,
        stop_reason="charge_flipping_complete",
        iters_run=cf_res.iters_run,
        cycles_run=cf_res.cycles_run,
        r_wp=cf_res.r_factor * 100.0,
        r_p=cf_res.r_factor_1 * 100.0,
        gof=1.0,
        params=params_out,
        structures=[st_res],
        cf_result=cf_res,
        messages=cf_warnings,
        mode="charge_flipping",
        extra_state=extra_state,
    )


register_mode("charge_flipping", handle_charge_flipping)


__all__ = [
    "CfAtomPeak",
    "CfConfig",
    "ChargeFlippingEngine",
    "ChargeFlippingError",
    "ChargeFlippingResult",
    "PickAtomsConfig",
    "TangentConfig",
    "handle_charge_flipping",
    "read_fc_file",
    "validate_charge_flipping_inp",
    "write_fc_file",
]
