"""2-theta shift, intensity (LP, roughness, cylindrical, thickness), and window/exclude corrections."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from crystra.crystal.hkl import UnitCell
from crystra.inp.ast_nodes import AstNode, ExprNode, InpDocument, LamNode, ParamDef, XddNode
from crystra.inp.expr import _cyl_corr_ab, _cyl_corr_al, eval_expr_vectorized
from crystra.physics.emission import EmissionProfile

_RAD_TO_DEG = 180.0 / math.pi

# Degree-10 Chebyshev fit of Sabine et al. (1998) cylindrical absorption on mu_r in [0, 3]
_SABINE_AB_CHEB = (
    0.351563545341,
    -0.364965483608,
    0.170459726861,
    -0.071867636468,
    0.027455792184,
    -0.009544468498,
    0.003032617746,
    -0.00088315938,
    0.000236206838,
    -0.000056488354,
    0.000011760272,
)
_SABINE_AL_CHEB = (
    0.275959007597,
    -0.407737553924,
    0.205668034511,
    -0.078651447133,
    0.024185453145,
    -0.006210452023,
    0.001366038531,
    -0.00026136865,
    0.000042574675,
    -0.000005101955,
    -0.000000876295,
)


def _as_scalar_or_array(res: np.ndarray, is_scalar: bool) -> float | np.ndarray:
    if is_scalar:
        return float(np.asarray(res).reshape(-1)[0])
    return np.asarray(res, dtype=np.float64)


def _build_scope_chain(
    doc: InpDocument,
    phase_node: AstNode | None = None,
    xdd_node: AstNode | None = None,
) -> list[AstNode]:
    chain: list[AstNode] = []
    for candidate in (phase_node, xdd_node):
        cur = candidate
        while cur is not None:
            if all(cur is not existing for existing in chain):
                chain.append(cur)
            cur = cur.parent
    if all(doc.root is not existing for existing in chain):
        chain.append(doc.root)
    return chain


def _eval_param_safe(
    param: ParamDef,
    doc: InpDocument,
    *,
    scope_node: AstNode | None,
    state: Mapping[str, Any] | None = None,
    extra_reserved: Mapping[str, float] | None = None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    eval_cache: dict[int, float] | None = None,
    shared_eval_cache: bool = False,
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
            eval_cache=eval_cache,
            shared_eval_cache=shared_eval_cache,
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


def _resolve_lam_from_scope(
    scope_chain: Sequence[AstNode],
    doc: InpDocument,
    *,
    state: Mapping[str, Any] | None = None,
    lam_a: float | None = None,
) -> float:
    if lam_a is not None:
        return float(lam_a)
    if state is not None and "Lam" in state:
        return float(state["Lam"])
    xdd_node = next((n for n in scope_chain if isinstance(n, XddNode)), None)
    for node in scope_chain:
        for ch in node.children:
            if isinstance(ch, LamNode):
                try:
                    eff = EmissionProfile.from_lam_node(
                        ch,
                        doc,
                        xdd_node=xdd_node,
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
# 2-Theta Shift Corrections
# ---------------------------------------------------------------------------


def zero_error_shift(offset_deg: float | np.ndarray) -> float | np.ndarray:
    """Zero-error 2-theta shift in degrees (``Zero_Error`` / ``ZE``)."""
    is_scalar = np.ndim(offset_deg) == 0
    arr = np.asarray(offset_deg, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Zero_Error offset must be finite (got {offset_deg!r}).")
    return _as_scalar_or_array(arr, is_scalar)


def specimen_displacement_shift(
    disp_mm: float | np.ndarray,
    th_rad: float | np.ndarray,
    rs_mm: float = 217.5,
) -> float | np.ndarray:
    """Specimen displacement 2-theta shift in degrees: ``-2 * (180/pi) * s * cos(th) / Rs``."""
    rs_val = float(rs_mm)
    if not math.isfinite(rs_val) or rs_val <= 0.0:
        raise ValueError(f"Goniometer radius rs_mm must be finite and > 0 (got {rs_mm!r}).")
    is_scalar = np.ndim(disp_mm) == 0 and np.ndim(th_rad) == 0
    s_arr = np.asarray(disp_mm, dtype=np.float64)
    th_arr = np.asarray(th_rad, dtype=np.float64)
    res = -2.0 * _RAD_TO_DEG * s_arr * np.cos(th_arr) / rs_val
    return _as_scalar_or_array(res, is_scalar)


def cylindrical_2th_correction(
    mu_r: float | np.ndarray,
    th_rad: float | np.ndarray,
) -> float | np.ndarray:
    """Sabine cylindrical capillary 2-theta shift in degrees (``Cylindrical_2Th_Correction``)."""
    is_scalar = np.ndim(mu_r) == 0 and np.ndim(th_rad) == 0
    ur = np.asarray(mu_r, dtype=np.float64)
    if np.any(ur < 0.0) or not np.all(np.isfinite(ur)):
        raise ValueError(f"mu_r must be finite and >= 0 (got {mu_r!r}).")
    th_deg = np.clip(np.degrees(np.asarray(th_rad, dtype=np.float64)), 0.0, 90.0)
    p1 = 1.168 - 0.22 * ur + 0.0168 * (ur ** 2)
    p2 = 1.155 + 0.2054 * ur - 0.0224 * (ur ** 2)
    res = 0.000033 * ur * (th_deg ** p1) * ((90.0 - th_deg) ** p2)
    return _as_scalar_or_array(res, is_scalar)


# ---------------------------------------------------------------------------
# Intensity Corrections
# ---------------------------------------------------------------------------


def _validate_sin_cos_th(th_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sin_th = np.sin(th_arr)
    cos_th = np.cos(th_arr)
    if np.any(np.abs(sin_th) <= 1e-12) or np.any(np.abs(cos_th) <= 1e-12):
        raise ValueError("sin(theta) and cos(theta) must be non-zero for LP/Lorentz/absorption factors.")
    return sin_th, cos_th


def lorentz_factor(th_rad: float | np.ndarray) -> float | np.ndarray:
    """Powder Lorentz factor ``1 / (sin(th)^2 * cos(th))`` (``Lorentz_Factor``)."""
    is_scalar = np.ndim(th_rad) == 0
    th_arr = np.asarray(th_rad, dtype=np.float64)
    sin_th, cos_th = _validate_sin_cos_th(th_arr)
    res = 1.0 / ((sin_th ** 2) * cos_th)
    return _as_scalar_or_array(res, is_scalar)


def lp_factor(
    th_rad: float | np.ndarray,
    mono_angle_deg: float = 0.0,
) -> float | np.ndarray:
    """TOPAS ``LP_Factor``: ``(1 + cos(mono)^2 * cos(2*th)^2) / (sin(th)^2 * cos(th))``."""
    is_scalar = np.ndim(th_rad) == 0
    th_arr = np.asarray(th_rad, dtype=np.float64)
    sin_th, cos_th = _validate_sin_cos_th(th_arr)
    cos2_m = math.cos(math.radians(float(mono_angle_deg))) ** 2
    cos2_2th = np.cos(2.0 * th_arr) ** 2
    res = (1.0 + cos2_m * cos2_2th) / ((sin_th ** 2) * cos_th)
    return _as_scalar_or_array(res, is_scalar)


def lp_factor_synchrotron(
    th_rad: float | np.ndarray,
    pp: float = 0.05,
    mono_angle_deg: float = 0.0,
) -> float | np.ndarray:
    """TOPAS ``LP_Factor_Synchrotron`` polarization-weighted Lorentz-polarization factor."""
    is_scalar = np.ndim(th_rad) == 0 and np.ndim(pp) == 0
    th_arr = np.asarray(th_rad, dtype=np.float64)
    pp_arr = np.asarray(pp, dtype=np.float64)
    sin_th, cos_th = _validate_sin_cos_th(th_arr)
    cos2_m = math.cos(math.radians(float(mono_angle_deg))) ** 2
    denom = 1.0 + pp_arr * cos2_m
    if np.any(np.abs(denom) <= 1e-12):
        raise ValueError("Invalid polarization factor causing zero denominator in LP_Factor_Synchrotron.")
    cos2_2th = np.cos(2.0 * th_arr) ** 2
    res = (1.0 / ((sin_th ** 2) * cos_th)) * ((1.0 + pp_arr * cos2_m * cos2_2th) / denom)
    return _as_scalar_or_array(res, is_scalar)


def lp_factor_x_parts(
    th_rad: float | np.ndarray,
    x_deg: float | np.ndarray,
    mono_angle_deg: float = 0.0,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Return ``(scale_pks, scale_phase_X)`` matching ``LP_Factor_X(mono_angle_deg)``."""
    is_s_pks = np.ndim(th_rad) == 0
    th_arr = np.asarray(th_rad, dtype=np.float64)
    sin_th = np.sin(th_arr)
    if np.any(np.abs(sin_th) <= 1e-12):
        raise ValueError("sin(theta) must be non-zero for LP_Factor_X scale_pks.")
    scale_pks = _as_scalar_or_array(1.0 / sin_th, is_s_pks)

    is_s_x = np.ndim(x_deg) == 0
    th_x = np.radians(0.5 * np.asarray(x_deg, dtype=np.float64))
    sin_x, cos_x = _validate_sin_cos_th(th_x)
    cos2_m = math.cos(math.radians(float(mono_angle_deg))) ** 2
    scale_x_arr = (1.0 + cos2_m * (np.cos(2.0 * th_x) ** 2)) / (sin_x * cos_x)
    scale_phase_x = _as_scalar_or_array(scale_x_arr, is_s_x)
    return scale_pks, scale_phase_x


def surface_roughness_pitschke(
    th_rad: float | np.ndarray,
    a1: float,
    a2: float,
) -> float | np.ndarray:
    """Pitschke et al. Bragg-Brentano surface-roughness intensity factor."""
    a1_f = float(a1)
    a2_f = float(a2)
    denom = 1.0 - a1_f + a1_f * a2_f
    if abs(denom) <= 1e-15:
        raise ValueError(f"Surface_Roughness_Pitschke_et_al singular denominator for a1={a1}, a2={a2}.")
    is_scalar = np.ndim(th_rad) == 0
    th_arr = np.asarray(th_rad, dtype=np.float64)
    sin_th = np.sin(th_arr)
    if np.any(np.abs(sin_th) <= 1e-12):
        raise ValueError("sin(theta) must be non-zero for Surface_Roughness_Pitschke_et_al.")
    res = (1.0 - a1_f * (1.0 / sin_th - a2_f / (sin_th ** 2))) / denom
    return _as_scalar_or_array(res, is_scalar)


def surface_roughness_suortti(
    th_rad: float | np.ndarray,
    a1: float,
    a2: float,
) -> float | np.ndarray:
    """Suortti Bragg-Brentano surface-roughness intensity factor."""
    a1_f = float(a1)
    a2_f = float(a2)
    denom = a1_f + (1.0 - a1_f) * math.exp(-a2_f)
    if abs(denom) <= 1e-15:
        raise ValueError(f"Surface_Roughness_Suortti singular denominator for a1={a1}, a2={a2}.")
    is_scalar = np.ndim(th_rad) == 0
    th_arr = np.asarray(th_rad, dtype=np.float64)
    sin_th = np.sin(th_arr)
    if np.any(np.abs(sin_th) <= 1e-12):
        raise ValueError("sin(theta) must be non-zero for Surface_Roughness_Suortti.")
    res = (a1_f + (1.0 - a1_f) * np.exp(-a2_f / sin_th)) / denom
    return _as_scalar_or_array(res, is_scalar)


def ab_cyl_corr(
    mu_r: float | np.ndarray,
    *,
    method: str = "quadrature",
) -> float | np.ndarray:
    """Cylindrical absorption backscattering factor ``AB_Cyl_Corr(mu_r)``.

    ``method="quadrature"`` (default) uses 16-point Gauss-Legendre integration for all
    ``mu_r >= 0``; ``method="sabine"`` evaluates the Sabine polynomial fit on ``[0, 3]``.
    """
    is_scalar = np.ndim(mu_r) == 0
    ur = np.asarray(mu_r, dtype=np.float64)
    if np.any(ur < 0.0) or not np.all(np.isfinite(ur)):
        raise ValueError(f"mu_r must be finite and >= 0 (got {mu_r!r}).")

    mode = method.lower().strip()
    if mode == "quadrature":
        from crystra.physics._native_bridge import get_native_physics
        phys = get_native_physics()
        if phys is not None:
            ur_flat = np.ascontiguousarray(ur, dtype=np.float64).reshape(-1)
            vals = phys.ab_cyl_corr_batch(ur_flat)
            return _as_scalar_or_array(vals.reshape(ur.shape), is_scalar)
        vals = np.array([_cyl_corr_ab(float(v)) for v in ur.reshape(-1)], dtype=np.float64)
        return _as_scalar_or_array(vals.reshape(ur.shape), is_scalar)
    if mode == "sabine":
        if np.any(ur > 3.0):
            raise ValueError("method='sabine' is only valid for mu_r in [0, 3]; use method='quadrature'.")
        u = (2.0 * ur / 3.0) - 1.0
        vals = np.polynomial.chebyshev.chebval(u, _SABINE_AB_CHEB)
        return _as_scalar_or_array(np.asarray(vals, dtype=np.float64).reshape(ur.shape), is_scalar)
    raise ValueError(f"Unknown cylindrical correction method {method!r}; expected 'quadrature' or 'sabine'.")


def al_cyl_corr(
    mu_r: float | np.ndarray,
    *,
    method: str = "quadrature",
) -> float | np.ndarray:
    """Cylindrical absorption transmission factor ``AL_Cyl_Corr(mu_r)``."""
    is_scalar = np.ndim(mu_r) == 0
    ur = np.asarray(mu_r, dtype=np.float64)
    if np.any(ur < 0.0) or not np.all(np.isfinite(ur)):
        raise ValueError(f"mu_r must be finite and >= 0 (got {mu_r!r}).")

    mode = method.lower().strip()
    if mode == "quadrature":
        from crystra.physics._native_bridge import get_native_physics
        phys = get_native_physics()
        if phys is not None:
            ur_flat = np.ascontiguousarray(ur, dtype=np.float64).reshape(-1)
            vals = phys.al_cyl_corr_batch(ur_flat)
            return _as_scalar_or_array(vals.reshape(ur.shape), is_scalar)
        vals = np.array([_cyl_corr_al(float(v)) for v in ur.reshape(-1)], dtype=np.float64)
        return _as_scalar_or_array(vals.reshape(ur.shape), is_scalar)
    if mode == "sabine":
        if np.any(ur > 3.0):
            raise ValueError("method='sabine' is only valid for mu_r in [0, 3]; use method='quadrature'.")
        u = (2.0 * ur / 3.0) - 1.0
        vals = np.polynomial.chebyshev.chebval(u, _SABINE_AL_CHEB)
        return _as_scalar_or_array(np.asarray(vals, dtype=np.float64).reshape(ur.shape), is_scalar)
    raise ValueError(f"Unknown cylindrical correction method {method!r}; expected 'quadrature' or 'sabine'.")


def cylindrical_i_correction(
    mu_r: float | np.ndarray,
    th_rad: float | np.ndarray,
    *,
    method: str = "quadrature",
) -> float | np.ndarray:
    """Cylindrical absorption intensity factor: ``AL(mu_r)*cos^2(th) + AB(mu_r)*sin^2(th)``."""
    is_scalar = np.ndim(mu_r) == 0 and np.ndim(th_rad) == 0
    th_arr = np.asarray(th_rad, dtype=np.float64)
    al_v = np.asarray(al_cyl_corr(mu_r, method=method), dtype=np.float64)
    ab_v = np.asarray(ab_cyl_corr(mu_r, method=method), dtype=np.float64)
    res = al_v * (np.cos(th_arr) ** 2) + ab_v * (np.sin(th_arr) ** 2)
    return _as_scalar_or_array(res, is_scalar)


def absorption_sample_thickness(
    th_rad: float | np.ndarray,
    mu_cm_inv: float | np.ndarray,
    thickness_mm: float | np.ndarray,
) -> float | np.ndarray:
    """Flat-plate thickness intensity correction: ``1 - exp(-0.2 * mu * d / sin(th))``."""
    is_scalar = np.ndim(th_rad) == 0 and np.ndim(mu_cm_inv) == 0 and np.ndim(thickness_mm) == 0
    th_arr = np.asarray(th_rad, dtype=np.float64)
    sin_th = np.sin(th_arr)
    if np.any(np.abs(sin_th) <= 1e-12):
        raise ValueError("sin(theta) must be non-zero for absorption_sample_thickness.")
    mu_arr = np.asarray(mu_cm_inv, dtype=np.float64)
    d_arr = np.asarray(thickness_mm, dtype=np.float64)
    res = 1.0 - np.exp(-0.2 * mu_arr * d_arr / sin_th)
    return _as_scalar_or_array(res, is_scalar)


def scale_phase_x(
    x_grid: np.ndarray | Sequence[float] | float,
    scale_spec: (
        float
        | Callable[[float], float]
        | Callable[[np.ndarray], np.ndarray]
        | ParamDef
        | ExprNode
        | Sequence[ParamDef | ExprNode]
    ),
    *,
    doc: InpDocument | None = None,
    scope_node: AstNode | None = None,
    state: Mapping[str, Any] | None = None,
    lam_a: float = 1.540596,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    eval_cache: dict[int, float] | None = None,
) -> np.ndarray:
    """Evaluate pointwise ``scale_phase_X`` multiplier on ``x_grid``."""
    x_arr = np.asarray(x_grid, dtype=np.float64)
    is_scalar = x_arr.ndim == 0
    x_1d = np.atleast_1d(x_arr)

    if isinstance(scale_spec, (int, float, np.number)):
        out = np.full(x_1d.shape, float(scale_spec), dtype=np.float64)
    elif callable(scale_spec):
        try:
            res = scale_spec(x_1d)
            out = np.asarray(res, dtype=np.float64).reshape(x_1d.shape)
        except Exception:
            out = np.array([float(scale_spec(float(xv))) for xv in x_1d], dtype=np.float64)
    else:
        if doc is None:
            raise ValueError("InpDocument `doc` is required to evaluate AST scale_phase_X expressions.")
        items = (
            [scale_spec]
            if isinstance(scale_spec, (ParamDef, ExprNode))
            else list(scale_spec)
        )
        out = np.ones(x_1d.shape, dtype=np.float64)
        local_cache = eval_cache if eval_cache is not None else {}
        arr_vars: dict[str, np.ndarray] | None = None
        scalar_res = {"Lam": float(lam_a)}
        for item in items:
            if isinstance(item, ParamDef):
                if item.expr is None or (
                    state is not None
                    and item.name in state
                    and (not item.is_local or item.name not in doc.params.globals_by_name)
                ):
                    val = _eval_param_safe(
                        item,
                        doc,
                        scope_node=scope_node,
                        state=state,
                        callbacks=callbacks,
                        eval_cache=local_cache,
                        shared_eval_cache=True,
                    )
                    out *= val
                    continue
                expr = item.expr
                sc = item.owner_node or item.scope_node or scope_node
            else:
                expr = item
                sc = scope_node
            if arr_vars is None:
                arr_vars = {
                    "X": x_1d,
                    "Xo": x_1d,
                    "Th": np.radians(0.5 * x_1d),
                    "2Th": x_1d,
                }
            vec = eval_expr_vectorized(
                expr,
                doc,
                scope_node=sc,
                state=state,
                array_vars=arr_vars,
                scalar_reserved=scalar_res,
                callbacks=callbacks,
                eval_cache=local_cache,
            )
            if vec is not None:
                out *= vec
            else:
                for idx, xv in enumerate(x_1d):
                    xf = float(xv)
                    out[idx] *= _eval_expr_safe(
                        expr,
                        doc,
                        scope_node=sc,
                        state=state,
                        extra_reserved={
                            "X": xf,
                            "Xo": xf,
                            "Th": math.radians(0.5 * xf),
                            "2Th": xf,
                            "Lam": float(lam_a),
                        },
                        callbacks=callbacks,
                        eval_cache=local_cache,
                        shared_eval_cache=True,
                    )

    if is_scalar:
        return out.reshape(())
    return out.reshape(x_arr.shape)


def stretch_pks(
    x_or_th2: float | np.ndarray,
    stretch_factor: float = 1.0,
    *,
    offset: float = 0.0,
) -> float | np.ndarray:
    """Apply linear peak-position stretching ``offset + stretch_factor * (x - offset)``.

    Note: ``stretch_pks`` is NOT a TOPAS V6 INP keyword; TOPAS V6 uses ``x_angle_scaler``
    / ``x_scaler`` and internal ``peak_buffer_step`` / ``peak_buffer_based_on`` for
    peak stretching. Provided as a Python helper for ``x_angle_scaler``-style workflows.
    """
    sf = float(stretch_factor)
    off = float(offset)
    if not math.isfinite(sf) or sf <= 0.0:
        raise ValueError(f"stretch_factor must be finite and > 0 (got {stretch_factor!r}).")
    if not math.isfinite(off):
        raise ValueError(f"offset must be finite (got {offset!r}).")
    is_scalar = np.ndim(x_or_th2) == 0
    arr = np.asarray(x_or_th2, dtype=np.float64)
    res = off + sf * (arr - off)
    return _as_scalar_or_array(res, is_scalar)


# ---------------------------------------------------------------------------
# X Window & Excludes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class XWindowResult:
    """Result of applying ``start_X``, ``finish_X``, ``extra_X_left/right``, and ``exclude``."""

    x: np.ndarray
    fit_mask: np.ndarray
    excluded_mask: np.ndarray
    x_fit: np.ndarray
    bkg_domain: tuple[float, float]
    calc_range: tuple[float, float]
    hkl_th2_bounds: tuple[float, float]


def _snap_window_bound(
    x_sorted: np.ndarray,
    bound: float | None,
    *,
    is_start: bool,
) -> float | None:
    if bound is None or x_sorted.size < 2:
        return bound
    b_val = float(bound)
    pos_diffs = np.diff(x_sorted)
    pos_diffs = pos_diffs[pos_diffs > 0.0]
    if pos_diffs.size == 0:
        return b_val
    dx_med = float(np.median(pos_diffs))
    idx = int(np.searchsorted(x_sorted, b_val, side="left"))
    candidates: list[int] = []
    if idx < x_sorted.size:
        candidates.append(idx)
    if idx > 0:
        candidates.append(idx - 1)
    if len(candidates) == 2:
        cand_dx = abs(float(x_sorted[candidates[0]]) - float(x_sorted[candidates[1]]))
        if cand_dx <= 0.0:
            cand_dx = dx_med
    else:
        cand_dx = dx_med
    tie_tol = max(1e-12 * cand_dx, 1e-12 * max(1.0, abs(b_val)))
    if cand_dx > 0.0:
        tie_tol = min(tie_tol, 1e-3 * cand_dx)
    best_i = candidates[0]
    best_d = abs(float(x_sorted[best_i]) - b_val)
    for c_i in candidates[1:]:
        d_c = abs(float(x_sorted[c_i]) - b_val)
        if d_c < best_d - tie_tol:
            best_i = c_i
            best_d = d_c
        elif abs(d_c - best_d) <= tie_tol:
            if (is_start and c_i > best_i) or ((not is_start) and c_i < best_i):
                best_i = c_i
                best_d = d_c
    if 0 < best_i < x_sorted.size - 1:
        local_dx = max(
            abs(float(x_sorted[best_i + 1]) - float(x_sorted[best_i])),
            abs(float(x_sorted[best_i]) - float(x_sorted[best_i - 1])),
        )
    elif best_i == 0:
        local_dx = abs(float(x_sorted[1]) - float(x_sorted[0]))
    else:
        local_dx = abs(float(x_sorted[-1]) - float(x_sorted[-2]))
    if local_dx <= 0.0:
        local_dx = dx_med
    if best_d <= 0.5 * local_dx + 1e-9:
        return float(x_sorted[best_i])
    return b_val


def apply_x_window_and_excludes(
    x: Sequence[float] | np.ndarray,
    start_x: float | None = None,
    finish_x: float | None = None,
    extra_x_left: float = 0.5,
    extra_x_right: float = 0.5,
    excludes: Sequence[tuple[float, float]] = (),
    *,
    exclude_pad_step: bool = True,
    snap_to_grid: bool = True,
) -> XWindowResult:
    """Compute active fitting mask, excluded mask, Chebyshev bkg domain, and extended HKL/calc bounds."""
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1 or x_arr.size == 0:
        raise ValueError("x grid must be a non-empty 1D array.")
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("x grid contains non-finite values.")

    ex_l = float(extra_x_left)
    ex_r = float(extra_x_right)
    if not math.isfinite(ex_l) or ex_l < 0.0:
        raise ValueError(f"extra_x_left must be finite and >= 0 (got {extra_x_left!r}).")
    if not math.isfinite(ex_r) or ex_r < 0.0:
        raise ValueError(f"extra_x_right must be finite and >= 0 (got {extra_x_right!r}).")

    if start_x is not None and finish_x is not None and float(start_x) > float(finish_x):
        raise ValueError(f"Invalid X window: start_X ({start_x}) > finish_X ({finish_x}).")

    x_sorted = x_arr if (x_arr.size < 2 or not np.any(np.diff(x_arr) < 0.0)) else np.sort(x_arr)
    eff_start = float(x_sorted[0]) if start_x is None else float(start_x)
    eff_finish = float(x_sorted[-1]) if finish_x is None else float(finish_x)
    if snap_to_grid:
        if start_x is not None:
            snapped_s = _snap_window_bound(x_sorted, eff_start, is_start=True)
            if snapped_s is not None:
                eff_start = snapped_s
        if finish_x is not None:
            snapped_f = _snap_window_bound(x_sorted, eff_finish, is_start=False)
            if snapped_f is not None:
                eff_finish = snapped_f
    if eff_start > eff_finish:
        raise ValueError(f"Effective X window is empty: {eff_start} > {eff_finish}.")

    in_window = (x_arr >= eff_start - 1e-12) & (x_arr <= eff_finish + 1e-12)

    dx = float(np.median(np.abs(np.diff(x_arr)))) if (exclude_pad_step and x_arr.size >= 2) else 0.0
    excluded_mask = np.zeros(x_arr.shape, dtype=bool)
    for lo_raw, hi_raw in excludes:
        lo_f = float(lo_raw)
        hi_f = float(hi_raw)
        if lo_f > hi_f:
            lo_f, hi_f = hi_f, lo_f
        excluded_mask |= (x_arr >= lo_f - dx - 1e-12) & (x_arr <= hi_f + dx + 1e-12)

    fit_mask = in_window & (~excluded_mask)
    if not np.any(fit_mask):
        raise ValueError(
            "Empty active fitting range after applying start_X/finish_X and exclude intervals."
        )

    bkg_domain = (eff_start, eff_finish)
    ext_bounds = (eff_start - ex_l, eff_finish + ex_r)
    return XWindowResult(
        x=x_arr,
        fit_mask=fit_mask,
        excluded_mask=excluded_mask,
        x_fit=x_arr[fit_mask],
        bkg_domain=bkg_domain,
        calc_range=ext_bounds,
        hkl_th2_bounds=ext_bounds,
    )


# ---------------------------------------------------------------------------
# AST Extraction & Phase Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorrectionsSpec:
    """AST-extracted phase/xdd correction parameters and window configuration."""

    th2_offset_params: tuple[ParamDef, ...] = ()
    scale_pks_params: tuple[ParamDef, ...] = ()
    scale_phase_x_params: tuple[ParamDef, ...] = ()
    start_x: float | None = None
    finish_x: float | None = None
    extra_x_left: float = 0.5
    extra_x_right: float = 0.5
    excludes: tuple[tuple[float, float], ...] = ()
    rs_mm: float = 217.5
    lam_a: float = 1.540596
    x_angle_scaler: float | None = None
    x_scaler: float | None = None
    state: Mapping[str, Any] = field(default_factory=dict)


def extract_corrections_from_ast(
    doc: InpDocument,
    *,
    phase_node: AstNode | None = None,
    xdd_node: AstNode | None = None,
    state: Mapping[str, Any] | None = None,
) -> CorrectionsSpec:
    """Extract all additive ``th2_offset``, multiplicative ``scale_pks``, ``scale_phase_X``,
    goniometer ``Rs``, and X-window/exclude settings from an ``InpDocument`` scope chain."""
    target_xdd = xdd_node
    if target_xdd is None and phase_node is not None:
        cur = phase_node.parent
        while cur is not None:
            if isinstance(cur, XddNode):
                target_xdd = cur
                break
            cur = cur.parent
    if target_xdd is None:
        target_xdd = next((ch for ch in doc.root.children if isinstance(ch, XddNode)), None)

    scope_chain = _build_scope_chain(doc, phase_node=phase_node, xdd_node=target_xdd)
    phase_fit_objs = (
        [ch for ch in phase_node.children if getattr(ch, "node_type", "") == "fit_obj"]
        if phase_node is not None
        else []
    )
    xdd_fit_objs = (
        [ch for ch in target_xdd.children if getattr(ch, "node_type", "") == "fit_obj"]
        if target_xdd is not None
        else []
    )

    # Build innermost-first lookup_chain including FitObjNode siblings under phase_node and
    # target_xdd because macros like One_on_X leave the parser cursor on FitObjNode.
    lookup_chain: list[AstNode] = []
    seen_lookup: set[int] = set()

    def _add_lookup(node: AstNode) -> None:
        nid = id(node)
        if nid not in seen_lookup:
            seen_lookup.add(nid)
            lookup_chain.append(node)

    for n in scope_chain:
        if n is phase_node:
            for fch in reversed(phase_fit_objs):
                _add_lookup(fch)
        if n is target_xdd:
            for fch in reversed(xdd_fit_objs):
                _add_lookup(fch)
        _add_lookup(n)

    scope_ids = set(seen_lookup)

    # Scan doc.params.all_params so multiple th2_offset / scale_pks / scale_phase_X are never overwritten
    th2_offsets: list[ParamDef] = []
    scale_pks: list[ParamDef] = []
    scale_px: list[ParamDef] = []
    _all_p = doc.params.all_params
    _idx_pairs: list[tuple[int, ParamDef]] = []
    for _sid in scope_ids:
        for _ip in doc.params.param_indices_by_owner_id(_sid):
            _p_c = _all_p[_ip]
            if _p_c.keyword in ("th2_offset", "scale_pks", "scale_phase_X"):
                _idx_pairs.append((_ip, _p_c))
    if len(_idx_pairs) > 1:
        _idx_pairs.sort(key=lambda item: item[0])
    for _ip, p in _idx_pairs:
        if p.keyword == "th2_offset":
            th2_offsets.append(p)
        elif p.keyword == "scale_pks":
            scale_pks.append(p)
        elif p.keyword == "scale_phase_X":
            scale_px.append(p)

    def _get_opt_param(kw: str) -> float | None:
        for n in lookup_chain:
            p = n.node_params.get(kw)
            if isinstance(p, ParamDef):
                return _eval_param_safe(p, doc, scope_node=n, state=state)
        return None

    start_x = _get_opt_param("start_X")
    finish_x = _get_opt_param("finish_X")
    ex_l = _get_opt_param("extra_X_left")
    ex_r = _get_opt_param("extra_X_right")
    rs_val = _get_opt_param("Rs")
    if rs_val is None:
        rs_val = _get_opt_param("Radius")
    x_ang_scaler = _get_opt_param("x_angle_scaler")
    x_scaler = _get_opt_param("x_scaler")

    excludes: list[tuple[float, float]] = []
    for n in reversed(lookup_chain):
        raw_ex = n.attrs.get("exclude")
        if raw_ex:
            for pair in raw_ex:
                if isinstance(pair, (tuple, list)) and len(pair) == 2:
                    lo_p, hi_p = pair
                    lo_v = (
                        _eval_param_safe(lo_p, doc, scope_node=n, state=state)
                        if isinstance(lo_p, ParamDef)
                        else float(lo_p)
                    )
                    hi_v = (
                        _eval_param_safe(hi_p, doc, scope_node=n, state=state)
                        if isinstance(hi_p, ParamDef)
                        else float(hi_p)
                    )
                    excludes.append((lo_v, hi_v))

    lam_a = _resolve_lam_from_scope(lookup_chain, doc, state=state)

    return CorrectionsSpec(
        th2_offset_params=tuple(th2_offsets),
        scale_pks_params=tuple(scale_pks),
        scale_phase_x_params=tuple(scale_px),
        start_x=start_x,
        finish_x=finish_x,
        extra_x_left=0.5 if ex_l is None else float(ex_l),
        extra_x_right=0.5 if ex_r is None else float(ex_r),
        excludes=tuple(excludes),
        rs_mm=217.5 if rs_val is None else float(rs_val),
        lam_a=lam_a,
        x_angle_scaler=x_ang_scaler,
        x_scaler=x_scaler,
        state=dict(state) if state is not None else {},
    )


def _reflection_reserved(
    *,
    th_rad: float,
    lam_a: float,
    rs_mm: float,
    hkl: tuple[float, float, float] | None = None,
    d_spacing: float | None = None,
    cell: UnitCell | None = None,
    peak_calc_step: float | None = None,
) -> dict[str, float]:
    th_f = float(th_rad)
    xo_deg = 2.0 * math.degrees(th_f)
    res: dict[str, float] = {
        "Th": th_f,
        "Xo": xo_deg,
        "2Th": xo_deg,
        "Lam": float(lam_a),
        "Rs": float(rs_mm),
    }
    if peak_calc_step is not None:
        res["Peak_Calculation_Step"] = float(peak_calc_step)
    if d_spacing is not None:
        res["D_spacing"] = float(d_spacing)
    elif abs(math.sin(th_f)) > 1e-12:
        res["D_spacing"] = float(lam_a) / (2.0 * math.sin(th_f))
    if hkl is not None:
        res["H"] = float(hkl[0])
        res["K"] = float(hkl[1])
        res["L"] = float(hkl[2])
    if cell is not None:
        res["a"] = float(cell.a)
        res["b"] = float(cell.b)
        res["c"] = float(cell.c)
        res["al"] = float(cell.al)
        res["be"] = float(cell.be)
        res["ga"] = float(cell.ga)
        res["cell_volume"] = float(cell.volume)
    return res


def _find_opt_param_handle(
    lookup_chain: Sequence[AstNode],
    kw: str,
) -> tuple[AstNode, ParamDef] | None:
    for n in lookup_chain:
        p = n.node_params.get(kw)
        if isinstance(p, ParamDef):
            return (n, p)
    return None


@dataclass(frozen=True)
class CorrectionsTemplate:
    """Pre-resolved scope/parameter template for fast per-theta ``CorrectionsSpec`` binding."""

    target_xdd: AstNode | None
    lookup_chain: tuple[AstNode, ...]
    th2_offset_params: tuple[ParamDef, ...]
    scale_pks_params: tuple[ParamDef, ...]
    scale_phase_x_params: tuple[ParamDef, ...]
    start_x_handle: tuple[AstNode, ParamDef] | None
    finish_x_handle: tuple[AstNode, ParamDef] | None
    extra_x_left_handle: tuple[AstNode, ParamDef] | None
    extra_x_right_handle: tuple[AstNode, ParamDef] | None
    rs_handle: tuple[AstNode, ParamDef] | None
    x_angle_scaler_handle: tuple[AstNode, ParamDef] | None
    x_scaler_handle: tuple[AstNode, ParamDef] | None
    exclude_handles: tuple[tuple[AstNode, ParamDef | float, ParamDef | float], ...]

    @classmethod
    def compile(
        cls,
        doc: InpDocument,
        *,
        phase_node: AstNode | None = None,
        xdd_node: AstNode | None = None,
    ) -> CorrectionsTemplate:
        target_xdd = xdd_node
        if target_xdd is None and phase_node is not None:
            cur = phase_node.parent
            while cur is not None:
                if isinstance(cur, XddNode):
                    target_xdd = cur
                    break
                cur = cur.parent
        if target_xdd is None:
            target_xdd = next((ch for ch in doc.root.children if isinstance(ch, XddNode)), None)

        scope_chain = _build_scope_chain(doc, phase_node=phase_node, xdd_node=target_xdd)
        phase_fit_objs = (
            [ch for ch in phase_node.children if getattr(ch, "node_type", "") == "fit_obj"]
            if phase_node is not None
            else []
        )
        xdd_fit_objs = (
            [ch for ch in target_xdd.children if getattr(ch, "node_type", "") == "fit_obj"]
            if target_xdd is not None
            else []
        )

        lookup_chain: list[AstNode] = []
        seen_lookup: set[int] = set()

        def _add_lookup(node: AstNode) -> None:
            nid = id(node)
            if nid not in seen_lookup:
                seen_lookup.add(nid)
                lookup_chain.append(node)

        for n in scope_chain:
            if n is phase_node:
                for fch in reversed(phase_fit_objs):
                    _add_lookup(fch)
            if n is target_xdd:
                for fch in reversed(xdd_fit_objs):
                    _add_lookup(fch)
            _add_lookup(n)

        th2_offsets: list[ParamDef] = []
        scale_pks: list[ParamDef] = []
        scale_px: list[ParamDef] = []
        for n_lk in lookup_chain:
            for p in doc.params.params_by_owner(n_lk):
                if p.keyword == "th2_offset":
                    th2_offsets.append(p)
                elif p.keyword == "scale_pks":
                    scale_pks.append(p)
                elif p.keyword == "scale_phase_X":
                    scale_px.append(p)
        if len(th2_offsets) > 1:
            th2_offsets.sort(key=lambda p: p.id)
        if len(scale_pks) > 1:
            scale_pks.sort(key=lambda p: p.id)
        if len(scale_px) > 1:
            scale_px.sort(key=lambda p: p.id)

        rs_handle = _find_opt_param_handle(lookup_chain, "Rs")
        if rs_handle is None:
            rs_handle = _find_opt_param_handle(lookup_chain, "Radius")

        excludes_h: list[tuple[AstNode, ParamDef | float, ParamDef | float]] = []
        for n in reversed(lookup_chain):
            raw_ex = n.attrs.get("exclude")
            if raw_ex:
                for pair in raw_ex:
                    if isinstance(pair, (tuple, list)) and len(pair) == 2:
                        lo_p, hi_p = pair
                        excludes_h.append(
                            (
                                n,
                                lo_p if isinstance(lo_p, ParamDef) else float(lo_p),
                                hi_p if isinstance(hi_p, ParamDef) else float(hi_p),
                            )
                        )

        return cls(
            target_xdd=target_xdd,
            lookup_chain=tuple(lookup_chain),
            th2_offset_params=tuple(th2_offsets),
            scale_pks_params=tuple(scale_pks),
            scale_phase_x_params=tuple(scale_px),
            start_x_handle=_find_opt_param_handle(lookup_chain, "start_X"),
            finish_x_handle=_find_opt_param_handle(lookup_chain, "finish_X"),
            extra_x_left_handle=_find_opt_param_handle(lookup_chain, "extra_X_left"),
            extra_x_right_handle=_find_opt_param_handle(lookup_chain, "extra_X_right"),
            rs_handle=rs_handle,
            x_angle_scaler_handle=_find_opt_param_handle(lookup_chain, "x_angle_scaler"),
            x_scaler_handle=_find_opt_param_handle(lookup_chain, "x_scaler"),
            exclude_handles=tuple(excludes_h),
        )

    def bind_theta(
        self,
        doc: InpDocument,
        *,
        state: Mapping[str, Any] | None = None,
        lam_a_override: float | None = None,
        eval_cache: dict[int, float] | None = None,
    ) -> CorrectionsSpec:
        def _eval_h(handle: tuple[AstNode, ParamDef] | None) -> float | None:
            if handle is None:
                return None
            n, p = handle
            return _eval_param_safe(
                p,
                doc,
                scope_node=n,
                state=state,
                eval_cache=eval_cache,
                shared_eval_cache=eval_cache is not None,
            )

        start_x = _eval_h(self.start_x_handle)
        finish_x = _eval_h(self.finish_x_handle)
        ex_l = _eval_h(self.extra_x_left_handle)
        ex_r = _eval_h(self.extra_x_right_handle)
        rs_val = _eval_h(self.rs_handle)
        x_ang_scaler = _eval_h(self.x_angle_scaler_handle)
        x_scaler = _eval_h(self.x_scaler_handle)

        excludes: list[tuple[float, float]] = []
        for n, lo_p, hi_p in self.exclude_handles:
            lo_v = (
                _eval_param_safe(
                    lo_p,
                    doc,
                    scope_node=n,
                    state=state,
                    eval_cache=eval_cache,
                    shared_eval_cache=eval_cache is not None,
                )
                if isinstance(lo_p, ParamDef)
                else float(lo_p)
            )
            hi_v = (
                _eval_param_safe(
                    hi_p,
                    doc,
                    scope_node=n,
                    state=state,
                    eval_cache=eval_cache,
                    shared_eval_cache=eval_cache is not None,
                )
                if isinstance(hi_p, ParamDef)
                else float(hi_p)
            )
            excludes.append((lo_v, hi_v))

        lam_a = (
            float(lam_a_override)
            if lam_a_override is not None
            else _resolve_lam_from_scope(list(self.lookup_chain), doc, state=state)
        )

        return CorrectionsSpec(
            th2_offset_params=self.th2_offset_params,
            scale_pks_params=self.scale_pks_params,
            scale_phase_x_params=self.scale_phase_x_params,
            start_x=start_x,
            finish_x=finish_x,
            extra_x_left=0.5 if ex_l is None else float(ex_l),
            extra_x_right=0.5 if ex_r is None else float(ex_r),
            excludes=tuple(excludes),
            rs_mm=217.5 if rs_val is None else float(rs_val),
            lam_a=lam_a,
            x_angle_scaler=x_ang_scaler,
            x_scaler=x_scaler,
            state=dict(state) if state is not None else {},
        )


def _batch_reflection_arrays(
    *,
    th_rad_arr: np.ndarray,
    lam_a: float,
    rs_mm: float,
    hkl_arr: np.ndarray | None = None,
    d_spacing_arr: np.ndarray | None = None,
    cell: UnitCell | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    th_arr = np.asarray(th_rad_arr, dtype=np.float64)
    xo_arr = 2.0 * np.degrees(th_arr)
    arr_vars: dict[str, np.ndarray] = {
        "Th": th_arr,
        "Xo": xo_arr,
        "2Th": xo_arr,
    }
    if d_spacing_arr is not None:
        arr_vars["D_spacing"] = np.asarray(d_spacing_arr, dtype=np.float64)
    else:
        sin_th = np.sin(th_arr)
        if np.all(np.abs(sin_th) > 1e-12):
            arr_vars["D_spacing"] = float(lam_a) / (2.0 * sin_th)
    if hkl_arr is not None:
        hkl_2d = np.asarray(hkl_arr, dtype=np.float64)
        arr_vars["H"] = hkl_2d[:, 0]
        arr_vars["K"] = hkl_2d[:, 1]
        arr_vars["L"] = hkl_2d[:, 2]
    scalar_res: dict[str, float] = {
        "Lam": float(lam_a),
        "Rs": float(rs_mm),
    }
    if cell is not None:
        scalar_res["a"] = float(cell.a)
        scalar_res["b"] = float(cell.b)
        scalar_res["c"] = float(cell.c)
        scalar_res["al"] = float(cell.al)
        scalar_res["be"] = float(cell.be)
        scalar_res["ga"] = float(cell.ga)
        scalar_res["cell_volume"] = float(cell.volume)
    return arr_vars, scalar_res


def evaluate_phase_th2_offset_batch(
    spec: CorrectionsSpec,
    doc: InpDocument,
    *,
    phase_node: AstNode | None = None,
    xdd_node: AstNode | None = None,
    th_rad_arr: np.ndarray,
    hkl_arr: np.ndarray | None = None,
    d_spacing_arr: np.ndarray | None = None,
    cell: UnitCell | None = None,
    lam_a: float | None = None,
    state: Mapping[str, Any] | None = None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    eval_cache: dict[int, float] | None = None,
    peak_calc_step: float | np.ndarray | None = None,
    extra_array_vars: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Vectorized evaluation of ``th2_offset`` across a batch of reflections."""
    th_arr = np.asarray(th_rad_arr, dtype=np.float64)
    n_refl = int(th_arr.size)
    if n_refl == 0 or not spec.th2_offset_params:
        return np.zeros(n_refl, dtype=np.float64)

    merged_state = dict(spec.state)
    if state is not None:
        merged_state.update(state)
    eff_lam = spec.lam_a if lam_a is None else float(lam_a)
    arr_vars, scalar_res = _batch_reflection_arrays(
        th_rad_arr=th_arr,
        lam_a=eff_lam,
        rs_mm=spec.rs_mm,
        hkl_arr=hkl_arr,
        d_spacing_arr=d_spacing_arr,
        cell=cell,
    )
    pk_step_arr: np.ndarray | None = None
    pk_step_scalar: float | None = None
    if peak_calc_step is not None:
        merged_state.pop("Peak_Calculation_Step", None)
        if np.ndim(peak_calc_step) == 0:
            pk_step_scalar = float(peak_calc_step)
            scalar_res["Peak_Calculation_Step"] = pk_step_scalar
        else:
            pk_step_arr = np.asarray(peak_calc_step, dtype=np.float64)
            if pk_step_arr.ndim != 1 or pk_step_arr.size != n_refl:
                raise ValueError(
                    f"peak_calc_step array must be 1D of length {n_refl}, got shape {pk_step_arr.shape}."
                )
            arr_vars["Peak_Calculation_Step"] = pk_step_arr
    if extra_array_vars:
        for k, v in extra_array_vars.items():
            arr_vars[k] = np.asarray(v, dtype=np.float64)
    use_shared_cache = not bool(extra_array_vars)
    local_cache = (eval_cache if eval_cache is not None else {}) if use_shared_cache else None
    total = np.zeros(n_refl, dtype=np.float64)
    for pdef in spec.th2_offset_params:
        p_scope = pdef.owner_node or phase_node or xdd_node
        if (
            pdef.expr is None
            or (
                merged_state
                and pdef.name in merged_state
                and (not pdef.is_local or pdef.name not in doc.params.globals_by_name)
            )
        ):
            total += _eval_param_safe(
                pdef,
                doc,
                scope_node=p_scope,
                state=merged_state,
                extra_reserved=scalar_res,
                callbacks=callbacks,
                eval_cache=local_cache,
                shared_eval_cache=use_shared_cache,
            )
            continue
        vec = eval_expr_vectorized(
            pdef.expr,
            doc,
            scope_node=pdef.owner_node or pdef.scope_node or p_scope,
            state=merged_state,
            array_vars=arr_vars,
            scalar_reserved=scalar_res,
            callbacks=callbacks,
            eval_cache=local_cache,
        )
        if vec is not None:
            total += vec
        else:
            for r_idx in range(n_refl):
                hkl_i = (
                    (float(hkl_arr[r_idx, 0]), float(hkl_arr[r_idx, 1]), float(hkl_arr[r_idx, 2]))
                    if hkl_arr is not None
                    else None
                )
                d_i = float(d_spacing_arr[r_idx]) if d_spacing_arr is not None else None
                pk_i = float(pk_step_arr[r_idx]) if pk_step_arr is not None else pk_step_scalar
                res_i = _reflection_reserved(
                    th_rad=float(th_arr[r_idx]),
                    lam_a=eff_lam,
                    rs_mm=spec.rs_mm,
                    hkl=hkl_i,
                    d_spacing=d_i,
                    cell=cell,
                    peak_calc_step=pk_i,
                )
                if extra_array_vars:
                    st_i = dict(merged_state)
                    for k, arr_v in extra_array_vars.items():
                        fv = float(arr_v[r_idx])
                        res_i[k] = fv
                        st_i[k] = fv
                else:
                    st_i = merged_state
                total[r_idx] += _eval_param_safe(
                    pdef,
                    doc,
                    scope_node=p_scope,
                    state=st_i,
                    extra_reserved=res_i,
                    callbacks=callbacks,
                    eval_cache=local_cache,
                    shared_eval_cache=use_shared_cache,
                )
    return total


def evaluate_phase_scale_pks_batch(
    spec: CorrectionsSpec,
    doc: InpDocument,
    *,
    phase_node: AstNode | None = None,
    xdd_node: AstNode | None = None,
    th_rad_arr: np.ndarray,
    hkl_arr: np.ndarray | None = None,
    d_spacing_arr: np.ndarray | None = None,
    cell: UnitCell | None = None,
    lam_a: float | None = None,
    state: Mapping[str, Any] | None = None,
    texture_values_batch: Mapping[str, np.ndarray] | None = None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    eval_cache: dict[int, float] | None = None,
    peak_calc_step: float | np.ndarray | None = None,
    extra_array_vars: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Vectorized evaluation of ``scale_pks`` across a batch of reflections."""
    th_arr = np.asarray(th_rad_arr, dtype=np.float64)
    n_refl = int(th_arr.size)
    if n_refl == 0 or not spec.scale_pks_params:
        return np.ones(n_refl, dtype=np.float64)
    const_cache = getattr(doc, "_corr_const_scale_pks_cache", None)
    if const_cache is None:
        const_cache = {}
        setattr(doc, "_corr_const_scale_pks_cache", const_cache)
    sp_ids = tuple(p.id for p in spec.scale_pks_params)
    const_sp = const_cache.get(sp_ids)
    if const_sp is not None and const_sp is not False and not texture_values_batch and not extra_array_vars:
        return np.full(n_refl, const_sp, dtype=np.float64)
    if const_sp is None and not texture_values_batch and not extra_array_vars:
        def _expr_is_pure_const(node: Any) -> bool:
            tname = type(node).__name__
            if tname == "LiteralNode":
                return True
            if tname == "UnaryOpNode":
                return _expr_is_pure_const(node.operand)
            if tname == "BinaryOpNode":
                return _expr_is_pure_const(node.left) and _expr_is_pure_const(node.right)
            if tname == "CallNode":
                if str(getattr(node, "func", "")).lower() in ("rand", "get", "lor", "lpsd_beam_spill_correct_intensity"):
                    return False
                return all(_expr_is_pure_const(a) for a in node.args)
            if tname == "ConstantNode":
                return _expr_is_pure_const(node.inner)
            return False

        is_const_sp = all(
            not p.is_refined
            and "val_on_continue" not in p.attrs
            and (p.expr is None or _expr_is_pure_const(p.expr))
            for p in spec.scale_pks_params
        )
        if is_const_sp:
            cval = evaluate_phase_scale_pks(
                spec,
                doc,
                phase_node=phase_node,
                xdd_node=xdd_node,
                th_rad=float(th_arr[0]),
                lam_a=lam_a,
                state=state,
                callbacks=callbacks,
            )
            const_cache[sp_ids] = float(cval)
            return np.full(n_refl, float(cval), dtype=np.float64)
        else:
            const_cache[sp_ids] = False
    if n_refl == 1 and not texture_values_batch:
        th_0 = float(th_arr[0])
        th_cache_map = getattr(doc, "_corr_th_scale_pks_cache", None)
        if th_cache_map is None:
            th_cache_map = {}
            setattr(doc, "_corr_th_scale_pks_cache", th_cache_map)
        th_cache = th_cache_map.get(sp_ids)
        if th_cache is False:
            pass
        elif th_cache is not None:
            hit_v = th_cache.get(th_0)
            if hit_v is not None:
                return np.array([hit_v], dtype=np.float64)
        else:
            def _expr_is_th_only(node: Any) -> bool:
                tname = type(node).__name__
                if tname == "LiteralNode":
                    return True
                if tname == "VarNode":
                    return node.name in ("Th", "Xo", "2Th")
                if tname == "UnaryOpNode":
                    return _expr_is_th_only(node.operand)
                if tname == "BinaryOpNode":
                    return _expr_is_th_only(node.left) and _expr_is_th_only(node.right)
                if tname == "CallNode":
                    fname = str(getattr(node, "func", ""))
                    if fname.lower() in ("rand", "get", "lor", "lpsd_beam_spill_correct_intensity"):
                        return False
                    if fname in doc.functions:
                        return False
                    return all(_expr_is_th_only(a) for a in node.args)
                if tname == "ConstantNode":
                    return _expr_is_th_only(node.inner)
                return False

            if all(
                not p.is_refined
                and "val_on_continue" not in p.attrs
                and (
                    p.expr is None
                    or (
                        _expr_is_th_only(p.expr)
                        and not doc.expr_has_volatile_constant(p.expr, p.owner_node or phase_node or xdd_node)
                    )
                )
                for p in spec.scale_pks_params
            ):
                th_cache = {}
                th_cache_map[sp_ids] = th_cache
            else:
                th_cache = False
                th_cache_map[sp_ids] = False

        if isinstance(th_cache, dict):
            th_ctx_key = ("ctx", sp_ids, id(phase_node), id(xdd_node))
            th_ctxs = th_cache_map.get(th_ctx_key)
            if th_ctxs is None:
                from crystra.inp.expr import compile_fast_scalar_eval

                th_ctxs = []
                for pdef in spec.scale_pks_params:
                    if pdef.expr is None:
                        th_ctxs.append((pdef, None, None))
                    else:
                        comp = compile_fast_scalar_eval(pdef.expr, doc.functions)
                        if comp is not None and set(comp[1]).issubset({"Th", "Xo", "2Th", "Pi", "Deg", "Rad"}):
                            th_ctxs.append((pdef, comp, None))
                        else:
                            th_ctxs.append(
                                (
                                    pdef,
                                    None,
                                    doc.make_eval_context(
                                        scope_node=pdef.owner_node or phase_node or xdd_node,
                                        state={},
                                    ),
                                )
                            )
                th_cache_map[th_ctx_key] = th_ctxs
            xo_0 = 2.0 * math.degrees(th_0)
            val_0 = 1.0
            for pdef, comp_th, ctx_th in th_ctxs:
                if pdef.expr is None:
                    val_0 *= float(pdef.initial_value)
                elif comp_th is not None:
                    fn_th, ext_th = comp_th
                    args_th: list[float] = []
                    for nm in ext_th:
                        if nm == "Th":
                            args_th.append(th_0)
                        elif nm in ("Xo", "2Th"):
                            args_th.append(xo_0)
                        elif nm == "Pi":
                            args_th.append(math.pi)
                        elif nm == "Deg":
                            args_th.append(math.pi / 180.0)
                        elif nm == "Rad":
                            args_th.append(180.0 / math.pi)
                    val_0 *= float(fn_th(args_th))
                elif ctx_th is not None:
                    ctx_th.reserved["Th"] = th_0
                    ctx_th.reserved["Xo"] = xo_0
                    ctx_th.reserved["2Th"] = xo_0
                    if callbacks is not None:
                        ctx_th.callbacks = callbacks
                    ctx_th.constants_cache = {}
                    val_0 *= float(pdef.expr.eval_float(ctx_th))
            if len(th_cache) > 512:
                th_cache.clear()
            th_cache[th_0] = float(val_0)
            return np.array([float(val_0)], dtype=np.float64)
        hkl_0 = (float(hkl_arr[0, 0]), float(hkl_arr[0, 1]), float(hkl_arr[0, 2])) if hkl_arr is not None else None
        d_0 = float(d_spacing_arr[0]) if d_spacing_arr is not None else None
        pk_0 = (
            float(peak_calc_step[0])
            if (peak_calc_step is not None and np.ndim(peak_calc_step) > 0)
            else (float(peak_calc_step) if peak_calc_step is not None else None)
        )
        val_0 = evaluate_phase_scale_pks(
            spec,
            doc,
            phase_node=phase_node,
            xdd_node=xdd_node,
            th_rad=th_0,
            hkl=hkl_0,
            d_spacing=d_0,
            cell=cell,
            lam_a=lam_a,
            state=state,
            callbacks=callbacks,
            peak_calc_step=pk_0,
        )
        return np.array([val_0], dtype=np.float64)

    d_cache_map = getattr(doc, "_corr_d_scale_pks_cache", None)
    if d_cache_map is None:
        d_cache_map = {}
        setattr(doc, "_corr_d_scale_pks_cache", d_cache_map)
    sp_d_deps = d_cache_map.get(("deps", sp_ids))
    if ("deps", sp_ids) not in d_cache_map:
        sp_d_deps = False
        if all(
            not p.is_refined and "val_on_continue" not in p.attrs
            for p in spec.scale_pks_params
        ):
            def _expr_d_only(node: Any) -> bool:
                tname = type(node).__name__
                if tname == "LiteralNode":
                    return True
                if tname == "VarNode":
                    return node.name in ("D_spacing", "Pi", "Deg", "Rad")
                if tname == "UnaryOpNode":
                    return _expr_d_only(node.operand)
                if tname == "BinaryOpNode":
                    return _expr_d_only(node.left) and _expr_d_only(node.right)
                if tname == "CallNode":
                    fname = str(getattr(node, "func", ""))
                    if fname.lower() in ("rand", "get", "lor", "lpsd_beam_spill_correct_intensity"):
                        return False
                    if fname in doc.functions:
                        return False
                    return all(_expr_d_only(a) for a in node.args)
                if tname == "ConstantNode":
                    return _expr_d_only(node.inner)
                return False

            if all(p.expr is None or _expr_d_only(p.expr) for p in spec.scale_pks_params):
                sp_d_deps = True
        d_cache_map[("deps", sp_ids)] = sp_d_deps

    if sp_d_deps and not texture_values_batch and not extra_array_vars and not callbacks and d_spacing_arr is not None:
        _cell_k = (
            (float(cell.a), float(cell.b), float(cell.c), float(cell.al), float(cell.be), float(cell.ga))
            if cell is not None
            else None
        )
        _hit_d = d_cache_map.get(("val", sp_ids))
        if _hit_d is not None and _hit_d[0] is d_spacing_arr and _hit_d[1] == _cell_k:
            return _hit_d[2]
        d_vec_only = np.asarray(d_spacing_arr, dtype=np.float64)
        prod_d = np.ones(n_refl, dtype=np.float64)
        arr_d_only = {"D_spacing": d_vec_only}
        ok_d_only = True
        for pdef in spec.scale_pks_params:
            if pdef.expr is None:
                prod_d *= float(pdef.initial_value)
            else:
                vec_d = eval_expr_vectorized(
                    pdef.expr,
                    doc,
                    scope_node=pdef.owner_node or pdef.scope_node or phase_node or xdd_node,
                    state={},
                    array_vars=arr_d_only,
                    scalar_reserved={},
                    callbacks=None,
                )
                if vec_d is None:
                    ok_d_only = False
                    break
                prod_d *= vec_d
        if ok_d_only:
            prod_d.setflags(write=False)
            d_cache_map[("val", sp_ids)] = (d_spacing_arr, _cell_k, prod_d)
            return prod_d

    merged_state = dict(spec.state)
    if state is not None:
        merged_state.update(state)
    eff_lam = spec.lam_a if lam_a is None else float(lam_a)
    arr_vars, scalar_res = _batch_reflection_arrays(
        th_rad_arr=th_arr,
        lam_a=eff_lam,
        rs_mm=spec.rs_mm,
        hkl_arr=hkl_arr,
        d_spacing_arr=d_spacing_arr,
        cell=cell,
    )
    pk_step_arr: np.ndarray | None = None
    pk_step_scalar: float | None = None
    if peak_calc_step is not None:
        merged_state.pop("Peak_Calculation_Step", None)
        if np.ndim(peak_calc_step) == 0:
            pk_step_scalar = float(peak_calc_step)
            scalar_res["Peak_Calculation_Step"] = pk_step_scalar
        else:
            pk_step_arr = np.asarray(peak_calc_step, dtype=np.float64)
            if pk_step_arr.ndim != 1 or pk_step_arr.size != n_refl:
                raise ValueError(
                    f"peak_calc_step array must be 1D of length {n_refl}, got shape {pk_step_arr.shape}."
                )
            arr_vars["Peak_Calculation_Step"] = pk_step_arr
    if texture_values_batch:
        for k, v in texture_values_batch.items():
            arr_vars[k] = np.asarray(v, dtype=np.float64)
    if extra_array_vars:
        for k, v in extra_array_vars.items():
            arr_vars[k] = np.asarray(v, dtype=np.float64)

    use_shared_cache = not bool(texture_values_batch) and not bool(extra_array_vars)
    local_cache = (eval_cache if eval_cache is not None else {}) if use_shared_cache else None
    prod = np.ones(n_refl, dtype=np.float64)
    for pdef in spec.scale_pks_params:
        p_scope = pdef.owner_node or phase_node or xdd_node
        if (
            pdef.expr is None
            or (
                merged_state
                and pdef.name in merged_state
                and (not pdef.is_local or pdef.name not in doc.params.globals_by_name)
            )
        ):
            prod *= _eval_param_safe(
                pdef,
                doc,
                scope_node=p_scope,
                state=merged_state,
                extra_reserved=scalar_res,
                callbacks=callbacks,
                eval_cache=local_cache,
                shared_eval_cache=use_shared_cache,
            )
            continue
        vec = eval_expr_vectorized(
            pdef.expr,
            doc,
            scope_node=pdef.owner_node or pdef.scope_node or p_scope,
            state=merged_state,
            array_vars=arr_vars,
            scalar_reserved=scalar_res,
            callbacks=callbacks,
            eval_cache=local_cache,
        )
        if vec is not None:
            prod *= vec
        else:
            for r_idx in range(n_refl):
                hkl_i = (
                    (float(hkl_arr[r_idx, 0]), float(hkl_arr[r_idx, 1]), float(hkl_arr[r_idx, 2]))
                    if hkl_arr is not None
                    else None
                )
                d_i = float(d_spacing_arr[r_idx]) if d_spacing_arr is not None else None
                pk_i = float(pk_step_arr[r_idx]) if pk_step_arr is not None else pk_step_scalar
                res_i = _reflection_reserved(
                    th_rad=float(th_arr[r_idx]),
                    lam_a=eff_lam,
                    rs_mm=spec.rs_mm,
                    hkl=hkl_i,
                    d_spacing=d_i,
                    cell=cell,
                    peak_calc_step=pk_i,
                )
                st_i = dict(merged_state)
                if texture_values_batch:
                    for k, arr_v in texture_values_batch.items():
                        fv = float(arr_v[r_idx])
                        res_i[k] = fv
                        st_i[k] = fv
                if extra_array_vars:
                    for k, arr_v in extra_array_vars.items():
                        fv = float(arr_v[r_idx])
                        res_i[k] = fv
                        st_i[k] = fv
                prod[r_idx] *= _eval_param_safe(
                    pdef,
                    doc,
                    scope_node=p_scope,
                    state=st_i,
                    extra_reserved=res_i,
                    callbacks=callbacks,
                    eval_cache=local_cache,
                    shared_eval_cache=use_shared_cache,
                )
    return prod


def evaluate_phase_th2_offset(
    spec: CorrectionsSpec,
    doc: InpDocument,
    *,
    phase_node: AstNode | None = None,
    xdd_node: AstNode | None = None,
    th_rad: float = 0.3490658503988659,
    hkl: tuple[float, float, float] | None = None,
    d_spacing: float | None = None,
    cell: UnitCell | None = None,
    lam_a: float | None = None,
    state: Mapping[str, Any] | None = None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    peak_calc_step: float | None = None,
) -> float:
    """Evaluate total additive ``th2_offset`` in degrees across all scoped declarations."""
    merged_state = dict(spec.state)
    if state is not None:
        merged_state.update(state)
    if peak_calc_step is not None:
        merged_state.pop("Peak_Calculation_Step", None)
    reserved = _reflection_reserved(
        th_rad=th_rad,
        lam_a=spec.lam_a if lam_a is None else float(lam_a),
        rs_mm=spec.rs_mm,
        hkl=hkl,
        d_spacing=d_spacing,
        cell=cell,
        peak_calc_step=peak_calc_step,
    )
    total = 0.0
    for pdef in spec.th2_offset_params:
        total += _eval_param_safe(
            pdef,
            doc,
            scope_node=pdef.owner_node or phase_node or xdd_node,
            state=merged_state,
            extra_reserved=reserved,
            callbacks=callbacks,
        )
    return float(total)


def evaluate_phase_scale_pks(
    spec: CorrectionsSpec,
    doc: InpDocument,
    *,
    phase_node: AstNode | None = None,
    xdd_node: AstNode | None = None,
    th_rad: float = 0.3490658503988659,
    hkl: tuple[float, float, float] | None = None,
    d_spacing: float | None = None,
    cell: UnitCell | None = None,
    lam_a: float | None = None,
    state: Mapping[str, Any] | None = None,
    texture_values: Mapping[str, float] | None = None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    peak_calc_step: float | None = None,
) -> float:
    """Evaluate total multiplicative ``scale_pks`` factor across all scoped declarations."""
    merged_state = dict(spec.state)
    if state is not None:
        merged_state.update(state)
    if peak_calc_step is not None:
        merged_state.pop("Peak_Calculation_Step", None)
    reserved = _reflection_reserved(
        th_rad=th_rad,
        lam_a=spec.lam_a if lam_a is None else float(lam_a),
        rs_mm=spec.rs_mm,
        hkl=hkl,
        d_spacing=d_spacing,
        cell=cell,
        peak_calc_step=peak_calc_step,
    )
    if texture_values:
        for k, v in texture_values.items():
            fv = float(v)
            reserved[k] = fv
            merged_state[k] = fv

    prod = 1.0
    for pdef in spec.scale_pks_params:
        prod *= _eval_param_safe(
            pdef,
            doc,
            scope_node=pdef.owner_node or phase_node or xdd_node,
            state=merged_state,
            extra_reserved=reserved,
            callbacks=callbacks,
        )
    return float(prod)


def evaluate_phase_scale_x(
    spec: CorrectionsSpec,
    x_grid: np.ndarray | Sequence[float] | float,
    doc: InpDocument,
    *,
    phase_node: AstNode | None = None,
    xdd_node: AstNode | None = None,
    state: Mapping[str, Any] | None = None,
    callbacks: Mapping[str, Callable[..., Any]] | None = None,
    eval_cache: dict[int, float] | None = None,
) -> np.ndarray:
    """Evaluate total multiplicative ``scale_phase_X`` across ``x_grid``."""
    x_arr = np.asarray(x_grid, dtype=np.float64)
    if not spec.scale_phase_x_params:
        return np.ones_like(x_arr, dtype=np.float64)
    merged_state = dict(spec.state)
    if state is not None:
        merged_state.update(state)
    return scale_phase_x(
        x_arr,
        spec.scale_phase_x_params,
        doc=doc,
        scope_node=phase_node or xdd_node,
        state=merged_state,
        lam_a=spec.lam_a,
        callbacks=callbacks,
        eval_cache=eval_cache,
    )


__all__ = [
    "CorrectionsSpec",
    "CorrectionsTemplate",
    "XWindowResult",
    "ab_cyl_corr",
    "absorption_sample_thickness",
    "al_cyl_corr",
    "apply_x_window_and_excludes",
    "cylindrical_2th_correction",
    "cylindrical_i_correction",
    "evaluate_phase_scale_pks",
    "evaluate_phase_scale_pks_batch",
    "evaluate_phase_scale_x",
    "evaluate_phase_th2_offset",
    "evaluate_phase_th2_offset_batch",
    "extract_corrections_from_ast",
    "lorentz_factor",
    "lp_factor",
    "lp_factor_synchrotron",
    "lp_factor_x_parts",
    "scale_phase_x",
    "specimen_displacement_shift",
    "stretch_pks",
    "surface_roughness_pitschke",
    "surface_roughness_suortti",
    "zero_error_shift",
]
