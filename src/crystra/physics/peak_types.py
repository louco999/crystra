"""Analytical and numerical diffraction peak profile functions and parameter models."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Mapping

import numpy as np

from crystra.inp.ast_nodes import AstNode, InpDocument, ParamDef, PeakTypeNode
from crystra.inp.expr import RESERVED_PARAM_NAMES, EvalContext, compile_fast_scalar_eval

_G1 = 2.0 * math.sqrt(math.log(2.0) / math.pi)
_G2 = 4.0 * math.log(2.0)
_L1 = 2.0 / math.pi
_L2 = 4.0
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_TWO_SQRT_2LN2 = 2.0 * math.sqrt(2.0 * math.log(2.0))
_SQRT_PI = math.sqrt(math.pi)
_IB_G_FACTOR = 0.5 * math.sqrt(math.pi / math.log(2.0))
_IB_L_FACTOR = 0.5 * math.pi

# Pre-fitted Pseudo-Voigt-to-Voigt mapping nodes over t = L / (G + L) in [0, 0.9995]
_VOIGT_TABLE_T = np.array(
    [
        0.0,
        0.0005,
        0.001,
        0.002,
        0.005,
        0.01,
        0.015,
        0.02,
        0.025,
        0.03,
        0.04,
        0.05,
        0.075,
        0.1,
        0.125,
        0.15,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.45,
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
        0.75,
        0.8,
        0.85,
        0.875,
        0.9,
        0.91,
        0.92,
        0.93,
        0.94,
        0.95,
        0.96,
        0.97,
        0.975,
        0.98,
        0.985,
        0.99,
        0.995,
        0.997,
        0.9985,
        0.9995,
    ],
    dtype=float,
)
_VOIGT_TABLE_FH = np.array(
    [
        1.0000000000,
        0.9997901350,
        0.9995885186,
        0.9991821382,
        0.9979387920,
        0.9957927186,
        0.9935663017,
        0.9912726471,
        0.9889240699,
        0.9865320595,
        0.9816594248,
        0.9767294005,
        0.9645185607,
        0.9528879371,
        0.9420130205,
        0.9317965895,
        0.9124882547,
        0.8937420221,
        0.8756935894,
        0.8591074235,
        0.8443258828,
        0.8312900897,
        0.8202904938,
        0.8122964191,
        0.8084592190,
        0.8095326460,
        0.8160346028,
        0.8288687554,
        0.8492381207,
        0.8774012301,
        0.8939591369,
        0.9117907970,
        0.9192389552,
        0.9268688380,
        0.9346968549,
        0.9427539784,
        0.9510882074,
        0.9597668292,
        0.9688783702,
        0.9736303441,
        0.9785341251,
        0.9836073468,
        0.9888691577,
        0.9943402159,
        0.9965921407,
        0.9983062616,
        0.9994610616,
    ],
    dtype=float,
)
_VOIGT_TABLE_FETA = np.array(
    [
        0.0000000000,
        0.0007294534,
        0.0013629580,
        0.0026438701,
        0.0065923976,
        0.0134862605,
        0.0207047889,
        0.0281783891,
        0.0358451240,
        0.0436503110,
        0.0594910756,
        0.0753922855,
        0.1141496277,
        0.1504676196,
        0.1844169260,
        0.2168131126,
        0.2803223688,
        0.3448615301,
        0.4104015232,
        0.4760813213,
        0.5416104828,
        0.6065900934,
        0.6700298904,
        0.7308549137,
        0.7882257609,
        0.8409418486,
        0.8870356527,
        0.9248249516,
        0.9543734239,
        0.9766669716,
        0.9848704606,
        0.9906034528,
        0.9921240590,
        0.9931995970,
        0.9938605793,
        0.9941738261,
        0.9942534442,
        0.9942727515,
        0.9944768911,
        0.9947477141,
        0.9951958182,
        0.9958778316,
        0.9968572868,
        0.9982049968,
        0.9988645007,
        0.9994091989,
        0.9997973689,
    ],
    dtype=float,
)

def _compute_natural_cubic_spline_coeffs(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute ``(4, n-1)`` piecewise cubic coefficients matching ``CubicSpline(..., bc_type='natural')``."""
    n = x.shape[0]
    h = np.diff(x)
    # Solve tridiagonal system A * m = rhs for second derivatives m[0..n-1] with m[0] = m[-1] = 0
    rhs = np.zeros(n, dtype=np.float64)
    dy = np.diff(y) / h
    rhs[1:-1] = 6.0 * (dy[1:] - dy[:-1])
    # Thomas algorithm on interior unknowns 1..n-2
    k = n - 2
    a_diag = h[1:-1].copy()
    b_diag = 2.0 * (h[:-1] + h[1:])
    c_diag = h[1:-1].copy()
    d_vec = rhs[1:-1].copy()
    for i in range(1, k):
        w = a_diag[i - 1] / b_diag[i - 1]
        b_diag[i] -= w * c_diag[i - 1]
        d_vec[i] -= w * d_vec[i - 1]
    m_int = np.empty(k, dtype=np.float64)
    m_int[-1] = d_vec[-1] / b_diag[-1]
    for i in range(k - 2, -1, -1):
        m_int[i] = (d_vec[i] - c_diag[i] * m_int[i + 1]) / b_diag[i]
    m = np.zeros(n, dtype=np.float64)
    m[1:-1] = m_int
    c0 = (m[1:] - m[:-1]) / (6.0 * h)
    c1 = 0.5 * m[:-1]
    c2 = dy - h * (2.0 * m[:-1] + m[1:]) / 6.0
    c3 = y[:-1]
    return np.vstack((c0, c1, c2, c3))


_VOIGT_TABLE_T_LIST: tuple[float, ...] = tuple(float(v) for v in _VOIGT_TABLE_T)
_VOIGT_FH_COEFFS = _compute_natural_cubic_spline_coeffs(_VOIGT_TABLE_T, _VOIGT_TABLE_FH)
_VOIGT_FETA_COEFFS = _compute_natural_cubic_spline_coeffs(_VOIGT_TABLE_T, _VOIGT_TABLE_FETA)
_VOIGT_T_MAX = float(_VOIGT_TABLE_T[-1])


class _NaturalCubicSpline:
    """Lightweight pure-NumPy evaluator matching ``scipy.interpolate.CubicSpline``."""

    __slots__ = ("x", "c", "_x_list")

    def __init__(self, x: np.ndarray, c: np.ndarray) -> None:
        self.x = x
        self.c = c
        self._x_list = tuple(float(v) for v in x)

    def __call__(self, t: float | np.ndarray) -> float | np.ndarray:
        if np.ndim(t) == 0:
            return _eval_natural_spline_scalar(self._x_list, self.c, float(t))
        return _eval_natural_spline_array(self.x, self.c, np.asarray(t, dtype=np.float64))


def _eval_natural_spline_scalar(x_list: tuple[float, ...], coeffs: np.ndarray, t_val: float) -> float:
    n_seg = len(x_list) - 1
    if t_val <= x_list[0]:
        idx = 0
    elif t_val >= x_list[-1]:
        idx = n_seg - 1
    else:
        idx = bisect.bisect_right(x_list, t_val) - 1
        if idx < 0:
            idx = 0
        elif idx >= n_seg:
            idx = n_seg - 1
    dt = t_val - x_list[idx]
    return ((float(coeffs[0, idx]) * dt + float(coeffs[1, idx])) * dt + float(coeffs[2, idx])) * dt + float(coeffs[3, idx])


def _eval_natural_spline_array(x_knots: np.ndarray, coeffs: np.ndarray, t_arr: np.ndarray) -> np.ndarray:
    n_seg = x_knots.shape[0] - 1
    idx = np.searchsorted(x_knots, t_arr, side="right") - 1
    idx = np.clip(idx, 0, n_seg - 1)
    dt = t_arr - x_knots[idx]
    return ((coeffs[0, idx] * dt + coeffs[1, idx]) * dt + coeffs[2, idx]) * dt + coeffs[3, idx]


_VOIGT_FH_SPLINE: Any = _NaturalCubicSpline(_VOIGT_TABLE_T, _VOIGT_FH_COEFFS)
_VOIGT_FETA_SPLINE: Any = _NaturalCubicSpline(_VOIGT_TABLE_T, _VOIGT_FETA_COEFFS)


def _get_voigt_splines() -> tuple[Any, Any]:
    return _VOIGT_FH_SPLINE, _VOIGT_FETA_SPLINE


def _normalize_numerical_area(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Normalize discrete profile samples to unit numerical integral."""
    if x.size < 2:
        return y
    diffs = np.diff(x)
    if np.allclose(diffs, diffs[0], rtol=1e-6, atol=1e-12):
        area = float(np.sum(y) * abs(diffs[0]))
    else:
        area = abs(float(np.trapezoid(y, x)) if hasattr(np, "trapezoid") else float(np.trapz(y, x)))
    if area > 0.0:
        return y / area
    return y


def _validate_width(
    width: float,
    name: str,
    *,
    force_positive_fwhm: bool,
    allow_zero: bool = False,
) -> float:
    w = float(width)
    if force_positive_fwhm:
        w = abs(w)
    if allow_zero:
        if w < 0.0:
            raise ValueError(f"{name} must be >= 0 (got {width})")
        return w
    if w <= 0.0:
        raise ValueError(f"{name} must be > 0 (got {width})")
    return w


def gaussian_profile(
    x: np.ndarray,
    x0: float,
    fwhm: float,
    *,
    force_positive_fwhm: bool = False,
    numerical_area: bool = False,
) -> np.ndarray:
    """Unit-area Gaussian profile ``G_UA(x - x0; fwhm)``."""
    x_arr = x if (isinstance(x, np.ndarray) and x.dtype == np.float64) else np.asarray(x, dtype=np.float64)
    h = _validate_width(fwhm, "fwhm", force_positive_fwhm=force_positive_fwhm)
    dx = x_arr - float(x0)
    y = (_G1 / h) * np.exp(-_G2 * (dx / h) ** 2)
    return _normalize_numerical_area(x_arr, y) if numerical_area else y


def lorentzian_profile(
    x: np.ndarray,
    x0: float,
    fwhm: float,
    *,
    force_positive_fwhm: bool = False,
    numerical_area: bool = False,
) -> np.ndarray:
    """Unit-area Lorentzian profile ``L_UA(x - x0; fwhm)``."""
    x_arr = x if (isinstance(x, np.ndarray) and x.dtype == np.float64) else np.asarray(x, dtype=np.float64)
    h = _validate_width(fwhm, "fwhm", force_positive_fwhm=force_positive_fwhm)
    dx = x_arr - float(x0)
    y = (_L1 / h) / (1.0 + _L2 * (dx / h) ** 2)
    return _normalize_numerical_area(x_arr, y) if numerical_area else y


def _tchz_voigt_fwhm_scalar(g: float, l: float) -> float:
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


def _exact_voigt_fwhm_scalar(g: float, l: float) -> float:
    g = max(0.0, g)
    l = max(0.0, l)
    if g <= 0.0:
        return l
    if l <= 0.0:
        return g
    from scipy import optimize as _scipy_opt  # type: ignore[import-untyped]
    from scipy import special as _scipy_special  # type: ignore[import-untyped]

    sigma = g / _TWO_SQRT_2LN2
    gamma = 0.5 * l
    inv_s2 = 1.0 / (sigma * math.sqrt(2.0))
    peak0 = float(_scipy_special.wofz(1j * gamma * inv_s2).real)
    target = 0.5 * peak0

    def _f(dx: float) -> float:
        return float(_scipy_special.wofz((dx + 1j * gamma) * inv_s2).real) - target

    lo = 0.5 * max(g, l) * 0.5
    hi = max(g + l, 1e-6)
    while _f(hi) > 0.0:
        hi *= 2.0
    hwhm = float(_scipy_opt.brentq(_f, 0.0 if _f(lo) < 0.0 else lo, hi, xtol=1e-13))
    return 2.0 * hwhm


def _exact_voigt_ib_scalar(g: float, l: float) -> float:
    g = max(0.0, g)
    l = max(0.0, l)
    if g <= 1e-15 and l <= 1e-15:
        return 0.0
    if g <= 1e-15:
        return _IB_L_FACTOR * l
    if l <= 1e-15:
        return _IB_G_FACTOR * g
    sqrt_ln2 = math.sqrt(math.log(2.0))
    k = sqrt_ln2 * l / g
    from crystra.physics._native_bridge import get_native_physics

    phys = get_native_physics()
    if phys is not None:
        re_w = float(phys.faddeeva_re(np.array([0.0], dtype=np.float64), np.array([k], dtype=np.float64))[0])
    else:
        from scipy import special as _scipy_special  # type: ignore[import-untyped]

        re_w = float(_scipy_special.wofz(1j * k).real)
    if re_w <= 0.0:
        return _IB_L_FACTOR * l
    return (0.5 * _SQRT_PI / sqrt_ln2) * g / re_w


def voigt_fwhm_gl(
    g_fwhm: float | np.ndarray,
    l_fwhm: float | np.ndarray,
    *,
    method: Literal["table", "tchz", "exact"] = "table",
) -> float | np.ndarray:
    """Compute Voigt FWHM from Gaussian ``g_fwhm`` and Lorentzian ``l_fwhm``."""
    is_scalar = np.ndim(g_fwhm) == 0 and np.ndim(l_fwhm) == 0
    if is_scalar and method == "table":
        g = max(0.0, float(g_fwhm))
        l = max(0.0, float(l_fwhm))
        total = g + l
        if total <= 0.0:
            return 0.0
        t = l / total
        if t > _VOIGT_T_MAX:
            t = _VOIGT_T_MAX
        return total * _eval_natural_spline_scalar(_VOIGT_TABLE_T_LIST, _VOIGT_FH_COEFFS, t)
    if is_scalar and method == "tchz":
        return _tchz_voigt_fwhm_scalar(float(g_fwhm), float(l_fwhm))

    g_arr = np.maximum(0.0, np.asarray(g_fwhm, dtype=float))
    l_arr = np.maximum(0.0, np.asarray(l_fwhm, dtype=float))

    if method == "tchz":
        val = (
            g_arr**5
            + 2.69269 * g_arr**4 * l_arr
            + 2.42843 * g_arr**3 * l_arr**2
            + 4.47163 * g_arr**2 * l_arr**3
            + 0.07842 * g_arr * l_arr**4
            + l_arr**5
        )
        out = np.where(val > 0.0, np.power(np.maximum(val, 0.0), 0.2), 0.0)
    elif method == "exact":
        g_b, l_b = np.broadcast_arrays(g_arr, l_arr)
        out = np.array(
            [_exact_voigt_fwhm_scalar(float(gv), float(lv)) for gv, lv in zip(g_b.flat, l_b.flat)],
            dtype=float,
        ).reshape(g_b.shape)
    elif method == "table":
        total = g_arr + l_arr
        t = np.where(total > 0.0, l_arr / np.where(total > 0.0, total, 1.0), 0.0)
        t = np.clip(t, 0.0, _VOIGT_T_MAX)
        fh = _eval_natural_spline_array(_VOIGT_TABLE_T, _VOIGT_FH_COEFFS, t)
        out = total * fh
    else:
        raise ValueError(f"Unknown voigt_fwhm_gl method: {method!r}")

    return float(out) if is_scalar else out


def pv_lor_from_gl(
    g_fwhm: float | np.ndarray,
    l_fwhm: float | np.ndarray,
    *,
    method: Literal["table", "tchz"] = "table",
) -> float | np.ndarray:
    """Compute equivalent Pseudo-Voigt mixing ``eta`` from ``g_fwhm`` and ``l_fwhm``."""
    is_scalar = np.ndim(g_fwhm) == 0 and np.ndim(l_fwhm) == 0
    if is_scalar and method == "table":
        g = max(0.0, float(g_fwhm))
        l = max(0.0, float(l_fwhm))
        total = g + l
        if total <= 0.0:
            return 0.0
        t = l / total
        if t > _VOIGT_T_MAX:
            t = _VOIGT_T_MAX
        eta = _eval_natural_spline_scalar(_VOIGT_TABLE_T_LIST, _VOIGT_FETA_COEFFS, t)
        if eta < 0.0:
            return 0.0
        if eta > 1.0:
            return 1.0
        return eta

    g_arr = np.maximum(0.0, np.asarray(g_fwhm, dtype=float))
    l_arr = np.maximum(0.0, np.asarray(l_fwhm, dtype=float))

    if method == "tchz":
        hv = np.asarray(voigt_fwhm_gl(g_arr, l_arr, method="tchz"), dtype=float)
        q = np.where(hv > 0.0, l_arr / np.where(hv > 0.0, hv, 1.0), 0.0)
        out = np.where(hv > 0.0, 1.36603 * q - 0.47719 * q**2 + 0.1116 * q**3, 0.0)
    elif method == "table":
        total = g_arr + l_arr
        t = np.where(total > 0.0, l_arr / np.where(total > 0.0, total, 1.0), 0.0)
        t = np.clip(t, 0.0, _VOIGT_T_MAX)
        feta = _eval_natural_spline_array(_VOIGT_TABLE_T, _VOIGT_FETA_COEFFS, t)
        out = np.where(total > 0.0, np.clip(feta, 0.0, 1.0), 0.0)
    else:
        raise ValueError(f"Unknown pv_lor_from_gl method: {method!r}")

    return float(out) if is_scalar else out


def voigt_integral_breadth_gl(
    g_fwhm: float | np.ndarray,
    l_fwhm: float | np.ndarray,
    *,
    method: Literal["table", "exact", "tchz"] = "table",
) -> float | np.ndarray:
    """Compute Voigt integral breadth ``beta = 1 / V(0)`` from ``g_fwhm`` and ``l_fwhm``."""
    g_arr = np.maximum(0.0, np.asarray(g_fwhm, dtype=float))
    l_arr = np.maximum(0.0, np.asarray(l_fwhm, dtype=float))
    is_scalar = np.ndim(g_fwhm) == 0 and np.ndim(l_fwhm) == 0

    if method == "exact":
        g_b, l_b = np.broadcast_arrays(g_arr, l_arr)
        out = np.array(
            [_exact_voigt_ib_scalar(float(gv), float(lv)) for gv, lv in zip(g_b.flat, l_b.flat)],
            dtype=float,
        ).reshape(g_b.shape)
    elif method in ("table", "tchz"):
        hv = np.asarray(voigt_fwhm_gl(g_arr, l_arr, method=method), dtype=float)
        eta = np.asarray(pv_lor_from_gl(g_arr, l_arr, method=method), dtype=float)
        denom = eta * _L1 + (1.0 - eta) * _G1
        out = np.where(denom > 0.0, hv / np.where(denom > 0.0, denom, 1.0), 0.0)
    else:
        raise ValueError(f"Unknown voigt_integral_breadth_gl method: {method!r}")

    return float(out) if is_scalar else out


def pv_profile(
    x: np.ndarray,
    x0: float,
    pv_fwhm: float,
    pv_lor: float,
    *,
    force_positive_fwhm: bool = False,
    numerical_area: bool = False,
) -> np.ndarray:
    """Symmetric unit-area Pseudo-Voigt profile with ``pv_lor`` clamped to ``[0, 1]``."""
    x_arr = x if (isinstance(x, np.ndarray) and x.dtype == np.float64) else np.asarray(x, dtype=np.float64)
    h = _validate_width(pv_fwhm, "pv_fwhm", force_positive_fwhm=force_positive_fwhm)
    eta = float(pv_lor)
    if eta < 0.0:
        eta = 0.0
    elif eta > 1.0:
        eta = 1.0
    inv_h = 1.0 / h
    scaled_dx = (x_arr - float(x0)) * inv_h
    dx2 = scaled_dx * scaled_dx
    lor_part = (_L1 * inv_h) / (1.0 + _L2 * dx2)
    gau_part = (_G1 * inv_h) * np.exp(-_G2 * dx2)
    y = eta * lor_part + (1.0 - eta) * gau_part
    return _normalize_numerical_area(x_arr, y) if numerical_area else y


def voigt_profile(
    x: np.ndarray,
    x0: float,
    g_fwhm: float,
    l_fwhm: float,
    *,
    more_accurate_voigt: bool = False,
    numerical_lor_gauss_conv: bool = False,
    force_positive_fwhm: bool = False,
    numerical_area: bool = False,
) -> np.ndarray:
    """Unit-area Voigt profile (PV-to-Voigt fit by default, exact Faddeeva when requested)."""
    x_arr = x if (isinstance(x, np.ndarray) and x.dtype == np.float64) else np.asarray(x, dtype=np.float64)
    g = float(g_fwhm)
    l = float(l_fwhm)
    if force_positive_fwhm:
        g = abs(g)
        l = abs(l)
    elif g < 0.0 or l < 0.0:
        raise ValueError(f"Negative FWHM encountered: g_fwhm={g}, l_fwhm={l}")

    if g == 0.0 and l == 0.0:
        raise ValueError("At least one of g_fwhm or l_fwhm must be > 0")
    if g == 0.0:
        return lorentzian_profile(x_arr, x0, l, force_positive_fwhm=force_positive_fwhm, numerical_area=numerical_area)
    if l == 0.0:
        return gaussian_profile(x_arr, x0, g, force_positive_fwhm=force_positive_fwhm, numerical_area=numerical_area)

    if more_accurate_voigt or numerical_lor_gauss_conv:
        from crystra.physics._native_bridge import get_native_physics

        phys = get_native_physics()
        if phys is not None:
            x_c = np.ascontiguousarray(x_arr.ravel(), dtype=np.float64)
            y = phys.voigt_profile_batch(
                x_c,
                float(x0),
                g,
                l,
                True,
                False,
                False,
            ).reshape(x_arr.shape)
            return _normalize_numerical_area(x_arr, y) if numerical_area else y
        sigma = g / _TWO_SQRT_2LN2
        gamma = 0.5 * l
        dx = x_arr - float(x0)
        z = (dx + 1j * gamma) / (sigma * math.sqrt(2.0))
        from scipy import special as _scipy_special  # type: ignore[import-untyped]

        y = np.real(_scipy_special.wofz(z)) / (sigma * _SQRT_2PI)
        return _normalize_numerical_area(x_arr, y) if numerical_area else y

    total = g + l
    t = l / total
    if t > _VOIGT_T_MAX:
        t = _VOIGT_T_MAX
    hv = total * _eval_natural_spline_scalar(_VOIGT_TABLE_T_LIST, _VOIGT_FH_COEFFS, t)
    eta = _eval_natural_spline_scalar(_VOIGT_TABLE_T_LIST, _VOIGT_FETA_COEFFS, t)
    if eta < 0.0:
        eta = 0.0
    elif eta > 1.0:
        eta = 1.0
    return pv_profile(x_arr, x0, hv, eta, force_positive_fwhm=force_positive_fwhm, numerical_area=numerical_area)


def spv_profile(
    x: np.ndarray,
    x0: float,
    spv_h1: float,
    spv_h2: float,
    spv_l1: float,
    spv_l2: float,
    *,
    force_positive_fwhm: bool = False,
    numerical_area: bool = False,
) -> np.ndarray:
    """Split Pseudo-Voigt profile using HWHMs ``spv_h1`` (left) and ``spv_h2`` (right).

    Enforces exact C^0 continuity at ``x0`` and analytical unit area.
    """
    x_arr = np.asarray(x, dtype=float)
    h1 = _validate_width(spv_h1, "spv_h1", force_positive_fwhm=force_positive_fwhm)
    h2 = _validate_width(spv_h2, "spv_h2", force_positive_fwhm=force_positive_fwhm)
    l1 = float(np.clip(float(spv_l1), 0.0, 1.0))
    l2 = float(np.clip(float(spv_l2), 0.0, 1.0))

    fwhm1 = 2.0 * h1
    fwhm2 = 2.0 * h2
    p_l0 = (l1 * _L1 + (1.0 - l1) * _G1) / fwhm1
    p_r0 = (l2 * _L1 + (1.0 - l2) * _G1) / fwhm2
    a = p_l0 / p_r0

    dx = x_arr - float(x0)
    left_mask = dx < 0.0
    y = np.empty_like(x_arr, dtype=float)

    if np.any(left_mask):
        dxl = dx[left_mask]
        pl = l1 * (_L1 / fwhm1) / (1.0 + _L2 * (dxl / fwhm1) ** 2) + (1.0 - l1) * (_G1 / fwhm1) * np.exp(
            -_G2 * (dxl / fwhm1) ** 2
        )
        y[left_mask] = (2.0 / (1.0 + a)) * pl

    right_mask = ~left_mask
    if np.any(right_mask):
        dxr = dx[right_mask]
        pr = l2 * (_L1 / fwhm2) / (1.0 + _L2 * (dxr / fwhm2) ** 2) + (1.0 - l2) * (_G1 / fwhm2) * np.exp(
            -_G2 * (dxr / fwhm2) ** 2
        )
        y[right_mask] = (2.0 * a / (1.0 + a)) * pr

    return _normalize_numerical_area(x_arr, y) if numerical_area else y


def spvii_profile(
    x: np.ndarray,
    x0: float,
    h1: float,
    h2: float,
    m1: float,
    m2: float,
    *,
    force_positive_fwhm: bool = False,
    numerical_area: bool = False,
) -> np.ndarray:
    """Split Pearson VII profile using HWHMs ``h1`` (left) and ``h2`` (right).

    Zeroes the profile when ``m1 <= 0.5`` or ``m2 <= 0.5`` and uses exact log-gamma
    normalization for C^0 continuity and unit area.
    """
    x_arr = np.asarray(x, dtype=float)
    m1_val = float(m1)
    m2_val = float(m2)
    if m1_val <= 0.5 or m2_val <= 0.5:
        return np.zeros_like(x_arr, dtype=float)

    h1_val = _validate_width(h1, "h1", force_positive_fwhm=force_positive_fwhm)
    h2_val = _validate_width(h2, "h2", force_positive_fwhm=force_positive_fwhm)

    b1 = (2.0 ** (1.0 / m1_val) - 1.0) / (h1_val * h1_val)
    b2 = (2.0 ** (1.0 / m2_val) - 1.0) / (h2_val * h2_val)

    from scipy import special as _scipy_special  # type: ignore[import-untyped]

    gamma_ratio_1 = math.exp(float(_scipy_special.gammaln(m1_val - 0.5) - _scipy_special.gammaln(m1_val)))
    gamma_ratio_2 = math.exp(float(_scipy_special.gammaln(m2_val - 0.5) - _scipy_special.gammaln(m2_val)))
    norm_a = 0.5 * _SQRT_PI * (gamma_ratio_1 / math.sqrt(b1) + gamma_ratio_2 / math.sqrt(b2))

    dx = x_arr - float(x0)
    left_mask = dx < 0.0
    y = np.empty_like(x_arr, dtype=float)

    if np.any(left_mask):
        dxl = dx[left_mask]
        y[left_mask] = np.exp(-m1_val * np.log1p(b1 * (dxl * dxl))) / norm_a

    right_mask = ~left_mask
    if np.any(right_mask):
        dxr = dx[right_mask]
        y[right_mask] = np.exp(-m2_val * np.log1p(b2 * (dxr * dxr))) / norm_a

    return _normalize_numerical_area(x_arr, y) if numerical_area else y


def pvii_profile(
    x: np.ndarray,
    x0: float,
    h: float,
    m: float,
    *,
    force_positive_fwhm: bool = False,
    numerical_area: bool = False,
    h_is_fwhm: bool = False,
) -> np.ndarray:
    """Symmetric Pearson VII profile (``h`` is HWHM by default so ``h1 = h2 = h``)."""
    half_w = 0.5 * float(h) if h_is_fwhm else float(h)
    return spvii_profile(
        x,
        x0,
        half_w,
        half_w,
        m,
        m,
        force_positive_fwhm=force_positive_fwhm,
        numerical_area=numerical_area,
    )


def uvw_fwhm(
    th_rad: float | np.ndarray,
    u: float,
    v: float,
    w: float,
    z: float = 0.0,
) -> float | np.ndarray:
    """Caglioti-style linear Gaussian FWHM: ``u * tan^2(th) + v * tan(th) + w (+ z / cos^2(th))``."""
    tan_th = np.tan(th_rad)
    res = float(u) * tan_th**2 + float(v) * tan_th + float(w)
    if z != 0.0:
        res = res + float(z) / (np.cos(th_rad) ** 2)
    return float(res) if np.ndim(th_rad) == 0 else res


def tchz_pv_params(
    th_rad: float | np.ndarray,
    u: float,
    v: float,
    w: float,
    z: float,
    x: float,
    y: float,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Modified Thompson-Cox-Hastings parameters ``(pv_fwhm, pv_lor)`` using exact ``0.1116 q^3``."""
    tan_th = np.tan(th_rad)
    cos_th = np.cos(th_rad)
    p_l = float(x) * tan_th + float(y) / cos_th
    p_g = np.sqrt(np.abs(float(u) * tan_th**2 + float(v) * tan_th + float(w) + float(z) / (cos_th**2)))
    poly = (
        p_g**5
        + 2.69269 * (p_g**4) * p_l
        + 2.42843 * (p_g**3) * (p_l**2)
        + 4.47163 * (p_g**2) * (p_l**3)
        + 0.07842 * p_g * (p_l**4)
        + p_l**5
    )
    p_tot = np.where(poly > 0.0, np.power(np.maximum(poly, 0.0), 0.2), 0.0)
    q = np.where(p_tot > 0.0, p_l / np.where(p_tot > 0.0, p_tot, 1.0), 0.0)
    eta = 1.36603 * q - 0.47719 * q**2 + 0.1116 * q**3
    if np.ndim(th_rad) == 0:
        return float(p_tot), float(eta)
    return p_tot, eta


def pv_peak_type_params(
    th_rad: float | np.ndarray,
    ha: float,
    hb: float,
    hc: float,
    lora: float,
    lorb: float,
    lorc: float,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Compute ``PV_Peak_Type`` parameters ``(pv_fwhm, pv_lor)`` at Bragg angle ``th_rad``."""
    tan_th = np.tan(th_rad)
    cos_th = np.cos(th_rad)
    fwhm = float(ha) + float(hb) * tan_th + float(hc) / cos_th
    lor = float(lora) + float(lorb) * tan_th + float(lorc) / cos_th
    if np.ndim(th_rad) == 0:
        return float(fwhm), float(lor)
    return fwhm, lor


def pvii_peak_type_params(
    th_rad: float | np.ndarray,
    ha: float,
    hb: float,
    hc: float,
    ma: float,
    mb: float,
    mc: float,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Compute ``PVII_Peak_Type`` parameters ``(h, m)`` where ``h = h1 = h2`` and ``m = 0.6 + ...``."""
    tan_th = np.tan(th_rad)
    cos_th = np.cos(th_rad)
    h = float(ha) + float(hb) / cos_th + float(hc) * tan_th
    m = 0.6 + float(ma) + float(mb) / cos_th + float(mc) * tan_th
    if np.ndim(th_rad) == 0:
        return float(h), float(m)
    return h, m


_ANGLE_DEP_VARS: frozenset[str] = frozenset({
    "Th", "Xo", "2Th", "D_spacing", "H", "K", "L", "Peak_Calculation_Step",
})
_HKL_DEP_VARS: frozenset[str] = frozenset({
    "H", "K", "L", "D_spacing", "hkl_I_d2Th_dL",
})
_PURE_ANGLE_VARS: frozenset[str] = frozenset({
    "Th", "Xo", "2Th", "Peak_Calculation_Step",
})
_PHASE_CONST_VOLATILE: frozenset[str] = frozenset({
    "Lam", "Rs", "Rp", "a", "b", "c", "al", "be", "ga",
    "cell_mass", "cell_volume", "weight_percent", "corrected_weight_percent",
    "weight_percent_amorphous", "phase_MAC", "mixture_MAC",
    "mixture_density_g_on_cm3", "Mixture_LAC_1_on_cm",
    "Phase_Density_g_on_cm3", "Phase_LAC_1_on_cm",
    "smv", "sum_smvs", "sum_smvs_minus_this", "generated_c",
    "Iter", "Cycle", "Cycle_Iter", "T",
})
_VOLATILE_ANGLE_KEYS: frozenset[str] = frozenset({
    "Th", "Xo", "2Th", "D_spacing", "Peak_Calculation_Step",
})


def _eval_param_in_scope(
    param: ParamDef,
    doc: InpDocument,
    *,
    scope_node: AstNode | None,
    state: Mapping[str, Any] | None,
    th_rad: float,
    peak_calc_step: float | None,
    d_spacing: float | None = None,
    eval_cache: dict[int, float] | None = None,
) -> float:
    if (
        state is not None
        and param.name in state
        and (not param.is_local or param.name not in doc.params.globals_by_name)
    ):
        return float(state[param.name])
    if param.expr is not None:
        eval_state = dict(state) if state is not None else {}
        eval_state["Th"] = float(th_rad)
        eval_state["Xo"] = 2.0 * math.degrees(float(th_rad))
        eval_state["2Th"] = eval_state["Xo"]
        if d_spacing is not None:
            eval_state["D_spacing"] = float(d_spacing)
        if peak_calc_step is not None:
            eval_state["Peak_Calculation_Step"] = float(peak_calc_step)
        ctx = doc.make_eval_context(
            scope_node=param.owner_node or param.scope_node or scope_node,
            state=eval_state,
            eval_cache=eval_cache,
            shared_eval_cache=(eval_cache is not None),
        )
        ctx.reserved["Th"] = float(th_rad)
        ctx.reserved["Xo"] = eval_state["Xo"]
        ctx.reserved["2Th"] = eval_state["Xo"]
        if d_spacing is not None:
            ctx.reserved["D_spacing"] = float(d_spacing)
        elif "D_spacing" in eval_state:
            ctx.reserved["D_spacing"] = float(eval_state["D_spacing"])
        if peak_calc_step is not None:
            ctx.reserved["Peak_Calculation_Step"] = float(peak_calc_step)
        return float(param.expr.eval_float(ctx))
    return float(param.initial_value)


def _find_flag_or_param(scope_chain: list[AstNode] | tuple[AstNode, ...], key: str) -> Any:
    for node in scope_chain:
        if key in node.node_params:
            return node.node_params[key]
        if key in node.attrs:
            return node.attrs[key]
    return None


def _pdef_flags(doc: InpDocument, raw: Any) -> tuple[bool, bool]:
    if not isinstance(raw, ParamDef) or raw.expr is None:
        return False, False
    vol, impure = doc.collect_pdef_volatile_deps(raw)
    dyn_vol = vol - _PHASE_CONST_VOLATILE
    return (impure or bool(dyn_vol)), (impure or bool(dyn_vol - _PURE_ANGLE_VARS))


@dataclass(frozen=True)
class PeakTypeTemplate:
    """One-time compiled AST template for ``PeakTypeSpec`` evaluation."""

    kind: Literal["fp", "pv", "spv", "pvii", "spvii"]
    peak_node: PeakTypeNode | None
    phase_node: AstNode | None
    xdd_node: AstNode | None
    scope_chain: tuple[AstNode, ...]
    force_positive_fwhm: bool
    more_accurate_voigt: bool
    numerical_lor_gauss_conv: bool
    x_calc_raw: ParamDef | float | None
    conv_raw: ParamDef | float | None
    num_area_raw: ParamDef | bool | None
    buf_raw: ParamDef | float | None
    param_items: tuple[tuple[str, ParamDef], ...]
    lor_pdefs: tuple[ParamDef, ...]
    gauss_pdefs: tuple[ParamDef, ...]
    x_calc_angle_dep: bool
    conv_angle_dep: bool
    num_area_angle_dep: bool
    buf_angle_dep: bool
    param_angle_dep: tuple[bool, ...]
    lor_angle_dep: tuple[bool, ...]
    gauss_angle_dep: tuple[bool, ...]
    is_angle_dependent: bool
    is_hkl_dependent: bool

    @classmethod
    def compile(
        cls,
        peak_node: PeakTypeNode | None,
        doc: InpDocument,
        *,
        phase_node: AstNode | None = None,
        xdd_node: AstNode | None = None,
    ) -> PeakTypeTemplate:
        cache_key = (
            id(peak_node) if peak_node is not None else 0,
            id(phase_node) if phase_node is not None else 0,
            id(xdd_node) if xdd_node is not None else 0,
        )
        cached = doc._peak_type_template_cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        scope_chain: list[AstNode] = []
        for candidate in (peak_node, phase_node, xdd_node):
            cur = candidate
            while cur is not None:
                if all(cur is not existing for existing in scope_chain):
                    scope_chain.append(cur)
                cur = cur.parent
        if all(doc.root is not existing for existing in scope_chain):
            scope_chain.append(doc.root)

        eff_peak = peak_node
        if eff_peak is None:
            for cand_n in list(scope_chain):
                for ch in reversed(cand_n.children):
                    if isinstance(ch, PeakTypeNode):
                        eff_peak = ch
                        scope_chain.insert(0, eff_peak)
                        break
                if eff_peak is not None:
                    break

        kind_raw = eff_peak.kind.lower() if eff_peak is not None and eff_peak.kind else "fp"
        if kind_raw not in ("fp", "pv", "spv", "pvii", "spvii"):
            raise ValueError(f"Unsupported peak_type {kind_raw!r}")
        kind: Literal["fp", "pv", "spv", "pvii", "spvii"] = kind_raw  # type: ignore[assignment]

        x_calc_raw = _find_flag_or_param(scope_chain, "x_calculation_step")
        if isinstance(x_calc_raw, (int, float)) and not isinstance(x_calc_raw, bool):
            x_calc_val: ParamDef | float | None = float(x_calc_raw)
        elif isinstance(x_calc_raw, ParamDef):
            x_calc_val = x_calc_raw
        else:
            x_calc_val = None

        conv_raw = _find_flag_or_param(scope_chain, "convolution_step")
        if isinstance(conv_raw, (int, float)) and not isinstance(conv_raw, bool):
            conv_val: ParamDef | float | None = float(conv_raw)
        elif isinstance(conv_raw, ParamDef):
            conv_val = conv_raw
        else:
            conv_val = 1.0

        force_pos = bool(_find_flag_or_param(scope_chain, "force_positive_fwhm"))
        more_voigt = bool(_find_flag_or_param(scope_chain, "more_accurate_Voigt"))
        num_lg = bool(_find_flag_or_param(scope_chain, "numerical_lor_gauss_conv"))

        num_area_raw = _find_flag_or_param(scope_chain, "numerical_area")
        if not isinstance(num_area_raw, ParamDef):
            num_area_val: ParamDef | bool | None = bool(num_area_raw)
        else:
            num_area_val = num_area_raw

        buf_raw = _find_flag_or_param(scope_chain, "peak_buffer_step")
        if isinstance(buf_raw, (int, float)) and not isinstance(buf_raw, bool):
            buf_val: ParamDef | float | None = float(buf_raw)
        elif isinstance(buf_raw, ParamDef):
            buf_val = buf_raw
        else:
            buf_val = None

        param_items = tuple(eff_peak.node_params.items()) if eff_peak is not None else ()

        scope_seen: set[int] = set()
        lor_list: list[ParamDef] = []
        gauss_list: list[ParamDef] = []
        for n in scope_chain:
            if n is eff_peak or id(n) in scope_seen:
                continue
            scope_seen.add(id(n))
            for p in doc.params.params_by_owner(n):
                if p.keyword == "lor_fwhm":
                    lor_list.append(p)
                elif p.keyword == "gauss_fwhm":
                    gauss_list.append(p)
        if len(lor_list) > 1:
            lor_list.sort(key=lambda p: p.id)
        if len(gauss_list) > 1:
            gauss_list.sort(key=lambda p: p.id)

        xc_a, xc_h = _pdef_flags(doc, x_calc_val)
        cv_a, cv_h = _pdef_flags(doc, conv_val)
        na_a, na_h = _pdef_flags(doc, num_area_val)
        bf_a, bf_h = _pdef_flags(doc, buf_val)
        p_flags = [_pdef_flags(doc, p) for _k, p in param_items]
        l_flags = [_pdef_flags(doc, p) for p in lor_list]
        g_flags = [_pdef_flags(doc, p) for p in gauss_list]

        is_ang = (
            xc_a or cv_a or na_a or bf_a
            or any(a for a, _ in p_flags)
            or any(a for a, _ in l_flags)
            or any(a for a, _ in g_flags)
        )
        is_hkl = (
            xc_h or cv_h or na_h or bf_h
            or any(h for _, h in p_flags)
            or any(h for _, h in l_flags)
            or any(h for _, h in g_flags)
        )

        tmpl = cls(
            kind=kind,
            peak_node=eff_peak,
            phase_node=phase_node,
            xdd_node=xdd_node,
            scope_chain=tuple(scope_chain),
            force_positive_fwhm=force_pos,
            more_accurate_voigt=more_voigt,
            numerical_lor_gauss_conv=num_lg,
            x_calc_raw=x_calc_val,
            conv_raw=conv_val,
            num_area_raw=num_area_val,
            buf_raw=buf_val,
            param_items=param_items,
            lor_pdefs=tuple(lor_list),
            gauss_pdefs=tuple(gauss_list),
            x_calc_angle_dep=xc_a,
            conv_angle_dep=cv_a,
            num_area_angle_dep=na_a,
            buf_angle_dep=bf_a,
            param_angle_dep=tuple(a for a, _ in p_flags),
            lor_angle_dep=tuple(a for a, _ in l_flags),
            gauss_angle_dep=tuple(a for a, _ in g_flags),
            is_angle_dependent=is_ang,
            is_hkl_dependent=is_hkl,
        )
        doc._peak_type_template_cache[cache_key] = tmpl
        return tmpl

    def bind_theta(
        self,
        doc: InpDocument,
        *,
        state: Mapping[str, Any] | None = None,
        lam_a: float | None = None,
        eval_cache: dict[int, float] | None = None,
        default_th_rad: float | None = None,
    ) -> BoundPeakType:
        """Evaluate all angle-independent peak-type terms once for a fixed ``theta``."""
        th_init = float(default_th_rad) if default_th_rad is not None else math.radians(20.0)
        base_state = (
            {k: v for k, v in state.items() if k not in _VOLATILE_ANGLE_KEYS}
            if state is not None
            else {}
        )
        if lam_a is not None:
            base_state.setdefault("Lam", float(lam_a))
        eff_lam = float(lam_a if lam_a is not None else base_state.get("Lam", 1.540596))
        def_scope = self.phase_node or self.xdd_node
        shared_cache = eval_cache if eval_cache is not None else {}

        def _eval_static(p: ParamDef, sc: AstNode | None, pk_step: float | None) -> float:
            return _eval_param_in_scope(
                p,
                doc,
                scope_node=sc,
                state=base_state,
                th_rad=th_init,
                peak_calc_step=pk_step,
                eval_cache=shared_cache,
            )

        static_conv = (
            1.0
            if self.conv_angle_dep
            else (
                _eval_static(self.conv_raw, def_scope, None)
                if isinstance(self.conv_raw, ParamDef)
                else float(self.conv_raw if self.conv_raw is not None else 1.0)
            )
        )
        static_x_calc: float | None = (
            None
            if self.x_calc_angle_dep
            else (
                _eval_static(self.x_calc_raw, def_scope, None)
                if isinstance(self.x_calc_raw, ParamDef)
                else (float(self.x_calc_raw) if self.x_calc_raw is not None else None)
            )
        )
        const_pk_step = (
            (static_x_calc / static_conv)
            if (not self.x_calc_angle_dep and not self.conv_angle_dep and static_x_calc is not None and static_conv > 0.0)
            else None
        )
        static_num_area = (
            False
            if self.num_area_angle_dep
            else (
                (_eval_static(self.num_area_raw, def_scope, const_pk_step) != 0.0)
                if isinstance(self.num_area_raw, ParamDef)
                else bool(self.num_area_raw)
            )
        )
        static_buf: float | None = (
            None
            if self.buf_angle_dep
            else (
                _eval_static(self.buf_raw, def_scope, const_pk_step)
                if isinstance(self.buf_raw, ParamDef)
                else (float(self.buf_raw) if self.buf_raw is not None else None)
            )
        )

        static_params: dict[str, float] = {}
        dyn_params: list[tuple[str, ParamDef]] = []
        for (k, p), is_dep in zip(self.param_items, self.param_angle_dep):
            if is_dep:
                dyn_params.append((k, p))
            else:
                static_params[k] = _eval_static(p, self.peak_node, const_pk_step)

        static_lor_sum = 0.0
        dyn_lor: list[ParamDef] = []
        for p, is_dep in zip(self.lor_pdefs, self.lor_angle_dep):
            if is_dep:
                dyn_lor.append(p)
            else:
                val = _eval_static(p, p.owner_node, const_pk_step)
                if val < 0.0 and not self.force_positive_fwhm:
                    raise ValueError(f"Negative FWHM encountered in lor_fwhm: {val}")
                static_lor_sum += abs(val) if self.force_positive_fwhm else val

        static_gauss_sq = 0.0
        dyn_gauss: list[ParamDef] = []
        for p, is_dep in zip(self.gauss_pdefs, self.gauss_angle_dep):
            if is_dep:
                dyn_gauss.append(p)
            else:
                val = _eval_static(p, p.owner_node, const_pk_step)
                if val < 0.0 and not self.force_positive_fwhm:
                    raise ValueError(f"Negative FWHM encountered in gauss_fwhm: {val}")
                gv = abs(val) if self.force_positive_fwhm else val
                static_gauss_sq += gv * gv

        const_spec: PeakTypeSpec | None = None
        if not self.is_angle_dependent:
            const_spec = PeakTypeSpec(
                kind=self.kind,
                params=static_params,
                lor_fwhm=float(static_lor_sum),
                gauss_fwhm=float(math.sqrt(static_gauss_sq)) if static_gauss_sq > 0.0 else 0.0,
                more_accurate_voigt=self.more_accurate_voigt,
                numerical_lor_gauss_conv=self.numerical_lor_gauss_conv,
                force_positive_fwhm=self.force_positive_fwhm,
                numerical_area=static_num_area,
                peak_buffer_step=static_buf,
                x_calculation_step=static_x_calc,
                convolution_step=static_conv,
            )

        default_pk_calc_step = const_pk_step
        if default_pk_calc_step is None and state is not None and "Peak_Calculation_Step" in state:
            default_pk_calc_step = float(state["Peak_Calculation_Step"])

        return BoundPeakType(
            template=self,
            doc=doc,
            base_state=base_state,
            lam_a=eff_lam,
            eval_cache=shared_cache,
            const_spec=const_spec,
            static_conv_step=static_conv,
            static_x_calc_step=static_x_calc,
            const_pk_calc_step=const_pk_step,
            default_pk_calc_step=default_pk_calc_step,
            static_num_area=static_num_area,
            static_buf_step=static_buf,
            static_params=static_params,
            static_lor_sum=static_lor_sum,
            static_gauss_sq=static_gauss_sq,
            dyn_params=tuple(dyn_params),
            dyn_lor=tuple(dyn_lor),
            dyn_gauss=tuple(dyn_gauss),
        )


class BoundPeakType:
    """Theta-bound ``PeakTypeTemplate`` reusing a single ``EvalContext`` per scope across angles."""

    __slots__ = (
        "template",
        "doc",
        "base_state",
        "lam_a",
        "eval_cache",
        "const_spec",
        "static_conv_step",
        "static_x_calc_step",
        "const_pk_calc_step",
        "default_pk_calc_step",
        "static_num_area",
        "static_buf_step",
        "static_params",
        "static_lor_sum",
        "static_gauss_sq",
        "dyn_params",
        "dyn_lor",
        "dyn_gauss",
        "_ctx_by_scope",
        "_vol_const_cache",
        "_compiled_dyn",
        "_uses_extra_cache",
        "_pb_batch_cache",
        "_pb_dep_cache",
    )

    def __init__(
        self,
        *,
        template: PeakTypeTemplate,
        doc: InpDocument,
        base_state: dict[str, Any],
        lam_a: float,
        eval_cache: dict[int, float],
        const_spec: PeakTypeSpec | None,
        static_conv_step: float,
        static_x_calc_step: float | None,
        const_pk_calc_step: float | None,
        default_pk_calc_step: float | None = None,
        static_num_area: bool,
        static_buf_step: float | None,
        static_params: dict[str, float],
        static_lor_sum: float,
        static_gauss_sq: float,
        dyn_params: tuple[tuple[str, ParamDef], ...],
        dyn_lor: tuple[ParamDef, ...],
        dyn_gauss: tuple[ParamDef, ...],
    ) -> None:
        self.template = template
        self.doc = doc
        self.base_state = base_state
        self.lam_a = lam_a
        self.eval_cache = eval_cache
        self.const_spec = const_spec
        self.static_conv_step = static_conv_step
        self.static_x_calc_step = static_x_calc_step
        self.const_pk_calc_step = const_pk_calc_step
        self.default_pk_calc_step = default_pk_calc_step if default_pk_calc_step is not None else const_pk_calc_step
        self.static_num_area = static_num_area
        self.static_buf_step = static_buf_step
        self.static_params = static_params
        self.static_lor_sum = static_lor_sum
        self.static_gauss_sq = static_gauss_sq
        self.dyn_params = dyn_params
        self.dyn_lor = dyn_lor
        self.dyn_gauss = dyn_gauss
        self._ctx_by_scope: dict[int, EvalContext] = {}
        self._vol_const_cache: dict[int, bool] = {}
        self._compiled_dyn: dict[int, tuple[Any, tuple[tuple[int, str, Any], ...], AstNode | None] | None] = {}
        self._uses_extra_cache: dict[frozenset[str], bool] = {}
        self._pb_batch_cache: dict[
            tuple[Any, ...],
            list[tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, str, tuple[bool, bool, bool, bool]]]],
        ] = {}
        self._pb_dep_cache: tuple[Any, ...] | None = None

    def _get_pb_dep_closure(self) -> tuple[int, bool, tuple[tuple[ParamDef, bool], ...], tuple[str, ...]]:
        doc_ver = getattr(self.doc.params, "_version", 0)
        cached = self._pb_dep_cache
        if cached is not None and cached[0] == doc_ver:
            return cached
        pds: list[ParamDef] = []
        seen_pids: set[int] = set()
        nms: set[str] = set()
        ok = True
        globals_by_name = self.doc.params.globals_by_name
        funcs = self.doc.functions
        volatile_pb = frozenset({
            "Iter", "Cycle", "Cycle_Iter", "T", "r_wp", "r_p", "r_exp", "gof",
            "Get", "Rand", "Val", "Change",
        })
        fallback_sc = self.template.phase_node or self.template.xdd_node
        queue: list[tuple[ParamDef, AstNode | None]] = [(p, self.template.peak_node) for _, p in self.dyn_params]
        queue.extend((p, p.owner_node or fallback_sc) for p in self.dyn_lor)
        queue.extend((p, p.owner_node or fallback_sc) for p in self.dyn_gauss)
        while queue:
            pd, sc = queue.pop()
            if "val_on_continue" in pd.attrs:
                ok = False
                break
            vol, impure = self.doc.collect_pdef_volatile_deps(pd)
            if impure or (vol & volatile_pb):
                ok = False
                break
            if id(pd) not in seen_pids:
                seen_pids.add(id(pd))
                pds.append(pd)
            if pd.name:
                nms.add(pd.name)
            if pd.expr is not None:
                cur_sc = pd.owner_node or pd.scope_node or sc
                for rn in pd.expr.referenced_vars(funcs):
                    if rn in volatile_pb:
                        ok = False
                        break
                    sub = self.doc._lookup_param_in_scope(rn, cur_sc)
                    if sub is None:
                        nms.add(rn)
                    elif id(sub) not in seen_pids:
                        queue.append((sub, cur_sc))
                if not ok:
                    break
        if ok:
            pd_pairs = tuple(
                (pd, (not pd.is_local or pd.name not in globals_by_name))
                for pd in pds
            )
            res = (doc_ver, True, pd_pairs, tuple(sorted(nms)))
        else:
            res = (doc_ver, False, (), ())
        self._pb_dep_cache = res
        return res

    def _pdef_uses_extra_keys(
        self,
        p: ParamDef,
        ks: frozenset[str],
        sc_fb: AstNode | None,
    ) -> bool:
        if p.name in ks:
            return True
        if p.expr is None:
            return False
        funcs = self.doc.functions
        seen: set[tuple[int, str]] = set()
        sc = p.owner_node or p.scope_node or sc_fb
        stack: list[tuple[Any, AstNode | None]] = [(p.expr, sc)]
        while stack:
            ex, cur_sc = stack.pop()
            refs = ex.referenced_vars(funcs)
            if refs & ks:
                return True
            for nm in refs:
                dep = self.doc._lookup_param_in_scope(nm, cur_sc)
                if dep is not None and dep.expr is not None:
                    d_key = (id(dep), nm)
                    if d_key not in seen:
                        seen.add(d_key)
                        d_sc = dep.owner_node or dep.scope_node or cur_sc
                        stack.append((dep.expr, d_sc))
        return False

    def uses_extra_keys(self, extra_keys: Iterable[str]) -> bool:
        """Return True if any dynamic peak-type expression depends on ``extra_keys``."""
        if self.const_spec is not None or not extra_keys:
            return False
        ks = frozenset(extra_keys)
        cached = self._uses_extra_cache.get(ks)
        if cached is not None:
            return cached
        fallback_sc = self.template.phase_node or self.template.xdd_node
        ans = False
        for _, p in self.dyn_params:
            if self._pdef_uses_extra_keys(p, ks, self.template.peak_node):
                ans = True
                break
        if not ans:
            for p in self.dyn_lor:
                if self._pdef_uses_extra_keys(p, ks, fallback_sc):
                    ans = True
                    break
        if not ans:
            for p in self.dyn_gauss:
                if self._pdef_uses_extra_keys(p, ks, fallback_sc):
                    ans = True
                    break
        self._uses_extra_cache[ks] = ans
        return ans

    def eval_no_extra_pdefs_batch(
        self,
        th_rad_arr: np.ndarray,
        extra_keys: Iterable[str],
        *,
        peak_calc_step: float | np.ndarray | None = None,
    ) -> dict[int, np.ndarray]:
        """Pre-evaluate dynamic peak-type ParamDefs independent of ``extra_keys`` on ``th_rad_arr``."""
        from crystra.physics.simulator import eval_expr_vectorized

        ks = frozenset(extra_keys)
        if self.const_spec is not None or not ks:
            return {}
        tmpl = self.template
        if (
            ((tmpl.conv_angle_dep or tmpl.x_calc_angle_dep) and peak_calc_step is None)
            or tmpl.num_area_angle_dep
            or tmpl.buf_angle_dep
            or isinstance(peak_calc_step, np.ndarray)
        ):
            return {}
        th_arr = np.asarray(th_rad_arr, dtype=np.float64)
        n = int(th_arr.size)
        if n == 0:
            return {}
        xo_arr = 2.0 * np.degrees(th_arr)
        s_th = np.sin(th_arr)
        d_arr = (
            np.where(np.abs(s_th) > 1e-12, self.lam_a / (2.0 * np.where(np.abs(s_th) > 1e-12, s_th, 1.0)), 1.5)
            if self.lam_a > 0.0
            else np.full(n, 1.5, dtype=np.float64)
        )
        arr_vars = {"Th": th_arr, "Xo": xo_arr, "2Th": xo_arr, "D_spacing": d_arr}
        sc_res: dict[str, float] = {"Lam": float(self.lam_a)}
        eff_pk_step = peak_calc_step if peak_calc_step is not None else self.const_pk_calc_step
        if eff_pk_step is not None:
            sc_res["Peak_Calculation_Step"] = float(eff_pk_step)
        elif self.default_pk_calc_step is not None:
            sc_res["Peak_Calculation_Step"] = float(self.default_pk_calc_step)

        fallback_sc = tmpl.phase_node or tmpl.xdd_node
        out: dict[int, np.ndarray] = {}
        cands: list[tuple[ParamDef, AstNode | None]] = [(p, tmpl.peak_node) for _, p in self.dyn_params]
        cands.extend((p, p.owner_node or fallback_sc) for p in self.dyn_lor)
        cands.extend((p, p.owner_node or fallback_sc) for p in self.dyn_gauss)
        for p, fb_sc in cands:
            if p.id in out or p.expr is None or p.name in arr_vars:
                continue
            if self._pdef_uses_extra_keys(p, ks, fb_sc):
                continue
            sc = p.owner_node or p.scope_node or fb_sc
            res = eval_expr_vectorized(
                p.expr,
                self.doc,
                scope_node=sc,
                state=self.base_state,
                array_vars=arr_vars,
                scalar_reserved=sc_res,
                eval_cache=self.eval_cache,
            )
            if res is not None:
                out[p.id] = np.asarray(res, dtype=np.float64)
        return out

    def _get_compiled_dyn(
        self,
        p: ParamDef,
        fallback_scope: AstNode | None,
    ) -> tuple[Any, tuple[tuple[int, str, Any], ...], AstNode | None] | None:
        cached = self._compiled_dyn.get(p.id)
        if cached is not None or p.id in self._compiled_dyn:
            return cached
        if p.expr is None:
            self._compiled_dyn[p.id] = None
            return None
        sc = p.owner_node or p.scope_node or fallback_scope
        has_vc = self._vol_const_cache.get(p.id)
        if has_vc is None:
            has_vc = self.doc.expr_has_volatile_constant(p.expr, sc)
            self._vol_const_cache[p.id] = has_vc
        if has_vc:
            self._compiled_dyn[p.id] = None
            return None
        comp = compile_fast_scalar_eval(p.expr, self.doc.functions)
        if comp is None:
            self._compiled_dyn[p.id] = None
            return None
        fn, ext_names = comp
        bindings: list[tuple[int, str, Any]] = []
        for nm in ext_names:
            if nm == "Th":
                bindings.append((0, nm, None))
            elif nm in ("Xo", "2Th"):
                bindings.append((1, nm, None))
            elif nm == "D_spacing":
                bindings.append((2, nm, None))
            elif nm == "Lam":
                bindings.append((3, nm, float(self.lam_a)))
            elif nm == "Peak_Calculation_Step":
                bindings.append((4, nm, None))
            elif nm == "Pi":
                bindings.append((5, nm, math.pi))
            elif nm == "Deg":
                bindings.append((5, nm, math.pi / 180.0))
            elif nm == "Rad":
                bindings.append((5, nm, 180.0 / math.pi))
            elif nm in RESERVED_PARAM_NAMES:
                if nm in self.base_state:
                    bindings.append((6, nm, None))
                else:
                    self._compiled_dyn[p.id] = None
                    return None
            else:
                pdef_dep = self.doc._lookup_param_in_scope(nm, sc)
                if pdef_dep is None:
                    if nm in self.base_state:
                        bindings.append((6, nm, None))
                    else:
                        self._compiled_dyn[p.id] = None
                        return None
                elif pdef_dep.expr is None:
                    bindings.append((7, nm, pdef_dep))
                else:
                    bindings.append((8, nm, pdef_dep))
        res = (fn, tuple(bindings), sc)
        self._compiled_dyn[p.id] = res
        return res

    def _eval_dyn_param(
        self,
        p: ParamDef,
        fallback_scope: AstNode | None,
        th_rad: float,
        xo_deg: float,
        d_spacing: float,
        pk_calc_step: float | None,
        state: Mapping[str, Any] | None,
    ) -> float:
        if (
            state is not None
            and p.name in state
            and (not p.is_local or p.name not in self.doc.params.globals_by_name)
        ):
            return float(state[p.name])
        if (
            p.name in self.base_state
            and (not p.is_local or p.name not in self.doc.params.globals_by_name)
        ):
            return float(self.base_state[p.name])
        if p.expr is None:
            return float(p.initial_value)
        if state is not None and type(p.expr).__name__ == "VarNode":
            vname = p.expr.name
            if (
                vname in state
                and vname not in ("Th", "Xo", "2Th", "D_spacing", "Lam", "Peak_Calculation_Step", "Iter", "Cycle", "Cycle_Iter", "Rs", "Rp")
                and len(self.doc.params.by_name.get(vname, ())) <= 1
            ):
                return float(state[vname])

        comp = self._get_compiled_dyn(p, fallback_scope)
        if comp is not None:
            fn, bindings, comp_sc = comp
            ext_vals: list[float] = []
            globals_by_name = self.doc.params.globals_by_name
            base_state = self.base_state
            ok_fast = True
            for kind_b, nm_b, aux_b in bindings:
                if kind_b == 0:
                    ext_vals.append(th_rad)
                elif kind_b == 1:
                    ext_vals.append(xo_deg)
                elif kind_b == 2:
                    ext_vals.append(d_spacing)
                elif kind_b == 3:
                    ext_vals.append(aux_b)
                elif kind_b == 4:
                    pks_v = pk_calc_step if pk_calc_step is not None else self.default_pk_calc_step
                    if pks_v is None:
                        ok_fast = False
                        break
                    ext_vals.append(float(pks_v))
                elif kind_b == 5:
                    ext_vals.append(aux_b)
                elif kind_b == 6:
                    if state is not None and nm_b in state:
                        ext_vals.append(float(state[nm_b]))
                    elif nm_b in base_state:
                        ext_vals.append(float(base_state[nm_b]))
                    else:
                        ok_fast = False
                        break
                elif kind_b == 7:
                    if state is not None and nm_b in state and (not aux_b.is_local or nm_b not in globals_by_name):
                        ext_vals.append(float(state[nm_b]))
                    elif nm_b in base_state and (not aux_b.is_local or nm_b not in globals_by_name):
                        ext_vals.append(float(base_state[nm_b]))
                    else:
                        ext_vals.append(float(aux_b.initial_value))
                else:
                    ext_vals.append(
                        self._eval_dyn_param(aux_b, comp_sc, th_rad, xo_deg, d_spacing, pk_calc_step, state)
                    )
            if ok_fast:
                try:
                    val_f = float(fn(ext_vals))
                    if math.isfinite(val_f):
                        return val_f
                except Exception:
                    pass

        sc = p.owner_node or p.scope_node or fallback_scope
        sc_id = id(sc) if sc is not None else 0
        if state is not None:
            st_map = getattr(self.doc, "_pt_state_ctx_box", None)
            if st_map is None:
                st_map = {}
                setattr(self.doc, "_pt_state_ctx_box", st_map)
            entry = st_map.get(sc_id)
            if entry is None:
                st_box: dict[Any, Any] = {"__np_state_box__": 1}
                st_box.update(state)
                sc_cache: dict[int, float] = {}
                ctx = self.doc.make_eval_context(
                    scope_node=sc,
                    state=st_box,
                    eval_cache=sc_cache,
                    shared_eval_cache=True,
                )
                entry = (ctx, st_box, sc_cache)
                st_map[sc_id] = entry
            else:
                ctx, st_box, sc_cache = entry
                st_box.clear()
                st_box.update(state)
                sc_cache.clear()
            ctx.reserved["Th"] = th_rad
            ctx.reserved["Xo"] = xo_deg
            ctx.reserved["2Th"] = xo_deg
            ctx.reserved["D_spacing"] = d_spacing
            ctx.reserved["Lam"] = self.lam_a
            if pk_calc_step is not None:
                ctx.reserved["Peak_Calculation_Step"] = pk_calc_step
            elif self.default_pk_calc_step is not None:
                ctx.reserved["Peak_Calculation_Step"] = self.default_pk_calc_step
            else:
                ctx.reserved.pop("Peak_Calculation_Step", None)
            has_vc = self._vol_const_cache.get(p.id)
            if has_vc is None:
                has_vc = self.doc.expr_has_volatile_constant(p.expr, sc)
                self._vol_const_cache[p.id] = has_vc
            if has_vc:
                ctx.constants_cache = {}
            return float(p.expr.eval_float(ctx))

        ctx = self._ctx_by_scope.get(sc_id)
        if ctx is None:
            ctx = self.doc.make_eval_context(
                scope_node=sc,
                state=self.base_state,
                eval_cache=self.eval_cache,
                shared_eval_cache=True,
            )
            self._ctx_by_scope[sc_id] = ctx
        ctx.reserved["Th"] = th_rad
        ctx.reserved["Xo"] = xo_deg
        ctx.reserved["2Th"] = xo_deg
        ctx.reserved["D_spacing"] = d_spacing
        ctx.reserved["Lam"] = self.lam_a
        if pk_calc_step is not None:
            ctx.reserved["Peak_Calculation_Step"] = pk_calc_step
        elif self.default_pk_calc_step is not None:
            ctx.reserved["Peak_Calculation_Step"] = self.default_pk_calc_step
        else:
            ctx.reserved.pop("Peak_Calculation_Step", None)
        has_vc = self._vol_const_cache.get(p.id)
        if has_vc is None:
            has_vc = self.doc.expr_has_volatile_constant(p.expr, sc)
            self._vol_const_cache[p.id] = has_vc
        if has_vc:
            ctx.constants_cache = {}
        return float(p.expr.eval_float(ctx))

    def eval_at(
        self,
        th_rad: float,
        *,
        peak_calc_step: float | None = None,
        d_spacing: float | None = None,
        state: Mapping[str, Any] | None = None,
    ) -> PeakTypeSpec:
        if self.const_spec is not None and state is None:
            return self.const_spec
        th_f = float(th_rad)
        xo_deg = 2.0 * math.degrees(th_f)
        if d_spacing is not None:
            d_val = float(d_spacing)
        else:
            s_th = math.sin(th_f)
            d_val = (self.lam_a / (2.0 * s_th)) if (self.lam_a > 0.0 and abs(s_th) > 1e-12) else 1.5
        tmpl = self.template
        def_scope = tmpl.phase_node or tmpl.xdd_node

        conv_step = (
            self._eval_dyn_param(tmpl.conv_raw, def_scope, th_f, xo_deg, d_val, peak_calc_step, state)
            if tmpl.conv_angle_dep and isinstance(tmpl.conv_raw, ParamDef)
            else self.static_conv_step
        )
        x_calc_step = (
            self._eval_dyn_param(tmpl.x_calc_raw, def_scope, th_f, xo_deg, d_val, peak_calc_step, state)
            if tmpl.x_calc_angle_dep and isinstance(tmpl.x_calc_raw, ParamDef)
            else self.static_x_calc_step
        )
        eff_pk_step = peak_calc_step
        if eff_pk_step is None:
            eff_pk_step = (
                (x_calc_step / conv_step)
                if (x_calc_step is not None and conv_step > 0.0)
                else self.const_pk_calc_step
            )

        num_area = (
            (self._eval_dyn_param(tmpl.num_area_raw, def_scope, th_f, xo_deg, d_val, eff_pk_step, state) != 0.0)
            if tmpl.num_area_angle_dep and isinstance(tmpl.num_area_raw, ParamDef)
            else self.static_num_area
        )
        buf_step = (
            self._eval_dyn_param(tmpl.buf_raw, def_scope, th_f, xo_deg, d_val, eff_pk_step, state)
            if tmpl.buf_angle_dep and isinstance(tmpl.buf_raw, ParamDef)
            else self.static_buf_step
        )

        if self.dyn_params:
            params = dict(self.static_params)
            for k, p in self.dyn_params:
                params[k] = self._eval_dyn_param(p, tmpl.peak_node, th_f, xo_deg, d_val, eff_pk_step, state)
        else:
            params = self.static_params

        lor_total = self.static_lor_sum
        force_pos = tmpl.force_positive_fwhm
        for p in self.dyn_lor:
            val = self._eval_dyn_param(p, p.owner_node, th_f, xo_deg, d_val, eff_pk_step, state)
            if val < 0.0 and not force_pos:
                raise ValueError(f"Negative FWHM encountered in lor_fwhm: {val}")
            lor_total += abs(val) if force_pos else val

        gauss_sq = self.static_gauss_sq
        for p in self.dyn_gauss:
            val = self._eval_dyn_param(p, p.owner_node, th_f, xo_deg, d_val, eff_pk_step, state)
            if val < 0.0 and not force_pos:
                raise ValueError(f"Negative FWHM encountered in gauss_fwhm: {val}")
            gv = abs(val) if force_pos else val
            gauss_sq += gv * gv

        return PeakTypeSpec(
            kind=tmpl.kind,
            params=params,
            lor_fwhm=float(lor_total),
            gauss_fwhm=float(math.sqrt(gauss_sq)) if gauss_sq > 0.0 else 0.0,
            more_accurate_voigt=tmpl.more_accurate_voigt,
            numerical_lor_gauss_conv=tmpl.numerical_lor_gauss_conv,
            force_positive_fwhm=force_pos,
            numerical_area=num_area,
            peak_buffer_step=buf_step,
            x_calculation_step=x_calc_step,
            convolution_step=conv_step,
        )

    def eval_batch(
        self,
        th_rad_arr: np.ndarray,
        *,
        peak_calc_step: float | np.ndarray | None = None,
        d_spacing_arr: np.ndarray | None = None,
        state: Mapping[str, Any] | None = None,
        extra_array_vars: Mapping[str, np.ndarray] | None = None,
        pre_pdef_grid: tuple[np.ndarray, Mapping[int, np.ndarray]] | None = None,
        reuse_pt_params: np.ndarray | None = None,
        reuse_pt_lor: np.ndarray | None = None,
        reuse_pt_gauss: np.ndarray | None = None,
        dyn_param_keys: frozenset[str] | None = None,
        state_override: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, tuple[bool, bool, bool, bool]] | None:
        """Vectorized batch evaluation returning ``(pt_params, pt_lor, pt_gauss, kind, flags)``."""
        from crystra.physics._native_bridge import pack_peak_type_params
        from crystra.physics.simulator import eval_expr_vectorized

        th_arr = np.asarray(th_rad_arr, dtype=np.float64)
        n = int(th_arr.size)
        if n == 0:
            return None
        tmpl = self.template
        flags = (
            bool(tmpl.force_positive_fwhm),
            bool(tmpl.more_accurate_voigt),
            bool(tmpl.numerical_lor_gauss_conv),
            bool(self.static_num_area),
        )
        if self.const_spec is not None and state is None:
            p0 = pack_peak_type_params(self.const_spec)
            pt_params = np.broadcast_to(np.array(p0, dtype=np.float64), (n, 4)).copy()
            pt_lor = np.full(n, float(self.const_spec.lor_fwhm), dtype=np.float64)
            pt_gauss = np.full(n, float(self.const_spec.gauss_fwhm), dtype=np.float64)
            return pt_params, pt_lor, pt_gauss, tmpl.kind, flags

        if (
            ((tmpl.conv_angle_dep or tmpl.x_calc_angle_dep) and peak_calc_step is None)
            or tmpl.num_area_angle_dep
            or tmpl.buf_angle_dep
            or state is not None
        ):
            return None

        _can_cache_pb = (
            d_spacing_arr is None
            and extra_array_vars is None
            and not isinstance(peak_calc_step, np.ndarray)
        )
        if (
            reuse_pt_params is not None
            and dyn_param_keys is None
            and reuse_pt_lor is not None
            and reuse_pt_gauss is not None
        ):
            return reuse_pt_params, reuse_pt_lor, reuse_pt_gauss, tmpl.kind, flags

        _partial_reuse = (
            reuse_pt_params is not None
            or reuse_pt_lor is not None
            or reuse_pt_gauss is not None
            or state_override is not None
        )
        _pb_cache_key: tuple[Any, ...] | None = None
        if _can_cache_pb and not _partial_reuse:
            _pb_cl = self._get_pb_dep_closure()
            if _pb_cl[1]:
                _st_pb = self.base_state
                _pb_pdef_vals = tuple(
                    float(_st_pb[_pd.id]) if _pd.id in _st_pb
                    else (
                        float(_st_pb[_pd.name]) if (_allow_nm and _pd.name in _st_pb)
                        else (float(_pd.initial_value) if _pd.expr is None else None)
                    )
                    for _pd, _allow_nm in _pb_cl[2]
                )
                _pb_st_vals = tuple((_nm, _st_pb[_nm]) for _nm in _pb_cl[3] if _nm in _st_pb)
                _pb_cache_key = (
                    None if peak_calc_step is None else float(peak_calc_step),
                    n,
                    _pb_cl[0],
                    float(self.lam_a),
                    _pb_pdef_vals,
                    _pb_st_vals,
                )
                _bucket = self._pb_batch_cache.get(_pb_cache_key)
                if _bucket is not None:
                    for _c_th, _c_out in _bucket:
                        if np.array_equal(_c_th, th_arr):
                            return (
                                _c_out[0].copy(),
                                _c_out[1].copy(),
                                _c_out[2].copy(),
                                _c_out[3],
                                _c_out[4],
                            )

        xo_arr = 2.0 * np.degrees(th_arr)
        if d_spacing_arr is not None:
            d_arr = np.asarray(d_spacing_arr, dtype=np.float64)
        else:
            s_th = np.sin(th_arr)
            d_arr = np.where(np.abs(s_th) > 1e-12, self.lam_a / (2.0 * np.where(np.abs(s_th) > 1e-12, s_th, 1.0)), 1.5) if self.lam_a > 0.0 else np.full(n, 1.5, dtype=np.float64)

        arr_vars = {"Th": th_arr, "Xo": xo_arr, "2Th": xo_arr, "D_spacing": d_arr}
        if extra_array_vars:
            for ek, ev in extra_array_vars.items():
                arr_vars[ek] = np.asarray(ev, dtype=np.float64)
        sc_res: dict[str, float] = {"Lam": float(self.lam_a)}
        if isinstance(peak_calc_step, np.ndarray):
            arr_vars["Peak_Calculation_Step"] = np.asarray(peak_calc_step, dtype=np.float64)
        else:
            eff_pk_step = peak_calc_step if peak_calc_step is not None else self.const_pk_calc_step
            if eff_pk_step is not None:
                sc_res["Peak_Calculation_Step"] = float(eff_pk_step)
            elif self.default_pk_calc_step is not None:
                sc_res["Peak_Calculation_Step"] = float(self.default_pk_calc_step)

        _eval_st = state_override if state_override is not None else self.base_state

        def _eval_vec_pdef(p: ParamDef, fallback_sc: AstNode | None) -> np.ndarray | None:
            if pre_pdef_grid is not None and p.id in pre_pdef_grid[1]:
                return pre_pdef_grid[1][p.id][pre_pdef_grid[0]]
            if p.name in arr_vars:
                return arr_vars[p.name]
            if p.id in _eval_st:
                return np.full(n, float(_eval_st[p.id]), dtype=np.float64)
            if (
                p.name in _eval_st
                and (not p.is_local or p.name not in self.doc.params.globals_by_name)
            ):
                return np.full(n, float(_eval_st[p.name]), dtype=np.float64)
            if p.expr is None:
                return np.full(n, float(p.initial_value), dtype=np.float64)
            sc = p.owner_node or p.scope_node or fallback_sc
            res = eval_expr_vectorized(
                p.expr,
                self.doc,
                scope_node=sc,
                state=_eval_st,
                array_vars=arr_vars,
                scalar_reserved=sc_res,
                eval_cache=(None if state_override is not None else self.eval_cache),
            )
            if res is None:
                return None
            return np.asarray(res, dtype=np.float64)

        # Evaluate dynamic peak_type params
        kind = tmpl.kind
        if reuse_pt_params is not None and dyn_param_keys is None:
            pt_params = reuse_pt_params
        else:
            dyn_p_vecs: dict[str, np.ndarray] = {}
            for k, p in self.dyn_params:
                if dyn_param_keys is not None and k not in dyn_param_keys:
                    continue
                v = _eval_vec_pdef(p, tmpl.peak_node)
                if v is None:
                    return None
                dyn_p_vecs[k] = v

            if reuse_pt_params is not None and dyn_param_keys is not None:
                pt_params = reuse_pt_params.copy()
                if kind == "pv":
                    if "pv_fwhm" in dyn_p_vecs:
                        pt_params[:, 0] = dyn_p_vecs["pv_fwhm"]
                    elif "pv_fwhm" in dyn_param_keys and "pv_fwhm" in self.static_params:
                        pt_params[:, 0] = float(self.static_params["pv_fwhm"])
                    if "pv_lor" in dyn_p_vecs:
                        pt_params[:, 1] = dyn_p_vecs["pv_lor"]
                    elif "pv_lor" in dyn_param_keys and "pv_lor" in self.static_params:
                        pt_params[:, 1] = float(self.static_params["pv_lor"])
                elif kind == "spv":
                    for ci, key_s in enumerate(("spv_h1", "spv_h2", "spv_l1", "spv_l2")):
                        if key_s in dyn_p_vecs:
                            pt_params[:, ci] = dyn_p_vecs[key_s]
                        elif key_s in dyn_param_keys and key_s in self.static_params:
                            pt_params[:, ci] = float(self.static_params[key_s])
                elif kind == "pvii":
                    if "h" in dyn_p_vecs or "m" in dyn_p_vecs or (
                        ("h" in dyn_param_keys and "h" in self.static_params)
                        or ("m" in dyn_param_keys and "m" in self.static_params)
                    ):
                        if "h" in dyn_p_vecs:
                            pt_params[:, 0] = dyn_p_vecs["h"]
                            pt_params[:, 1] = dyn_p_vecs["h"]
                        elif "h" in dyn_param_keys and "h" in self.static_params:
                            _hv_s = float(self.static_params["h"])
                            pt_params[:, 0] = _hv_s
                            pt_params[:, 1] = _hv_s
                        if "m" in dyn_p_vecs:
                            pt_params[:, 2] = dyn_p_vecs["m"]
                            pt_params[:, 3] = dyn_p_vecs["m"]
                        elif "m" in dyn_param_keys and "m" in self.static_params:
                            _mv_s = float(self.static_params["m"])
                            pt_params[:, 2] = _mv_s
                            pt_params[:, 3] = _mv_s
                    else:
                        for ci, key_s in enumerate(("h1", "h2", "m1", "m2")):
                            if key_s in dyn_p_vecs:
                                pt_params[:, ci] = dyn_p_vecs[key_s]
                            elif key_s in dyn_param_keys and key_s in self.static_params:
                                pt_params[:, ci] = float(self.static_params[key_s])
                elif kind == "spvii":
                    for ci, key_s in enumerate(("h1", "h2", "m1", "m2")):
                        if key_s in dyn_p_vecs:
                            pt_params[:, ci] = dyn_p_vecs[key_s]
                        elif key_s in dyn_param_keys and key_s in self.static_params:
                            pt_params[:, ci] = float(self.static_params[key_s])
                elif kind != "fp":
                    return None
            else:
                pt_params = np.zeros((n, 4), dtype=np.float64)
                if kind == "fp":
                    pass
                elif kind == "pv":
                    pt_params[:, 0] = dyn_p_vecs["pv_fwhm"] if "pv_fwhm" in dyn_p_vecs else float(self.static_params.get("pv_fwhm", 0.0))
                    pt_params[:, 1] = dyn_p_vecs["pv_lor"] if "pv_lor" in dyn_p_vecs else float(self.static_params.get("pv_lor", 0.0))
                elif kind == "spv":
                    for ci, key_s in enumerate(("spv_h1", "spv_h2", "spv_l1", "spv_l2")):
                        pt_params[:, ci] = dyn_p_vecs[key_s] if key_s in dyn_p_vecs else float(self.static_params.get(key_s, 0.0))
                elif kind == "pvii":
                    if "h" in dyn_p_vecs or "m" in dyn_p_vecs or "h" in self.static_params or "m" in self.static_params:
                        hv = dyn_p_vecs["h"] if "h" in dyn_p_vecs else float(self.static_params.get("h", 0.0))
                        mv = dyn_p_vecs["m"] if "m" in dyn_p_vecs else float(self.static_params.get("m", 0.0))
                        pt_params[:, 0] = hv
                        pt_params[:, 1] = hv
                        pt_params[:, 2] = mv
                        pt_params[:, 3] = mv
                    else:
                        for ci, key_s in enumerate(("h1", "h2", "m1", "m2")):
                            pt_params[:, ci] = dyn_p_vecs[key_s] if key_s in dyn_p_vecs else float(self.static_params.get(key_s, 0.0))
                elif kind == "spvii":
                    for ci, key_s in enumerate(("h1", "h2", "m1", "m2")):
                        pt_params[:, ci] = dyn_p_vecs[key_s] if key_s in dyn_p_vecs else float(self.static_params.get(key_s, 0.0))
                else:
                    return None

        force_pos = tmpl.force_positive_fwhm
        if reuse_pt_lor is not None:
            pt_lor = reuse_pt_lor
        else:
            pt_lor = np.full(n, float(self.static_lor_sum), dtype=np.float64)
            for p in self.dyn_lor:
                v = _eval_vec_pdef(p, p.owner_node)
                if v is None:
                    return None
                if not force_pos and np.any(v < 0.0):
                    raise ValueError(f"Negative FWHM encountered in lor_fwhm: {float(v[v < 0.0][0])}")
                pt_lor += np.abs(v) if force_pos else v

        if reuse_pt_gauss is not None:
            pt_gauss = reuse_pt_gauss
        else:
            gauss_sq = np.full(n, float(self.static_gauss_sq), dtype=np.float64)
            for p in self.dyn_gauss:
                v = _eval_vec_pdef(p, p.owner_node)
                if v is None:
                    return None
                if not force_pos and np.any(v < 0.0):
                    raise ValueError(f"Negative FWHM encountered in gauss_fwhm: {float(v[v < 0.0][0])}")
                gv = np.abs(v) if force_pos else v
                gauss_sq += gv * gv
            pt_gauss = np.where(gauss_sq > 0.0, np.sqrt(np.maximum(gauss_sq, 0.0)), 0.0)
        if _pb_cache_key is not None:
            _bucket = self._pb_batch_cache.setdefault(_pb_cache_key, [])
            if len(_bucket) < 8:
                _bucket.append(
                    (
                        th_arr.copy(),
                        (pt_params.copy(), pt_lor.copy(), pt_gauss.copy(), kind, flags),
                    )
                )
        return pt_params, pt_lor, pt_gauss, kind, flags


@dataclass(frozen=True)
class PeakTypeSpec:
    """Unified specification and evaluator for TOPAS ``peak_type`` models."""

    kind: Literal["fp", "pv", "spv", "pvii", "spvii"] = "fp"
    params: dict[str, float] = field(default_factory=dict)
    lor_fwhm: float = 0.0
    gauss_fwhm: float = 0.0
    more_accurate_voigt: bool = False
    numerical_lor_gauss_conv: bool = False
    force_positive_fwhm: bool = False
    numerical_area: bool = False
    peak_buffer_step: float | None = None
    x_calculation_step: float | None = None
    convolution_step: float = 1.0

    def effective_x_calculation_step(self, observed_dx: float | None = None) -> float | None:
        return self.x_calculation_step if self.x_calculation_step is not None else observed_dx

    def effective_peak_calculation_step(self, observed_dx: float | None = None) -> float | None:
        dx = self.effective_x_calculation_step(observed_dx)
        if dx is None:
            return None
        cstep = self.convolution_step if self.convolution_step > 0.0 else 1.0
        return dx / cstep

    def effective_peak_buffer_step(self, observed_dx: float | None = None) -> float | None:
        if self.peak_buffer_step is not None:
            return self.peak_buffer_step
        pk_step = self.effective_peak_calculation_step(observed_dx)
        return 500.0 * pk_step if pk_step is not None else None

    @classmethod
    def from_ast(
        cls,
        peak_node: PeakTypeNode | None,
        doc: InpDocument,
        *,
        phase_node: AstNode | None = None,
        xdd_node: AstNode | None = None,
        th_rad: float | None = None,
        state: dict[str, Any] | None = None,
        eval_cache: dict[int, float] | None = None,
    ) -> PeakTypeSpec:
        th_val = float(th_rad) if th_rad is not None else math.radians(20.0)
        tmpl = PeakTypeTemplate.compile(
            peak_node, doc, phase_node=phase_node, xdd_node=xdd_node
        )
        def_scope = phase_node or xdd_node

        conv_step = (
            _eval_param_in_scope(tmpl.conv_raw, doc, scope_node=def_scope, state=state, th_rad=th_val, peak_calc_step=None, eval_cache=eval_cache)
            if isinstance(tmpl.conv_raw, ParamDef)
            else float(tmpl.conv_raw if tmpl.conv_raw is not None else 1.0)
        )
        x_calc_step = (
            _eval_param_in_scope(tmpl.x_calc_raw, doc, scope_node=def_scope, state=state, th_rad=th_val, peak_calc_step=None, eval_cache=eval_cache)
            if isinstance(tmpl.x_calc_raw, ParamDef)
            else (float(tmpl.x_calc_raw) if tmpl.x_calc_raw is not None else None)
        )
        pk_calc_step = (x_calc_step / conv_step) if (x_calc_step is not None and conv_step > 0.0) else None

        num_area = (
            (_eval_param_in_scope(tmpl.num_area_raw, doc, scope_node=def_scope, state=state, th_rad=th_val, peak_calc_step=pk_calc_step, eval_cache=eval_cache) != 0.0)
            if isinstance(tmpl.num_area_raw, ParamDef)
            else bool(tmpl.num_area_raw)
        )
        pk_buf_step: float | None = (
            _eval_param_in_scope(tmpl.buf_raw, doc, scope_node=def_scope, state=state, th_rad=th_val, peak_calc_step=pk_calc_step, eval_cache=eval_cache)
            if isinstance(tmpl.buf_raw, ParamDef)
            else (float(tmpl.buf_raw) if tmpl.buf_raw is not None else None)
        )

        params: dict[str, float] = {}
        for k, p in tmpl.param_items:
            params[k] = _eval_param_in_scope(
                p, doc, scope_node=tmpl.peak_node, state=state, th_rad=th_val, peak_calc_step=pk_calc_step, eval_cache=eval_cache
            )

        force_pos = tmpl.force_positive_fwhm
        lor_total = 0.0
        for p in tmpl.lor_pdefs:
            val = _eval_param_in_scope(
                p, doc, scope_node=p.owner_node, state=state, th_rad=th_val, peak_calc_step=pk_calc_step, eval_cache=eval_cache
            )
            if val < 0.0 and not force_pos:
                raise ValueError(f"Negative FWHM encountered in lor_fwhm: {val}")
            lor_total += abs(val) if force_pos else val

        gauss_vals: list[float] = []
        for p in tmpl.gauss_pdefs:
            val = _eval_param_in_scope(
                p, doc, scope_node=p.owner_node, state=state, th_rad=th_val, peak_calc_step=pk_calc_step, eval_cache=eval_cache
            )
            if val < 0.0 and not force_pos:
                raise ValueError(f"Negative FWHM encountered in gauss_fwhm: {val}")
            gauss_vals.append(abs(val) if force_pos else val)

        gauss_total = float(math.hypot(*gauss_vals)) if gauss_vals else 0.0

        return cls(
            kind=tmpl.kind,
            params=params,
            lor_fwhm=float(lor_total),
            gauss_fwhm=gauss_total,
            more_accurate_voigt=tmpl.more_accurate_voigt,
            numerical_lor_gauss_conv=tmpl.numerical_lor_gauss_conv,
            force_positive_fwhm=force_pos,
            numerical_area=num_area,
            peak_buffer_step=pk_buf_step,
            x_calculation_step=x_calc_step,
            convolution_step=conv_step,
        )

    def _require_param(self, key: str) -> float:
        if key not in self.params:
            raise ValueError(f"peak_type {self.kind!r} requires parameter {key!r}")
        return float(self.params[key])

    def evaluate(
        self,
        x: np.ndarray,
        x0: float,
        *,
        comp_lor_fwhm: float = 0.0,
        comp_gauss_fwhm: float = 0.0,
        lh_ratio: float = 1.0,
    ) -> np.ndarray:
        """Evaluate the unit-area peak profile centered at ``x0``.

        Notes
        -----
        - ``fp`` and ``pv`` combine ``lor_fwhm`` / ``gauss_fwhm`` analytically.
        - For ``spv``, ``spvii``, and ``pvii``, ``lor_fwhm`` and ``gauss_fwhm`` are
          applied externally by the M3.2 numerical convolution pipeline (``fpa_conv``)
          and are not convolved inside this analytical evaluator.
        """
        x_arr = x if (isinstance(x, np.ndarray) and x.dtype == np.float64) else np.asarray(x, dtype=np.float64)
        lor_conv = self.lor_fwhm
        gauss_conv = self.gauss_fwhm
        if self.force_positive_fwhm:
            lor_conv = abs(lor_conv)
            gauss_conv = abs(gauss_conv)
        elif lor_conv < 0.0 or gauss_conv < 0.0:
            raise ValueError(f"Negative FWHM encountered: lor_fwhm={lor_conv}, gauss_fwhm={gauss_conv}")

        if self.kind == "fp":
            l_tot = float(comp_lor_fwhm) + lor_conv
            g_tot = math.hypot(float(comp_gauss_fwhm), gauss_conv)
            return voigt_profile(
                x_arr,
                x0,
                g_tot,
                l_tot,
                more_accurate_voigt=self.more_accurate_voigt,
                numerical_lor_gauss_conv=self.numerical_lor_gauss_conv,
                force_positive_fwhm=self.force_positive_fwhm,
                numerical_area=self.numerical_area,
            )

        if self.kind == "pv":
            pv_fwhm_raw = self._require_param("pv_fwhm") * float(lh_ratio)
            allow_zero_pv = (lor_conv + gauss_conv) > 0.0
            h_base = _validate_width(
                pv_fwhm_raw,
                "pv_fwhm",
                force_positive_fwhm=self.force_positive_fwhm and not allow_zero_pv,
                allow_zero=allow_zero_pv,
            )
            eta = float(np.clip(self._require_param("pv_lor"), 0.0, 1.0))
            if lor_conv == 0.0 and gauss_conv == 0.0:
                return pv_profile(
                    x_arr,
                    x0,
                    h_base,
                    eta,
                    force_positive_fwhm=self.force_positive_fwhm,
                    numerical_area=self.numerical_area,
                )
            # Analytical convolution of PV with lor_fwhm and gauss_fwhm
            y = np.zeros_like(x_arr, dtype=float)
            if eta > 0.0:
                y += eta * voigt_profile(
                    x_arr,
                    x0,
                    gauss_conv,
                    h_base + lor_conv,
                    more_accurate_voigt=self.more_accurate_voigt,
                    numerical_lor_gauss_conv=self.numerical_lor_gauss_conv,
                    force_positive_fwhm=self.force_positive_fwhm,
                    numerical_area=False,
                )
            if eta < 1.0:
                y += (1.0 - eta) * voigt_profile(
                    x_arr,
                    x0,
                    math.hypot(h_base, gauss_conv),
                    lor_conv,
                    more_accurate_voigt=self.more_accurate_voigt,
                    numerical_lor_gauss_conv=self.numerical_lor_gauss_conv,
                    force_positive_fwhm=self.force_positive_fwhm,
                    numerical_area=False,
                )
            return _normalize_numerical_area(x_arr, y) if self.numerical_area else y

        if self.kind == "spv":
            return spv_profile(
                x_arr,
                x0,
                self._require_param("spv_h1") * float(lh_ratio),
                self._require_param("spv_h2") * float(lh_ratio),
                self._require_param("spv_l1"),
                self._require_param("spv_l2"),
                force_positive_fwhm=self.force_positive_fwhm,
                numerical_area=self.numerical_area,
            )

        if self.kind == "spvii":
            return spvii_profile(
                x_arr,
                x0,
                self._require_param("h1") * float(lh_ratio),
                self._require_param("h2") * float(lh_ratio),
                self._require_param("m1"),
                self._require_param("m2"),
                force_positive_fwhm=self.force_positive_fwhm,
                numerical_area=self.numerical_area,
            )

        if self.kind == "pvii":
            if "h" in self.params or "m" in self.params:
                return pvii_profile(
                    x_arr,
                    x0,
                    self._require_param("h") * float(lh_ratio),
                    self._require_param("m"),
                    force_positive_fwhm=self.force_positive_fwhm,
                    numerical_area=self.numerical_area,
                )
            return spvii_profile(
                x_arr,
                x0,
                self._require_param("h1") * float(lh_ratio),
                self._require_param("h2") * float(lh_ratio),
                self._require_param("m1"),
                self._require_param("m2"),
                force_positive_fwhm=self.force_positive_fwhm,
                numerical_area=self.numerical_area,
            )

        raise ValueError(f"Unsupported peak_type {self.kind!r}")


__all__ = [
    "PeakTypeSpec",
    "gaussian_profile",
    "lorentzian_profile",
    "pv_lor_from_gl",
    "pv_peak_type_params",
    "pv_profile",
    "pvii_peak_type_params",
    "pvii_profile",
    "spv_profile",
    "spvii_profile",
    "tchz_pv_params",
    "uvw_fwhm",
    "voigt_fwhm_gl",
    "voigt_integral_breadth_gl",
    "voigt_profile",
]
