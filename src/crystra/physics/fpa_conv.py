"""Fundamental-parameters and numerical diffraction peak convolutions, RPN stack, and PeakBuffer."""

from __future__ import annotations

import bisect
from collections import OrderedDict
import functools
import math
from dataclasses import dataclass, field, replace as _dc_replace
from typing import Any, Callable, Literal, Mapping, Sequence, Union

import numpy as np

from crystra.inp.ast_nodes import (
    AstNode,
    BinaryOpNode,
    CallNode,
    ConvNode,
    FitObjNode,
    InpDocument,
    LamNode,
    ParamDef,
    PeakTypeNode,
    UnaryOpNode,
    XddNode,
)
from crystra.inp.expr import (
    ConstantNode,
    EvalContext,
    ExprEvalError,
    ExprNode,
    LiteralNode,
    ScopedExprNode,
    VarNode,
)
from crystra.inp.lexer import Token, TokenKind, tokenize_inp
from crystra.physics.peak_types import (
    _VOIGT_TABLE_FETA,
    _VOIGT_TABLE_FH,
    BoundPeakType,
    PeakTypeSpec,
    PeakTypeTemplate,
    pv_profile,
)

_DEFAULT_RS_MM = 217.5
_DEFAULT_LAM_A = 1.540596
_LN_0001 = math.log(0.001)  # -ln(1000)
_TWO_SQRT_2LN2 = 2.0 * math.sqrt(2.0 * math.log(2.0))
_SQRT_2 = math.sqrt(2.0)

_RPN_FLAG_KEYWORDS = frozenset(
    {
        "push_peak",
        "bring_2nd_peak_to_top",
        "add_pop_1st_2nd_peak",
    }
)
_CONV_PARAM_KEYWORDS = frozenset(
    {
        "circles_conv",
        "hat",
        "num_hats",
        "one_on_x_conv",
        "exp_conv_const",
        "exp_limit",
        "capillary_diameter_mm",
        "capillary_u_cm_inv",
        "lpsd_th2_angular_range_degrees",
        "lpsd_equitorial_divergence_degrees",
        "lpsd_equitorial_sample_length_mm",
        "lpsd_beam_spill_correct_intensity",
        "gauss_fwhm",
        "lor_fwhm",
        "numerical_lor_ymin_on_ymax",
        "scale_top_peak",
        "set_top_peak_area",
        "aberration_range_change_allowed",
    }
)


# ---------------------------------------------------------------------------
# Numba-accelerated inner kernels (lazily compiled on first invocation)
# ---------------------------------------------------------------------------


def _direct_convolve_1d_numpy(y: np.ndarray, w: np.ndarray, origin_idx: int) -> np.ndarray:
    n = y.shape[0]
    m = w.shape[0]
    if n == 0 or m == 0:
        return np.zeros(n, dtype=np.float64)
    full = np.convolve(y, w, mode="full")
    start = int(origin_idx)
    if 0 <= start and start + n <= full.shape[0]:
        return np.ascontiguousarray(full[start : start + n], dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    src_lo = max(0, start)
    src_hi = min(full.shape[0], start + n)
    if src_hi > src_lo:
        out[src_lo - start : src_hi - start] = full[src_lo:src_hi]
    return out


def _bin_scatter_linear_numpy(
    eps_deg: np.ndarray,
    weights: np.ndarray,
    eps_min: float,
    dx: float,
    out: np.ndarray,
) -> None:
    mask = weights > 0.0
    if not np.any(mask):
        return
    pos = (eps_deg[mask] - eps_min) / dx
    w = weights[mask]
    i0 = np.floor(pos).astype(np.int64)
    frac = pos - i0
    n_out = out.shape[0]
    m0 = (i0 >= 0) & (i0 < n_out)
    if np.any(m0):
        np.add.at(out, i0[m0], w[m0] * (1.0 - frac[m0]))
    i1 = i0 + 1
    m1 = (i1 >= 0) & (i1 < n_out)
    if np.any(m1):
        np.add.at(out, i1[m1], w[m1] * frac[m1])


def _lazy_njit(
    *njit_args: Any,
    py_fallback: Callable[..., Any] | None = None,
    **njit_kwargs: Any,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        compiled: Any = None

        @functools.wraps(fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            nonlocal compiled
            if compiled is None:
                try:
                    from numba import njit  # type: ignore[import-untyped]

                    compiled = njit(*njit_args, **njit_kwargs)(fn)
                except ImportError:
                    compiled = py_fallback if py_fallback is not None else fn
                globals()[fn.__name__] = compiled
            return compiled(*args, **kwargs)

        _wrapper.py_func = fn  # type: ignore[attr-defined]
        return _wrapper

    return _decorator


@_lazy_njit(cache=True, py_fallback=_direct_convolve_1d_numpy)
def _direct_convolve_1d_njit(y: np.ndarray, w: np.ndarray, origin_idx: int) -> np.ndarray:
    n = y.shape[0]
    m = w.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        acc = 0.0
        for k in range(m):
            j = i - (k - origin_idx)
            if 0 <= j < n:
                acc += y[j] * w[k]
        out[i] = acc
    return out


@_lazy_njit(cache=True, py_fallback=_bin_scatter_linear_numpy)
def _bin_scatter_linear_njit(
    eps_deg: np.ndarray,
    weights: np.ndarray,
    eps_min: float,
    dx: float,
    out: np.ndarray,
) -> None:
    n_out = out.shape[0]
    inv_dx = 1.0 / dx
    for idx in range(eps_deg.shape[0]):
        w = weights[idx]
        if w <= 0.0:
            continue
        pos = (eps_deg[idx] - eps_min) * inv_dx
        i0 = int(math.floor(pos))
        frac = pos - i0
        if 0 <= i0 < n_out:
            out[i0] += w * (1.0 - frac)
        i1 = i0 + 1
        if 0 <= i1 < n_out:
            out[i1] += w * frac


@_lazy_njit(cache=True)
def _capillary_disk_accumulate_njit(
    x_norm: np.ndarray,
    y_norm: np.ndarray,
    r_mm: float,
    mu_mm: float,
    cos_2th: float,
    sin_2th: float,
    sin_th: float,
    cos_th: float,
    rad_over_rs: float,
    beam_code: int,  # 0=parallel, 1=divergent, 2=convergent
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = x_norm.shape[0]
    max_pts = n * n
    eps_buf = np.empty(max_pts, dtype=np.float64)
    path_buf = np.empty(max_pts, dtype=np.float64)
    count = 0
    r2 = r_mm * r_mm
    for ix in range(n):
        xn = x_norm[ix]
        xn2 = xn * xn
        for iy in range(n):
            yn = y_norm[iy]
            if xn2 + yn * yn > 1.0:
                continue
            x_mm = r_mm * xn
            y_mm = r_mm * yn
            disc_in = r2 - y_mm * y_mm
            if disc_in < 0.0:
                disc_in = 0.0
            l_in = x_mm + math.sqrt(disc_in)
            p_mm = -x_mm * sin_2th + y_mm * cos_2th
            disc_out = r2 - p_mm * p_mm
            if disc_out < 0.0:
                disc_out = 0.0
            l_out = -(x_mm * cos_2th + y_mm * sin_2th) + math.sqrt(disc_out)
            tot_l = l_in + l_out
            if tot_l < 0.0:
                tot_l = 0.0
            if beam_code == 0:
                eps = rad_over_rs * p_mm
            elif beam_code == 1:
                eps = rad_over_rs * 2.0 * cos_th * (-x_mm * sin_th + y_mm * cos_th)
            else:
                eps = rad_over_rs * (p_mm - y_mm)
            eps_buf[count] = eps
            path_buf[count] = tot_l
            count += 1
    return eps_buf[:count], path_buf[:count], np.array([float(count)], dtype=np.float64)


@_lazy_njit(cache=True)
def _axial_slice_accumulate_njit(
    betas: np.ndarray,
    db: float,
    lf: float,
    ls: float,
    lr: float,
    rp: float,
    rs: float,
    a1_half: float,
    a2_half: float,
    has_a1: bool,
    has_a2: bool,
    zero_psol: bool,
    cot_2th: float,
    inv_sin_2th: float,
    n_u: int,
    eps_min: float,
    dx: float,
    out: np.ndarray,
) -> None:
    rad_to_deg = 180.0 / math.pi
    n_out = out.shape[0]
    inv_dx = 1.0 / dx
    half_lf = 0.5 * lf
    half_ls = 0.5 * ls
    half_lr = 0.5 * lr

    for ib in range(betas.shape[0]):
        beta = betas[ib]
        t2 = 1.0
        if has_a2:
            t2 = 1.0 - abs(beta) / a2_half
            if t2 <= 0.0:
                continue

        z0_min = -half_ls
        cand_min = -half_lr - rs * beta
        if cand_min > z0_min:
            z0_min = cand_min
        z0_max = half_ls
        cand_max = half_lr - rs * beta
        if cand_max < z0_max:
            z0_max = cand_max
        if z0_max < z0_min - 1e-14:
            continue
        w0 = z0_max - z0_min
        if w0 < 0.0:
            w0 = 0.0

        if zero_psol:
            ov_lo = -half_lf if -half_lf > z0_min else z0_min
            ov_hi = half_lf if half_lf < z0_max else z0_max
            if lf == 0.0:
                ov = 1.0 if (z0_min <= 0.0 <= z0_max) else 0.0
            elif w0 == 0.0:
                ov = 1.0 if (-half_lf <= z0_min <= half_lf) else 0.0
            else:
                ov = ov_hi - ov_lo
            if ov <= 0.0:
                continue
            wt = t2 * ov * db
            eps_deg = rad_to_deg * (-0.5 * beta * beta * cot_2th)
            pos = (eps_deg - eps_min) * inv_dx
            i0 = int(math.floor(pos))
            frac = pos - i0
            if 0 <= i0 < n_out:
                out[i0] += wt * (1.0 - frac)
            if 0 <= i0 + 1 < n_out:
                out[i0 + 1] += wt * frac
            continue

        u_lo = z0_min - half_lf
        u_hi = z0_max + half_lf
        if has_a1:
            lim = rp * a1_half
            if -lim > u_lo:
                u_lo = -lim
            if lim < u_hi:
                u_hi = lim

        if u_hi <= u_lo + 1e-15:
            u_pt = 0.5 * (u_lo + u_hi)
            g1 = u_pt / rp
            t1 = 1.0
            if has_a1:
                t1 = 1.0 - abs(g1) / a1_half
            if t1 > 0.0:
                wt = t2 * t1 * db
                eps_deg = rad_to_deg * (-0.5 * (g1 * g1 + beta * beta) * cot_2th + (g1 * beta) * inv_sin_2th)
                pos = (eps_deg - eps_min) * inv_dx
                i0 = int(math.floor(pos))
                frac = pos - i0
                if 0 <= i0 < n_out:
                    out[i0] += wt * (1.0 - frac)
                if 0 <= i0 + 1 < n_out:
                    out[i0 + 1] += wt * frac
            continue

        du = (u_hi - u_lo) / float(n_u)
        for iu in range(n_u):
            u_pt = u_lo + (float(iu) + 0.5) * du
            if lf == 0.0 or w0 == 0.0:
                pu = 1.0
            else:
                ov_lo = z0_min if z0_min > (u_pt - half_lf) else (u_pt - half_lf)
                ov_hi = z0_max if z0_max < (u_pt + half_lf) else (u_pt + half_lf)
                pu = ov_hi - ov_lo
                if pu <= 0.0:
                    continue
            g1 = u_pt / rp
            t1 = 1.0
            if has_a1:
                t1 = 1.0 - abs(g1) / a1_half
                if t1 <= 0.0:
                    continue
            wt = t2 * pu * t1 * du * db
            eps_deg = rad_to_deg * (-0.5 * (g1 * g1 + beta * beta) * cot_2th + (g1 * beta) * inv_sin_2th)
            pos = (eps_deg - eps_min) * inv_dx
            i0 = int(math.floor(pos))
            frac = pos - i0
            if 0 <= i0 < n_out:
                out[i0] += wt * (1.0 - frac)
            if 0 <= i0 + 1 < n_out:
                out[i0 + 1] += wt * frac


@_lazy_njit(cache=True)
def _lpsd_ray_accumulate_njit(
    deltas: np.ndarray,
    das: np.ndarray,
    th0_rad: float,
    tth0_rad: float,
    half_ls: float,
    rs: float,
    eps_min: float,
    dx: float,
    out: np.ndarray,
) -> float:
    rad_to_deg = 180.0 / math.pi
    n_out = out.shape[0]
    inv_dx = 1.0 / dx
    n_d = deltas.shape[0]
    n_a = das.shape[0]
    kept_total = 0.0
    total_rays = float(n_d * n_a)
    for idel in range(n_d):
        delta = deltas[idel]
        omega = th0_rad + 0.5 * delta
        cos_w = math.cos(omega)
        sin_w = math.sin(omega)
        if sin_w <= 1e-12:
            continue
        for ida in range(n_a):
            da = das[ida]
            denom = math.sin(omega - da)
            if abs(denom) <= 1e-12:
                continue
            s = rs * math.sin(da) / denom
            if abs(s) > half_ls:
                continue
            kept_total += 1.0
            px = s * cos_w
            py = s * sin_w
            phi_out = tth0_rad + da
            cos_p = math.cos(phi_out)
            sin_p = math.sin(phi_out)
            b = px * cos_p + py * sin_p
            c = px * px + py * py - rs * rs
            disc = b * b - c
            if disc < 0.0:
                disc = 0.0
            r = -b + math.sqrt(disc)
            xd = px + r * cos_p
            yd = py + r * sin_p
            psi_hit = math.atan2(yd, xd)
            eps_deg = rad_to_deg * (psi_hit - tth0_rad)
            pos = (eps_deg - eps_min) * inv_dx
            i0 = int(math.floor(pos))
            frac = pos - i0
            if 0 <= i0 < n_out:
                out[i0] += 1.0 - frac
            if 0 <= i0 + 1 < n_out:
                out[i0 + 1] += frac
    return kept_total / total_rays if total_rays > 0.0 else 1.0


@_lazy_njit(cache=True)
def _trim_and_norm_kernel_njit(
    weights: np.ndarray,
    origin_idx: int,
    target_area: float,
    trim_tol: float,
) -> tuple[np.ndarray, int]:
    n = weights.shape[0]
    w_sum = 0.0
    for i in range(n):
        w_sum += weights[i]
    if w_sum <= 0.0 or not math.isfinite(w_sum):
        return np.empty(0, dtype=np.float64), -1
    scale1 = target_area / w_sum
    w = weights * scale1
    if trim_tol > 0.0 and n > 1:
        thresh = trim_tol * target_area
        lo = origin_idx
        hi = origin_idx
        for i in range(n):
            if abs(w[i]) > thresh:
                if i < lo:
                    lo = i
                break
        for i in range(n - 1, -1, -1):
            if abs(w[i]) > thresh:
                if i > hi:
                    hi = i
                break
        if lo < 0:
            lo = 0
        if hi >= n:
            hi = n - 1
        w = w[lo : hi + 1].copy()
        origin_idx = origin_idx - lo
        s2 = 0.0
        for i in range(w.shape[0]):
            s2 += w[i]
        if s2 > 0.0:
            scale2 = target_area / s2
            for i in range(w.shape[0]):
                w[i] *= scale2
    return w, origin_idx


@_lazy_njit(cache=True)
def _pb_interp_accumulate_njit(
    x_loc: np.ndarray,
    th2: float,
    u0: float,
    u_max: float,
    inv_dx: float,
    p_lo: np.ndarray,
    p_hi: np.ndarray,
    t: float,
    weight: float,
    out: np.ndarray,
) -> None:
    m = p_lo.shape[0]
    n_x = x_loc.shape[0]
    one_minus_t = 1.0 - t
    has_blend = t != 0.0
    m_last = m - 1
    for i in range(n_x):
        u_rel = x_loc[i] - th2
        if u_rel < u0 or u_rel > u_max:
            continue
        pos = (u_rel - u0) * inv_dx
        if pos <= 0.0:
            val = one_minus_t * p_lo[0] + t * p_hi[0] if has_blend else p_lo[0]
        elif pos >= float(m_last):
            val = one_minus_t * p_lo[m_last] + t * p_hi[m_last] if has_blend else p_lo[m_last]
        else:
            idx = int(pos)
            if idx >= m_last:
                val = one_minus_t * p_lo[m_last] + t * p_hi[m_last] if has_blend else p_lo[m_last]
            else:
                frac = pos - float(idx)
                v_lo = p_lo[idx] * (1.0 - frac) + p_lo[idx + 1] * frac
                if has_blend:
                    v_hi = p_hi[idx] * (1.0 - frac) + p_hi[idx + 1] * frac
                    val = one_minus_t * v_lo + t * v_hi
                else:
                    val = v_lo
        out[i] += weight * val


@_lazy_njit(cache=True)
def _batch_pb_synthesize_njit(
    x_eval: np.ndarray,
    th2_src: np.ndarray,
    th2_off: np.ndarray,
    weights: np.ndarray,
    i_lo_arr: np.ndarray,
    i_hi_arr: np.ndarray,
    lo_row_arr: np.ndarray,
    hi_row_arr: np.ndarray,
    t_arr: np.ndarray,
    prof_mat: np.ndarray,
    u0: float,
    u_max: float,
    inv_dx: float,
    y_calc: np.ndarray,
) -> None:
    n_lines = th2_src.shape[0]
    m_last = prof_mat.shape[1] - 1
    for r in range(n_lines):
        w = weights[r]
        if w == 0.0:
            continue
        th2 = th2_src[r]
        off = th2_off[r]
        i_lo = i_lo_arr[r]
        i_hi = i_hi_arr[r]
        r_lo = lo_row_arr[r]
        r_hi = hi_row_arr[r]
        t = t_arr[r]
        one_minus_t = 1.0 - t
        has_blend = t != 0.0
        for i in range(i_lo, i_hi):
            u_rel = (x_eval[i] - off) - th2
            if u_rel < u0 or u_rel > u_max:
                continue
            pos = (u_rel - u0) * inv_dx
            if pos <= 0.0:
                val = one_minus_t * prof_mat[r_lo, 0] + t * prof_mat[r_hi, 0] if has_blend else prof_mat[r_lo, 0]
            elif pos >= float(m_last):
                val = one_minus_t * prof_mat[r_lo, m_last] + t * prof_mat[r_hi, m_last] if has_blend else prof_mat[r_lo, m_last]
            else:
                idx = int(pos)
                if idx >= m_last:
                    val = one_minus_t * prof_mat[r_lo, m_last] + t * prof_mat[r_hi, m_last] if has_blend else prof_mat[r_lo, m_last]
                else:
                    frac = pos - float(idx)
                    v_lo = prof_mat[r_lo, idx] * (1.0 - frac) + prof_mat[r_lo, idx + 1] * frac
                    if has_blend:
                        v_hi = prof_mat[r_hi, idx] * (1.0 - frac) + prof_mat[r_hi, idx + 1] * frac
                        val = one_minus_t * v_lo + t * v_hi
                    else:
                        val = v_lo
            y_calc[i] += w * val


# ---------------------------------------------------------------------------
# Core data types & operation descriptors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConvolutionKernel:
    """Discrete 1D convolution kernel on a uniform grid of spacing ``dx``.

    ``samples`` stores density values (units ``1/deg``) so ``sum(samples) * dx == area``.
    ``origin_idx`` is the array index corresponding to offset ``u = 0``.
    """

    samples: np.ndarray
    dx: float
    origin_idx: int
    area: float = 1.0
    kind: str = "generic"
    attenuation: float = 1.0
    raw_weight_sum: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def weights(self) -> np.ndarray:
        """Discrete dimensionless convolution weights ``samples * dx``."""
        return np.asarray(self.samples, dtype=float) * float(self.dx)

    @property
    def offsets(self) -> np.ndarray:
        """Offset coordinates ``u = (idx - origin_idx) * dx`` in degrees."""
        return (np.arange(self.samples.size, dtype=float) - float(self.origin_idx)) * float(self.dx)


@dataclass(frozen=True)
class AxialConvOp:
    """Cheary-Coelho (1998a,b) Full Axial Divergence convolution."""

    filament_length: float
    sample_length: float
    receiving_slit_length: float
    primary_soller_angle: float | None = None
    secondary_soller_angle: float | None = None
    rs: float | None = None
    rp: float | None = None
    axial_n_beta: int = 30
    aberration_range_change_allowed: float | None = None


@dataclass(frozen=True)
class CirclesConvOp:
    """Analytical circular/simple axial divergence convolution (``circles_conv``)."""

    value: float
    aberration_range_change_allowed: float | None = None


@dataclass(frozen=True)
class HatConvOp:
    """Rectangular boxcar convolution (``hat``, optional ``num_hats``)."""

    width: float
    num_hats: int = 1
    aberration_range_change_allowed: float | None = None


@dataclass(frozen=True)
class StackedHatsConvOp:
    """Stacked boxcar convolution (``stacked_hats_conv`` / ``Tube_Tails``)."""

    whole_hats: tuple[float | tuple[float, float], ...] = ()
    half_hats: tuple[tuple[float, float], ...] = ()
    hats: tuple[tuple[str, float, float], ...] | None = None
    aberration_range_change_allowed: float | None = None


@dataclass(frozen=True)
class OneOnXConvOp:
    """Inverse-square-root divergence convolution (``one_on_x_conv``)."""

    value: float
    aberration_range_change_allowed: float | None = None


@dataclass(frozen=True)
class ExpConvConstOp:
    """One-sided exponential tail convolution (``exp_conv_const`` + optional ``exp_limit``)."""

    const: float
    limit: float | None = None
    aberration_range_change_allowed: float | None = None


@dataclass(frozen=True)
class CapillaryConvOp:
    """Cylindrical capillary Beer-Lambert absorption & shift convolution."""

    diameter_mm: float
    u_cm_inv: float = 0.0
    rs: float | None = None
    beam_mode: Literal["parallel", "divergent", "convergent"] = "parallel"
    apply_attenuation: bool = False
    discrete_step_scaling: bool = False
    aberration_range_change_allowed: float | None = None


@dataclass(frozen=True)
class LpsdConvOp:
    """Linear Position Sensitive Detector equatorial defocusing & beam spill."""

    th2_range_deg: float
    eq_div_deg: float = 0.0
    eq_sample_len_mm: float = 0.0
    rs: float | None = None
    beam_spill_correct_intensity: bool = False
    aberration_range_change_allowed: float | None = None


@dataclass(frozen=True)
class GaussConvOp:
    """Gaussian broadening convolution (``gauss_fwhm``)."""

    fwhm: float
    force_positive_fwhm: bool = False


@dataclass(frozen=True)
class LorConvOp:
    """Lorentzian broadening convolution (``lor_fwhm``)."""

    fwhm: float
    ymin_on_ymax: float | None = None
    force_positive_fwhm: bool = False


@dataclass(frozen=True)
class FtConvOp:
    """Fourier-space convolution (``ft_conv`` / ``ft_conv_re_im``)."""

    re_fn: Callable[[np.ndarray], np.ndarray]
    x_axis_range: float
    im_fn: Callable[[np.ndarray], np.ndarray] | None = None
    ft_min: float = 0.0


@dataclass(frozen=True)
class UserDefinedConvOp:
    """User-defined real-space convolution kernel (``user_defined_convolution``)."""

    fn: Callable[[np.ndarray], np.ndarray]
    x_min: float
    x_max: float


@dataclass(frozen=True)
class ModifyPeakOp:
    """Pointwise peak modifier (``modify_peak``)."""

    eqn_fn: Callable[[Any, Any], Any]
    min_x: float | None = None
    max_x: float | None = None
    before_convolutions: bool = False
    x_in_wavelength: bool = False


@dataclass(frozen=True)
class StackOp:
    """RPN peak-stack instruction."""

    kind: Literal["push", "bring_2nd_to_top", "add_pop_1st_2nd", "scale_top", "set_top_area"]
    value: float | None = None


ConvOp = Union[
    AxialConvOp,
    CirclesConvOp,
    HatConvOp,
    StackedHatsConvOp,
    OneOnXConvOp,
    ExpConvConstOp,
    CapillaryConvOp,
    LpsdConvOp,
    GaussConvOp,
    LorConvOp,
    FtConvOp,
    UserDefinedConvOp,
    ModifyPeakOp,
    StackOp,
]


# ---------------------------------------------------------------------------
# Kernel builders (unit-area analytical bin integration & quadrature)
# ---------------------------------------------------------------------------


def _validate_dx(dx: float) -> float:
    dx_f = float(dx)
    if not math.isfinite(dx_f) or dx_f <= 0.0:
        raise ValueError(f"dx must be finite and > 0 (got {dx})")
    return dx_f


def delta_kernel(
    dx: float,
    kind: str = "delta",
    *,
    area: float = 1.0,
    attenuation: float = 1.0,
    raw_weight_sum: float = 1.0,
) -> ConvolutionKernel:
    """Return an exact discrete Dirac delta kernel of density ``area / dx`` at index 0."""
    dx_f = _validate_dx(dx)
    return ConvolutionKernel(
        samples=np.array([float(area) / dx_f], dtype=float),
        dx=dx_f,
        origin_idx=0,
        area=float(area),
        kind=kind,
        attenuation=float(attenuation),
        raw_weight_sum=float(raw_weight_sum),
    )


def _kernel_from_binned_weights(
    weights: np.ndarray,
    dx: float,
    origin_idx: int,
    *,
    kind: str,
    target_area: float = 1.0,
    attenuation: float = 1.0,
    raw_weight_sum: float | None = None,
    trim_tol: float = 1e-15,
) -> ConvolutionKernel:
    w = np.asarray(weights, dtype=np.float64)
    eff_raw = float(raw_weight_sum) if raw_weight_sum is not None else float(target_area)
    if w.size > 256:
        w_trimmed, origin_idx = _trim_and_norm_kernel_njit(
            np.ascontiguousarray(w, dtype=np.float64),
            int(origin_idx),
            float(target_area),
            float(trim_tol),
        )
        if origin_idx < 0 or w_trimmed.size == 0:
            return delta_kernel(
                dx,
                kind=kind,
                area=target_area,
                attenuation=attenuation,
                raw_weight_sum=eff_raw,
            )
        return ConvolutionKernel(
            samples=w_trimmed / dx,
            dx=dx,
            origin_idx=origin_idx,
            area=float(target_area),
            kind=kind,
            attenuation=float(attenuation),
            raw_weight_sum=eff_raw,
        )

    w_sum = float(np.sum(w))
    if w_sum <= 0.0 or not math.isfinite(w_sum):
        return delta_kernel(
            dx,
            kind=kind,
            area=target_area,
            attenuation=attenuation,
            raw_weight_sum=eff_raw,
        )
    w = w * (float(target_area) / w_sum)

    if trim_tol > 0.0 and w.size > 1:
        nz = np.flatnonzero(np.abs(w) > trim_tol * float(target_area))
        if nz.size > 0:
            lo = min(int(nz[0]), origin_idx)
            hi = max(int(nz[-1]), origin_idx)
            w = w[lo : hi + 1]
            origin_idx -= lo
            s2 = float(np.sum(w))
            if s2 > 0.0:
                w = w * (float(target_area) / s2)

    return ConvolutionKernel(
        samples=w / dx,
        dx=dx,
        origin_idx=origin_idx,
        area=float(target_area),
        kind=kind,
        attenuation=float(attenuation),
        raw_weight_sum=eff_raw,
    )


def hat_kernel(width: float, dx: float, *, num_hats: int = 1) -> ConvolutionKernel:
    """Symmetric boxcar kernel of full width ``width`` self-convolved ``num_hats`` times."""
    dx_f = _validate_dx(dx)
    w = float(width)
    if w < 0.0:
        raise ValueError(f"hat width must be >= 0 (got {width})")
    n_hats = int(num_hats)
    if n_hats < 1:
        raise ValueError(f"num_hats must be >= 1 (got {num_hats})")
    if w == 0.0:
        return delta_kernel(dx_f, kind="hat")

    if w < 2.0 * dx_f:
        # Sub-grid variance-exact 3-point stencil [-dx, 0, +dx]: 2*a*dx^2 = w^2 / 12
        a = (w * w) / (24.0 * dx_f * dx_f)
        base_w = np.array([a, 1.0 - 2.0 * a, a], dtype=np.float64)
        cur_w = base_w
        cur_origin = 1
        if n_hats > 1:
            for _ in range(n_hats - 1):
                cur_w = np.convolve(cur_w, base_w, mode="full")
                cur_origin += 1
        raw_sum = (w / dx_f) ** n_hats
        return _kernel_from_binned_weights(cur_w, dx_f, cur_origin, kind="hat", raw_weight_sum=raw_sum)

    half_w = 0.5 * w
    half_idx = int(math.ceil((half_w + 0.5 * dx_f) / dx_f))
    idx = np.arange(-half_idx, half_idx + 1, dtype=float)
    u = idx * dx_f
    ov = np.maximum(0.0, np.minimum(u + 0.5 * dx_f, half_w) - np.maximum(u - 0.5 * dx_f, -half_w))
    base_w = ov / w
    s0 = float(np.sum(base_w))
    if s0 <= 0.0:
        return delta_kernel(dx_f, kind="hat")
    base_w = base_w / s0

    cur_w = base_w
    cur_origin = half_idx
    if n_hats > 1:
        for _ in range(n_hats - 1):
            cur_w = np.convolve(cur_w, base_w, mode="full")
            cur_origin += half_idx
    raw_sum = (w / dx_f) ** n_hats
    return _kernel_from_binned_weights(cur_w, dx_f, cur_origin, kind="hat", raw_weight_sum=raw_sum)


def stacked_hats_kernel(
    whole_hats: Sequence[float | tuple[float, float]] = (),
    half_hats: Sequence[tuple[float, float] | float] = (),
    dx: float = 0.005,
    *,
    hats: Sequence[tuple[str, float, float]] | None = None,
) -> ConvolutionKernel:
    """Stacked boxcar kernel (``stacked_hats_conv`` / ``Tube_Tails``).

    ``whole_hat w`` spans ``[-w/2, +w/2]`` (``w >= 0``).
    ``half_hat s`` with ``s > 0`` spans ``[-s, 0]`` (low-2theta side) and with
    ``s < 0`` spans ``[0, |s|]`` (high-2theta side).
    """
    dx_f = _validate_dx(dx)
    intervals: list[tuple[float, float, float]] = []

    if hats is not None:
        for kind_str, span_val, h_val in hats:
            s_f = float(span_val)
            h_f = float(h_val)
            if h_f < 0.0:
                raise ValueError(f"hat_height must be >= 0 (got {h_val})")
            if kind_str == "whole_hat":
                if s_f < 0.0:
                    raise ValueError(f"whole_hat width must be >= 0 (got {span_val})")
                if s_f > 0.0 and h_f > 0.0:
                    intervals.append((-0.5 * s_f, 0.5 * s_f, h_f))
            elif kind_str == "half_hat":
                if s_f > 0.0 and h_f > 0.0:
                    intervals.append((-s_f, 0.0, h_f))
                elif s_f < 0.0 and h_f > 0.0:
                    intervals.append((0.0, abs(s_f), h_f))
            else:
                raise ValueError(f"Unknown stacked hat component kind {kind_str!r}")
    else:
        for item in whole_hats:
            if isinstance(item, (tuple, list)):
                w_f, h_f = float(item[0]), float(item[1])
            else:
                w_f, h_f = float(item), 1.0
            if w_f < 0.0:
                raise ValueError(f"whole_hat width must be >= 0 (got {w_f})")
            if h_f < 0.0:
                raise ValueError(f"hat_height must be >= 0 (got {h_f})")
            if w_f > 0.0 and h_f > 0.0:
                intervals.append((-0.5 * w_f, 0.5 * w_f, h_f))

        for item in half_hats:
            if isinstance(item, (tuple, list)):
                s_f, h_f = float(item[0]), float(item[1])
            else:
                s_f, h_f = float(item), 1.0
            if h_f < 0.0:
                raise ValueError(f"hat_height must be >= 0 (got {h_f})")
            if s_f > 0.0 and h_f > 0.0:
                intervals.append((-s_f, 0.0, h_f))
            elif s_f < 0.0 and h_f > 0.0:
                intervals.append((0.0, abs(s_f), h_f))

    if not intervals:
        return delta_kernel(dx_f, kind="stacked_hats")

    u_min = min(a for a, _b, _h in intervals)
    u_max = max(b for _a, b, _h in intervals)
    i_min = min(0, int(math.floor((u_min - 0.5 * dx_f) / dx_f)))
    i_max = max(0, int(math.ceil((u_max + 0.5 * dx_f) / dx_f)))
    u = np.arange(i_min, i_max + 1, dtype=float) * dx_f
    bin_lo = u - 0.5 * dx_f
    bin_hi = u + 0.5 * dx_f

    weights = np.zeros_like(u)
    raw_area_deg = 0.0
    for a, b, h_f in intervals:
        ov = np.maximum(0.0, np.minimum(bin_hi, b) - np.maximum(bin_lo, a))
        weights += h_f * ov
        raw_area_deg += (b - a) * h_f

    origin_idx = -i_min
    return _kernel_from_binned_weights(
        weights,
        dx_f,
        origin_idx,
        kind="stacked_hats",
        raw_weight_sum=raw_area_deg / dx_f if raw_area_deg > 0.0 else 1.0,
    )


def exp_conv_const_kernel(
    const: float,
    dx: float,
    *,
    exp_limit: float | None = None,
) -> ConvolutionKernel:
    """One-sided exponential tail kernel ``exp(ln(0.001) * u / const)`` with analytical bin integration."""
    dx_f = _validate_dx(dx)
    eps_m = float(const)
    if eps_m == 0.0:
        return delta_kernel(dx_f, kind="exp_conv_const")

    lim = abs(float(exp_limit)) if exp_limit is not None else abs(eps_m)
    if lim <= 0.0:
        return delta_kernel(dx_f, kind="exp_conv_const")

    lam_rate = abs(_LN_0001) / abs(eps_m)
    n_side = max(1, int(math.ceil((lim + 0.5 * dx_f) / dx_f)))
    if eps_m < 0.0:
        i_min, i_max = -n_side, 0
    else:
        i_min, i_max = 0, n_side
    u = np.arange(i_min, i_max + 1, dtype=float) * dx_f
    bin_lo = u - 0.5 * dx_f
    bin_hi = u + 0.5 * dx_f

    if eps_m < 0.0:
        t0 = np.maximum(0.0, -bin_hi)
        t1 = np.minimum(lim, -bin_lo)
    else:
        t0 = np.maximum(0.0, bin_lo)
        t1 = np.minimum(lim, bin_hi)

    dt = np.maximum(0.0, t1 - t0)
    # integral over [t0, t1] of exp(-lam * t) dt = exp(-lam*t0) * (-expm1(-lam*dt)) / lam
    bin_int = np.where(
        dt > 0.0,
        np.exp(-lam_rate * t0) * (-np.expm1(-lam_rate * dt)) / lam_rate,
        0.0,
    )
    origin_idx = -i_min
    raw_sum = float(np.sum(bin_int)) / dx_f
    return _kernel_from_binned_weights(
        bin_int,
        dx_f,
        origin_idx,
        kind="exp_conv_const",
        raw_weight_sum=raw_sum if raw_sum > 0.0 else 1.0,
    )


def one_on_x_kernel(value: float, dx: float) -> ConvolutionKernel:
    """Inverse square-root kernel ``(4 |eps_m u|)^(-1/2)`` with linear hat-basis projection.

    Preserves exact 0th moment (area = 1) and exact 1st moment (centroid = eps_m / 3)
    even on coarse step sizes ``dx``.
    """
    dx_f = _validate_dx(dx)
    eps_m = float(value)
    if eps_m == 0.0:
        return delta_kernel(dx_f, kind="one_on_x")

    span = abs(eps_m)
    n_max = max(1, int(math.ceil(span / dx_f)))
    wts = np.zeros(n_max + 1, dtype=float)
    inv_sqrt_l = 1.0 / math.sqrt(span)
    for k in range(n_max):
        a = k * dx_f
        b = min((k + 1) * dx_f, span)
        if b <= a:
            break
        i0 = (math.sqrt(b) - math.sqrt(a)) * inv_sqrt_l
        i1 = ((b ** 1.5 - a ** 1.5) / (3.0 * dx_f)) * inv_sqrt_l
        wts[k] += (k + 1) * i0 - i1
        wts[k + 1] += i1 - k * i0

    if eps_m < 0.0:
        weights = wts[::-1].copy()
        origin_idx = n_max
    else:
        weights = wts
        origin_idx = 0

    raw_sum = 2.0 * math.sqrt(span / dx_f)
    return _kernel_from_binned_weights(
        weights,
        dx_f,
        origin_idx,
        kind="one_on_x",
        raw_weight_sum=raw_sum if raw_sum > 0.0 else 1.0,
    )


def circles_conv_kernel(value: float, dx: float) -> ConvolutionKernel:
    """Analytical circular axial divergence kernel ``(sqrt(|eps_m / u|) - 1) / |eps_m|``."""
    dx_f = _validate_dx(dx)
    eps_m = float(value)
    if eps_m == 0.0:
        return delta_kernel(dx_f, kind="circles_conv")

    span = abs(eps_m)
    n_side = max(1, int(math.ceil((span + 0.5 * dx_f) / dx_f)))
    if eps_m < 0.0:
        i_min, i_max = -n_side, 0
    else:
        i_min, i_max = 0, n_side

    u = np.arange(i_min, i_max + 1, dtype=float) * dx_f
    bin_lo = u - 0.5 * dx_f
    bin_hi = u + 0.5 * dx_f

    if eps_m < 0.0:
        t0 = np.maximum(0.0, -bin_hi)
        t1 = np.minimum(span, -bin_lo)
    else:
        t0 = np.maximum(0.0, bin_lo)
        t1 = np.minimum(span, bin_hi)

    valid = t1 > t0
    weights = np.zeros_like(u)
    inv_sqrt_l = 1.0 / math.sqrt(span)
    inv_l = 1.0 / span
    weights[valid] = 2.0 * (np.sqrt(t1[valid]) - np.sqrt(t0[valid])) * inv_sqrt_l - (
        t1[valid] - t0[valid]
    ) * inv_l
    origin_idx = -i_min
    return _kernel_from_binned_weights(
        weights,
        dx_f,
        origin_idx,
        kind="circles_conv",
        raw_weight_sum=span / dx_f if span > 0.0 else 1.0,
    )


def axial_conv_kernel(
    two_theta_deg: float,
    filament_length: float,
    sample_length: float,
    receiving_slit_length: float,
    dx: float,
    *,
    primary_soller_angle: float | None = None,
    secondary_soller_angle: float | None = None,
    rs: float = _DEFAULT_RS_MM,
    rp: float | None = None,
    axial_n_beta: int = 30,
    need_raw_weight_sum: bool = True,
) -> ConvolutionKernel:
    """Cheary & Coelho (1998a,b) Full Axial Model convolution kernel at ``two_theta_deg``."""
    dx_f = _validate_dx(dx)
    rs_f = float(rs)
    rp_f = float(rp) if rp is not None else rs_f
    if rs_f <= 0.0 or rp_f <= 0.0:
        raise ValueError(f"Goniometer radii rp={rp_f}, rs={rs_f} must be > 0")

    lf = float(filament_length)
    ls = float(sample_length)
    lr = float(receiving_slit_length)
    if lf < 0.0 or ls < 0.0 or lr < 0.0:
        raise ValueError(
            f"Axial lengths must be >= 0 (got filament={lf}, sample={ls}, receiving_slit={lr})"
        )

    psol = float(primary_soller_angle) if primary_soller_angle is not None else None
    ssol = float(secondary_soller_angle) if secondary_soller_angle is not None else None
    if psol is not None and psol < 0.0:
        raise ValueError(f"primary_soller_angle must be >= 0 (got {psol})")
    if ssol is not None and ssol < 0.0:
        raise ValueError(f"secondary_soller_angle must be >= 0 (got {ssol})")

    n_beta = int(axial_n_beta)
    if n_beta < 1:
        raise ValueError(f"axial_n_beta must be >= 1 (got {axial_n_beta})")

    if (lf == 0.0 and ls == 0.0 and lr == 0.0) or (psol == 0.0 and ssol == 0.0):
        return delta_kernel(dx_f, kind="axial_conv", raw_weight_sum=0.0)

    th2_rad = math.radians(float(two_theta_deg))
    sin_2th = math.sin(th2_rad)
    if abs(sin_2th) <= 1e-6:
        return delta_kernel(dx_f, kind="axial_conv")
    cos_2th = math.cos(th2_rad)
    if abs(cos_2th) <= 1e-14:
        cos_2th = 0.0
    cot_2th = cos_2th / sin_2th
    inv_sin_2th = 1.0 / sin_2th

    has_a1 = psol is not None and psol > 0.0
    has_a2 = ssol is not None and ssol > 0.0
    zero_psol = psol is not None and psol == 0.0
    zero_ssol = ssol is not None and ssol == 0.0

    a1_half = 0.5 * math.radians(psol) if has_a1 and psol is not None else math.inf
    a2_half = 0.5 * math.radians(ssol) if has_a2 and ssol is not None else math.inf

    b_max = 0.5 * (ls + lr) / rs_f
    if has_a2:
        b_max = min(b_max, a2_half)

    if zero_psol:
        g1_max = 0.0
    else:
        g1_max = 0.5 * (lf + ls) / rp_f
        if has_a1:
            g1_max = min(g1_max, a1_half)
    g2_max = 0.0 if zero_ssol else b_max

    if g1_max == 0.0 and g2_max == 0.0:
        return delta_kernel(dx_f, kind="axial_conv", raw_weight_sum=0.0)

    # Conservative bounding shifts across all (g1, g2) in [-g1_max, g1_max] x [-g2_max, g2_max]
    corners = (
        (-g1_max, -g2_max),
        (-g1_max, g2_max),
        (g1_max, -g2_max),
        (g1_max, g2_max),
        (0.0, 0.0),
    )
    eps_vals = [
        math.degrees(-0.5 * (g1 * g1 + g2 * g2) * cot_2th + (g1 * g2) * inv_sin_2th)
        for g1, g2 in corners
    ]
    # Include edge stationary points g1 = g2 / cos_2th (or g2 = g1 / cos_2th) ONLY when inside box
    if abs(cos_2th) > 1e-9:
        tan_2th = sin_2th / cos_2th
        if g1_max > 0.0 and abs(g2_max / cos_2th) <= g1_max:
            eps_vals.append(math.degrees(0.5 * g2_max * g2_max * tan_2th))
        if g2_max > 0.0 and abs(g1_max / cos_2th) <= g2_max:
            eps_vals.append(math.degrees(0.5 * g1_max * g1_max * tan_2th))
    eps_lo_est = max(-180.0, min(eps_vals) - 2.0 * dx_f)
    eps_hi_est = min(180.0, max(eps_vals) + 2.0 * dx_f)

    i_min = min(0, int(math.floor(eps_lo_est / dx_f)))
    i_max = max(0, int(math.ceil(eps_hi_est / dx_f)))
    n_out = i_max - i_min + 1
    if n_out > 2_000_000:
        raise ValueError(
            f"axial_conv_kernel grid size {n_out} exceeds safety cap at 2th={two_theta_deg}, dx={dx_f}"
        )
    eps_min = float(i_min) * dx_f
    out = np.zeros(n_out, dtype=np.float64)

    if zero_ssol or b_max <= 0.0:
        betas = np.array([0.0], dtype=np.float64)
        db = 1.0
        eff_nb = 1
    elif zero_psol:
        # Smoothly sub-sample beta when gamma_1 == 0 so 1D curve has no picket-fence gaps
        eff_nb = max(n_beta * 32, 1024)
        db = 2.0 * b_max / float(eff_nb)
        betas = -b_max + (np.arange(eff_nb, dtype=np.float64) + 0.5) * db
    else:
        if n_beta >= 2:
            db = b_max / float(n_beta - 1)
            pos = np.linspace(0.0, b_max, n_beta, dtype=np.float64)
            betas = np.concatenate([-pos[::-1], pos])
        else:
            db = 2.0 * b_max
            betas = np.array([0.0], dtype=np.float64)

    n_u = 160
    _axial_slice_accumulate_njit(
        betas,
        db,
        lf,
        ls,
        lr,
        rp_f,
        rs_f,
        a1_half if math.isfinite(a1_half) else 1.0,
        a2_half if math.isfinite(a2_half) else 1.0,
        has_a1,
        has_a2,
        zero_psol,
        cot_2th,
        inv_sin_2th,
        n_u,
        eps_min,
        dx_f,
        out,
    )

    # Unnormalized Cheary-Coelho weight sum entering modify_peak_eqn / Absorption_Edge_Correction
    raw_sum = 1.0
    if zero_ssol or b_max <= 0.0:
        raw_sum = 0.0
    elif need_raw_weight_sum:
        if zero_psol:
            s_out = float(np.sum(out))
            if s_out > 0.0:
                raw_sum = s_out / float(eff_nb)
        else:
            is_symmetric = (lf == lr) and (psol == ssol) and (rp_f == rs_f)
            if is_symmetric:
                sw_db_raw = (
                    1.0
                    if (zero_ssol or b_max <= 0.0)
                    else ((2.0 * b_max / float(n_beta - 1)) if n_beta >= 2 else (2.0 * b_max))
                )
                s_sw = float(np.sum(out))
            else:
                # Swap primary/secondary roles (lf, psol, rp) <-> (lr, ssol, rs) for Cheary-Coelho primary-slice weight integral
                sw_lf, sw_lr = lr, lf
                sw_rp, sw_rs = rs_f, rp_f
                sw_has_a1, sw_has_a2 = has_a2, has_a1
                sw_a1_half, sw_a2_half = a2_half, a1_half
                sw_zero_psol, sw_zero_ssol = zero_ssol, zero_psol

                sw_b_max = 0.5 * (ls + sw_lr) / sw_rs
                if sw_has_a2:
                    sw_b_max = min(sw_b_max, sw_a2_half)
                if sw_zero_psol:
                    sw_g1_max = 0.0
                else:
                    sw_g1_max = 0.5 * (sw_lf + ls) / sw_rp
                    if sw_has_a1:
                        sw_g1_max = min(sw_g1_max, sw_a1_half)
                sw_g2_max = 0.0 if sw_zero_ssol else sw_b_max

                if sw_zero_ssol or sw_b_max <= 0.0:
                    sw_betas = np.array([0.0], dtype=np.float64)
                    sw_db = 1.0
                    sw_db_raw = 1.0
                else:
                    if n_beta >= 2:
                        sw_db = sw_b_max / float(n_beta - 1)
                        sw_db_raw = 2.0 * sw_b_max / float(n_beta - 1)
                        sw_pos = np.linspace(0.0, sw_b_max, n_beta, dtype=np.float64)
                        sw_betas = np.concatenate([-sw_pos[::-1], sw_pos])
                    else:
                        sw_db = 2.0 * sw_b_max
                        sw_db_raw = 2.0 * sw_b_max
                        sw_betas = np.array([0.0], dtype=np.float64)

                sw_corners = (
                    (-sw_g1_max, -sw_g2_max),
                    (-sw_g1_max, sw_g2_max),
                    (sw_g1_max, -sw_g2_max),
                    (sw_g1_max, sw_g2_max),
                    (0.0, 0.0),
                )
                sw_eps_vals = [
                    math.degrees(-0.5 * (g1 * g1 + g2 * g2) * cot_2th + (g1 * g2) * inv_sin_2th)
                    for g1, g2 in sw_corners
                ]
                if abs(cos_2th) > 1e-9:
                    sw_tan_2th = sin_2th / cos_2th
                    if sw_g1_max > 0.0 and abs(sw_g2_max / cos_2th) <= sw_g1_max:
                        sw_eps_vals.append(math.degrees(0.5 * sw_g2_max * sw_g2_max * sw_tan_2th))
                    if sw_g2_max > 0.0 and abs(sw_g1_max / cos_2th) <= sw_g2_max:
                        sw_eps_vals.append(math.degrees(0.5 * sw_g1_max * sw_g1_max * sw_tan_2th))
                sw_lo_est = max(-180.0, min(sw_eps_vals) - 2.0 * dx_f)
                sw_hi_est = min(180.0, max(sw_eps_vals) + 2.0 * dx_f)
                sw_i_min = min(0, int(math.floor(sw_lo_est / dx_f)))
                sw_i_max = max(0, int(math.ceil(sw_hi_est / dx_f)))
                sw_n_out = sw_i_max - sw_i_min + 1
                if sw_n_out > 2_000_000:
                    raise ValueError(
                        f"axial_conv_kernel swapped grid size {sw_n_out} exceeds safety cap at 2th={two_theta_deg}, dx={dx_f}"
                    )
                out_sw = np.zeros(sw_n_out, dtype=np.float64)
                _axial_slice_accumulate_njit(
                    sw_betas,
                    sw_db,
                    sw_lf,
                    ls,
                    sw_lr,
                    sw_rp,
                    sw_rs,
                    sw_a1_half if math.isfinite(sw_a1_half) else 1.0,
                    sw_a2_half if math.isfinite(sw_a2_half) else 1.0,
                    sw_has_a1,
                    sw_has_a2,
                    sw_zero_psol,
                    cot_2th,
                    inv_sin_2th,
                    n_u,
                    float(sw_i_min) * dx_f,
                    dx_f,
                    out_sw,
                )
                s_sw = float(np.sum(out_sw))
            if s_sw > 0.0 and sw_db_raw > 0.0:
                raw_sum = (
                    (s_sw / sw_db_raw)
                    * (a1_half if has_a1 else 1.0)
                    * (a2_half if has_a2 else 1.0)
                )

    origin_idx = -i_min
    return _kernel_from_binned_weights(
        out,
        dx_f,
        origin_idx,
        kind="axial_conv",
        raw_weight_sum=raw_sum,
    )


def finger_et_al_kernel(
    two_theta_deg: float,
    filament_length: float,
    receiving_slit_length: float,
    dx: float,
    *,
    sample_length: float | None = None,
    secondary_soller_angle: float | None = None,
    rs: float = _DEFAULT_RS_MM,
    rp: float | None = None,
    axial_n_beta: int = 30,
    need_raw_weight_sum: bool = True,
) -> ConvolutionKernel:
    """Finger, Cox & Jephcoat (1994) axial divergence kernel (``sample_length = source_len``)."""
    eff_sample = float(filament_length) if sample_length is None else float(sample_length)
    return axial_conv_kernel(
        two_theta_deg=two_theta_deg,
        filament_length=filament_length,
        sample_length=eff_sample,
        receiving_slit_length=receiving_slit_length,
        dx=dx,
        primary_soller_angle=0.0,
        secondary_soller_angle=secondary_soller_angle,
        rs=rs,
        rp=rp,
        axial_n_beta=axial_n_beta,
        need_raw_weight_sum=need_raw_weight_sum,
    )


def _taylor_z_over_1_minus_exp_neg_z(z: float) -> float:
    """Smooth evaluation of ``z / (1 - exp(-z))`` avoiding cancellation as ``z -> 0``."""
    if abs(z) < 1e-6:
        return 1.0 + 0.5 * z + (z * z) / 12.0 - (z**4) / 720.0
    return z / (-math.expm1(-z))


def _capillary_disk_samples(
    two_theta_deg: float,
    diameter_mm: float,
    u_cm_inv: float,
    rs_mm: float,
    beam_mode: Literal["parallel", "divergent", "convergent"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Compute cross-section shifts, path lengths, area weights, raw and TOPAS-normalized attenuation."""
    d_mm = float(diameter_mm)
    r_mm = 0.5 * d_mm
    u_cm = float(u_cm_inv)
    mu_mm = u_cm * 0.1
    z = mu_mm * d_mm
    th2_rad = math.radians(float(two_theta_deg))
    th_rad = 0.5 * th2_rad
    cos_2th = math.cos(th2_rad)
    sin_2th = math.sin(th2_rad)
    sin_th = math.sin(th_rad)
    cos_th = math.cos(th_rad)
    rad_over_rs = math.degrees(1.0) / rs_mm
    beam_code = 0 if beam_mode == "parallel" else (1 if beam_mode == "divergent" else 2)

    if z > 8.0 and mu_mm > 0.0:
        n_ang = 512
        n_rad = 64
        thetas_rim = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
        depth_max = min(r_mm, 16.0 / mu_mm)
        u = (np.arange(n_rad, dtype=np.float64) + 0.5) / float(n_rad)
        depths = depth_max * u * u
        rr = r_mm - depths[:, None]
        x_rim = rr * np.cos(thetas_rim[None, :])
        y_rim = rr * np.sin(thetas_rim[None, :])
        l_in = x_rim + np.sqrt(np.maximum(0.0, r_mm * r_mm - y_rim * y_rim))
        p_rim = -x_rim * sin_2th + y_rim * cos_2th
        l_out = -(x_rim * cos_2th + y_rim * sin_2th) + np.sqrt(np.maximum(0.0, r_mm * r_mm - p_rim * p_rim))
        path_arr = np.maximum(0.0, l_in + l_out).ravel()
        if beam_code == 0:
            eps_arr = (rad_over_rs * p_rim).ravel()
        elif beam_code == 1:
            eps_arr = (rad_over_rs * 2.0 * cos_th * (-x_rim * sin_th + y_rim * cos_th)).ravel()
        else:
            eps_arr = (rad_over_rs * (p_rim - y_rim)).ravel()
        area_weights = np.broadcast_to(rr * (2.0 * u[:, None]), x_rim.shape).ravel()
        raw_atten = float((2.0 / (r_mm * r_mm)) * depth_max * np.mean(np.exp(-mu_mm * path_arr) * area_weights))
    else:
        n_grid = 104
        coords = np.linspace(-1.0 + 1.0 / n_grid, 1.0 - 1.0 / n_grid, n_grid, dtype=np.float64)
        eps_arr, path_arr, _cnt = _capillary_disk_accumulate_njit(
            coords,
            coords,
            r_mm,
            mu_mm,
            cos_2th,
            sin_2th,
            sin_th,
            cos_th,
            rad_over_rs,
            beam_code,
        )
        if path_arr.size == 0:
            return eps_arr, path_arr, np.empty(0, dtype=np.float64), 1.0, 1.0
        area_weights = np.ones_like(path_arr)
        raw_atten = 1.0 if mu_mm == 0.0 else float(np.mean(np.exp(-mu_mm * path_arr)))

    topas_factor = _taylor_z_over_1_minus_exp_neg_z(z)
    attenuation = raw_atten * topas_factor
    return eps_arr, path_arr, area_weights, raw_atten, attenuation


def capillary_attenuation(
    two_theta_deg: float,
    diameter_mm: float,
    u_cm_inv: float,
    *,
    beam_mode: Literal["parallel", "divergent", "convergent"] = "parallel",
    rs: float = _DEFAULT_RS_MM,
    apply_topas_norm: bool = True,
) -> float:
    """Compute 2D Beer-Lambert cylindrical capillary transmission factor."""
    d_mm = float(diameter_mm)
    u_cm = float(u_cm_inv)
    rs_f = float(rs)
    if rs_f <= 0.0:
        raise ValueError(f"rs must be > 0 (got {rs})")
    if d_mm < 0.0:
        raise ValueError(f"capillary_diameter_mm must be >= 0 (got {diameter_mm})")
    if u_cm < 0.0:
        raise ValueError(f"capillary_u_cm_inv must be >= 0 (got {u_cm_inv})")
    if beam_mode not in ("parallel", "divergent", "convergent"):
        raise ValueError(f"Unsupported capillary beam_mode {beam_mode!r}")
    if d_mm == 0.0 or u_cm == 0.0:
        return 1.0

    _eps, _paths, _aw, raw_mean, topas_atten = _capillary_disk_samples(
        two_theta_deg, d_mm, u_cm, rs_f, beam_mode
    )
    return topas_atten if apply_topas_norm else raw_mean


def capillary_kernel(
    two_theta_deg: float,
    diameter_mm: float,
    u_cm_inv: float,
    dx: float,
    *,
    rs: float = _DEFAULT_RS_MM,
    beam_mode: Literal["parallel", "divergent", "convergent"] = "parallel",
    normalize: bool = True,
    apply_attenuation: bool = False,
    discrete_step_scaling: bool = False,
) -> ConvolutionKernel:
    """Cylindrical Debye-Scherrer capillary Beer-Lambert absorption & peak-shift kernel."""
    dx_f = _validate_dx(dx)
    rs_f = float(rs)
    d_mm = float(diameter_mm)
    u_cm = float(u_cm_inv)
    if rs_f <= 0.0:
        raise ValueError(f"rs must be > 0 (got {rs})")
    if d_mm < 0.0:
        raise ValueError(f"capillary_diameter_mm must be >= 0 (got {diameter_mm})")
    if u_cm < 0.0:
        raise ValueError(f"capillary_u_cm_inv must be >= 0 (got {u_cm_inv})")
    if beam_mode not in ("parallel", "divergent", "convergent"):
        raise ValueError(f"Unsupported capillary beam_mode {beam_mode!r}")

    if d_mm == 0.0:
        return delta_kernel(dx_f, kind="capillary")

    mu_mm = u_cm * 0.1
    cos_th = math.cos(0.5 * math.radians(float(two_theta_deg)))
    eps_arr, path_arr, area_weights, _raw_atten, attenuation = _capillary_disk_samples(
        two_theta_deg, d_mm, u_cm, rs_f, beam_mode
    )

    if eps_arr.size == 0:
        return delta_kernel(dx_f, kind="capillary")

    # Smooth Beer-Lambert weights without underflow/NaN
    min_path = float(np.min(path_arr))
    if mu_mm == 0.0:
        raw_weights = area_weights
    else:
        raw_weights = np.exp(-mu_mm * (path_arr - min_path)) * area_weights

    eps_max_abs = max(float(np.max(np.abs(eps_arr))), 0.5 * dx_f)
    i_side = max(1, int(math.ceil((eps_max_abs + dx_f) / dx_f)))
    i_min, i_max = -i_side, i_side
    n_out = i_max - i_min + 1
    out = np.zeros(n_out, dtype=np.float64)
    _bin_scatter_linear_njit(eps_arr, raw_weights, float(i_min) * dx_f, dx_f, out)

    if discrete_step_scaling:
        geom_scale = (math.pi / 4.0) * math.degrees(d_mm / rs_f)
        if beam_mode == "divergent":
            geom_scale *= abs(cos_th)
        target_area = attenuation * geom_scale / dx_f
    elif apply_attenuation or not normalize:
        target_area = attenuation
    else:
        target_area = 1.0

    return _kernel_from_binned_weights(
        out,
        dx_f,
        -i_min,
        kind="capillary",
        target_area=target_area,
        attenuation=attenuation,
    )


def lpsd_beam_spill_factor(
    two_theta_deg: float,
    th2_range_deg: float,
    eq_div_deg: float,
    eq_sample_len_mm: float,
    *,
    rs: float = _DEFAULT_RS_MM,
) -> float:
    """Compute window-averaged LPSD beam-spill intensity factor."""
    rs_f = float(rs)
    alpha = float(th2_range_deg)
    gamma = float(eq_div_deg)
    ls = float(eq_sample_len_mm)
    if rs_f <= 0.0:
        raise ValueError(f"rs must be > 0 (got {rs})")
    if alpha < 0.0 or gamma < 0.0 or ls < 0.0:
        raise ValueError("LPSD dimensions must be >= 0")
    if gamma == 0.0:
        return 1.0
    if ls == 0.0:
        return 0.0
    gam_rad = math.radians(gamma)
    psi0 = math.radians(float(two_theta_deg))
    if alpha == 0.0:
        return min(1.0, max(0.0, ls * math.sin(0.5 * psi0) / (gam_rad * rs_f)))
    deltas = np.radians(np.linspace(-0.5 * alpha, 0.5 * alpha, 257, dtype=float))
    frac = np.minimum(1.0, np.maximum(0.0, ls * np.sin(0.5 * (psi0 + deltas)) / (gam_rad * rs_f)))
    return float(np.mean(frac))


def lpsd_kernel(
    two_theta_deg: float,
    th2_range_deg: float,
    eq_div_deg: float,
    eq_sample_len_mm: float,
    dx: float,
    *,
    rs: float = _DEFAULT_RS_MM,
    beam_spill_correct_intensity: bool = False,
) -> ConvolutionKernel:
    """Cheary & Coelho (1994) LPSD flat-plate defocusing & beam-spill kernel."""
    dx_f = _validate_dx(dx)
    rs_f = float(rs)
    alpha_deg = float(th2_range_deg)
    gamma_deg = float(eq_div_deg)
    ls = float(eq_sample_len_mm)

    if rs_f <= 0.0:
        raise ValueError(f"rs must be > 0 (got {rs})")
    if alpha_deg < 0.0 or gamma_deg < 0.0 or ls < 0.0:
        raise ValueError(
            f"LPSD parameters must be >= 0 (got range={alpha_deg}, div={gamma_deg}, sample_len={ls})"
        )

    spill_factor = (
        lpsd_beam_spill_factor(two_theta_deg, alpha_deg, gamma_deg, ls, rs=rs_f)
        if beam_spill_correct_intensity
        else 1.0
    )

    if alpha_deg == 0.0 or gamma_deg == 0.0 or ls == 0.0:
        return delta_kernel(
            dx_f,
            kind="lpsd",
            area=spill_factor if beam_spill_correct_intensity else 1.0,
            attenuation=spill_factor,
        )

    tth0 = math.radians(float(two_theta_deg))
    th0 = 0.5 * tth0
    alpha_rad = math.radians(alpha_deg)
    gamma_rad = math.radians(gamma_deg)

    n_delta = 97
    n_div = 97
    deltas = -0.5 * alpha_rad + (np.arange(n_delta, dtype=np.float64) + 0.5) * (alpha_rad / float(n_delta))
    das = -0.5 * gamma_rad + (np.arange(n_div, dtype=np.float64) + 0.5) * (gamma_rad / float(n_div))

    # Bound maximum shift cleanly from flat-specimen + defocusing geometry
    sin_th0 = max(math.sin(th0), 1e-4)
    s_est = min(0.5 * ls, 0.5 * gamma_rad * rs_f / sin_th0)
    est_rad = 2.0 * (s_est / rs_f) * math.sin(0.25 * alpha_rad) + 0.6 * (s_est / rs_f) ** 2 / max(math.tan(th0), 0.05)
    est_deg = max(math.degrees(est_rad), 0.2) + 4.0 * dx_f

    i_side = max(2, int(math.ceil(est_deg / dx_f)))
    i_min, i_max = -i_side, i_side
    n_out = i_max - i_min + 1
    out = np.zeros(n_out, dtype=np.float64)

    kept_frac = _lpsd_ray_accumulate_njit(
        deltas,
        das,
        th0,
        tth0,
        0.5 * ls,
        rs_f,
        float(i_min) * dx_f,
        dx_f,
        out,
    )
    if float(np.sum(out)) <= 0.0:
        return delta_kernel(
            dx_f,
            kind="lpsd",
            area=spill_factor if beam_spill_correct_intensity else 1.0,
            attenuation=spill_factor,
        )

    eff_atten = spill_factor if beam_spill_correct_intensity else kept_frac
    target_area = spill_factor if beam_spill_correct_intensity else 1.0
    return _kernel_from_binned_weights(
        out,
        dx_f,
        -i_min,
        kind="lpsd",
        target_area=target_area,
        attenuation=eff_atten,
    )


def gauss_kernel(
    fwhm: float,
    dx: float,
    *,
    force_positive_fwhm: bool = False,
) -> ConvolutionKernel:
    """Unit-area Gaussian convolution kernel using exact error-function bin integrals."""
    dx_f = _validate_dx(dx)
    h = float(fwhm)
    if force_positive_fwhm:
        h = abs(h)
    elif h < 0.0:
        raise ValueError(f"Negative FWHM encountered in gauss_fwhm: {fwhm}")
    if h <= 1e-12 * dx_f:
        return delta_kernel(dx_f, kind="gauss")

    sigma = h / _TWO_SQRT_2LN2
    half_width = max(6.5 * sigma, 4.0 * dx_f)
    n_side = max(1, int(math.ceil((half_width + 0.5 * dx_f) / dx_f)))
    u = np.arange(-n_side, n_side + 1, dtype=float) * dx_f
    inv_s2 = 1.0 / (sigma * _SQRT_2)
    erf_hi = np.fromiter(
        (math.erf(float(v)) for v in (u + 0.5 * dx_f) * inv_s2),
        dtype=np.float64,
        count=u.size,
    )
    erf_lo = np.fromiter(
        (math.erf(float(v)) for v in (u - 0.5 * dx_f) * inv_s2),
        dtype=np.float64,
        count=u.size,
    )
    cdf_hi = 0.5 * (1.0 + erf_hi)
    cdf_lo = 0.5 * (1.0 + erf_lo)
    weights = np.maximum(0.0, cdf_hi - cdf_lo)
    return _kernel_from_binned_weights(weights, dx_f, n_side, kind="gauss")


def lor_kernel(
    fwhm: float,
    dx: float,
    *,
    ymin_on_ymax: float | None = None,
    force_positive_fwhm: bool = False,
    max_half_width: float = 15.0,
) -> ConvolutionKernel:
    """Unit-area Lorentzian convolution kernel using exact arctan bin integrals."""
    dx_f = _validate_dx(dx)
    h = float(fwhm)
    if force_positive_fwhm:
        h = abs(h)
    elif h < 0.0:
        raise ValueError(f"Negative FWHM encountered in lor_fwhm: {fwhm}")
    if h <= 1e-12 * dx_f:
        return delta_kernel(dx_f, kind="lor")

    if ymin_on_ymax is not None and 0.0 < float(ymin_on_ymax) < 1.0:
        r = float(ymin_on_ymax)
        half_width = 0.5 * h * math.sqrt(1.0 / r - 1.0)
    else:
        half_width = max(35.0 * h, 10.0 * dx_f)
    half_width = min(half_width, float(max_half_width))
    half_width = max(half_width, 4.0 * dx_f)

    n_side = max(1, int(math.ceil((half_width + 0.5 * dx_f) / dx_f)))
    u = np.arange(-n_side, n_side + 1, dtype=float) * dx_f
    inv_half_h = 2.0 / h
    weights = (np.arctan((u + 0.5 * dx_f) * inv_half_h) - np.arctan((u - 0.5 * dx_f) * inv_half_h)) / math.pi
    return _kernel_from_binned_weights(np.maximum(0.0, weights), dx_f, n_side, kind="lor")


def _eval_ft_spectrum(
    freqs: np.ndarray,
    re_fn: Callable[[np.ndarray], np.ndarray],
    im_fn: Callable[[np.ndarray], np.ndarray] | None,
    ft_min: float,
) -> np.ndarray:
    re_raw = np.asarray(re_fn(freqs), dtype=float)
    if re_raw.shape != freqs.shape:
        re_raw = np.broadcast_to(re_raw, freqs.shape).astype(float)
    if im_fn is not None:
        im_raw = np.asarray(im_fn(freqs), dtype=float)
        if im_raw.shape != freqs.shape:
            im_raw = np.broadcast_to(im_raw, freqs.shape).astype(float)
        h_spec = re_raw + 1j * im_raw
    else:
        h_spec = re_raw.astype(complex)

    dc = h_spec[0].real
    if abs(dc) > 1e-30:
        h_spec = h_spec / dc

    if ft_min > 0.0 or im_fn is not None:
        if im_fn is None:
            h_spec = np.where(h_spec.real >= ft_min, h_spec, 0.0 + 0.0j)
        else:
            h_spec = np.where(np.abs(h_spec) >= ft_min, h_spec, 0.0 + 0.0j)
    return h_spec


def ft_conv_kernel(
    dx: float,
    re_fn: Callable[[np.ndarray], np.ndarray],
    x_axis_range: float,
    *,
    im_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ft_min: float = 0.0,
    extra_terms: Sequence[tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray] | None, float, float]] | None = None,
) -> ConvolutionKernel:
    """Build real-space kernel from Fourier-space transfer function(s) ``H(FT_K)``."""
    dx_f = _validate_dx(dx)
    rng = float(x_axis_range)
    if rng <= 0.0 or not math.isfinite(rng):
        raise ValueError(f"ft_x_axis_range must be > 0 (got {x_axis_range})")

    terms: list[tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray] | None, float, float]] = [
        (re_fn, im_fn, rng, float(ft_min))
    ]
    if extra_terms:
        for t_re, t_im, t_rng, t_min in extra_terms:
            if float(t_rng) <= 0.0:
                raise ValueError(f"ft_x_axis_range must be > 0 (got {t_rng})")
            terms.append((t_re, t_im, float(t_rng), float(t_min)))

    max_rng = max(t[2] for t in terms)
    dx_ft = 0.5 * dx_f
    n_half = max(1, int(math.ceil(max_rng / dx_f)))
    crop_half = n_half + 4
    n_half_ft = 2 * crop_half
    min_n = max(64, 2 * n_half_ft + 1)
    n_fft = 1 << (min_n - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, d=dx_ft)

    total_spec = np.ones(freqs.shape, dtype=complex)
    for t_re, t_im, _t_rng, t_min in terms:
        total_spec *= _eval_ft_spectrum(freqs, t_re, t_im, t_min)
    total_spec[-1] = 0.0 + 0.0j

    k_real = np.fft.fftshift(np.fft.irfft(total_spec, n=n_fft))
    center = n_fft // 2
    indices = center + 2 * np.arange(-crop_half, crop_half + 1)
    crop = k_real[indices].copy()
    c_sum = float(np.sum(crop))
    if abs(c_sum) > 1e-30:
        crop /= c_sum
    else:
        return delta_kernel(dx_f, kind="ft_conv")

    return ConvolutionKernel(
        samples=crop / dx_f,
        dx=dx_f,
        origin_idx=crop_half,
        area=1.0,
        kind="ft_conv",
    )


def ft_conv_apply(
    x: np.ndarray,
    y: np.ndarray,
    re_fn: Callable[[np.ndarray], np.ndarray],
    x_axis_range: float,
    *,
    im_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ft_min: float = 0.0,
    extra_terms: Sequence[tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray] | None, float, float]] | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Apply Fourier-space convolution(s) to discrete peak array ``y`` on uniform grid ``x``."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.shape != y_arr.shape or x_arr.ndim != 1:
        raise ValueError("x and y must be 1D arrays of identical shape")
    if x_arr.size < 2:
        return y_arr.copy()
    dx = float(abs(x_arr[1] - x_arr[0]))
    kernel = ft_conv_kernel(
        dx,
        re_fn,
        x_axis_range,
        im_fn=im_fn,
        ft_min=ft_min,
        extra_terms=extra_terms,
    )
    out = convolve_with_kernel(y_arr, kernel, apply_area=True)
    if normalize:
        area_in = float(np.sum(y_arr) * dx)
        area_out = float(np.sum(out) * dx)
        if abs(area_in) > 0.0 and abs(area_out) > 0.0:
            out = out * (area_in / area_out)
    return out


def user_defined_kernel(
    dx: float,
    fn: Callable[[np.ndarray], np.ndarray] | Callable[[float], float],
    x_min: float,
    x_max: float,
) -> ConvolutionKernel:
    """Build unit-area real-space kernel from user function ``fn(X)`` on ``[x_min, x_max]``."""
    dx_f = _validate_dx(dx)
    lo = float(x_min)
    hi = float(x_max)
    if hi < lo:
        raise ValueError(f"user_defined_convolution requires max >= min (got min={lo}, max={hi})")
    if hi == lo:
        return delta_kernel(dx_f, kind="user_defined_convolution")

    k_lo = int(math.floor(lo / dx_f + 1e-12)) + 1
    k_hi = int(math.ceil(hi / dx_f - 1e-12)) - 1
    interior = (
        np.arange(k_lo, k_hi + 1, dtype=float) * dx_f
        if k_hi >= k_lo
        else np.empty(0, dtype=float)
    )
    x_pts = np.unique(np.concatenate(([lo], interior, [hi])))
    try:
        f_pts = np.asarray(fn(x_pts), dtype=float)
        if f_pts.shape != x_pts.shape:
            f_pts = np.array([float(fn(float(xv))) for xv in x_pts], dtype=float)
    except Exception:
        f_pts = np.array([float(fn(float(xv))) for xv in x_pts], dtype=float)

    j_min = min(0, int(math.floor(lo / dx_f + 1e-12)))
    j_max = max(0, int(math.ceil(hi / dx_f - 1e-12)))
    vals = np.zeros(j_max - j_min + 1, dtype=float)
    for idx_seg in range(x_pts.size - 1):
        x0_seg = float(x_pts[idx_seg])
        x1_seg = float(x_pts[idx_seg + 1])
        seg_len = x1_seg - x0_seg
        if seg_len <= 1e-14 * dx_f:
            continue
        f0 = float(f_pts[idx_seg])
        f1 = float(f_pts[idx_seg + 1])
        m = int(math.floor(0.5 * (x0_seg + x1_seg) / dx_f))
        s0 = (x0_seg - m * dx_f) / dx_f
        s1 = (x1_seg - m * dx_f) / dx_f
        int_right = (seg_len / dx_f) * ((f0 * (2.0 * s0 + s1) + f1 * (s0 + 2.0 * s1)) / 6.0)
        int_left = (seg_len / dx_f) * (0.5 * (f0 + f1)) - int_right
        if j_min <= m <= j_max:
            vals[m - j_min] += int_left
        if j_min <= m + 1 <= j_max:
            vals[m + 1 - j_min] += int_right

    # Preserve signed or non-negative normalized weights
    v_sum = float(np.sum(vals))
    if abs(v_sum) <= 1e-30:
        return delta_kernel(dx_f, kind="user_defined_convolution")
    weights = vals / v_sum
    return ConvolutionKernel(
        samples=weights / dx_f,
        dx=dx_f,
        origin_idx=-j_min,
        area=1.0,
        kind="user_defined_convolution",
    )


def user_defined_convolution(
    x: np.ndarray,
    y: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray] | Callable[[float], float],
    x_min: float,
    x_max: float,
    *,
    normalize: bool = True,
) -> np.ndarray:
    """Convolve ``y(x)`` with user kernel ``fn(X)`` on ``[x_min, x_max]``."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.shape != y_arr.shape or x_arr.ndim != 1:
        raise ValueError("x and y must be 1D arrays of identical shape")
    if x_arr.size < 2:
        return y_arr.copy()
    dx = float(abs(x_arr[1] - x_arr[0]))
    kernel = user_defined_kernel(dx, fn, x_min, x_max)
    out = convolve_with_kernel(y_arr, kernel, apply_area=True)
    if normalize:
        area_in = float(np.sum(y_arr) * dx)
        area_out = float(np.sum(out) * dx)
        if abs(area_in) > 0.0 and abs(area_out) > 0.0:
            out = out * (area_in / area_out)
    return out


def modify_peak(
    x: np.ndarray,
    y: np.ndarray,
    eqn_fn: Callable[[Any, Any], Any],
    *,
    min_x: float | None = None,
    max_x: float | None = None,
    renormalize: bool = True,
    target_area: float | None = None,
    coord_x: np.ndarray | None = None,
) -> np.ndarray:
    """Pointwise transform ``y`` via ``eqn_fn(x_val, y_val)`` with optional area normalization.

    Note: ``min_x`` / ``max_x`` (``current_peak_min_x`` / ``current_peak_max_x``) are accepted
    for API compatibility as peak-buffer generation bounds; TOPAS evaluates ``modify_peak_eqn``
    across the full peak array without masking outside ``[min_x, max_x]``.
    """
    _ = min_x, max_x
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.shape != y_arr.shape or x_arr.ndim != 1:
        raise ValueError("x and y must be 1D arrays of identical shape")
    if x_arr.size == 0:
        return y_arr.copy()

    cx = np.asarray(coord_x, dtype=float) if coord_x is not None else x_arr
    if cx.shape != x_arr.shape:
        raise ValueError("coord_x must match x shape")

    try:
        res = eqn_fn(cx, y_arr)
        res_arr = np.asarray(res, dtype=float)
        if res_arr.shape == y_arr.shape:
            out = res_arr.copy()
        else:
            out = np.array([float(eqn_fn(float(xv), float(yv))) for xv, yv in zip(cx, y_arr)], dtype=float)
    except Exception:
        out = np.array([float(eqn_fn(float(xv), float(yv))) for xv, yv in zip(cx, y_arr)], dtype=float)

    if renormalize and x_arr.size >= 2:
        dx = float(abs(x_arr[1] - x_arr[0]))
        if target_area is not None:
            desired = float(target_area)
        else:
            desired = float(np.sum(y_arr) * dx)
        actual = float(np.sum(out) * dx)
        if abs(desired) > 0.0 and abs(actual) > 0.0:
            out = out * (desired / actual)
    return out


def convolve_with_kernel(
    y: np.ndarray,
    kernel: ConvolutionKernel,
    *,
    apply_area: bool = True,
) -> np.ndarray:
    """Convolve 1D profile ``y`` with ``kernel`` using direct Numba or FFT linear convolution."""
    y_arr = np.ascontiguousarray(y, dtype=np.float64)
    if y_arr.size == 0:
        return y_arr.copy()

    w = np.ascontiguousarray(kernel.weights, dtype=np.float64)
    if not apply_area and abs(kernel.area) > 0.0:
        w = w / float(kernel.area)

    if w.size == 1 and kernel.origin_idx == 0:
        return y_arr * w[0]

    if w.size <= 128 and y_arr.size * w.size <= 65536:
        return _direct_convolve_1d_njit(y_arr, w, int(kernel.origin_idx))

    n_full = y_arr.size + w.size - 1
    if n_full <= 1:
        full = y_arr * w
    else:
        n_fft = 1 << (n_full - 1).bit_length()
        full = np.fft.irfft(np.fft.rfft(y_arr, n_fft) * np.fft.rfft(w, n_fft), n_fft)[:n_full]
    start = int(kernel.origin_idx)
    end = start + y_arr.size
    if start < 0 or end > full.size:
        out = np.zeros(y_arr.size, dtype=np.float64)
        src_lo = max(0, start)
        src_hi = min(full.size, end)
        dst_lo = src_lo - start
        dst_hi = dst_lo + (src_hi - src_lo)
        if src_hi > src_lo:
            out[dst_lo:dst_hi] = full[src_lo:src_hi]
        return out
    return np.ascontiguousarray(full[start:end], dtype=np.float64)


# ---------------------------------------------------------------------------
# RPN Peak Stack & Pipeline Execution
# ---------------------------------------------------------------------------


class RpnPeakStack:
    """RPN stack of 1D peak buffers supporting TOPAS peak-stack operations."""

    def __init__(self, initial: np.ndarray | None = None) -> None:
        self._stack: list[np.ndarray] = []
        if initial is not None:
            self._stack.append(np.asarray(initial, dtype=np.float64).copy())

    def __len__(self) -> int:
        return len(self._stack)

    def push(self, peak: np.ndarray | None = None) -> None:
        """Push ``peak`` onto the stack, or duplicate the current top peak if ``peak is None``."""
        if peak is None:
            if not self._stack:
                raise ValueError("RPN peak stack underflow: push_peak requires an existing peak on the stack")
            self._stack.append(self._stack[-1].copy())
        else:
            self._stack.append(np.asarray(peak, dtype=np.float64).copy())

    def top(self) -> np.ndarray:
        """Return the active top peak array."""
        if not self._stack:
            raise ValueError("RPN peak stack underflow: stack is empty")
        return self._stack[-1]

    def replace_top(self, peak: np.ndarray) -> None:
        if not self._stack:
            raise ValueError("RPN peak stack underflow: stack is empty")
        self._stack[-1] = np.asarray(peak, dtype=np.float64).copy()

    def bring_2nd_to_top(self) -> None:
        """Swap the top two peaks on the stack (``bring_2nd_peak_to_top``)."""
        if len(self._stack) < 2:
            raise ValueError(
                "RPN peak stack underflow: bring_2nd_peak_to_top requires at least two peaks on the stack"
            )
        self._stack[-1], self._stack[-2] = self._stack[-2], self._stack[-1]

    def add_pop_1st_2nd(self) -> None:
        """Add top two peaks (``2nd + 1st``), pop both, and leave sum on top."""
        if len(self._stack) < 2:
            raise ValueError(
                "RPN peak stack underflow: add_pop_1st_2nd_peak requires at least two peaks on the stack"
            )
        top_arr = self._stack.pop()
        self._stack[-1] = self._stack[-1] + top_arr

    def scale_top(self, factor: float) -> None:
        """Multiply top peak samples by ``factor``."""
        if not self._stack:
            raise ValueError("RPN peak stack underflow: scale_top_peak requires at least one peak on the stack")
        self._stack[-1] = self._stack[-1] * float(factor)

    def set_top_area(self, area: float, dx: float) -> None:
        """Rescale top peak so its discrete integral ``sum(top) * dx`` equals ``area``."""
        if not self._stack:
            raise ValueError("RPN peak stack underflow: set_top_peak_area requires at least one peak on the stack")
        dx_f = _validate_dx(dx)
        cur_area = float(np.sum(self._stack[-1]) * dx_f)
        if abs(cur_area) > 1e-30:
            self._stack[-1] = self._stack[-1] * (float(area) / cur_area)


def _estimate_op_half_width(op: ConvOp, x0: float, rs: float) -> float:
    if isinstance(op, HatConvOp):
        return 0.5 * abs(op.width) * op.num_hats
    if isinstance(op, StackedHatsConvOp):
        if op.hats is not None:
            return max([abs(s) for _k, s, _h in op.hats] + [0.0])
        w_max = max([abs(x[0] if isinstance(x, tuple) else x) * 0.5 for x in op.whole_hats] + [0.0])
        h_max = max([abs(x[0] if isinstance(x, tuple) else x) for x in op.half_hats] + [0.0])
        return max(w_max, h_max)
    if isinstance(op, ExpConvConstOp):
        return abs(op.limit) if op.limit is not None else abs(op.const)
    if isinstance(op, (OneOnXConvOp, CirclesConvOp)):
        return abs(op.value)
    if isinstance(op, AxialConvOp):
        th2 = math.radians(x0)
        sin_2th = max(abs(math.sin(th2)), 1e-3)
        eff_rs = op.rs if op.rs is not None else rs
        eff_rp = op.rp if op.rp is not None else eff_rs
        g1 = 0.0 if op.primary_soller_angle == 0.0 else 0.5 * (op.filament_length + op.sample_length) / eff_rp
        if op.primary_soller_angle is not None and op.primary_soller_angle > 0.0:
            g1 = min(g1, 0.5 * math.radians(op.primary_soller_angle))
        g2 = 0.0 if op.secondary_soller_angle == 0.0 else 0.5 * (op.sample_length + op.receiving_slit_length) / eff_rs
        if op.secondary_soller_angle is not None and op.secondary_soller_angle > 0.0:
            g2 = min(g2, 0.5 * math.radians(op.secondary_soller_angle))
        return math.degrees(0.5 * (g1 * g1 + g2 * g2) / abs(math.tan(th2) if abs(math.tan(th2)) > 1e-4 else 1e4) + g1 * g2 / sin_2th) + 0.1
    if isinstance(op, CapillaryConvOp):
        eff_rs = op.rs if op.rs is not None else rs
        half_deg = 0.5 * math.degrees(op.diameter_mm / eff_rs)
        if op.beam_mode == "divergent":
            half_deg *= 2.0 * abs(math.cos(math.radians(0.5 * x0)))
        elif op.beam_mode == "convergent":
            half_deg *= 2.0 * abs(math.sin(math.radians(0.5 * x0)))
        return half_deg + 0.05
    if isinstance(op, LpsdConvOp):
        if op.th2_range_deg <= 0.0 or op.eq_div_deg <= 0.0 or op.eq_sample_len_mm <= 0.0:
            return 0.0
        eff_rs = op.rs if op.rs is not None else rs
        th0 = 0.5 * math.radians(x0)
        sin_th0 = max(abs(math.sin(th0)), 1e-4)
        alpha_rad = math.radians(op.th2_range_deg)
        gamma_rad = math.radians(op.eq_div_deg)
        s_est = min(0.5 * op.eq_sample_len_mm, 0.5 * gamma_rad * eff_rs / sin_th0)
        est_rad = 2.0 * (s_est / eff_rs) * math.sin(0.25 * alpha_rad) + 0.6 * (s_est / eff_rs) ** 2 / max(
            abs(math.tan(th0)), 0.05
        )
        return math.degrees(est_rad) + 0.05
    if isinstance(op, GaussConvOp):
        return 4.0 * abs(op.fwhm)
    if isinstance(op, LorConvOp):
        return 15.0 * abs(op.fwhm)
    if isinstance(op, FtConvOp):
        return abs(op.x_axis_range)
    if isinstance(op, UserDefinedConvOp):
        lo_u = -abs(float(op.x_min))
        hi_u = max(0.0, float(op.x_max))
        return max(abs(lo_u), abs(hi_u))
    return 0.0


_KERNEL_CACHE_MAXSIZE = 4096
_COMPOSED_INSTR_CACHE_MAXSIZE = 2048
_KERNEL_CACHE: OrderedDict[tuple[Any, ...], ConvolutionKernel] = OrderedDict()
_COMPOSED_INSTR_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_ZERO_SIGNAL_SENTINEL = object()
_LINEAR_CACHEABLE_OPS = (
    AxialConvOp,
    CirclesConvOp,
    HatConvOp,
    StackedHatsConvOp,
    OneOnXConvOp,
    ExpConvConstOp,
    CapillaryConvOp,
    LpsdConvOp,
    GaussConvOp,
    LorConvOp,
)


def _kernel_cache_key(
    op: ConvOp,
    x0: float,
    dx_f: float,
    rs: float,
    rp: float | None,
    need_raw_weight_sum: bool,
) -> tuple[Any, ...] | None:
    if isinstance(op, HatConvOp):
        return ("hat", float(op.width), int(op.num_hats), dx_f, bool(need_raw_weight_sum))
    if isinstance(op, CirclesConvOp):
        return ("circles", float(op.value), dx_f, bool(need_raw_weight_sum))
    if isinstance(op, OneOnXConvOp):
        return ("one_on_x", float(op.value), dx_f, bool(need_raw_weight_sum))
    if isinstance(op, ExpConvConstOp):
        lim = float(op.limit) if op.limit is not None else None
        return ("exp_conv", float(op.const), lim, dx_f, bool(need_raw_weight_sum))
    if isinstance(op, StackedHatsConvOp):
        wh = tuple(tuple(x) if isinstance(x, (list, tuple)) else float(x) for x in op.whole_hats)
        hh = tuple(tuple(x) if isinstance(x, (list, tuple)) else float(x) for x in op.half_hats)
        hs = (
            tuple(tuple(x) if isinstance(x, (list, tuple)) else x for x in op.hats)
            if op.hats is not None
            else None
        )
        return ("stacked_hats", wh, hh, hs, dx_f, bool(need_raw_weight_sum))
    if isinstance(op, GaussConvOp):
        return ("gauss", float(op.fwhm), bool(op.force_positive_fwhm), dx_f)
    if isinstance(op, LorConvOp):
        ym = float(op.ymin_on_ymax) if op.ymin_on_ymax is not None else None
        return ("lor", float(op.fwhm), ym, bool(op.force_positive_fwhm), dx_f)
    if isinstance(op, AxialConvOp):
        eff_rs = float(op.rs if op.rs is not None else rs)
        eff_rp = float(op.rp if op.rp is not None else (rp if rp is not None else eff_rs))
        return (
            "axial",
            float(x0),
            float(op.filament_length),
            float(op.sample_length),
            float(op.receiving_slit_length),
            float(op.primary_soller_angle) if op.primary_soller_angle is not None else None,
            float(op.secondary_soller_angle) if op.secondary_soller_angle is not None else None,
            eff_rs,
            eff_rp,
            int(op.axial_n_beta),
            dx_f,
            bool(need_raw_weight_sum),
        )
    if isinstance(op, CapillaryConvOp):
        eff_rs = float(op.rs if op.rs is not None else rs)
        return (
            "capillary",
            float(x0),
            float(op.diameter_mm),
            float(op.u_cm_inv),
            eff_rs,
            op.beam_mode,
            bool(op.apply_attenuation),
            bool(op.discrete_step_scaling),
            dx_f,
        )
    if isinstance(op, LpsdConvOp):
        eff_rs = float(op.rs if op.rs is not None else rs)
        return (
            "lpsd",
            float(x0),
            float(op.th2_range_deg),
            float(op.eq_div_deg),
            float(op.eq_sample_len_mm),
            eff_rs,
            bool(op.beam_spill_correct_intensity),
            dx_f,
        )
    return None


def _get_cached_kernel(
    op: ConvOp,
    x0: float,
    dx: float,
    *,
    rs: float,
    rp: float | None,
    need_raw_weight_sum: bool = False,
) -> ConvolutionKernel | None:
    dx_f = float(dx)
    key = _kernel_cache_key(op, x0, dx_f, float(rs), float(rp) if rp is not None else None, need_raw_weight_sum)
    if key is not None:
        cached = _KERNEL_CACHE.get(key)
        if cached is not None:
            _KERNEL_CACHE.move_to_end(key)
            return cached
    kern = _build_kernel_for_op(
        op,
        x0,
        dx_f,
        rs=rs,
        rp=rp,
        need_raw_weight_sum=need_raw_weight_sum,
    )
    if key is not None and kern is not None:
        _KERNEL_CACHE[key] = kern
        if len(_KERNEL_CACHE) > _KERNEL_CACHE_MAXSIZE:
            _KERNEL_CACHE.popitem(last=False)
    return kern


def _compose_linear_kernels(kernels: Sequence[ConvolutionKernel], dx: float) -> ConvolutionKernel:
    if len(kernels) == 1:
        return kernels[0]
    w_tot = np.asarray(kernels[0].weights, dtype=np.float64)
    origin_tot = int(kernels[0].origin_idx)
    area_tot = float(kernels[0].area)
    for k in kernels[1:]:
        wk = np.asarray(k.weights, dtype=np.float64)
        if w_tot.size * wk.size > 65536:
            n_full = w_tot.size + wk.size - 1
            n_fft = 1 << (n_full - 1).bit_length()
            w_tot = np.fft.irfft(np.fft.rfft(w_tot, n_fft) * np.fft.rfft(wk, n_fft), n_fft)[:n_full]
        else:
            w_tot = np.convolve(w_tot, wk, mode="full")
        origin_tot += int(k.origin_idx)
        area_tot *= float(k.area)
    return _kernel_from_binned_weights(
        w_tot,
        dx,
        origin_tot,
        kind="composed_instr",
        target_area=area_tot,
        trim_tol=1e-15,
    )


def _get_composed_instr_kernel(
    instr_ops: tuple[ConvOp, ...],
    x0_val: float,
    dx: float,
    rs: float,
    rp: float | None,
) -> Any:
    eff_rp = float(rp) if rp is not None else float(rs)
    dx_f = float(dx)
    op_keys = tuple(
        _kernel_cache_key(op, x0_val, dx_f, float(rs), eff_rp, False) or (id(op),)
        for op in instr_ops
    )
    ckey = (op_keys, float(x0_val), dx_f, float(rs), eff_rp)
    cached = _COMPOSED_INSTR_CACHE.get(ckey)
    if cached is not None:
        _COMPOSED_INSTR_CACHE.move_to_end(ckey)
        return cached
    kerns: list[ConvolutionKernel] = []
    for op in instr_ops:
        kern = _get_cached_kernel(op, x0_val, dx, rs=rs, rp=rp, need_raw_weight_sum=False)
        if kern is not None:
            if float(kern.raw_weight_sum) == 0.0:
                _COMPOSED_INSTR_CACHE[ckey] = _ZERO_SIGNAL_SENTINEL
                if len(_COMPOSED_INSTR_CACHE) > _COMPOSED_INSTR_CACHE_MAXSIZE:
                    _COMPOSED_INSTR_CACHE.popitem(last=False)
                return _ZERO_SIGNAL_SENTINEL
            kerns.append(kern)
    if not kerns:
        res: Any = None
    else:
        res = _compose_linear_kernels(kerns, float(dx))
    _COMPOSED_INSTR_CACHE[ckey] = res
    if len(_COMPOSED_INSTR_CACHE) > _COMPOSED_INSTR_CACHE_MAXSIZE:
        _COMPOSED_INSTR_CACHE.popitem(last=False)
    return res


def _build_kernel_for_op(
    op: ConvOp,
    x0: float,
    dx: float,
    *,
    rs: float,
    rp: float | None,
    need_raw_weight_sum: bool = True,
) -> ConvolutionKernel | None:
    if isinstance(op, AxialConvOp):
        eff_rs = op.rs if op.rs is not None else rs
        eff_rp = op.rp if op.rp is not None else (rp if rp is not None else eff_rs)
        return axial_conv_kernel(
            x0,
            op.filament_length,
            op.sample_length,
            op.receiving_slit_length,
            dx,
            primary_soller_angle=op.primary_soller_angle,
            secondary_soller_angle=op.secondary_soller_angle,
            rs=eff_rs,
            rp=eff_rp,
            axial_n_beta=op.axial_n_beta,
            need_raw_weight_sum=need_raw_weight_sum,
        )
    if isinstance(op, CirclesConvOp):
        return circles_conv_kernel(op.value, dx)
    if isinstance(op, HatConvOp):
        return hat_kernel(op.width, dx, num_hats=op.num_hats)
    if isinstance(op, StackedHatsConvOp):
        return stacked_hats_kernel(op.whole_hats, op.half_hats, dx, hats=op.hats)
    if isinstance(op, OneOnXConvOp):
        return one_on_x_kernel(op.value, dx)
    if isinstance(op, ExpConvConstOp):
        return exp_conv_const_kernel(op.const, dx, exp_limit=op.limit)
    if isinstance(op, CapillaryConvOp):
        eff_rs = op.rs if op.rs is not None else rs
        return capillary_kernel(
            x0,
            op.diameter_mm,
            op.u_cm_inv,
            dx,
            rs=eff_rs,
            beam_mode=op.beam_mode,
            normalize=not op.apply_attenuation,
            apply_attenuation=op.apply_attenuation,
            discrete_step_scaling=op.discrete_step_scaling,
        )
    if isinstance(op, LpsdConvOp):
        eff_rs = op.rs if op.rs is not None else rs
        return lpsd_kernel(
            x0,
            op.th2_range_deg,
            op.eq_div_deg,
            op.eq_sample_len_mm,
            dx,
            rs=eff_rs,
            beam_spill_correct_intensity=op.beam_spill_correct_intensity,
        )
    if isinstance(op, GaussConvOp):
        return gauss_kernel(op.fwhm, dx, force_positive_fwhm=op.force_positive_fwhm)
    if isinstance(op, LorConvOp):
        return lor_kernel(
            op.fwhm,
            dx,
            ymin_on_ymax=op.ymin_on_ymax,
            force_positive_fwhm=op.force_positive_fwhm,
        )
    if isinstance(op, UserDefinedConvOp):
        lo_u = -abs(float(op.x_min))
        hi_u = max(0.0, float(op.x_max))
        return user_defined_kernel(dx, op.fn, lo_u, hi_u)
    return None


def _eval_base_peak_grid(
    u_grid: np.ndarray,
    x0_val: float,
    dx: float,
    peak_type: PeakTypeSpec | None,
    comp_lor_fwhm: float,
    comp_gauss_fwhm: float,
    lh_ratio: float,
    *,
    force_analytical_area: bool = False,
    ops_for_extra: Sequence[ConvOp] = (),
) -> tuple[np.ndarray, bool, list[ConvOp]]:
    """Evaluate a single base peak profile onto ``u_grid`` without pre-interpolation."""
    eff_comp_g = float(comp_gauss_fwhm)
    eff_comp_l = float(comp_lor_fwhm)
    eff_peak_type = peak_type
    use_delta = False
    if eff_peak_type is not None:
        l_scale = max(1.0, abs(eff_comp_l) + abs(float(eff_peak_type.lor_fwhm)))
        g_scale = max(1.0, abs(eff_comp_g) + abs(float(eff_peak_type.gauss_fwhm)))
        if 0.0 < abs(eff_comp_g) <= 1e-12 * l_scale:
            eff_comp_g = 0.0
        if 0.0 < abs(eff_comp_l) <= 1e-12 * g_scale:
            eff_comp_l = 0.0
        pt_g = float(eff_peak_type.gauss_fwhm)
        pt_l = float(eff_peak_type.lor_fwhm)
        new_pt_g = 0.0 if (0.0 < abs(pt_g) <= 1e-12 * l_scale) else pt_g
        new_pt_l = 0.0 if (0.0 < abs(pt_l) <= 1e-12 * g_scale) else pt_l
        if force_analytical_area and eff_peak_type.kind in ("fp", "pv") and eff_peak_type.numerical_area:
            eff_peak_type = _dc_replace(
                eff_peak_type,
                gauss_fwhm=new_pt_g,
                lor_fwhm=new_pt_l,
                numerical_area=False,
            )
        elif new_pt_g != pt_g or new_pt_l != pt_l:
            eff_peak_type = _dc_replace(eff_peak_type, gauss_fwhm=new_pt_g, lor_fwhm=new_pt_l)

        if eff_peak_type.kind == "fp":
            if (
                eff_comp_l + float(eff_peak_type.lor_fwhm) == 0.0
                and eff_comp_g == 0.0
                and float(eff_peak_type.gauss_fwhm) == 0.0
            ):
                use_delta = True
        elif eff_peak_type.kind == "pv":
            if (
                float(eff_peak_type.params.get("pv_fwhm", 0.0)) == 0.0
                and float(eff_peak_type.lor_fwhm) == 0.0
                and float(eff_peak_type.gauss_fwhm) == 0.0
            ):
                use_delta = True

    extra_sample_ops: list[ConvOp] = []
    if eff_peak_type is not None and not use_delta:
        handled_fp_tail = False
        if (
            eff_peak_type.kind == "fp"
            and not eff_peak_type.more_accurate_voigt
            and not eff_peak_type.numerical_lor_gauss_conv
        ):
            raw_pt_l = float(eff_peak_type.lor_fwhm)
            raw_pt_g = float(eff_peak_type.gauss_fwhm)
            if eff_peak_type.force_positive_fwhm or (
                eff_comp_g >= 0.0 and raw_pt_g >= 0.0 and eff_comp_l >= 0.0 and raw_pt_l >= 0.0
            ):
                l_eff = abs(eff_comp_l + raw_pt_l) if eff_peak_type.force_positive_fwhm else (eff_comp_l + raw_pt_l)
                g_pt = abs(raw_pt_g) if eff_peak_type.force_positive_fwhm else raw_pt_g
                g_eff = math.hypot(eff_comp_g, g_pt)
                if l_eff > 0.0 and 0.0 < g_eff < (0.0005 / 0.9995) * l_eff:
                    t_v = l_eff / (g_eff + l_eff)
                    u_v = max(0.0, min(1.0, (t_v - 0.9995) / 0.0005))
                    fh_v = float(_VOIGT_TABLE_FH[-1]) * (1.0 - u_v) + 1.0 * u_v
                    eta_v = float(_VOIGT_TABLE_FETA[-1]) * (1.0 - u_v) + 1.0 * u_v
                    result_u = pv_profile(
                        u_grid,
                        x0_val,
                        (g_eff + l_eff) * fh_v,
                        eta_v,
                        force_positive_fwhm=eff_peak_type.force_positive_fwhm,
                        numerical_area=eff_peak_type.numerical_area,
                    )
                    handled_fp_tail = True
        if not handled_fp_tail:
            result_u = eff_peak_type.evaluate(
                u_grid,
                x0_val,
                comp_lor_fwhm=eff_comp_l,
                comp_gauss_fwhm=eff_comp_g,
                lh_ratio=lh_ratio,
            )
        if eff_peak_type.kind in ("spv", "spvii", "pvii"):
            has_explicit_g = any(isinstance(op, GaussConvOp) for op in ops_for_extra)
            has_explicit_l = any(isinstance(op, LorConvOp) for op in ops_for_extra)
            if not has_explicit_g and eff_peak_type.gauss_fwhm != 0.0:
                extra_sample_ops.append(
                    GaussConvOp(eff_peak_type.gauss_fwhm, force_positive_fwhm=eff_peak_type.force_positive_fwhm)
                )
            if not has_explicit_l and eff_peak_type.lor_fwhm != 0.0:
                extra_sample_ops.append(
                    LorConvOp(eff_peak_type.lor_fwhm, force_positive_fwhm=eff_peak_type.force_positive_fwhm)
                )
    else:
        result_u = np.zeros_like(u_grid)
        pos = (x0_val - u_grid[0]) / dx
        i0 = int(math.floor(pos))
        frac = pos - i0
        if 0 <= i0 < result_u.size:
            result_u[i0] += (1.0 - frac) / dx
        if 0 <= i0 + 1 < result_u.size:
            result_u[i0 + 1] += frac / dx
    return result_u, use_delta, extra_sample_ops


def _smooth_ymin_clip(arr: np.ndarray, thresh: float, eps: float = 0.05) -> np.ndarray:
    """C^1 smoothstep taper over [(1-eps)*thresh, (1+eps)*thresh] to prevent FD Jacobian spikes."""
    if thresh <= 0.0:
        return arr
    lo = (1.0 - eps) * thresh
    span = (1.0 + eps) * thresh - lo
    if span <= 0.0:
        return np.where(arr >= thresh, arr, 0.0)
    t = np.clip((arr - lo) / span, 0.0, 1.0)
    return arr * (t * t * (3.0 - 2.0 * t))


def convolve_peak_pipeline(
    x_grid: np.ndarray,
    y_init: np.ndarray | None = None,
    ops: Sequence[ConvOp] = (),
    *,
    x0: float = 0.0,
    th_rad: float | None = None,
    peak_calc_step: float | None = None,
    rs: float = _DEFAULT_RS_MM,
    rp: float | None = None,
    peak_type: PeakTypeSpec | None = None,
    comp_lor_fwhm: float = 0.0,
    comp_gauss_fwhm: float = 0.0,
    lh_ratio: float = 1.0,
    normalize_output: bool = True,
    target_area: float = 1.0,
    coord_x_for_modify: np.ndarray | None = None,
    reference_lam_a: float | None = None,
    normalize_rpn_kernels: bool = False,
    apply_modify_before_convolutions: bool = False,
    ymin_on_ymax: float | None = None,
    ymin_ref_peak_max: float | None = None,
    emission_lines: Sequence[tuple[float, float, float, float, float]] | None = None,
) -> np.ndarray:
    """Execute the full M3.2 numerical convolution + RPN stack pipeline on a peak."""
    x_out = np.asarray(x_grid, dtype=float)
    if x_out.ndim != 1 or x_out.size == 0:
        raise ValueError("x_grid must be a non-empty 1D array")

    th_val = float(th_rad) if th_rad is not None else math.radians(0.5 * float(x0))
    x0_val = float(x0) if x0 != 0.0 or th_rad is None else 2.0 * math.degrees(th_val)

    # Determine internal uniform step dx
    if peak_calc_step is not None and peak_calc_step > 0.0:
        dx = float(peak_calc_step)
    elif x_out.size >= 2:
        dx = float(abs(x_out[1] - x_out[0]))
    else:
        dx = 0.01

    can_compose_linear = (
        y_init is None
        and len(ops) > 0
        and all(isinstance(op, _LINEAR_CACHEABLE_OPS) for op in ops)
    )
    if can_compose_linear:
        hat_ops = tuple(op for op in ops if isinstance(op, HatConvOp))
        need_sub_hat = dx > 0.005 and any(abs(float(op.width)) > 0.0 for op in hat_ops)
        if need_sub_hat:
            other_ops = tuple(op for op in ops if not isinstance(op, HatConvOp))
            instr_ops = tuple(op for op in other_ops if not isinstance(op, (GaussConvOp, LorConvOp)))
            sample_ops_base = [op for op in other_ops if isinstance(op, (GaussConvOp, LorConvOp))]
            ops_for_extra = other_ops
        else:
            instr_ops = tuple(op for op in ops if not isinstance(op, (GaussConvOp, LorConvOp)))
            sample_ops_base = [op for op in ops if isinstance(op, (GaussConvOp, LorConvOp))]
            ops_for_extra = ops

        k_instr = (
            _get_composed_instr_kernel(instr_ops, x0_val, dx, rs, rp)
            if instr_ops
            else None
        )
        if k_instr is _ZERO_SIGNAL_SENTINEL:
            return np.zeros(x_out.shape, dtype=np.float64)

        pad_deg = sum(_estimate_op_half_width(op, x0_val, rs) for op in ops)
        if peak_type is not None and peak_type.kind in ("fp", "pv"):
            if peak_type.kind == "fp":
                lor_w = abs(float(comp_lor_fwhm) + float(peak_type.lor_fwhm))
            else:
                lor_w = abs(float(peak_type.lor_fwhm)) + abs(float(peak_type.params.get("pv_fwhm", 0.0)))
            if lor_w > 0.0:
                if x0_val > 180.0 or lor_w > 5.0:
                    pad_deg = max(pad_deg, min(25.0 * lor_w, 5000.0 * dx))
                else:
                    pad_deg = max(pad_deg, min(25.0 * lor_w, 20.0))
        if emission_lines:
            x0_em_vals = [float(el[1]) for el in emission_lines]
            span_lo = min(float(np.min(x_out)), x0_val - 2.0, min(x0_em_vals) - 2.0) - pad_deg
            span_hi = max(float(np.max(x_out)), x0_val + 2.0, max(x0_em_vals) + 2.0) + pad_deg
        else:
            span_lo = min(float(np.min(x_out)), x0_val - 2.0) - pad_deg
            span_hi = max(float(np.max(x_out)), x0_val + 2.0) + pad_deg
        n_lo = int(math.ceil((x0_val - span_lo) / dx))
        n_hi = int(math.ceil((span_hi - x0_val) / dx))
        u_grid = x0_val + np.arange(-n_lo, n_hi + 1, dtype=np.float64) * dx

        if need_sub_hat:
            sub = max(1, int(math.ceil(dx / 0.005)))
            dx_s = dx / float(sub)
            pad_hat_steps = max(
                4,
                int(math.ceil(sum(_estimate_op_half_width(op, x0_val, rs) for op in hat_ops) / dx)) + 2,
            )
            u_sub = (
                x0_val
                + np.arange(
                    -n_lo * sub - pad_hat_steps * sub,
                    n_hi * sub + pad_hat_steps * sub + 1,
                    dtype=np.float64,
                )
                * dx_s
            )
            k_hat = _get_composed_instr_kernel(hat_ops, x0_val, dx_s, rs, rp)
            if k_hat is _ZERO_SIGNAL_SENTINEL:
                return np.zeros(x_out.shape, dtype=np.float64)
            sub_off = pad_hat_steps * sub
        else:
            sub = 1
            dx_s = dx
            u_sub = u_grid
            k_hat = None
            sub_off = 0

        def _eval_line(
            x0_l: float, cl_l: float, cg_l: float, lh_l: float, force_an: bool
        ) -> tuple[np.ndarray, bool, list[ConvOp]]:
            pu_sub, d_k, ex_k = _eval_base_peak_grid(
                u_sub, x0_l, dx_s, peak_type, cl_l, cg_l, lh_l,
                force_analytical_area=force_an, ops_for_extra=ops_for_extra,
            )
            if sub > 1:
                if k_hat is not None:
                    pu_sub = convolve_with_kernel(pu_sub, k_hat, apply_area=True)
                pu = pu_sub[sub_off : sub_off + u_grid.size * sub : sub].copy()
            else:
                pu = pu_sub
            return pu, d_k, ex_k

        parts: list[tuple[float, np.ndarray]] = []
        extra_sample_ops: list[ConvOp] = []
        use_delta = False
        if emission_lines:
            if len(emission_lines) == 1:
                w_0, x0_0, cl_0, cg_0, lh_0 = emission_lines[0]
                pu_0, use_delta, extra_sample_ops = _eval_line(x0_0, cl_0, cg_0, lh_0, False)
                parts.append((float(w_0), pu_0))
            else:
                for idx_em, (w_k, x0_k, cl_k, cg_k, lh_k) in enumerate(emission_lines):
                    if w_k == 0.0:
                        continue
                    pu_k, d_k, ex_k = _eval_line(x0_k, cl_k, cg_k, lh_k, True)
                    parts.append((float(w_k), pu_k))
                    if d_k:
                        use_delta = True
                    if idx_em == 0 or not extra_sample_ops:
                        extra_sample_ops = ex_k
        else:
            pu_0, use_delta, extra_sample_ops = _eval_line(
                x0_val, comp_lor_fwhm, comp_gauss_fwhm, lh_ratio, False
            )
            parts.append((1.0, pu_0))

        def _apply_rest(arr: np.ndarray) -> tuple[np.ndarray, float]:
            ascale = 1.0
            res_u = arr
            for sop in extra_sample_ops:
                skern = _get_cached_kernel(sop, x0_val, dx, rs=rs, rp=rp, need_raw_weight_sum=False)
                if skern is not None:
                    res_u = convolve_with_kernel(res_u, skern, apply_area=True)
                    if abs(skern.area - 1.0) > 1e-12:
                        ascale *= skern.area
            if k_instr is not None:
                res_u = convolve_with_kernel(res_u, k_instr, apply_area=True)
                if abs(k_instr.area - 1.0) > 1e-12:
                    ascale *= k_instr.area
            for sop in sample_ops_base:
                skern = _get_cached_kernel(sop, x0_val, dx, rs=rs, rp=rp, need_raw_weight_sum=False)
                if skern is not None:
                    res_u = convolve_with_kernel(res_u, skern, apply_area=True)
                    if abs(skern.area - 1.0) > 1e-12:
                        ascale *= skern.area
            return res_u, ascale

        if not parts:
            return np.zeros(x_out.shape, dtype=np.float64)
        if len(parts) == 1:
            raw_sum = parts[0][1] * parts[0][0] if parts[0][0] != 1.0 else parts[0][1]
        else:
            raw_sum = np.zeros_like(u_grid)
            for w_k, pu_k in parts:
                raw_sum += w_k * pu_k

        retained_ratio = 1.0
        if ymin_on_ymax is not None and ymin_on_ymax > 0.0 and not use_delta and raw_sum.size > 0:
            pre_clip_area = float(np.sum(raw_sum) * dx)
            if pre_clip_area > 1e-30:
                if ymin_ref_peak_max is not None and ymin_ref_peak_max > 0.0:
                    ref_max = float(ymin_ref_peak_max)
                elif len(parts) > 1:
                    conv_sum, _ = _apply_rest(raw_sum)
                    ref_max = 0.5 * float(np.max(raw_sum)) + 0.5 * float(np.max(conv_sum))
                else:
                    ref_max = float(np.max(raw_sum))
                thresh = float(ymin_on_ymax) * ref_max
                if thresh > 0.0:
                    if len(parts) > 1:
                        clipped = np.zeros_like(raw_sum)
                        for w_k, pu_k in parts:
                            w_pu = w_k * pu_k
                            clipped += (
                                _smooth_ymin_clip(w_pu, thresh)
                                if dx <= 0.005
                                else np.where(w_pu >= thresh, w_pu, 0.0)
                            )
                    else:
                        clipped = (
                            _smooth_ymin_clip(raw_sum, thresh)
                            if dx <= 0.005
                            else np.where(raw_sum >= thresh, raw_sum, 0.0)
                        )
                    post_clip_area = float(np.sum(clipped) * dx)
                    retained_ratio = post_clip_area / pre_clip_area
                    if retained_ratio <= 0.0:
                        return np.zeros(x_out.shape, dtype=np.float64)
                    raw_sum = clipped

        result_u, area_scale_multiplier = _apply_rest(raw_sum)

        if normalize_output:
            desired_area = float(target_area) * retained_ratio * area_scale_multiplier
            cur_area = float(np.sum(result_u) * dx)
            if abs(desired_area) > 0.0 and abs(cur_area) > 0.0:
                result_u = result_u * (desired_area / cur_area)

        if u_grid.shape == x_out.shape and np.allclose(u_grid, x_out, rtol=1e-10, atol=1e-12):
            return result_u
        return np.interp(x_out, u_grid, result_u, left=0.0, right=0.0)

    # Check if y_init was explicitly supplied on x_out
    if y_init is not None:
        y_in_arr = np.asarray(y_init, dtype=float)
        if y_in_arr.shape != x_out.shape:
            raise ValueError("y_init shape must match x_grid shape")
        # If x_out is already uniform at dx and no upsampling needed, use padded working grid
        is_uniform = x_out.size >= 2 and np.allclose(np.diff(x_out), x_out[1] - x_out[0], rtol=1e-5, atol=1e-10)
        if is_uniform and abs(abs(x_out[1] - x_out[0]) - dx) <= 1e-9:
            pad_deg = sum(_estimate_op_half_width(op, x0_val, rs) for op in ops)
            n_pad = min(int(math.ceil(pad_deg / dx)) + 4, 4096) if pad_deg > 0.0 else 0
            ascending = bool(x_out[-1] >= x_out[0])
            x_sorted = x_out if ascending else x_out[::-1]
            y_sorted = y_in_arr if ascending else y_in_arr[::-1]
            if n_pad > 0:
                left_x = x_sorted[0] - np.arange(n_pad, 0, -1, dtype=float) * dx
                right_x = x_sorted[-1] + np.arange(1, n_pad + 1, dtype=float) * dx
                u_grid = np.concatenate([left_x, x_sorted, right_x])
                u_init = np.concatenate([np.zeros(n_pad), y_sorted, np.zeros(n_pad)])
            else:
                u_grid = x_sorted.copy()
                u_init = y_sorted.copy()
        else:
            u_min = float(np.min(x_out))
            u_max = float(np.max(x_out))
            u_grid = np.arange(u_min, u_max + 0.5 * dx, dx, dtype=float)
            order = np.argsort(x_out)
            u_init = np.interp(u_grid, x_out[order], y_in_arr[order], left=0.0, right=0.0)
        in_area = float(np.sum(u_init) * dx)
    else:
        # Synthesize base peak from PeakTypeSpec on padded uniform grid around x0_val
        pad_deg = sum(_estimate_op_half_width(op, x0_val, rs) for op in ops)
        if peak_type is not None and peak_type.kind in ("fp", "pv"):
            if peak_type.kind == "fp":
                lor_w = abs(float(comp_lor_fwhm) + float(peak_type.lor_fwhm))
            else:
                lor_w = abs(float(peak_type.lor_fwhm)) + abs(float(peak_type.params.get("pv_fwhm", 0.0)))
            if lor_w > 0.0:
                if x0_val > 180.0 or lor_w > 5.0:
                    pad_deg = max(pad_deg, min(25.0 * lor_w, 5000.0 * dx))
                else:
                    pad_deg = max(pad_deg, min(25.0 * lor_w, 20.0))
        if emission_lines:
            x0_em_vals = [float(el[1]) for el in emission_lines]
            span_lo = min(float(np.min(x_out)), x0_val - 2.0, min(x0_em_vals) - 2.0) - pad_deg
            span_hi = max(float(np.max(x_out)), x0_val + 2.0, max(x0_em_vals) + 2.0) + pad_deg
        else:
            span_lo = min(float(np.min(x_out)), x0_val - 2.0) - pad_deg
            span_hi = max(float(np.max(x_out)), x0_val + 2.0) + pad_deg
        n_lo = int(math.ceil((x0_val - span_lo) / dx))
        n_hi = int(math.ceil((span_hi - x0_val) / dx))
        u_grid = x0_val + np.arange(-n_lo, n_hi + 1, dtype=float) * dx
        if emission_lines:
            if len(emission_lines) == 1:
                w_0, x0_0, cl_0, cg_0, lh_0 = emission_lines[0]
                u_init, use_delta, extra_ops = _eval_base_peak_grid(
                    u_grid, x0_0, dx, peak_type, cl_0, cg_0, lh_0,
                    force_analytical_area=False, ops_for_extra=ops,
                )
                if w_0 != 1.0:
                    u_init = u_init * float(w_0)
            else:
                u_init = np.zeros_like(u_grid)
                use_delta = False
                extra_ops = []
                for idx_em, (w_k, x0_k, cl_k, cg_k, lh_k) in enumerate(emission_lines):
                    if w_k == 0.0:
                        continue
                    part_u, d_k, ex_k = _eval_base_peak_grid(
                        u_grid, x0_k, dx, peak_type, cl_k, cg_k, lh_k,
                        force_analytical_area=True, ops_for_extra=ops,
                    )
                    u_init += float(w_k) * part_u
                    if d_k:
                        use_delta = True
                    if idx_em == 0 or not extra_ops:
                        extra_ops = ex_k
        else:
            u_init, use_delta, extra_ops = _eval_base_peak_grid(
                u_grid, x0_val, dx, peak_type, comp_lor_fwhm, comp_gauss_fwhm, lh_ratio,
                force_analytical_area=False, ops_for_extra=ops,
            )
        if extra_ops:
            ops = tuple(extra_ops) + tuple(ops)
        retained_ratio_gen = 1.0
        if ymin_on_ymax is not None and ymin_on_ymax > 0.0 and not use_delta and u_init.size > 0:
            pre_clip_area_g = float(np.sum(u_init) * dx)
            ref_max_g = (
                float(ymin_ref_peak_max)
                if (ymin_ref_peak_max is not None and ymin_ref_peak_max > 0.0)
                else float(np.max(u_init))
            )
            thresh_g = float(ymin_on_ymax) * ref_max_g
            if thresh_g > 0.0 and pre_clip_area_g > 1e-30:
                u_init = (
                    _smooth_ymin_clip(u_init, thresh_g)
                    if dx <= 0.005
                    else np.where(u_init >= thresh_g, u_init, 0.0)
                )
                post_clip_area_g = float(np.sum(u_init) * dx)
                retained_ratio_gen = post_clip_area_g / pre_clip_area_g
                if retained_ratio_gen <= 0.0:
                    return np.zeros(x_out.shape, dtype=np.float64)
        in_area = float(target_area) * retained_ratio_gen

    # Coordinate grid for modify_peak_eqn
    if coord_x_for_modify is not None:
        if coord_x_for_modify.shape == u_grid.shape:
            mod_coord_x = coord_x_for_modify
        else:
            order = np.argsort(x_out)
            mod_coord_x = np.interp(u_grid, x_out[order], coord_x_for_modify[order])
    elif reference_lam_a is not None and reference_lam_a > 0.0 and abs(math.sin(th_val)) > 1e-12:
        # Map 2theta -> wavelength via Bragg's law at reference d-spacing = Lam / (2 sin th)
        d_ref = float(reference_lam_a) / (2.0 * math.sin(th_val))
        mod_coord_x = 2.0 * d_ref * np.sin(np.radians(0.5 * u_grid))
    else:
        mod_coord_x = u_grid

    if apply_modify_before_convolutions:
        pre_mods = [op for op in ops if isinstance(op, ModifyPeakOp) and op.before_convolutions]
        post_mods = [op for op in ops if isinstance(op, ModifyPeakOp) and not op.before_convolutions]
    else:
        pre_mods = []
        post_mods = [op for op in ops if isinstance(op, ModifyPeakOp)]
    main_ops = [op for op in ops if not isinstance(op, ModifyPeakOp)]
    has_stack_ops = any(isinstance(op, StackOp) for op in main_ops)

    stack = RpnPeakStack(u_init)
    for mop in pre_mods:
        stack.replace_top(
            modify_peak(
                u_grid,
                stack.top(),
                mop.eqn_fn,
                min_x=mop.min_x,
                max_x=mop.max_x,
                renormalize=True,
                coord_x=mod_coord_x,
            )
        )

    area_scale_multiplier = 1.0
    idx_op = 0
    n_ops = len(main_ops)
    while idx_op < n_ops:
        op = main_ops[idx_op]
        if isinstance(op, StackOp):
            if op.kind == "push":
                stack.push(None)
            elif op.kind == "bring_2nd_to_top":
                stack.bring_2nd_to_top()
            elif op.kind == "add_pop_1st_2nd":
                stack.add_pop_1st_2nd()
            elif op.kind == "scale_top":
                stack.scale_top(float(op.value if op.value is not None else 1.0))
            elif op.kind == "set_top_area":
                stack.set_top_area(float(op.value if op.value is not None else 1.0), dx)
            idx_op += 1
            continue

        if isinstance(op, FtConvOp):
            # Compose consecutive FtConvOps multiplicatively in Fourier space
            extra_terms: list[tuple[Any, Any, float, float]] = []
            j = idx_op + 1
            while j < n_ops and isinstance(main_ops[j], FtConvOp):
                nxt = main_ops[j]
                assert isinstance(nxt, FtConvOp)
                extra_terms.append((nxt.re_fn, nxt.im_fn, nxt.x_axis_range, nxt.ft_min))
                j += 1
            kern = ft_conv_kernel(
                dx,
                op.re_fn,
                op.x_axis_range,
                im_fn=op.im_fn,
                ft_min=op.ft_min,
                extra_terms=extra_terms or None,
            )
            stack.replace_top(convolve_with_kernel(stack.top(), kern, apply_area=True))
            idx_op = j
            continue

        kern = _get_cached_kernel(
            op,
            x0_val,
            dx,
            rs=rs,
            rp=rp,
            need_raw_weight_sum=bool(has_stack_ops and not normalize_rpn_kernels),
        )
        if kern is not None:
            if float(kern.raw_weight_sum) == 0.0:
                convolved = np.zeros_like(stack.top(), dtype=float)
            else:
                convolved = convolve_with_kernel(stack.top(), kern, apply_area=True)
                if has_stack_ops and not normalize_rpn_kernels and not isinstance(op, (CapillaryConvOp, LpsdConvOp)):
                    convolved = convolved * float(kern.raw_weight_sum)
            stack.replace_top(convolved)
            if abs(kern.area - 1.0) > 1e-12:
                area_scale_multiplier *= kern.area
        idx_op += 1

    if len(stack) > 1:
        # Leave top of stack active (matches RPN convention)
        pass

    result_u = stack.top()
    for mop in post_mods:
        result_u = modify_peak(
            u_grid,
            result_u,
            mop.eqn_fn,
            min_x=mop.min_x,
            max_x=mop.max_x,
            renormalize=True,
            coord_x=mod_coord_x,
        )

    if normalize_output:
        desired_area = in_area * area_scale_multiplier
        cur_area = float(np.sum(result_u) * dx)
        if abs(desired_area) > 0.0 and abs(cur_area) > 0.0:
            result_u = result_u * (desired_area / cur_area)

    # Resample onto output x_grid
    if u_grid.shape == x_out.shape and np.allclose(u_grid, x_out, rtol=1e-10, atol=1e-12):
        return result_u
    return np.interp(x_out, u_grid, result_u, left=0.0, right=0.0)


# ---------------------------------------------------------------------------
# PeakBuffer interpolation cache
# ---------------------------------------------------------------------------


@dataclass
class _PeakBufferEntry:
    two_theta_deg: float
    rel_u: np.ndarray
    profile: np.ndarray
    based_on_val: float | None = None
    aberration_span: float | None = None


class PeakBuffer:
    """Angle-indexed interpolation cache for convolved reflection profiles."""

    def __init__(
        self,
        evaluator: Callable[[float, np.ndarray], np.ndarray],
        *,
        peak_calc_step: float = 0.005,
        peak_buffer_step: float | None = None,
        aberration_range_change_allowed: float | None = None,
        peak_buffer_based_on: Callable[[float], float] | None = None,
        peak_buffer_based_on_tol: float | None = None,
        half_window_deg: float = 4.0,
        span_estimator: Callable[[float], float] | None = None,
        is_noop: bool = False,
    ) -> None:
        self._evaluator = evaluator
        self.is_noop: bool = bool(is_noop)
        self.peak_calc_step = _validate_dx(peak_calc_step)
        self.peak_buffer_step = (
            float(peak_buffer_step)
            if peak_buffer_step is not None
            else 500.0 * self.peak_calc_step
        )
        self.aberration_range_change_allowed = (
            float(aberration_range_change_allowed)
            if aberration_range_change_allowed is not None
            else self.peak_calc_step
        )
        self.peak_buffer_based_on = peak_buffer_based_on
        self.peak_buffer_based_on_tol = (
            float(peak_buffer_based_on_tol) if peak_buffer_based_on_tol is not None else None
        )
        self.half_window_deg = float(half_window_deg)
        self._span_estimator = span_estimator
        self._n_half: int = max(8, int(math.ceil(self.half_window_deg / self.peak_calc_step)))
        self._rel_u: np.ndarray = np.arange(-self._n_half, self._n_half + 1, dtype=np.float64) * self.peak_calc_step
        self._u0: float = float(self._rel_u[0])
        self._u_max: float = float(self._rel_u[-1])
        self._inv_dx: float = 1.0 / self.peak_calc_step
        self._entries: list[_PeakBufferEntry] = []
        self._entry_angles: list[float] = []
        self._grid_entries: dict[int, _PeakBufferEntry] = {}
        self._prof_mat: np.ndarray | None = None
        self._entry_to_row: dict[int, int] = {}
        self.num_evaluations: int = 0

    @property
    def num_peaks(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._entry_angles.clear()
        self._grid_entries.clear()
        self._prof_mat = None
        self._entry_to_row.clear()
        self.num_evaluations = 0

    def _compute_entry(self, th2_deg: float, *, grid_idx: int | None = None) -> _PeakBufferEntry:
        th2_f = float(th2_deg)
        x_local = th2_f + self._rel_u
        prof = np.ascontiguousarray(self._evaluator(th2_f, x_local), dtype=np.float64)
        b_val = float(self.peak_buffer_based_on(th2_f)) if self.peak_buffer_based_on is not None else None
        span_val = float(self._span_estimator(th2_f)) if self._span_estimator is not None else None
        entry = _PeakBufferEntry(
            two_theta_deg=th2_f,
            rel_u=self._rel_u,
            profile=prof,
            based_on_val=b_val,
            aberration_span=span_val,
        )
        self.num_evaluations += 1
        ins = bisect.bisect_left(self._entry_angles, th2_f)
        self._entry_angles.insert(ins, th2_f)
        self._entries.insert(ins, entry)
        if grid_idx is not None:
            self._grid_entries[grid_idx] = entry
        elif self.peak_buffer_step > 0.0:
            k_near = round(th2_f / self.peak_buffer_step)
            if abs(th2_f - k_near * self.peak_buffer_step) <= 1e-12:
                self._grid_entries[k_near] = entry
        self._prof_mat = None
        return entry

    def _anchors_valid(self, e_lo: _PeakBufferEntry, e_hi: _PeakBufferEntry, th2_deg: float) -> bool:
        if (e_hi.two_theta_deg - e_lo.two_theta_deg) > self.peak_buffer_step + 1e-12:
            return False
        if self.peak_buffer_based_on is not None and self.peak_buffer_based_on_tol is not None:
            if e_lo.based_on_val is not None and e_hi.based_on_val is not None:
                if abs(e_hi.based_on_val - e_lo.based_on_val) > self.peak_buffer_based_on_tol:
                    return False
                cur_b = float(self.peak_buffer_based_on(th2_deg))
                if abs(cur_b - e_lo.based_on_val) > self.peak_buffer_based_on_tol and abs(cur_b - e_hi.based_on_val) > self.peak_buffer_based_on_tol:
                    return False
        if self._span_estimator is not None:
            if e_lo.aberration_span is not None and e_hi.aberration_span is not None:
                if abs(e_hi.aberration_span - e_lo.aberration_span) > self.aberration_range_change_allowed:
                    return False
                cur_span = float(self._span_estimator(th2_deg))
                if abs(cur_span - e_lo.aberration_span) > self.aberration_range_change_allowed and abs(cur_span - e_hi.aberration_span) > self.aberration_range_change_allowed:
                    return False
        return True

    def resolve_bracket(self, two_theta_deg: float) -> tuple[_PeakBufferEntry, _PeakBufferEntry, float]:
        """Resolve ``(e_lo, e_hi, t)`` for ``two_theta_deg`` in O(1) for quantized grid anchors."""
        th2 = float(two_theta_deg)
        step = self.peak_buffer_step
        k_floor = math.floor(th2 / step)
        q_lo = k_floor * step
        if abs(th2 - q_lo) <= 1e-12:
            ent = self._grid_entries.get(k_floor)
            if ent is None:
                ent = self._compute_entry(q_lo, grid_idx=k_floor)
            return ent, ent, 0.0
        k_ceil = k_floor + 1
        q_hi = k_ceil * step
        if abs(q_hi - th2) <= 1e-12:
            ent = self._grid_entries.get(k_ceil)
            if ent is None:
                ent = self._compute_entry(q_hi, grid_idx=k_ceil)
            return ent, ent, 0.0

        # Check O(log N) exact match on off-grid adaptive entries
        angles = self._entry_angles
        if angles:
            pos = bisect.bisect_left(angles, th2)
            if pos < len(angles) and abs(angles[pos] - th2) <= 1e-12:
                ent = self._entries[pos]
                return ent, ent, 0.0
            if pos > 0 and abs(angles[pos - 1] - th2) <= 1e-12:
                ent = self._entries[pos - 1]
                return ent, ent, 0.0

        e_lo = self._grid_entries.get(k_floor)
        if e_lo is None:
            e_lo = self._compute_entry(q_lo, grid_idx=k_floor)
        e_hi = self._grid_entries.get(k_ceil)
        if e_hi is None:
            e_hi = self._compute_entry(q_hi, grid_idx=k_ceil)

        if not self._anchors_valid(e_lo, e_hi, th2):
            pos = bisect.bisect_right(self._entry_angles, th2)
            best_lo = self._entries[pos - 1] if pos > 0 else None
            best_hi = self._entries[pos] if pos < len(self._entries) else None
            if best_lo is not None and best_hi is not None and self._anchors_valid(best_lo, best_hi, th2):
                e_lo, e_hi = best_lo, best_hi
            else:
                ent = self._compute_entry(th2)
                return ent, ent, 0.0

        span = e_hi.two_theta_deg - e_lo.two_theta_deg
        t = (th2 - e_lo.two_theta_deg) / span if span > 1e-15 else 0.0
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        return e_lo, e_hi, t

    def get_profile_matrix(self) -> tuple[np.ndarray, dict[int, int]]:
        """Return contiguous ``(N_entries, M)`` profile array and ``{id(entry): row_idx}``."""
        if self._prof_mat is None:
            n_ent = len(self._entries)
            if n_ent == 0:
                self._prof_mat = np.empty((0, self._rel_u.size), dtype=np.float64)
                self._entry_to_row = {}
            else:
                mat = np.empty((n_ent, self._rel_u.size), dtype=np.float64)
                row_map: dict[int, int] = {}
                for idx, ent in enumerate(self._entries):
                    mat[idx] = ent.profile
                    row_map[id(ent)] = idx
                self._prof_mat = mat
                self._entry_to_row = row_map
        return self._prof_mat, self._entry_to_row

    def evaluate_into(
        self,
        two_theta_deg: float,
        x_grid: np.ndarray,
        out: np.ndarray,
        weight: float = 1.0,
    ) -> None:
        """Accumulate ``weight * profile(two_theta_deg, x_grid)`` in-place into ``out``."""
        if self.is_noop:
            return
        th2 = float(two_theta_deg)
        x_out = x_grid if (isinstance(x_grid, np.ndarray) and x_grid.dtype == np.float64 and x_grid.flags.c_contiguous) else np.ascontiguousarray(x_grid, dtype=np.float64)
        if self.peak_buffer_step <= 0.0:
            self.num_evaluations += 1
            out += float(weight) * np.asarray(self._evaluator(th2, x_out), dtype=np.float64)
            return
        e_lo, e_hi, t = self.resolve_bracket(th2)
        _pb_interp_accumulate_njit(
            x_out,
            th2,
            self._u0,
            self._u_max,
            self._inv_dx,
            e_lo.profile,
            e_hi.profile,
            t,
            float(weight),
            out,
        )

    def evaluate(self, two_theta_deg: float, x_grid: np.ndarray) -> np.ndarray:
        """Evaluate convolved profile (preserving physical area/intensity) at ``two_theta_deg`` on ``x_grid``."""
        th2 = float(two_theta_deg)
        x_out = x_grid if (isinstance(x_grid, np.ndarray) and x_grid.dtype == np.float64 and x_grid.flags.c_contiguous) else np.ascontiguousarray(x_grid, dtype=np.float64)
        if self.peak_buffer_step <= 0.0:
            self.num_evaluations += 1
            return np.asarray(self._evaluator(th2, x_out), dtype=np.float64)
        out = np.zeros(x_out.shape, dtype=np.float64)
        e_lo, e_hi, t = self.resolve_bracket(th2)
        _pb_interp_accumulate_njit(
            x_out.ravel(),
            th2,
            self._u0,
            self._u_max,
            self._inv_dx,
            e_lo.profile,
            e_hi.profile,
            t,
            1.0,
            out.ravel(),
        )
        return out


# ---------------------------------------------------------------------------
# AST Extraction & FpaPipelineSpec
# ---------------------------------------------------------------------------


def _expr_contains_erf_approx(expr: ExprNode | None) -> bool:
    if expr is None:
        return False
    if isinstance(expr, CallNode):
        if expr.func == "Erf_Approx":
            return True
        return any(_expr_contains_erf_approx(a) for a in expr.args)
    if isinstance(expr, BinaryOpNode):
        return _expr_contains_erf_approx(expr.left) or _expr_contains_erf_approx(expr.right)
    if isinstance(expr, UnaryOpNode):
        return _expr_contains_erf_approx(expr.operand)
    return False


def _make_full_eval_context(
    doc: InpDocument,
    *,
    scope_node: AstNode | None,
    state: dict[str, Any] | None,
    th_rad: float,
    rs: float,
    rp: float,
    lam_a: float,
    peak_calc_step: float | None,
    d_spacing: float | None = None,
    extra_reserved: dict[str, float] | None = None,
):
    eval_state = dict(state) if state is not None else {}
    eval_state["Th"] = float(th_rad)
    xo_deg = 2.0 * math.degrees(float(th_rad))
    eval_state["Xo"] = xo_deg
    eval_state["2Th"] = xo_deg
    eval_state["Rs"] = float(rs)
    eval_state["Rp"] = float(rp)
    eval_state["Lam"] = float(lam_a)
    if d_spacing is not None:
        eval_state["D_spacing"] = float(d_spacing)
    elif "D_spacing" not in eval_state or eval_state["D_spacing"] is None:
        sin_th = math.sin(float(th_rad))
        if abs(sin_th) > 1e-12:
            eval_state["D_spacing"] = float(lam_a) / (2.0 * sin_th)
    if peak_calc_step is not None:
        eval_state["Peak_Calculation_Step"] = float(peak_calc_step)
    if extra_reserved:
        for k, v in extra_reserved.items():
            eval_state[k] = float(v)

    ctx = doc.make_eval_context(scope_node=scope_node, state=eval_state)
    for k in ("Th", "Xo", "2Th", "Rs", "Rp", "Lam", "D_spacing", "Peak_Calculation_Step"):
        if k in eval_state:
            ctx.reserved[k] = float(eval_state[k])
    if extra_reserved:
        for k, v in extra_reserved.items():
            ctx.reserved[k] = float(v)

    base_get_attr = ctx.get_attr

    def _wrapped_get_attr(*args: Any) -> Any:
        if args and isinstance(args[0], str):
            key = args[0]
            if extra_reserved and key in extra_reserved:
                return float(extra_reserved[key])
            if key in eval_state and key not in ("Th", "Xo", "2Th"):
                val = base_get_attr(*args)
                if val == 0.0 and key in eval_state:
                    return eval_state[key]
                return val
        return base_get_attr(*args)

    ctx.get_attr = _wrapped_get_attr
    return ctx, eval_state


def _eval_param_with_ctx(
    param: ParamDef,
    doc: InpDocument,
    *,
    scope_node: AstNode | None,
    state: dict[str, Any] | None,
    th_rad: float,
    rs: float,
    rp: float,
    lam_a: float,
    peak_calc_step: float | None,
    d_spacing: float | None = None,
    extra_reserved: dict[str, float] | None = None,
) -> float:
    if (
        state is not None
        and param.name in state
        and (not param.is_local or param.name not in doc.params.globals_by_name)
    ):
        return float(state[param.name])
    if param.expr is not None:
        ctx, _ = _make_full_eval_context(
            doc,
            scope_node=param.owner_node or param.scope_node or scope_node,
            state=state,
            th_rad=th_rad,
            rs=rs,
            rp=rp,
            lam_a=lam_a,
            peak_calc_step=peak_calc_step,
            d_spacing=d_spacing,
            extra_reserved=extra_reserved,
        )
        return float(param.expr.eval_float(ctx))
    return float(param.initial_value)


def _eval_expr_with_ctx(
    expr: ExprNode,
    doc: InpDocument,
    *,
    scope_node: AstNode | None,
    state: dict[str, Any] | None,
    th_rad: float,
    rs: float,
    rp: float,
    lam_a: float,
    peak_calc_step: float | None,
    d_spacing: float | None = None,
    extra_reserved: dict[str, float] | None = None,
) -> float:
    ctx, _ = _make_full_eval_context(
        doc,
        scope_node=scope_node,
        state=state,
        th_rad=th_rad,
        rs=rs,
        rp=rp,
        lam_a=lam_a,
        peak_calc_step=peak_calc_step,
        d_spacing=d_spacing,
        extra_reserved=extra_reserved,
    )
    return float(expr.eval_float(ctx))


def _resolve_lam_from_ast(
    scope_nodes: Sequence[AstNode],
    doc: InpDocument,
    state: dict[str, Any] | None,
    th_rad: float,
) -> float:
    for node in scope_nodes:
        for ch in node.children:
            if isinstance(ch, LamNode):
                if "Lam" in ch.node_params:
                    p = ch.node_params["Lam"]
                    if isinstance(p, ParamDef):
                        return _eval_param_with_ctx(
                            p,
                            doc,
                            scope_node=ch,
                            state=state,
                            th_rad=th_rad,
                            rs=_DEFAULT_RS_MM,
                            rp=_DEFAULT_RS_MM,
                            lam_a=_DEFAULT_LAM_A,
                            peak_calc_step=None,
                        )
                best_la = -1.0
                best_lo = None
                for i, p in enumerate(doc.params.all_params):
                    if p.owner_node is ch and p.keyword == "lo":
                        lo_v = float(p.initial_value)
                        la_v = 1.0
                        if i > 0 and doc.params.all_params[i - 1].keyword == "la":
                            la_v = float(doc.params.all_params[i - 1].initial_value)
                        if la_v > best_la and lo_v > 0.0:
                            best_la = la_v
                            best_lo = lo_v
                if best_lo is not None:
                    return best_lo
    return _DEFAULT_LAM_A


def _resolve_rs_rp(
    scope_chain: Sequence[AstNode],
    doc: InpDocument,
    state: dict[str, Any] | None,
    th_rad: float,
    lam_a: float,
) -> tuple[float, float]:
    rs_val: float | None = None
    rp_val: float | None = None
    for node in scope_chain:
        if rs_val is None and "Rs" in node.node_params:
            p = node.node_params["Rs"]
            if isinstance(p, ParamDef):
                rs_val = _eval_param_with_ctx(
                    p,
                    doc,
                    scope_node=node,
                    state=state,
                    th_rad=th_rad,
                    rs=_DEFAULT_RS_MM,
                    rp=_DEFAULT_RS_MM,
                    lam_a=lam_a,
                    peak_calc_step=None,
                )
        if rp_val is None and "Rp" in node.node_params:
            p = node.node_params["Rp"]
            if isinstance(p, ParamDef):
                rp_val = _eval_param_with_ctx(
                    p,
                    doc,
                    scope_node=node,
                    state=state,
                    th_rad=th_rad,
                    rs=_DEFAULT_RS_MM,
                    rp=_DEFAULT_RS_MM,
                    lam_a=lam_a,
                    peak_calc_step=None,
                )
    eff_rs = rs_val if rs_val is not None else _DEFAULT_RS_MM
    eff_rp = rp_val if rp_val is not None else eff_rs
    return eff_rs, eff_rp


def _collect_rpn_tokens_by_scope(
    doc: InpDocument,
    target_nodes: Sequence[AstNode],
) -> list[tuple[int, int, str, AstNode | None]]:
    """Recover ordered RPN flag tokens (line, col_start, keyword, nearest_node) from doc.source_text."""
    if not doc.source_text.strip():
        return []

    has_any_rpn = any(
        kw in node.attrs for node in target_nodes for kw in _RPN_FLAG_KEYWORDS
    )
    if not has_any_rpn:
        return []

    tokens, _ = tokenize_inp(doc.source_text)
    line_map = doc.line_map

    def _orig_line(exp_line: int) -> int:
        if line_map and 1 <= exp_line <= len(line_map):
            return int(line_map[exp_line - 1].source_line)
        return exp_line

    # Build original-line bounds for candidate phase/xdd nodes from their child ParamDefs & source_line
    node_ranges: list[tuple[int, int, AstNode]] = []
    for node in target_nodes:
        lines: list[int] = []
        if node.source_line is not None:
            lines.append(node.source_line)
        for p in doc.params.all_params:
            if p.owner_node is node and p.source_line is not None:
                lines.append(p.source_line)
        for ch in node.children:
            if ch.source_line is not None:
                lines.append(ch.source_line)
        if lines:
            node_ranges.append((min(lines), max(lines), node))

    hits: list[tuple[int, int, str, AstNode | None]] = []
    for tok in tokens:
        if tok.kind == TokenKind.IDENT and tok.lexeme in _RPN_FLAG_KEYWORDS:
            oline = _orig_line(tok.line)
            matched_node: AstNode | None = None
            best_span = 10**9
            for lo, hi, node in node_ranges:
                if tok.lexeme not in node.attrs:
                    continue
                if lo <= oline <= hi + 20 and (hi - lo) < best_span:
                    best_span = hi - lo
                    matched_node = node
            if matched_node is None:
                for node in reversed(target_nodes):
                    if tok.lexeme in node.attrs:
                        matched_node = node
                        break
            if matched_node is not None:
                hits.append((oline, tok.start, tok.lexeme, matched_node))
    return hits


def _eval_expr_vectorized(
    expr: ExprNode,
    ctx: EvalContext,
    var_name: str,
    var_arr: np.ndarray,
    *,
    var_overrides: Mapping[str, float] | None = None,
) -> np.ndarray | None:
    """Fast vectorized evaluation of pure-math ExprNode over a 1D ``var_name`` array.

    Returns ``None`` on any unsupported AST node or non-finite domain result so the caller
    can fall back to the exact scalar ``EvalContext`` evaluator.
    """
    _UNARY_NP = {
        "Abs": np.abs,
        "Sqrt": np.sqrt,
        "Sin": np.sin,
        "Cos": np.cos,
        "Cos_Approx": np.cos,
        "Tan": np.tan,
        "Sinh": np.sinh,
        "Cosh": np.cosh,
        "Tanh": np.tanh,
        "ArcSin": np.arcsin,
        "Asin": np.arcsin,
        "ArcCos": np.arccos,
        "Acos": np.arccos,
        "ArcTan": np.arctan,
        "Atan": np.arctan,
        "Ln": np.log,
        "Log": np.log10,
        "Log10": np.log10,
        "Exp": np.exp,
        "Ceil": np.ceil,
        "Floor": np.floor,
    }

    def _eval_node(node: ExprNode) -> float | np.ndarray | None:
        if isinstance(node, LiteralNode):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            return None
        if isinstance(node, VarNode):
            if node.name == var_name:
                return var_arr
            if var_overrides is not None and node.name in var_overrides:
                return float(var_overrides[node.name])
            val = ctx.lookup_var(node.name, node.source_file, node.source_line)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
            return None
        if isinstance(node, ConstantNode):
            if var_name not in node.inner.referenced_vars(ctx.functions):
                return float(node.eval_float(ctx))
            return _eval_node(node.inner)
        if isinstance(node, ScopedExprNode):
            if var_name not in node.referenced_vars(ctx.functions):
                return float(node.eval_float(ctx))
            return None
        if isinstance(node, UnaryOpNode):
            if node.bang_candidate_name is not None:
                return None
            v = _eval_node(node.operand)
            if v is None:
                return None
            if node.op == "-":
                return -v
            if node.op == "+":
                return v
            if node.op == "!":
                if isinstance(v, np.ndarray):
                    return np.where(v != 0.0, 0.0, 1.0)
                return 0.0 if v != 0.0 else 1.0
            return None
        if isinstance(node, BinaryOpNode):
            l = _eval_node(node.left)
            if l is None:
                return None
            r = _eval_node(node.right)
            if r is None:
                return None
            op = node.op
            if op == "+":
                return l + r
            if op == "-":
                return l - r
            if op == "*":
                return l * r
            if op == "/":
                return l / r
            if op == "^":
                return l ** r
            if op == "==":
                return np.asarray(l == r, dtype=np.float64) if (isinstance(l, np.ndarray) or isinstance(r, np.ndarray)) else (1.0 if l == r else 0.0)
            if op == "!=":
                return np.asarray(l != r, dtype=np.float64) if (isinstance(l, np.ndarray) or isinstance(r, np.ndarray)) else (1.0 if l != r else 0.0)
            if op == "<":
                return np.asarray(l < r, dtype=np.float64) if (isinstance(l, np.ndarray) or isinstance(r, np.ndarray)) else (1.0 if l < r else 0.0)
            if op == "<=":
                return np.asarray(l <= r, dtype=np.float64) if (isinstance(l, np.ndarray) or isinstance(r, np.ndarray)) else (1.0 if l <= r else 0.0)
            if op == ">":
                return np.asarray(l > r, dtype=np.float64) if (isinstance(l, np.ndarray) or isinstance(r, np.ndarray)) else (1.0 if l > r else 0.0)
            if op == ">=":
                return np.asarray(l >= r, dtype=np.float64) if (isinstance(l, np.ndarray) or isinstance(r, np.ndarray)) else (1.0 if l >= r else 0.0)
            if op == "&&":
                if isinstance(l, np.ndarray) or isinstance(r, np.ndarray):
                    return np.where((l != 0.0) & (r != 0.0), 1.0, 0.0)
                return 1.0 if (l != 0.0 and r != 0.0) else 0.0
            if op == "||":
                if isinstance(l, np.ndarray) or isinstance(r, np.ndarray):
                    return np.where((l != 0.0) | (r != 0.0), 1.0, 0.0)
                return 1.0 if (l != 0.0 or r != 0.0) else 0.0
            return None
        if isinstance(node, CallNode):
            fn = node.func
            if fn in ctx.functions or fn in ctx.callbacks:
                if var_name not in node.referenced_vars(ctx.functions):
                    return float(node.eval_float(ctx))
                return None
            if fn == "Get":
                if var_name not in node.referenced_vars(ctx.functions):
                    return float(node.eval_float(ctx))
                return None
            if fn == "If" and len(node.args) == 3:
                cond = _eval_node(node.args[0])
                if cond is None:
                    return None
                if not isinstance(cond, np.ndarray):
                    return _eval_node(node.args[1] if cond != 0.0 else node.args[2])
                t_val = _eval_node(node.args[1])
                f_val = _eval_node(node.args[2])
                if t_val is None or f_val is None:
                    return None
                return np.where(cond != 0.0, t_val, f_val)
            if len(node.args) == 1 and fn in _UNARY_NP:
                v = _eval_node(node.args[0])
                if v is None:
                    return None
                return _UNARY_NP[fn](v)
            if len(node.args) >= 1 and fn in ("Min", "Max"):
                vals: list[float | np.ndarray] = []
                for a in node.args:
                    va = _eval_node(a)
                    if va is None:
                        return None
                    vals.append(va)
                acc = vals[0]
                op_fn = np.minimum if fn == "Min" else np.maximum
                for va in vals[1:]:
                    acc = op_fn(acc, va)
                return acc
            if len(node.args) == 2:
                a0 = _eval_node(node.args[0])
                a1 = _eval_node(node.args[1])
                if a0 is None or a1 is None:
                    return None
                if fn == "Pow":
                    return np.power(a0, a1)
                if fn == "Mod":
                    return np.mod(a0, a1)
                if fn in ("ArcTan2", "Atan2"):
                    return np.arctan2(a0, a1)
            return None
        return None

    try:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            raw = _eval_node(expr)
    except (ExprEvalError, ArithmeticError, ValueError, TypeError):
        return None
    if raw is None:
        return None
    if isinstance(raw, np.ndarray):
        out = np.asarray(raw, dtype=np.float64)
        if out.shape != var_arr.shape or not np.all(np.isfinite(out)):
            return None
        return out
    val_f = float(raw)
    if not math.isfinite(val_f):
        return None
    return np.full(var_arr.shape, val_f, dtype=np.float64)


def _build_conv_node_op(
    cnode: ConvNode,
    doc: InpDocument,
    *,
    state: dict[str, Any] | None,
    th_rad: float,
    rs: float,
    rp: float,
    lam_a: float,
    peak_calc_step: float | None,
    arca: float | None,
    skip_absorption_edge: bool,
    eval_cache: dict[int, float] | None = None,
) -> ConvOp | None:
    kind = cnode.conv_kind
    if kind == "axial_conv":
        params_in_order = [p for p in doc.params.all_params if p.owner_node is cnode]
        p_map: dict[str, ParamDef] = {
            k: v for k, v in cnode.node_params.items() if isinstance(v, ParamDef)
        }
        for p in params_in_order:
            p_map[p.keyword] = p

        # Evaluate filament_length first so source_len is available to Finger_et_al
        fil = 0.0
        if "filament_length" in p_map:
            fil = _eval_param_with_ctx(
                p_map["filament_length"],
                doc,
                scope_node=cnode,
                state=state,
                th_rad=th_rad,
                rs=rs,
                rp=rp,
                lam_a=lam_a,
                peak_calc_step=peak_calc_step,
            )
        extra_res = {"source_len": fil}
        sam = (
            _eval_param_with_ctx(
                p_map["sample_length"],
                doc,
                scope_node=cnode,
                state=state,
                th_rad=th_rad,
                rs=rs,
                rp=rp,
                lam_a=lam_a,
                peak_calc_step=peak_calc_step,
                extra_reserved=extra_res,
            )
            if "sample_length" in p_map
            else 0.0
        )
        rsl = (
            _eval_param_with_ctx(
                p_map["receiving_slit_length"],
                doc,
                scope_node=cnode,
                state=state,
                th_rad=th_rad,
                rs=rs,
                rp=rp,
                lam_a=lam_a,
                peak_calc_step=peak_calc_step,
                extra_reserved=extra_res,
            )
            if "receiving_slit_length" in p_map
            else 0.0
        )
        psol = (
            _eval_param_with_ctx(
                p_map["primary_soller_angle"],
                doc,
                scope_node=cnode,
                state=state,
                th_rad=th_rad,
                rs=rs,
                rp=rp,
                lam_a=lam_a,
                peak_calc_step=peak_calc_step,
                extra_reserved=extra_res,
            )
            if "primary_soller_angle" in p_map
            else None
        )
        ssol = (
            _eval_param_with_ctx(
                p_map["secondary_soller_angle"],
                doc,
                scope_node=cnode,
                state=state,
                th_rad=th_rad,
                rs=rs,
                rp=rp,
                lam_a=lam_a,
                peak_calc_step=peak_calc_step,
                extra_reserved=extra_res,
            )
            if "secondary_soller_angle" in p_map
            else None
        )
        n_beta = (
            int(
                round(
                    _eval_param_with_ctx(
                        p_map["axial_n_beta"],
                        doc,
                        scope_node=cnode,
                        state=state,
                        th_rad=th_rad,
                        rs=rs,
                        rp=rp,
                        lam_a=lam_a,
                        peak_calc_step=peak_calc_step,
                        extra_reserved=extra_res,
                    )
                )
            )
            if "axial_n_beta" in p_map
            else 30
        )
        return AxialConvOp(
            filament_length=fil,
            sample_length=sam,
            receiving_slit_length=rsl,
            primary_soller_angle=psol,
            secondary_soller_angle=ssol,
            rs=rs,
            rp=rp,
            axial_n_beta=n_beta,
            aberration_range_change_allowed=arca,
        )

    if kind == "stacked_hats_conv":
        params_in_order = [p for p in doc.params.all_params if p.owner_node is cnode]
        hats_list: list[tuple[str, float, float]] = []
        whole_hats: list[tuple[float, float]] = []
        half_hats: list[tuple[float, float]] = []
        for p in params_in_order:
            if p.keyword in ("whole_hat", "half_hat"):
                val = _eval_param_with_ctx(
                    p,
                    doc,
                    scope_node=cnode,
                    state=state,
                    th_rad=th_rad,
                    rs=rs,
                    rp=rp,
                    lam_a=lam_a,
                    peak_calc_step=peak_calc_step,
                )
                hats_list.append((p.keyword, val, 1.0))
            elif p.keyword == "hat_height" and hats_list:
                h_val = _eval_param_with_ctx(
                    p,
                    doc,
                    scope_node=cnode,
                    state=state,
                    th_rad=th_rad,
                    rs=rs,
                    rp=rp,
                    lam_a=lam_a,
                    peak_calc_step=peak_calc_step,
                )
                prev_k, prev_s, _ = hats_list[-1]
                hats_list[-1] = (prev_k, prev_s, h_val)
        for k_s, s_v, h_v in hats_list:
            if k_s == "whole_hat":
                whole_hats.append((s_v, h_v))
            else:
                half_hats.append((s_v, h_v))
        return StackedHatsConvOp(
            whole_hats=tuple(whole_hats),
            half_hats=tuple(half_hats),
            hats=tuple(hats_list),
            aberration_range_change_allowed=arca,
        )

    if kind == "ft_conv":
        ft_p = cnode.node_params.get("ft_conv")
        rng_p = cnode.node_params.get("ft_x_axis_range")
        min_p = cnode.node_params.get("ft_min")
        if rng_p is None:
            raise ValueError("ft_conv needs an ft_x_axis_range")
        rng_val = _eval_param_with_ctx(
            rng_p,
            doc,
            scope_node=cnode,
            state=state,
            th_rad=th_rad,
            rs=rs,
            rp=rp,
            lam_a=lam_a,
            peak_calc_step=peak_calc_step,
        )
        ft_min_val = (
            _eval_param_with_ctx(
                min_p,
                doc,
                scope_node=cnode,
                state=state,
                th_rad=th_rad,
                rs=rs,
                rp=rp,
                lam_a=lam_a,
                peak_calc_step=peak_calc_step,
            )
            if isinstance(min_p, ParamDef)
            else 0.0
        )

        def _re_fn(k_arr: np.ndarray, _p: ParamDef | None = ft_p) -> np.ndarray:
            if _p is None:
                return np.ones_like(k_arr, dtype=float)
            if _p.expr is None:
                return np.full_like(k_arr, float(_p.initial_value), dtype=float)
            k_in = np.asarray(k_arr, dtype=np.float64)
            ctx, _ = _make_full_eval_context(
                doc,
                scope_node=cnode,
                state=state,
                th_rad=th_rad,
                rs=rs,
                rp=rp,
                lam_a=lam_a,
                peak_calc_step=peak_calc_step,
            )
            if eval_cache is not None:
                ctx.shared_eval_cache = True
                ctx.eval_cache = eval_cache
            vec_res = _eval_expr_vectorized(_p.expr, ctx, "FT_K", k_in)
            if vec_res is not None:
                return vec_res
            out = np.empty_like(k_in, dtype=float)
            for idx_k, kv in enumerate(k_in):
                ctx.reserved["FT_K"] = float(kv)
                ctx.constants_cache.clear()
                out[idx_k] = float(_p.expr.eval_float(ctx))
            return out

        return FtConvOp(re_fn=_re_fn, x_axis_range=rng_val, ft_min=ft_min_val)

    if kind == "user_defined_convolution":
        ud_p = cnode.node_params.get("user_defined_convolution")
        if ud_p is None:
            return None
        min_attr = ud_p.attrs.get("min")
        max_attr = ud_p.attrs.get("max")
        x_min_val = (
            _eval_expr_with_ctx(
                min_attr.expr,
                doc,
                scope_node=cnode,
                state=state,
                th_rad=th_rad,
                rs=rs,
                rp=rp,
                lam_a=lam_a,
                peak_calc_step=peak_calc_step,
            )
            if min_attr is not None and min_attr.expr is not None
            else (float(min_attr.value) if min_attr is not None and min_attr.value is not None else -1.0)
        )
        x_max_val = (
            _eval_expr_with_ctx(
                max_attr.expr,
                doc,
                scope_node=cnode,
                state=state,
                th_rad=th_rad,
                rs=rs,
                rp=rp,
                lam_a=lam_a,
                peak_calc_step=peak_calc_step,
            )
            if max_attr is not None and max_attr.expr is not None
            else (float(max_attr.value) if max_attr is not None and max_attr.value is not None else 1.0)
        )

        def _u_fn(x_arr: np.ndarray, _p: ParamDef = ud_p) -> np.ndarray:
            if _p.expr is None:
                return np.full_like(x_arr, float(_p.initial_value), dtype=float)
            out = np.empty_like(x_arr, dtype=float)
            for idx_x, xv in enumerate(x_arr):
                out[idx_x] = _eval_expr_with_ctx(
                    _p.expr,
                    doc,
                    scope_node=cnode,
                    state=state,
                    th_rad=th_rad,
                    rs=rs,
                    rp=rp,
                    lam_a=lam_a,
                    peak_calc_step=peak_calc_step,
                    extra_reserved={"X": float(xv)},
                )
            return out

        lo_u = -abs(float(x_min_val))
        hi_u = max(0.0, float(x_max_val))
        return UserDefinedConvOp(fn=_u_fn, x_min=lo_u, x_max=hi_u)

    if kind == "modify_peak":
        eqn_p = cnode.node_params.get("modify_peak_eqn")
        if eqn_p is None or eqn_p.expr is None:
            return None
        if skip_absorption_edge and _expr_contains_erf_approx(eqn_p.expr):
            return None
        before = bool(cnode.attrs.get("modify_peak_apply_before_convolutions", False))
        min_p = cnode.node_params.get("current_peak_min_x")
        max_p = cnode.node_params.get("current_peak_max_x")
        min_x = (
            _eval_param_with_ctx(
                min_p, doc, scope_node=cnode, state=state, th_rad=th_rad, rs=rs, rp=rp, lam_a=lam_a, peak_calc_step=peak_calc_step
            )
            if isinstance(min_p, ParamDef)
            else None
        )
        max_x = (
            _eval_param_with_ctx(
                max_p, doc, scope_node=cnode, state=state, th_rad=th_rad, rs=rs, rp=rp, lam_a=lam_a, peak_calc_step=peak_calc_step
            )
            if isinstance(max_p, ParamDef)
            else None
        )

        def _mod_fn(xv: float, yv: float, _expr: ExprNode = eqn_p.expr) -> float:
            return _eval_expr_with_ctx(
                _expr,
                doc,
                scope_node=cnode,
                state=state,
                th_rad=th_rad,
                rs=rs,
                rp=rp,
                lam_a=lam_a,
                peak_calc_step=peak_calc_step,
                extra_reserved={"current_peak": float(yv), "current_peak_x": float(xv)},
            )

        return ModifyPeakOp(
            eqn_fn=_mod_fn,
            min_x=min_x,
            max_x=max_x,
            before_convolutions=before,
        )

    return None


def _resolve_peak_calc_step_from_ast(
    scope_chain: Sequence[AstNode],
    doc: InpDocument,
    state: dict[str, Any] | None,
    th_rad: float,
    rs: float,
    rp: float,
    lam_a: float,
    explicit_step: float | None,
) -> float:
    if explicit_step is not None and explicit_step > 0.0:
        return float(explicit_step)

    def _find(key: str) -> Any:
        for n in scope_chain:
            if key in n.node_params:
                return n.node_params[key]
            if key in n.attrs:
                return n.attrs[key]
        return None

    conv_raw = _find("convolution_step")
    conv_step = (
        _eval_param_with_ctx(
            conv_raw,
            doc,
            scope_node=conv_raw.owner_node or (scope_chain[0] if scope_chain else doc.root),
            state=state,
            th_rad=th_rad,
            rs=rs,
            rp=rp,
            lam_a=lam_a,
            peak_calc_step=0.002,
        )
        if isinstance(conv_raw, ParamDef)
        else (float(conv_raw) if isinstance(conv_raw, (int, float)) else 1.0)
    )
    if conv_step <= 0.0:
        conv_step = 1.0

    x_raw = _find("x_calculation_step")
    x_step: float | None = None
    if isinstance(x_raw, ParamDef):
        x_step = _eval_param_with_ctx(
            x_raw,
            doc,
            scope_node=x_raw.owner_node or (scope_chain[0] if scope_chain else doc.root),
            state=state,
            th_rad=th_rad,
            rs=rs,
            rp=rp,
            lam_a=lam_a,
            peak_calc_step=0.002,
        )
    elif isinstance(x_raw, (int, float)):
        x_step = float(x_raw)

    if x_step is None:
        yobs_raw = _find("yobs_eqn")
        if isinstance(yobs_raw, ParamDef) and "del" in yobs_raw.attrs:
            del_attr = yobs_raw.attrs["del"]
            if del_attr.expr is not None:
                x_step = _eval_expr_with_ctx(
                    del_attr.expr,
                    doc,
                    scope_node=yobs_raw.owner_node or (scope_chain[0] if scope_chain else doc.root),
                    state=state,
                    th_rad=th_rad,
                    rs=rs,
                    rp=rp,
                    lam_a=lam_a,
                    peak_calc_step=0.002,
                )

    if x_step is not None and x_step > 0.0:
        return float(x_step) / float(conv_step)
    return 0.002


def extract_conv_ops_from_ast(
    doc: InpDocument,
    *,
    phase_node: AstNode | None = None,
    xdd_node: AstNode | None = None,
    th_rad: float | None = None,
    state: dict[str, Any] | None = None,
    peak_calc_step: float | None = None,
    lam_a: float | None = None,
    d_spacing: float | None = None,
    skip_absorption_edge: bool = True,
    apply_capillary_attenuation: bool = True,
) -> list[ConvOp]:
    """Reconstruct ordered convolution & RPN stack operations from ``InpDocument`` AST."""
    th_val = float(th_rad) if th_rad is not None else math.radians(20.0)
    if xdd_node is None and phase_node is not None:
        cur = phase_node.parent
        while cur is not None:
            if isinstance(cur, XddNode):
                xdd_node = cur
                break
            cur = cur.parent
    if xdd_node is None and doc.xdds:
        xdd_node = doc.xdds[0]

    scope_chain: list[AstNode] = []
    for cand in (phase_node, xdd_node, doc.root):
        if cand is not None and all(cand is not s for s in scope_chain):
            scope_chain.append(cand)
    # Process xdd/root level first, then phase-level
    ordered_scopes = list(reversed(scope_chain))

    eff_lam = float(lam_a) if lam_a is not None else _resolve_lam_from_ast(scope_chain, doc, state, th_val)
    rs_val, rp_val = _resolve_rs_rp(scope_chain, doc, state, th_val, eff_lam)
    eff_pk_step = _resolve_peak_calc_step_from_ast(
        scope_chain, doc, state, th_val, rs_val, rp_val, eff_lam, peak_calc_step
    )

    scope_ids = {id(n) for n in ordered_scopes}
    # In TOPAS V6 (Technical Reference §10.16), lor_fwhm and gauss_fwhm are always combined
    # globally at the emission/peak_type level (never separate RPN branch convolutions).
    has_rpn = any(kw in n.attrs for n in ordered_scopes for kw in _RPN_FLAG_KEYWORDS)
    pt_state = dict(state) if state is not None else {}
    pt_state.setdefault("Lam", eff_lam)
    pt_state.setdefault("Rs", rs_val)
    pt_state.setdefault("Rp", rp_val)
    pt_state.setdefault("Peak_Calculation_Step", eff_pk_step)
    if d_spacing is not None:
        pt_state["D_spacing"] = float(d_spacing)
    elif abs(math.sin(th_val)) > 1e-12:
        pt_state.setdefault("D_spacing", eff_lam / (2.0 * math.sin(th_val)))
    if d_spacing is not None:
        state = {**(state or {}), "D_spacing": float(d_spacing)}
    pt_spec = PeakTypeSpec.from_ast(
        None,
        doc,
        phase_node=phase_node,
        xdd_node=xdd_node,
        th_rad=th_val,
        state=pt_state,
    )
    include_lg_ops = (not has_rpn) and pt_spec.kind in ("spv", "spvii", "pvii")
    force_pos = pt_spec.force_positive_fwhm

    # Build unified timeline events: (scope_rank, source_line, char_offset, seq_idx, event_kind, payload)
    events: list[tuple[int, int, int, int, str, Any]] = []
    scope_rank = {id(n): i for i, n in enumerate(ordered_scopes)}
    seq = 0

    for n in ordered_scopes:
        rank = scope_rank[id(n)]
        for ch in n.children:
            if isinstance(ch, ConvNode):
                line = ch.source_line or 0
                if line == 0:
                    for p in doc.params.all_params:
                        if p.owner_node is ch and p.source_line:
                            line = p.source_line
                            break
                events.append((rank, line, 0, seq, "conv_node", ch))
                seq += 1

    for p in doc.params.all_params:
        if p.owner_node is None or id(p.owner_node) not in scope_ids:
            continue
        if p.keyword in _CONV_PARAM_KEYWORDS:
            if p.keyword in ("gauss_fwhm", "lor_fwhm") and not include_lg_ops:
                continue
            rank = scope_rank[id(p.owner_node)]
            line = p.source_line or 0
            col = p.eq_span[0] if p.eq_span else (p.value_span[0] if p.value_span else 0)
            events.append((rank, line, col, seq, "param", p))
            seq += 1

    rpn_hits = _collect_rpn_tokens_by_scope(doc, ordered_scopes)
    if rpn_hits:
        for line, col, kw, matched_node in rpn_hits:
            rank = scope_rank.get(id(matched_node), len(ordered_scopes) - 1)
            events.append((rank, line, col, seq, "rpn", kw))
            seq += 1
    elif has_rpn:
        # Synthetic AST without source_text
        for n in ordered_scopes:
            rank = scope_rank[id(n)]
            for kw in ("push_peak", "bring_2nd_peak_to_top", "add_pop_1st_2nd_peak"):
                if n.attrs.get(kw):
                    events.append((rank, 999999, 0, seq, "rpn", kw))
                    seq += 1

    # Check direct-on-node modify_peak_eqn (outside ConvNode) when not skipping
    for n in ordered_scopes:
        if "modify_peak_eqn" in n.node_params:
            mp = n.node_params["modify_peak_eqn"]
            if isinstance(mp, ParamDef) and mp.expr is not None:
                if not (skip_absorption_edge and _expr_contains_erf_approx(mp.expr)):
                    events.append((scope_rank[id(n)], mp.source_line or 0, 0, seq, "direct_modify", (n, mp)))
                    seq += 1

    events.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    # Convert sorted timeline into ConvOp instances, pairing hat+num_hats, exp_conv_const+exp_limit,
    # capillary_diameter_mm+capillary_u_cm_inv, lpsd_*, and aberration_range_change_allowed
    ops: list[ConvOp] = []
    if has_rpn and pt_spec.kind in ("spv", "spvii", "pvii"):
        if pt_spec.gauss_fwhm != 0.0:
            ops.append(GaussConvOp(fwhm=pt_spec.gauss_fwhm, force_positive_fwhm=force_pos))
        if pt_spec.lor_fwhm != 0.0:
            ops.append(LorConvOp(fwhm=pt_spec.lor_fwhm, force_positive_fwhm=force_pos))

    def _find_sibling_param_value(kw_name: str, cur_idx: int, owner_n: AstNode | None) -> float | None:
        # 1. Search backward in events within same owner scope, then any enclosing scope
        for j in range(cur_idx - 1, -1, -1):
            if events[j][4] == "param" and events[j][5].keyword == kw_name:
                cand_p: ParamDef = events[j][5]
                if owner_n is None or cand_p.owner_node is owner_n:
                    return _eval_param_with_ctx(
                        cand_p, doc, scope_node=cand_p.owner_node, state=state, th_rad=th_val, rs=rs_val, rp=rp_val, lam_a=eff_lam, peak_calc_step=eff_pk_step
                    )
        for j in range(cur_idx - 1, -1, -1):
            if events[j][4] == "param" and events[j][5].keyword == kw_name:
                cand_p = events[j][5]
                return _eval_param_with_ctx(
                    cand_p, doc, scope_node=cand_p.owner_node, state=state, th_rad=th_val, rs=rs_val, rp=rp_val, lam_a=eff_lam, peak_calc_step=eff_pk_step
                )
        # 2. Fallback to scope_chain node_params / attrs
        search_nodes = ([owner_n] if owner_n is not None else []) + [n for n in scope_chain if n is not owner_n]
        for sn in search_nodes:
            if kw_name in sn.node_params and isinstance(sn.node_params[kw_name], ParamDef):
                sp: ParamDef = sn.node_params[kw_name]
                return _eval_param_with_ctx(
                    sp, doc, scope_node=sp.owner_node or sn, state=state, th_rad=th_val, rs=rs_val, rp=rp_val, lam_a=eff_lam, peak_calc_step=eff_pk_step
                )
            if kw_name in sn.attrs:
                av = sn.attrs[kw_name]
                if isinstance(av, bool):
                    return 1.0 if av else 0.0
                if isinstance(av, (int, float)):
                    return float(av)
        return None

    i_ev = 0
    n_ev = len(events)
    while i_ev < n_ev:
        _rank, _line, _col, _seq, ev_kind, payload = events[i_ev]

        if ev_kind == "rpn":
            if payload == "push_peak":
                ops.append(StackOp("push"))
            elif payload == "bring_2nd_peak_to_top":
                ops.append(StackOp("bring_2nd_to_top"))
            elif payload == "add_pop_1st_2nd_peak":
                ops.append(StackOp("add_pop_1st_2nd"))
            i_ev += 1
            continue

        if ev_kind == "conv_node":
            cnode: ConvNode = payload
            arca_val: float | None = None
            if i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword == "aberration_range_change_allowed":
                arca_p: ParamDef = events[i_ev + 1][5]
                arca_val = _eval_param_with_ctx(
                    arca_p, doc, scope_node=arca_p.owner_node, state=state, th_rad=th_val, rs=rs_val, rp=rp_val, lam_a=eff_lam, peak_calc_step=eff_pk_step
                )
                i_ev += 1
            op = _build_conv_node_op(
                cnode,
                doc,
                state=state,
                th_rad=th_val,
                rs=rs_val,
                rp=rp_val,
                lam_a=eff_lam,
                peak_calc_step=eff_pk_step,
                arca=arca_val,
                skip_absorption_edge=skip_absorption_edge,
            )
            if op is not None:
                ops.append(op)
            i_ev += 1
            continue

        if ev_kind == "direct_modify":
            owner_n, mp_def = payload
            before = bool(owner_n.attrs.get("modify_peak_apply_before_convolutions", False))

            def _d_mod(xv: float, yv: float, _expr: ExprNode = mp_def.expr, _own: AstNode = owner_n) -> float:
                return _eval_expr_with_ctx(
                    _expr,
                    doc,
                    scope_node=_own,
                    state=state,
                    th_rad=th_val,
                    rs=rs_val,
                    rp=rp_val,
                    lam_a=eff_lam,
                    peak_calc_step=eff_pk_step,
                    extra_reserved={"current_peak": float(yv), "current_peak_x": float(xv)},
                )

            ops.append(ModifyPeakOp(eqn_fn=_d_mod, before_convolutions=before))
            i_ev += 1
            continue

        # ev_kind == "param"
        p: ParamDef = payload
        kw = p.keyword
        val = _eval_param_with_ctx(
            p,
            doc,
            scope_node=p.owner_node,
            state=state,
            th_rad=th_val,
            rs=rs_val,
            rp=rp_val,
            lam_a=eff_lam,
            peak_calc_step=eff_pk_step,
        )

        if kw == "hat":
            n_hats = 1
            arca_v: float | None = None
            while i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword in ("num_hats", "aberration_range_change_allowed"):
                nxt_p: ParamDef = events[i_ev + 1][5]
                nxt_val = _eval_param_with_ctx(
                    nxt_p, doc, scope_node=nxt_p.owner_node, state=state, th_rad=th_val, rs=rs_val, rp=rp_val, lam_a=eff_lam, peak_calc_step=eff_pk_step
                )
                if nxt_p.keyword == "num_hats":
                    n_hats = int(round(nxt_val))
                else:
                    arca_v = nxt_val
                i_ev += 1
            ops.append(HatConvOp(width=val, num_hats=n_hats, aberration_range_change_allowed=arca_v))

        elif kw == "circles_conv":
            arca_v = None
            if i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword == "aberration_range_change_allowed":
                nxt_p = events[i_ev + 1][5]
                arca_v = _eval_param_with_ctx(
                    nxt_p, doc, scope_node=nxt_p.owner_node, state=state, th_rad=th_val, rs=rs_val, rp=rp_val, lam_a=eff_lam, peak_calc_step=eff_pk_step
                )
                i_ev += 1
            ops.append(CirclesConvOp(value=val, aberration_range_change_allowed=arca_v))

        elif kw == "one_on_x_conv":
            arca_v = None
            if i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword == "aberration_range_change_allowed":
                nxt_p = events[i_ev + 1][5]
                arca_v = _eval_param_with_ctx(
                    nxt_p, doc, scope_node=nxt_p.owner_node, state=state, th_rad=th_val, rs=rs_val, rp=rp_val, lam_a=eff_lam, peak_calc_step=eff_pk_step
                )
                i_ev += 1
            ops.append(OneOnXConvOp(value=val, aberration_range_change_allowed=arca_v))

        elif kw == "exp_conv_const":
            lim_v: float | None = None
            arca_v = None
            while i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword in ("exp_limit", "aberration_range_change_allowed"):
                nxt_p = events[i_ev + 1][5]
                nxt_val = _eval_param_with_ctx(
                    nxt_p, doc, scope_node=nxt_p.owner_node, state=state, th_rad=th_val, rs=rs_val, rp=rp_val, lam_a=eff_lam, peak_calc_step=eff_pk_step
                )
                if nxt_p.keyword == "exp_limit":
                    lim_v = nxt_val
                else:
                    arca_v = nxt_val
                i_ev += 1
            ops.append(ExpConvConstOp(const=val, limit=lim_v, aberration_range_change_allowed=arca_v))

        elif kw == "exp_limit":
            # Look ahead in case Sample_Thickness places exp_limit before exp_conv_const
            if i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword == "exp_conv_const":
                nxt_p = events[i_ev + 1][5]
                c_val = _eval_param_with_ctx(
                    nxt_p, doc, scope_node=nxt_p.owner_node, state=state, th_rad=th_val, rs=rs_val, rp=rp_val, lam_a=eff_lam, peak_calc_step=eff_pk_step
                )
                i_ev += 1
                arca_v = None
                if i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword == "aberration_range_change_allowed":
                    arca_p2 = events[i_ev + 1][5]
                    arca_v = _eval_param_with_ctx(
                        arca_p2, doc, scope_node=arca_p2.owner_node, state=state, th_rad=th_val, rs=rs_val, rp=rp_val, lam_a=eff_lam, peak_calc_step=eff_pk_step
                    )
                    i_ev += 1
                ops.append(ExpConvConstOp(const=c_val, limit=val, aberration_range_change_allowed=arca_v))

        elif kw == "capillary_diameter_mm":
            cap_idx = i_ev
            u_val: float | None = None
            arca_v = None
            while i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword in ("capillary_u_cm_inv", "aberration_range_change_allowed"):
                nxt_p = events[i_ev + 1][5]
                nxt_val = _eval_param_with_ctx(
                    nxt_p, doc, scope_node=nxt_p.owner_node, state=state, th_rad=th_val, rs=rs_val, rp=rp_val, lam_a=eff_lam, peak_calc_step=eff_pk_step
                )
                if nxt_p.keyword == "capillary_u_cm_inv":
                    u_val = nxt_val
                else:
                    arca_v = nxt_val
                i_ev += 1
            if u_val is None:
                u_val = _find_sibling_param_value("capillary_u_cm_inv", cap_idx, p.owner_node)
            eff_u = float(u_val) if u_val is not None else 0.0
            owner = p.owner_node
            beam_mode: Literal["parallel", "divergent", "convergent"] = "parallel"
            if owner is not None and owner.attrs.get("capillary_divergent_beam"):
                beam_mode = "divergent"
            elif owner is not None and owner.attrs.get("capillary_parallel_beam"):
                beam_mode = "parallel"
            elif any(n.attrs.get("capillary_divergent_beam") for n in ordered_scopes):
                beam_mode = "divergent"
            ops.append(
                CapillaryConvOp(
                    diameter_mm=val,
                    u_cm_inv=eff_u,
                    rs=rs_val,
                    beam_mode=beam_mode,
                    apply_attenuation=apply_capillary_attenuation,
                    aberration_range_change_allowed=arca_v,
                )
            )

        elif kw == "lpsd_th2_angular_range_degrees":
            lpsd_idx = i_ev
            eq_div: float | None = None
            eq_len: float | None = None
            spill_val: float | None = None
            arca_v = None
            while i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword in (
                "lpsd_equitorial_divergence_degrees",
                "lpsd_equitorial_sample_length_mm",
                "lpsd_beam_spill_correct_intensity",
                "aberration_range_change_allowed",
            ):
                nxt_p = events[i_ev + 1][5]
                nxt_val = _eval_param_with_ctx(
                    nxt_p, doc, scope_node=nxt_p.owner_node, state=state, th_rad=th_val, rs=rs_val, rp=rp_val, lam_a=eff_lam, peak_calc_step=eff_pk_step
                )
                if nxt_p.keyword == "lpsd_equitorial_divergence_degrees":
                    eq_div = nxt_val
                elif nxt_p.keyword == "lpsd_equitorial_sample_length_mm":
                    eq_len = nxt_val
                elif nxt_p.keyword == "lpsd_beam_spill_correct_intensity":
                    spill_val = nxt_val
                else:
                    arca_v = nxt_val
                i_ev += 1
            if eq_div is None:
                eq_div = _find_sibling_param_value("lpsd_equitorial_divergence_degrees", lpsd_idx, p.owner_node)
            if eq_len is None:
                eq_len = _find_sibling_param_value("lpsd_equitorial_sample_length_mm", lpsd_idx, p.owner_node)
            if spill_val is None:
                spill_val = _find_sibling_param_value("lpsd_beam_spill_correct_intensity", lpsd_idx, p.owner_node)
            ops.append(
                LpsdConvOp(
                    th2_range_deg=val,
                    eq_div_deg=float(eq_div) if eq_div is not None else 0.0,
                    eq_sample_len_mm=float(eq_len) if eq_len is not None else 0.0,
                    rs=rs_val,
                    beam_spill_correct_intensity=(spill_val is not None and spill_val != 0.0),
                    aberration_range_change_allowed=arca_v,
                )
            )

        elif kw == "gauss_fwhm":
            ops.append(GaussConvOp(fwhm=val, force_positive_fwhm=force_pos))

        elif kw == "lor_fwhm":
            ops.append(LorConvOp(fwhm=val, force_positive_fwhm=force_pos))

        elif kw == "scale_top_peak":
            ops.append(StackOp("scale_top", value=val))

        elif kw == "set_top_peak_area":
            ops.append(StackOp("set_top_area", value=val))

        i_ev += 1

    return ops


_CONV_TH_VARS: frozenset[str] = frozenset({
    "Th", "Xo", "2Th", "D_spacing", "H", "K", "L", "Peak_Calculation_Step",
})
_CONV_HKL_VARS: frozenset[str] = frozenset({
    "H", "K", "L", "D_spacing", "hkl_I_d2Th_dL",
})
_CONV_PURE_ANGLE_VARS: frozenset[str] = frozenset({
    "Th", "Xo", "2Th", "Peak_Calculation_Step",
})
_CONV_PHASE_CONST_VOLATILE: frozenset[str] = frozenset({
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


def _conv_pdef_flags(
    doc: InpDocument,
    p: ParamDef | None,
    *,
    ignore_vars: frozenset[str] = frozenset(),
) -> tuple[bool, bool]:
    if p is None or p.expr is None:
        return False, False
    vol, impure = doc.collect_pdef_volatile_deps(p)
    if ignore_vars:
        vol = vol - ignore_vars
    dyn_vol = vol - _CONV_PHASE_CONST_VOLATILE
    return (impure or bool(dyn_vol)), (impure or bool(dyn_vol - _CONV_PURE_ANGLE_VARS))


@dataclass(frozen=True)
class _ConvSlot:
    kind: str
    payload: Any
    is_th_dependent: bool = False
    is_hkl_dependent: bool = False


class BoundConvPipeline:
    """Theta-bound ``ConvPipelineTemplate`` reusing one ``EvalContext`` per scope across angles."""

    __slots__ = (
        "template",
        "doc",
        "base_state",
        "lam_a",
        "rs",
        "rp",
        "default_pk_step",
        "eval_cache",
        "bound_pt",
        "pre_rpn_lg_ops",
        "slot_values",
        "static_ops",
        "_ctx_by_scope",
        "_vol_const_cache",
        "_live_state",
        "_state_is_base",
    )

    def __init__(
        self,
        *,
        template: ConvPipelineTemplate,
        doc: InpDocument,
        base_state: dict[str, Any],
        lam_a: float,
        rs: float,
        rp: float,
        default_pk_step: float | None,
        eval_cache: dict[int, float],
        bound_pt: BoundPeakType | None,
        pre_rpn_lg_ops: tuple[ConvOp, ...],
        slot_values: list[ConvOp | None],
        static_ops: tuple[ConvOp, ...] | None,
    ) -> None:
        self.template = template
        self.doc = doc
        self.base_state = base_state
        self.lam_a = lam_a
        self.rs = rs
        self.rp = rp
        self.default_pk_step = default_pk_step
        self.eval_cache = eval_cache
        self.bound_pt = bound_pt
        self.pre_rpn_lg_ops = pre_rpn_lg_ops
        self.slot_values = slot_values
        self.static_ops = static_ops
        self._ctx_by_scope: dict[int, EvalContext] = {}
        self._vol_const_cache: dict[int, bool] = {}
        self._live_state: dict[str, Any] = dict(base_state)
        self._state_is_base: bool = True

    def _sync_live_state(self, state: Mapping[str, Any] | None) -> None:
        if state is not None:
            self._live_state.clear()
            self._live_state.update(state)
            self._state_is_base = False
        elif not self._state_is_base:
            self._live_state.clear()
            self._live_state.update(self.base_state)
            self._state_is_base = True

    def _get_scope_ctx(
        self,
        sc: AstNode | None,
        th_rad: float,
        xo_deg: float,
        d_spacing: float,
        pk_step: float | None,
    ) -> EvalContext:
        sc_id = id(sc) if sc is not None else 0
        ctx = self._ctx_by_scope.get(sc_id)
        if ctx is None:
            ctx = self.doc.make_eval_context(
                scope_node=sc,
                state=self._live_state,
                eval_cache=self.eval_cache,
                shared_eval_cache=True,
            )
            self._ctx_by_scope[sc_id] = ctx
        ctx.reserved["Th"] = th_rad
        ctx.reserved["Xo"] = xo_deg
        ctx.reserved["2Th"] = xo_deg
        ctx.reserved["Lam"] = self.lam_a
        ctx.reserved["Rs"] = self.rs
        ctx.reserved["Rp"] = self.rp
        ctx.reserved["D_spacing"] = d_spacing
        if pk_step is not None:
            ctx.reserved["Peak_Calculation_Step"] = pk_step
        else:
            ctx.reserved.pop("Peak_Calculation_Step", None)
        return ctx

    def _eval_param_fast(
        self,
        p: ParamDef,
        fallback_scope: AstNode | None,
        th_rad: float,
        xo_deg: float,
        d_spacing: float,
        pk_step: float | None,
        state: Mapping[str, Any] | None,
        extra_res: Mapping[str, float] | None = None,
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
        sc = p.owner_node or p.scope_node or fallback_scope
        ctx = self._get_scope_ctx(sc, th_rad, xo_deg, d_spacing, pk_step)
        if extra_res:
            for k_ex, v_ex in extra_res.items():
                ctx.reserved[k_ex] = v_ex
        has_vc = self._vol_const_cache.get(p.id)
        if has_vc is None:
            has_vc = self.doc.expr_has_volatile_constant(p.expr, sc)
            self._vol_const_cache[p.id] = has_vc
        if has_vc or state is not None:
            ctx.constants_cache.clear()
        try:
            return float(p.expr.eval_float(ctx))
        finally:
            if extra_res:
                for k_ex in extra_res:
                    ctx.reserved.pop(k_ex, None)

    def _eval_slot(
        self,
        slot: _ConvSlot,
        th_rad: float,
        xo_deg: float,
        d_spacing: float,
        pk_step: float | None,
        state: Mapping[str, Any] | None,
    ) -> ConvOp | None:
        kind = slot.kind
        pl = slot.payload
        force_pos = self.template.force_positive_fwhm

        if kind == "rpn":
            return pl
        if kind == "scale_top":
            p = pl
            val = self._eval_param_fast(p, p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
            return StackOp("scale_top", value=val)
        if kind == "set_top_area":
            p = pl
            val = self._eval_param_fast(p, p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
            return StackOp("set_top_area", value=val)
        if kind == "gauss":
            p = pl
            val = self._eval_param_fast(p, p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
            return GaussConvOp(fwhm=val, force_positive_fwhm=force_pos)
        if kind == "lor":
            p = pl
            val = self._eval_param_fast(p, p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
            return LorConvOp(fwhm=val, force_positive_fwhm=force_pos)
        if kind == "hat":
            p, num_hats_p, arca_p = pl
            val = self._eval_param_fast(p, p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
            n_hats = (
                int(round(self._eval_param_fast(num_hats_p, num_hats_p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)))
                if num_hats_p is not None
                else 1
            )
            arca_v = (
                self._eval_param_fast(arca_p, arca_p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
                if arca_p is not None
                else None
            )
            return HatConvOp(width=val, num_hats=n_hats, aberration_range_change_allowed=arca_v)
        if kind == "circles":
            p, arca_p = pl
            val = self._eval_param_fast(p, p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
            arca_v = (
                self._eval_param_fast(arca_p, arca_p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
                if arca_p is not None
                else None
            )
            return CirclesConvOp(value=val, aberration_range_change_allowed=arca_v)
        if kind == "one_on_x":
            p, arca_p = pl
            val = self._eval_param_fast(p, p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
            arca_v = (
                self._eval_param_fast(arca_p, arca_p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
                if arca_p is not None
                else None
            )
            return OneOnXConvOp(value=val, aberration_range_change_allowed=arca_v)
        if kind == "exp_conv":
            p, lim_p, arca_p = pl
            val = self._eval_param_fast(p, p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
            lim_v = (
                self._eval_param_fast(lim_p, lim_p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
                if lim_p is not None
                else None
            )
            arca_v = (
                self._eval_param_fast(arca_p, arca_p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
                if arca_p is not None
                else None
            )
            return ExpConvConstOp(const=val, limit=lim_v, aberration_range_change_allowed=arca_v)
        if kind == "capillary":
            p, u_raw, beam_mode, arca_p = pl
            val = self._eval_param_fast(p, p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
            if isinstance(u_raw, ParamDef):
                eff_u = self._eval_param_fast(u_raw, u_raw.owner_node or p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
            elif isinstance(u_raw, (int, float)):
                eff_u = float(u_raw)
            else:
                eff_u = 0.0
            arca_v = (
                self._eval_param_fast(arca_p, arca_p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
                if arca_p is not None
                else None
            )
            eff_mode = self.template.cap_beam_mode if self.template.cap_beam_mode is not None else beam_mode
            eff_rs = self.rp if self.template.use_rp_for_capillary else self.rs
            return CapillaryConvOp(
                diameter_mm=val,
                u_cm_inv=eff_u,
                rs=eff_rs,
                beam_mode=eff_mode,
                apply_attenuation=self.template.apply_capillary_attenuation,
                discrete_step_scaling=self.template.capillary_discrete_step_scaling,
                aberration_range_change_allowed=arca_v,
            )
        if kind == "lpsd":
            p, eq_div_raw, eq_len_raw, spill_raw, arca_p = pl
            val = self._eval_param_fast(p, p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
            eq_div = (
                self._eval_param_fast(eq_div_raw, eq_div_raw.owner_node or p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
                if isinstance(eq_div_raw, ParamDef)
                else (float(eq_div_raw) if isinstance(eq_div_raw, (int, float)) else 0.0)
            )
            eq_len = (
                self._eval_param_fast(eq_len_raw, eq_len_raw.owner_node or p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
                if isinstance(eq_len_raw, ParamDef)
                else (float(eq_len_raw) if isinstance(eq_len_raw, (int, float)) else 0.0)
            )
            if self.template.lpsd_spill_override is not None:
                eff_spill = self.template.lpsd_spill_override
            elif isinstance(spill_raw, ParamDef):
                eff_spill = self._eval_param_fast(spill_raw, spill_raw.owner_node or p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state) != 0.0
            elif isinstance(spill_raw, (int, float, bool)):
                eff_spill = float(spill_raw) != 0.0
            else:
                eff_spill = False
            arca_v = (
                self._eval_param_fast(arca_p, arca_p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
                if arca_p is not None
                else None
            )
            return LpsdConvOp(
                th2_range_deg=val,
                eq_div_deg=eq_div,
                eq_sample_len_mm=eq_len,
                rs=self.rs,
                beam_spill_correct_intensity=eff_spill,
                aberration_range_change_allowed=arca_v,
            )
        if kind == "axial_conv":
            cnode, p_map, arca_p = pl
            arca_v = (
                self._eval_param_fast(arca_p, arca_p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
                if arca_p is not None
                else None
            )
            fil = (
                self._eval_param_fast(p_map["filament_length"], cnode, th_rad, xo_deg, d_spacing, pk_step, state)
                if "filament_length" in p_map
                else 0.0
            )
            ex_src = {"source_len": fil}
            sam = (
                self._eval_param_fast(p_map["sample_length"], cnode, th_rad, xo_deg, d_spacing, pk_step, state, ex_src)
                if "sample_length" in p_map
                else 0.0
            )
            rsl = (
                self._eval_param_fast(p_map["receiving_slit_length"], cnode, th_rad, xo_deg, d_spacing, pk_step, state, ex_src)
                if "receiving_slit_length" in p_map
                else 0.0
            )
            psol = (
                self._eval_param_fast(p_map["primary_soller_angle"], cnode, th_rad, xo_deg, d_spacing, pk_step, state, ex_src)
                if "primary_soller_angle" in p_map
                else None
            )
            ssol = (
                self._eval_param_fast(p_map["secondary_soller_angle"], cnode, th_rad, xo_deg, d_spacing, pk_step, state, ex_src)
                if "secondary_soller_angle" in p_map
                else None
            )
            n_beta = (
                int(round(self._eval_param_fast(p_map["axial_n_beta"], cnode, th_rad, xo_deg, d_spacing, pk_step, state, ex_src)))
                if "axial_n_beta" in p_map
                else 30
            )
            return AxialConvOp(
                filament_length=fil,
                sample_length=sam,
                receiving_slit_length=rsl,
                primary_soller_angle=psol,
                secondary_soller_angle=ssol,
                rs=self.rs,
                rp=self.rp,
                axial_n_beta=n_beta,
                aberration_range_change_allowed=arca_v,
            )
        if kind == "stacked_hats":
            cnode, hat_items, arca_p = pl
            arca_v = (
                self._eval_param_fast(arca_p, arca_p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
                if arca_p is not None
                else None
            )
            hats_list: list[tuple[str, float, float]] = []
            whole_hats: list[tuple[float, float]] = []
            half_hats: list[tuple[float, float]] = []
            for kw_h, p_h, p_ht in hat_items:
                sv = self._eval_param_fast(p_h, cnode, th_rad, xo_deg, d_spacing, pk_step, state)
                hv = self._eval_param_fast(p_ht, cnode, th_rad, xo_deg, d_spacing, pk_step, state) if p_ht is not None else 1.0
                hats_list.append((kw_h, sv, hv))
                if kw_h == "whole_hat":
                    whole_hats.append((sv, hv))
                else:
                    half_hats.append((sv, hv))
            return StackedHatsConvOp(
                whole_hats=tuple(whole_hats),
                half_hats=tuple(half_hats),
                hats=tuple(hats_list),
                aberration_range_change_allowed=arca_v,
            )
        if kind == "ft_conv":
            cnode, ft_p, rng_p, min_p, _arca_p, ft_vars = pl
            if rng_p is None:
                raise ValueError("ft_conv needs an ft_x_axis_range")
            rng_val = (
                self._eval_param_fast(rng_p, cnode, th_rad, xo_deg, d_spacing, pk_step, state)
                if isinstance(rng_p, ParamDef)
                else float(rng_p)
            )
            ft_min_val = (
                self._eval_param_fast(min_p, cnode, th_rad, xo_deg, d_spacing, pk_step, state)
                if isinstance(min_p, ParamDef)
                else 0.0
            )
            ctx_ft = self._get_scope_ctx(cnode, th_rad, xo_deg, d_spacing, pk_step)
            snap_vars: dict[str, float] | None = None
            if ft_p is not None and ft_p.expr is not None and ft_vars:
                snap_tmp: dict[str, float] = {}
                ok_snap = True
                for vn in ft_vars:
                    try:
                        vv = ctx_ft.lookup_var(vn, ft_p.source_file, ft_p.source_line)
                    except ExprEvalError:
                        ok_snap = False
                        break
                    if isinstance(vv, (int, float)) and not isinstance(vv, bool):
                        snap_tmp[vn] = float(vv)
                    else:
                        ok_snap = False
                        break
                if ok_snap:
                    snap_vars = snap_tmp
            elif ft_p is not None and ft_p.expr is not None and not ft_vars:
                snap_vars = {}
            eff_st_fb = dict(state) if state is not None else dict(self.base_state)

            def _re_fn(
                k_arr: np.ndarray,
                _p: ParamDef | None = ft_p,
                _snap: dict[str, float] | None = snap_vars,
                _cnode: AstNode = cnode,
                _eff_st: dict[str, Any] = eff_st_fb,
                _ctx_fast: EvalContext = ctx_ft,
                _th: float = th_rad,
                _pk: float | None = pk_step,
            ) -> np.ndarray:
                if _p is None:
                    return np.ones_like(k_arr, dtype=float)
                if _p.expr is None:
                    return np.full_like(k_arr, float(_p.initial_value), dtype=float)
                k_in = np.asarray(k_arr, dtype=np.float64)
                if _snap is not None:
                    vec_res = _eval_expr_vectorized(
                        _p.expr, _ctx_fast, "FT_K", k_in, var_overrides=_snap
                    )
                    if vec_res is not None:
                        return vec_res
                ctx_f, _ = _make_full_eval_context(
                    self.doc,
                    scope_node=_cnode,
                    state=_eff_st,
                    th_rad=_th,
                    rs=self.rs,
                    rp=self.rp,
                    lam_a=self.lam_a,
                    peak_calc_step=_pk,
                )
                ctx_f.shared_eval_cache = True
                ctx_f.eval_cache = self.eval_cache
                vec_res = _eval_expr_vectorized(_p.expr, ctx_f, "FT_K", k_in)
                if vec_res is not None:
                    return vec_res
                out = np.empty_like(k_in, dtype=float)
                for idx_k, kv in enumerate(k_in):
                    ctx_f.reserved["FT_K"] = float(kv)
                    ctx_f.constants_cache.clear()
                    out[idx_k] = float(_p.expr.eval_float(ctx_f))
                return out

            return FtConvOp(re_fn=_re_fn, x_axis_range=rng_val, ft_min=ft_min_val)
        if kind in ("conv_node_dynamic", "direct_modify"):
            eff_st = dict(state) if state is not None else dict(self.base_state)
            if kind == "direct_modify":
                owner_n, mp_def, before = pl

                def _d_mod(xv: float, yv: float, _expr: ExprNode = mp_def.expr, _own: AstNode = owner_n) -> float:
                    return _eval_expr_with_ctx(
                        _expr,
                        self.doc,
                        scope_node=_own,
                        state=eff_st,
                        th_rad=th_rad,
                        rs=self.rs,
                        rp=self.rp,
                        lam_a=self.lam_a,
                        peak_calc_step=pk_step,
                        extra_reserved={"current_peak": float(yv), "current_peak_x": float(xv)},
                    )

                return ModifyPeakOp(eqn_fn=_d_mod, before_convolutions=before)
            cnode, arca_p = pl
            arca_v = (
                self._eval_param_fast(arca_p, arca_p.owner_node, th_rad, xo_deg, d_spacing, pk_step, state)
                if arca_p is not None
                else None
            )
            return _build_conv_node_op(
                cnode,
                self.doc,
                state=eff_st,
                th_rad=th_rad,
                rs=self.rs,
                rp=self.rp,
                lam_a=self.lam_a,
                peak_calc_step=pk_step,
                arca=arca_v,
                skip_absorption_edge=self.template.skip_absorption_edge,
                eval_cache=self.eval_cache,
            )
        return None

    def ops_at(
        self,
        th_rad: float,
        peak_calc_step: float | None = None,
        d_spacing: float | None = None,
        state: Mapping[str, Any] | None = None,
    ) -> tuple[ConvOp, ...]:
        if self.static_ops is not None and state is None:
            return self.static_ops
        self._sync_live_state(state)
        th_f = float(th_rad)
        xo_deg = 2.0 * math.degrees(th_f)
        if d_spacing is not None:
            d_val = float(d_spacing)
        else:
            s_th = math.sin(th_f)
            d_val = (
                (self.lam_a / (2.0 * s_th))
                if (self.lam_a != 0.0 and abs(s_th) > 1e-12)
                else float(self.base_state.get("D_spacing", 2.0))
            )
        eff_pk = peak_calc_step
        pt_pre_eval: PeakTypeSpec | None = None
        if eff_pk is None:
            if self.bound_pt is not None and (
                self.bound_pt.template.x_calc_angle_dep or self.bound_pt.template.conv_angle_dep
            ):
                pt_pre_eval = self.bound_pt.eval_at(th_f, d_spacing=d_val, state=state)
                eff_pk = pt_pre_eval.effective_peak_calculation_step()
            if eff_pk is None:
                eff_pk = self.default_pk_step

        out: list[ConvOp] = []
        if self.template.has_rpn and self.bound_pt is not None and self.bound_pt.template.kind in ("spv", "spvii", "pvii"):
            if self.bound_pt.template.is_angle_dependent or state is not None:
                pt_cur = (
                    pt_pre_eval
                    if (pt_pre_eval is not None and peak_calc_step is None)
                    else self.bound_pt.eval_at(th_f, peak_calc_step=eff_pk, d_spacing=d_val, state=state)
                )
                if pt_cur.gauss_fwhm != 0.0:
                    out.append(GaussConvOp(fwhm=pt_cur.gauss_fwhm, force_positive_fwhm=self.template.force_positive_fwhm))
                if pt_cur.lor_fwhm != 0.0:
                    out.append(LorConvOp(fwhm=pt_cur.lor_fwhm, force_positive_fwhm=self.template.force_positive_fwhm))
            else:
                out.extend(self.pre_rpn_lg_ops)

        for slot, cached_op in zip(self.template.slots, self.slot_values):
            if not slot.is_th_dependent and state is None:
                if cached_op is not None:
                    out.append(cached_op)
            else:
                op = self._eval_slot(slot, th_f, xo_deg, d_val, eff_pk, state)
                if op is not None:
                    out.append(op)
        return tuple(out)


@dataclass(frozen=True)
class ConvPipelineTemplate:
    """One-time compiled AST convolution pipeline template."""

    slots: tuple[_ConvSlot, ...]
    has_rpn: bool
    pt_template: PeakTypeTemplate
    force_positive_fwhm: bool
    has_th_dependent_ops: bool
    has_hkl_dependent_ops: bool
    skip_absorption_edge: bool
    apply_capillary_attenuation: bool
    cap_beam_mode: Literal["parallel", "divergent", "convergent"] | None
    lpsd_spill_override: bool | None
    use_rp_for_capillary: bool
    capillary_discrete_step_scaling: bool

    @classmethod
    def compile(
        cls,
        doc: InpDocument,
        *,
        phase_node: AstNode | None = None,
        xdd_node: AstNode | None = None,
        include_xdd_fit_objs: bool = False,
        cap_beam_mode: Literal["parallel", "divergent", "convergent"] | None = None,
        lpsd_spill: bool | None = None,
        skip_absorption_edge: bool = True,
        apply_capillary_attenuation: bool = True,
        use_rp_for_capillary: bool = False,
        capillary_discrete_step_scaling: bool = False,
    ) -> ConvPipelineTemplate:
        eff_xdd = xdd_node
        if eff_xdd is None and phase_node is not None:
            cur = phase_node.parent
            while cur is not None:
                if isinstance(cur, XddNode):
                    eff_xdd = cur
                    break
                cur = cur.parent
        if eff_xdd is None and doc.xdds:
            eff_xdd = doc.xdds[0]

        ckey = (
            id(phase_node) if phase_node is not None else 0,
            id(eff_xdd) if eff_xdd is not None else 0,
            bool(include_xdd_fit_objs),
            cap_beam_mode,
            lpsd_spill,
            bool(skip_absorption_edge),
            bool(apply_capillary_attenuation),
            bool(use_rp_for_capillary),
            bool(capillary_discrete_step_scaling),
        )
        cached = doc._conv_template_cache.get(ckey)
        if cached is not None:
            return cached  # type: ignore[return-value]

        pt_tmpl = PeakTypeTemplate.compile(None, doc, phase_node=phase_node, xdd_node=eff_xdd)

        def _compile_events_for_scopes(
            ordered_scopes: list[AstNode],
            *,
            include_lg_ops: bool,
        ) -> tuple[list[_ConvSlot], bool]:
            scope_ids = {id(n) for n in ordered_scopes}
            has_rpn_local = any(kw in n.attrs for n in ordered_scopes for kw in _RPN_FLAG_KEYWORDS)
            events: list[tuple[int, int, int, int, str, Any]] = []
            scope_rank = {id(n): i for i, n in enumerate(ordered_scopes)}
            seq = 0
            for n in ordered_scopes:
                rank = scope_rank[id(n)]
                for ch in n.children:
                    if isinstance(ch, ConvNode):
                        line = ch.source_line or 0
                        if line == 0:
                            for p in doc.params.all_params:
                                if p.owner_node is ch and p.source_line:
                                    line = p.source_line
                                    break
                        events.append((rank, line, 0, seq, "conv_node", ch))
                        seq += 1
            for p in doc.params.all_params:
                if p.owner_node is None or id(p.owner_node) not in scope_ids:
                    continue
                if p.keyword in _CONV_PARAM_KEYWORDS:
                    if p.keyword in ("gauss_fwhm", "lor_fwhm") and not include_lg_ops:
                        continue
                    rank = scope_rank[id(p.owner_node)]
                    line = p.source_line or 0
                    col = p.eq_span[0] if p.eq_span else (p.value_span[0] if p.value_span else 0)
                    events.append((rank, line, col, seq, "param", p))
                    seq += 1
            rpn_hits = _collect_rpn_tokens_by_scope(doc, ordered_scopes)
            if rpn_hits:
                for line, col, kw, matched_node in rpn_hits:
                    rank = scope_rank.get(id(matched_node), len(ordered_scopes) - 1)
                    events.append((rank, line, col, seq, "rpn", kw))
                    seq += 1
            elif has_rpn_local:
                for n in ordered_scopes:
                    rank = scope_rank[id(n)]
                    for kw in ("push_peak", "bring_2nd_peak_to_top", "add_pop_1st_2nd_peak"):
                        if n.attrs.get(kw):
                            events.append((rank, 999999, 0, seq, "rpn", kw))
                            seq += 1
            for n in ordered_scopes:
                if "modify_peak_eqn" in n.node_params:
                    mp = n.node_params["modify_peak_eqn"]
                    if isinstance(mp, ParamDef) and mp.expr is not None:
                        if not (skip_absorption_edge and _expr_contains_erf_approx(mp.expr)):
                            events.append((scope_rank[id(n)], mp.source_line or 0, 0, seq, "direct_modify", (n, mp)))
                            seq += 1
            events.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

            scope_chain_rev = list(reversed(ordered_scopes))

            def _find_sibling_raw(kw_name: str, cur_idx: int, owner_n: AstNode | None) -> Any:
                for j in range(cur_idx - 1, -1, -1):
                    if events[j][4] == "param" and events[j][5].keyword == kw_name:
                        cand_p: ParamDef = events[j][5]
                        if owner_n is None or cand_p.owner_node is owner_n:
                            return cand_p
                for j in range(cur_idx - 1, -1, -1):
                    if events[j][4] == "param" and events[j][5].keyword == kw_name:
                        return events[j][5]
                search_nodes = ([owner_n] if owner_n is not None else []) + [n for n in scope_chain_rev if n is not owner_n]
                for sn in search_nodes:
                    if kw_name in sn.node_params and isinstance(sn.node_params[kw_name], ParamDef):
                        return sn.node_params[kw_name]
                    if kw_name in sn.attrs:
                        av = sn.attrs[kw_name]
                        if isinstance(av, bool):
                            return 1.0 if av else 0.0
                        if isinstance(av, (int, float)):
                            return float(av)
                return None

            slots_out: list[_ConvSlot] = []
            i_ev = 0
            n_ev = len(events)
            while i_ev < n_ev:
                _rank, _line, _col, _seq, ev_kind, payload = events[i_ev]
                if ev_kind == "rpn":
                    if payload == "push_peak":
                        slots_out.append(_ConvSlot("rpn", StackOp("push")))
                    elif payload == "bring_2nd_peak_to_top":
                        slots_out.append(_ConvSlot("rpn", StackOp("bring_2nd_to_top")))
                    elif payload == "add_pop_1st_2nd_peak":
                        slots_out.append(_ConvSlot("rpn", StackOp("add_pop_1st_2nd")))
                    i_ev += 1
                    continue
                if ev_kind == "conv_node":
                    cnode: ConvNode = payload
                    arca_p: ParamDef | None = None
                    if i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword == "aberration_range_change_allowed":
                        arca_p = events[i_ev + 1][5]
                        i_ev += 1
                    ck = cnode.conv_kind
                    if ck == "axial_conv":
                        params_in_order = [p for p in doc.params.all_params if p.owner_node is cnode]
                        p_map: dict[str, ParamDef] = {
                            k: v for k, v in cnode.node_params.items() if isinstance(v, ParamDef)
                        }
                        for p in params_in_order:
                            p_map[p.keyword] = p
                        ign = frozenset({"source_len"})
                        th_d, hk_d = _conv_pdef_flags(doc, arca_p)
                        for p_ax in p_map.values():
                            ta, ha = _conv_pdef_flags(doc, p_ax, ignore_vars=ign)
                            th_d = th_d or ta
                            hk_d = hk_d or ha
                        slots_out.append(_ConvSlot("axial_conv", (cnode, p_map, arca_p), th_d, hk_d))
                    elif ck == "stacked_hats_conv":
                        params_in_order = [p for p in doc.params.all_params if p.owner_node is cnode]
                        hat_items: list[list[Any]] = []
                        th_d, hk_d = _conv_pdef_flags(doc, arca_p)
                        for p in params_in_order:
                            if p.keyword in ("whole_hat", "half_hat"):
                                ta, ha = _conv_pdef_flags(doc, p)
                                th_d = th_d or ta
                                hk_d = hk_d or ha
                                hat_items.append([p.keyword, p, None])
                            elif p.keyword == "hat_height" and hat_items:
                                ta, ha = _conv_pdef_flags(doc, p)
                                th_d = th_d or ta
                                hk_d = hk_d or ha
                                hat_items[-1][2] = p
                        slots_out.append(
                            _ConvSlot(
                                "stacked_hats",
                                (cnode, tuple((a, b, c) for a, b, c in hat_items), arca_p),
                                th_d,
                                hk_d,
                            )
                        )
                    elif ck == "ft_conv":
                        ft_p = cnode.node_params.get("ft_conv")
                        rng_p = cnode.node_params.get("ft_x_axis_range")
                        min_p = cnode.node_params.get("ft_min")
                        ign_ft = frozenset({"FT_K"})
                        th_d, hk_d = _conv_pdef_flags(doc, arca_p)
                        for p_ft, ign in ((ft_p, ign_ft), (rng_p, frozenset()), (min_p, frozenset())):
                            if isinstance(p_ft, ParamDef):
                                tf, hf = _conv_pdef_flags(doc, p_ft, ignore_vars=ign)
                                th_d = th_d or tf
                                hk_d = hk_d or hf
                        ft_vars = (
                            tuple(sorted(v for v in ft_p.expr.referenced_vars(doc.functions) if v != "FT_K"))
                            if (isinstance(ft_p, ParamDef) and ft_p.expr is not None)
                            else ()
                        )
                        slots_out.append(
                            _ConvSlot("ft_conv", (cnode, ft_p, rng_p, min_p, arca_p, ft_vars), th_d, hk_d)
                        )
                    else:
                        if ck == "modify_peak":
                            eqn_p = cnode.node_params.get("modify_peak_eqn")
                            if eqn_p is None or eqn_p.expr is None:
                                i_ev += 1
                                continue
                            if skip_absorption_edge and _expr_contains_erf_approx(eqn_p.expr):
                                i_ev += 1
                                continue
                        slots_out.append(_ConvSlot("conv_node_dynamic", (cnode, arca_p), True, True))
                    i_ev += 1
                    continue
                if ev_kind == "direct_modify":
                    owner_n, mp_def = payload
                    before = bool(owner_n.attrs.get("modify_peak_apply_before_convolutions", False))
                    slots_out.append(_ConvSlot("direct_modify", (owner_n, mp_def, before), True, True))
                    i_ev += 1
                    continue

                p: ParamDef = payload
                kw = p.keyword
                th_d, hk_d = _conv_pdef_flags(doc, p)
                if kw == "hat":
                    num_hats_p: ParamDef | None = None
                    arca_p = None
                    while i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword in ("num_hats", "aberration_range_change_allowed"):
                        nxt_p: ParamDef = events[i_ev + 1][5]
                        ta, ha = _conv_pdef_flags(doc, nxt_p)
                        th_d = th_d or ta
                        hk_d = hk_d or ha
                        if nxt_p.keyword == "num_hats":
                            num_hats_p = nxt_p
                        else:
                            arca_p = nxt_p
                        i_ev += 1
                    slots_out.append(_ConvSlot("hat", (p, num_hats_p, arca_p), th_d, hk_d))
                elif kw == "circles_conv":
                    arca_p = None
                    if i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword == "aberration_range_change_allowed":
                        arca_p = events[i_ev + 1][5]
                        ta, ha = _conv_pdef_flags(doc, arca_p)
                        th_d = th_d or ta
                        hk_d = hk_d or ha
                        i_ev += 1
                    slots_out.append(_ConvSlot("circles", (p, arca_p), th_d, hk_d))
                elif kw == "one_on_x_conv":
                    arca_p = None
                    if i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword == "aberration_range_change_allowed":
                        arca_p = events[i_ev + 1][5]
                        ta, ha = _conv_pdef_flags(doc, arca_p)
                        th_d = th_d or ta
                        hk_d = hk_d or ha
                        i_ev += 1
                    slots_out.append(_ConvSlot("one_on_x", (p, arca_p), th_d, hk_d))
                elif kw == "exp_conv_const":
                    lim_p: ParamDef | None = None
                    arca_p = None
                    while i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword in ("exp_limit", "aberration_range_change_allowed"):
                        nxt_p = events[i_ev + 1][5]
                        ta, ha = _conv_pdef_flags(doc, nxt_p)
                        th_d = th_d or ta
                        hk_d = hk_d or ha
                        if nxt_p.keyword == "exp_limit":
                            lim_p = nxt_p
                        else:
                            arca_p = nxt_p
                        i_ev += 1
                    slots_out.append(_ConvSlot("exp_conv", (p, lim_p, arca_p), th_d, hk_d))
                elif kw == "exp_limit":
                    if i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword == "exp_conv_const":
                        c_p: ParamDef = events[i_ev + 1][5]
                        ta, ha = _conv_pdef_flags(doc, c_p)
                        th_d = th_d or ta
                        hk_d = hk_d or ha
                        i_ev += 1
                        arca_p = None
                        if i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword == "aberration_range_change_allowed":
                            arca_p = events[i_ev + 1][5]
                            ta2, ha2 = _conv_pdef_flags(doc, arca_p)
                            th_d = th_d or ta2
                            hk_d = hk_d or ha2
                            i_ev += 1
                        slots_out.append(_ConvSlot("exp_conv", (c_p, p, arca_p), th_d, hk_d))
                elif kw == "capillary_diameter_mm":
                    cap_idx = i_ev
                    u_raw: Any = None
                    arca_p = None
                    while i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword in ("capillary_u_cm_inv", "aberration_range_change_allowed"):
                        nxt_p = events[i_ev + 1][5]
                        ta, ha = _conv_pdef_flags(doc, nxt_p)
                        th_d = th_d or ta
                        hk_d = hk_d or ha
                        if nxt_p.keyword == "capillary_u_cm_inv":
                            u_raw = nxt_p
                        else:
                            arca_p = nxt_p
                        i_ev += 1
                    if u_raw is None:
                        u_raw = _find_sibling_raw("capillary_u_cm_inv", cap_idx, p.owner_node)
                        if isinstance(u_raw, ParamDef):
                            ta, ha = _conv_pdef_flags(doc, u_raw)
                            th_d = th_d or ta
                            hk_d = hk_d or ha
                    owner = p.owner_node
                    beam_mode: Literal["parallel", "divergent", "convergent"] = "parallel"
                    if owner is not None and owner.attrs.get("capillary_divergent_beam"):
                        beam_mode = "divergent"
                    elif owner is not None and owner.attrs.get("capillary_parallel_beam"):
                        beam_mode = "parallel"
                    elif any(n.attrs.get("capillary_divergent_beam") for n in ordered_scopes):
                        beam_mode = "divergent"
                    slots_out.append(_ConvSlot("capillary", (p, u_raw, beam_mode, arca_p), th_d, hk_d))
                elif kw == "lpsd_th2_angular_range_degrees":
                    lpsd_idx = i_ev
                    eq_div_raw: Any = None
                    eq_len_raw: Any = None
                    spill_raw: Any = None
                    arca_p = None
                    while i_ev + 1 < n_ev and events[i_ev + 1][4] == "param" and events[i_ev + 1][5].keyword in (
                        "lpsd_equitorial_divergence_degrees",
                        "lpsd_equitorial_sample_length_mm",
                        "lpsd_beam_spill_correct_intensity",
                        "aberration_range_change_allowed",
                    ):
                        nxt_p = events[i_ev + 1][5]
                        ta, ha = _conv_pdef_flags(doc, nxt_p)
                        th_d = th_d or ta
                        hk_d = hk_d or ha
                        if nxt_p.keyword == "lpsd_equitorial_divergence_degrees":
                            eq_div_raw = nxt_p
                        elif nxt_p.keyword == "lpsd_equitorial_sample_length_mm":
                            eq_len_raw = nxt_p
                        elif nxt_p.keyword == "lpsd_beam_spill_correct_intensity":
                            spill_raw = nxt_p
                        else:
                            arca_p = nxt_p
                        i_ev += 1
                    if eq_div_raw is None:
                        eq_div_raw = _find_sibling_raw("lpsd_equitorial_divergence_degrees", lpsd_idx, p.owner_node)
                    if eq_len_raw is None:
                        eq_len_raw = _find_sibling_raw("lpsd_equitorial_sample_length_mm", lpsd_idx, p.owner_node)
                    if spill_raw is None:
                        spill_raw = _find_sibling_raw("lpsd_beam_spill_correct_intensity", lpsd_idx, p.owner_node)
                    for extra_raw in (eq_div_raw, eq_len_raw, spill_raw):
                        if isinstance(extra_raw, ParamDef):
                            ta, ha = _conv_pdef_flags(doc, extra_raw)
                            th_d = th_d or ta
                            hk_d = hk_d or ha
                    slots_out.append(_ConvSlot("lpsd", (p, eq_div_raw, eq_len_raw, spill_raw, arca_p), th_d, hk_d))
                elif kw == "gauss_fwhm":
                    slots_out.append(_ConvSlot("gauss", p, th_d, hk_d))
                elif kw == "lor_fwhm":
                    slots_out.append(_ConvSlot("lor", p, th_d, hk_d))
                elif kw == "scale_top_peak":
                    slots_out.append(_ConvSlot("scale_top", p, th_d, hk_d))
                elif kw == "set_top_peak_area":
                    slots_out.append(_ConvSlot("set_top_area", p, th_d, hk_d))
                i_ev += 1
            return slots_out, has_rpn_local

        xdd_fit_objs = (
            [
                ch
                for ch in eff_xdd.children
                if isinstance(ch, FitObjNode) and ch is not phase_node
            ]
            if (include_xdd_fit_objs and eff_xdd is not None)
            else []
        )
        has_fit_obj_convs = any(
            any(isinstance(sub, ConvNode) for sub in fch.children)
            or any(
                kw in fch.node_params
                for kw in (
                    "hat", "circles_conv", "one_on_x_conv", "exp_conv_const",
                    "exp_limit", "capillary_diameter_mm", "lpsd_th2_angular_range_degrees",
                    "user_defined_convolution", "modify_peak_eqn",
                )
            )
            for fch in xdd_fit_objs
        )

        base_scopes: list[AstNode] = []
        for cand in (doc.root, eff_xdd):
            if cand is not None and all(cand is not s for s in base_scopes):
                base_scopes.append(cand)

        if has_fit_obj_convs:
            pt_base = PeakTypeTemplate.compile(None, doc, phase_node=None, xdd_node=eff_xdd)
            base_has_rpn = any(kw in n.attrs for n in base_scopes for kw in _RPN_FLAG_KEYWORDS)
            base_slots, has_rpn = _compile_events_for_scopes(
                base_scopes,
                include_lg_ops=(not base_has_rpn) and pt_base.kind in ("spv", "spvii", "pvii"),
            )
            n_base = len(base_slots)
            merged_slots: list[_ConvSlot] = list(base_slots)
            for fch in xdd_fit_objs:
                f_scopes = list(base_scopes) + [fch]
                pt_f = PeakTypeTemplate.compile(None, doc, phase_node=fch, xdd_node=eff_xdd)
                f_has_rpn = any(kw in n.attrs for n in f_scopes for kw in _RPN_FLAG_KEYWORDS)
                f_slots, f_rpn = _compile_events_for_scopes(
                    f_scopes,
                    include_lg_ops=(not f_has_rpn) and pt_f.kind in ("spv", "spvii", "pvii"),
                )
                merged_slots.extend(f_slots[n_base:])
                has_rpn = has_rpn or f_rpn
            if phase_node is not None and phase_node is not eff_xdd:
                p_scopes = list(base_scopes) + [phase_node]
                p_has_rpn = any(kw in n.attrs for n in p_scopes for kw in _RPN_FLAG_KEYWORDS)
                p_slots, p_rpn = _compile_events_for_scopes(
                    p_scopes,
                    include_lg_ops=(not p_has_rpn) and pt_tmpl.kind in ("spv", "spvii", "pvii"),
                )
                merged_slots.extend(p_slots[n_base:])
                has_rpn = has_rpn or p_rpn
            slots = tuple(merged_slots)
        else:
            full_scopes = list(base_scopes)
            if phase_node is not None and all(phase_node is not s for s in full_scopes):
                full_scopes.append(phase_node)
            f_has_rpn = any(kw in n.attrs for n in full_scopes for kw in _RPN_FLAG_KEYWORDS)
            slots_l, has_rpn = _compile_events_for_scopes(
                full_scopes,
                include_lg_ops=(not f_has_rpn) and pt_tmpl.kind in ("spv", "spvii", "pvii"),
            )
            slots = tuple(slots_l)

        has_th_dep = any(s.is_th_dependent for s in slots) or (
            has_rpn and pt_tmpl.kind in ("spv", "spvii", "pvii") and pt_tmpl.is_angle_dependent
        )
        has_hkl_dep = any(s.is_hkl_dependent for s in slots) or (
            has_rpn and pt_tmpl.kind in ("spv", "spvii", "pvii") and pt_tmpl.is_hkl_dependent
        )
        tmpl = cls(
            slots=slots,
            has_rpn=has_rpn,
            pt_template=pt_tmpl,
            force_positive_fwhm=pt_tmpl.force_positive_fwhm,
            has_th_dependent_ops=has_th_dep,
            has_hkl_dependent_ops=has_hkl_dep,
            skip_absorption_edge=skip_absorption_edge,
            apply_capillary_attenuation=apply_capillary_attenuation,
            cap_beam_mode=cap_beam_mode,
            lpsd_spill_override=lpsd_spill,
            use_rp_for_capillary=use_rp_for_capillary,
            capillary_discrete_step_scaling=capillary_discrete_step_scaling,
        )
        doc._conv_template_cache[ckey] = tmpl
        return tmpl

    def bind_theta(
        self,
        doc: InpDocument,
        *,
        state: Mapping[str, Any] | None = None,
        lam_a: float = _DEFAULT_LAM_A,
        rs: float = _DEFAULT_RS_MM,
        rp: float | None = None,
        peak_calc_step: float | None = None,
        eval_cache: dict[int, float] | None = None,
        default_th_rad: float | None = None,
        bound_pt: BoundPeakType | None = None,
    ) -> BoundConvPipeline:
        th_init = float(default_th_rad) if default_th_rad is not None else math.radians(20.0)
        eff_rs = float(rs)
        eff_rp = float(rp) if rp is not None else eff_rs
        eff_default_pk = peak_calc_step
        if eff_default_pk is None and state is not None and "Peak_Calculation_Step" in state:
            eff_default_pk = float(state["Peak_Calculation_Step"])
        base_state = (
            {k: v for k, v in state.items() if k not in _VOLATILE_ANGLE_KEYS}
            if state is not None
            else {}
        )
        base_state.setdefault("Lam", float(lam_a))
        base_state.setdefault("Rs", eff_rs)
        base_state.setdefault("Rp", eff_rp)
        shared_cache = eval_cache if eval_cache is not None else {}

        eff_bound_pt = bound_pt
        pre_lg_ops: list[ConvOp] = []
        if eff_bound_pt is None and (
            (self.has_rpn and self.pt_template.kind in ("spv", "spvii", "pvii"))
            or self.pt_template.x_calc_angle_dep
            or self.pt_template.conv_angle_dep
        ):
            eff_bound_pt = self.pt_template.bind_theta(
                doc, state=base_state, lam_a=float(lam_a), eval_cache=shared_cache, default_th_rad=th_init
            )
        if self.has_rpn and self.pt_template.kind in ("spv", "spvii", "pvii"):
            assert eff_bound_pt is not None
            if not self.pt_template.is_angle_dependent:
                pt_spec = eff_bound_pt.eval_at(th_init, peak_calc_step=eff_default_pk)
                if pt_spec.gauss_fwhm != 0.0:
                    pre_lg_ops.append(GaussConvOp(fwhm=pt_spec.gauss_fwhm, force_positive_fwhm=self.force_positive_fwhm))
                if pt_spec.lor_fwhm != 0.0:
                    pre_lg_ops.append(LorConvOp(fwhm=pt_spec.lor_fwhm, force_positive_fwhm=self.force_positive_fwhm))

        bound = BoundConvPipeline(
            template=self,
            doc=doc,
            base_state=base_state,
            lam_a=float(lam_a),
            rs=eff_rs,
            rp=eff_rp,
            default_pk_step=eff_default_pk,
            eval_cache=shared_cache,
            bound_pt=eff_bound_pt,
            pre_rpn_lg_ops=tuple(pre_lg_ops),
            slot_values=[None] * len(self.slots),
            static_ops=None,
        )

        xo_init = 2.0 * math.degrees(th_init)
        s_th = math.sin(th_init)
        d_init = (
            (float(lam_a) / (2.0 * s_th))
            if (float(lam_a) != 0.0 and abs(s_th) > 1e-12)
            else float(base_state.get("D_spacing", 2.0))
        )
        for idx, slot in enumerate(self.slots):
            if not slot.is_th_dependent:
                bound.slot_values[idx] = bound._eval_slot(slot, th_init, xo_init, d_init, eff_default_pk, None)

        if not self.has_th_dependent_ops:
            static_list = list(pre_lg_ops)
            for op in bound.slot_values:
                if op is not None:
                    static_list.append(op)
            bound.static_ops = tuple(static_list)
        return bound


@dataclass(frozen=True)
class FpaPipelineSpec:
    """Complete FPA / numerical convolution specification extracted from an AST or constructed directly."""

    ops: tuple[ConvOp, ...] = ()
    rs: float = _DEFAULT_RS_MM
    rp: float = _DEFAULT_RS_MM
    peak_type: PeakTypeSpec | None = None
    peak_calc_step: float | None = None
    peak_buffer_step: float | None = None
    aberration_range_change_allowed: float | None = None
    peak_buffer_based_on: Callable[[float], float] | None = None
    peak_buffer_based_on_tol: float | None = None
    lor_ymin_on_ymax: float | None = None
    lam_a: float = _DEFAULT_LAM_A
    d_spacing: float | None = None
    _ast_extractor: Callable[..., tuple[ConvOp, ...]] | None = field(
        default=None, repr=False, compare=False
    )
    _bound_conv: BoundConvPipeline | None = field(
        default=None, repr=False, compare=False
    )
    _bound_peak_type: BoundPeakType | None = field(
        default=None, repr=False, compare=False
    )

    def ops_at(
        self,
        th_rad: float,
        peak_calc_step: float | None = None,
        d_spacing: float | None = None,
    ) -> tuple[ConvOp, ...]:
        """Return convolution operations evaluated at Bragg angle ``th_rad``."""
        if self._bound_conv is not None:
            eff_d = d_spacing if d_spacing is not None else self.d_spacing
            return self._bound_conv.ops_at(float(th_rad), peak_calc_step=peak_calc_step, d_spacing=eff_d)
        if self._ast_extractor is not None:
            eff_d = d_spacing if d_spacing is not None else self.d_spacing
            try:
                return self._ast_extractor(float(th_rad), peak_calc_step, eff_d)
            except TypeError:
                return self._ast_extractor(float(th_rad), peak_calc_step)
        return self.ops

    def create_peak_buffer(
        self,
        *,
        observed_dx: float | None = None,
        half_window_deg: float = 4.0,
    ) -> PeakBuffer:
        """Create a ``PeakBuffer`` configured from this pipeline specification."""
        pk_step = self.peak_calc_step
        if pk_step is None and self.peak_type is not None:
            pk_step = self.peak_type.effective_peak_calculation_step(observed_dx)
        if pk_step is None:
            pk_step = float(observed_dx) if observed_dx is not None else 0.005

        buf_step = self.peak_buffer_step
        if buf_step is None and self.peak_type is not None:
            buf_step = self.peak_type.effective_peak_buffer_step(observed_dx)
        if buf_step is None:
            buf_step = 500.0 * pk_step

        eff_arca = self.aberration_range_change_allowed
        if eff_arca is None:
            op_arcas = [
                float(v)
                for v in (getattr(op, "aberration_range_change_allowed", None) for op in self.ops)
                if v is not None
            ]
            if op_arcas:
                eff_arca = min(op_arcas)

        span_est: Callable[[float], float] | None = None
        if eff_arca is not None:
            def _span_est(th2_deg: float) -> float:
                th_r = math.radians(0.5 * th2_deg)
                return float(sum(_estimate_op_half_width(op, th2_deg, self.rs) for op in self.ops_at(th_r, pk_step)))

            span_est = _span_est

        def _eval_at(th2_deg: float, x_local: np.ndarray) -> np.ndarray:
            th_r = math.radians(0.5 * th2_deg)
            cur_ops = self.ops_at(th_r, pk_step)
            cur_pt = (
                self._bound_peak_type.eval_at(th_r, peak_calc_step=pk_step)
                if self._bound_peak_type is not None
                else self.peak_type
            )
            return convolve_peak_pipeline(
                x_local,
                None,
                cur_ops,
                x0=th2_deg,
                th_rad=th_r,
                peak_calc_step=pk_step,
                rs=self.rs,
                rp=self.rp,
                peak_type=cur_pt,
                normalize_output=True,
                target_area=1.0,
                reference_lam_a=self.lam_a,
            )

        return PeakBuffer(
            _eval_at,
            peak_calc_step=pk_step,
            peak_buffer_step=buf_step,
            aberration_range_change_allowed=eff_arca,
            peak_buffer_based_on=self.peak_buffer_based_on,
            peak_buffer_based_on_tol=self.peak_buffer_based_on_tol,
            half_window_deg=half_window_deg,
            span_estimator=span_est,
        )

    @classmethod
    def from_ast(
        cls,
        doc: InpDocument,
        *,
        phase_node: AstNode | None = None,
        xdd_node: AstNode | None = None,
        th_rad: float | None = None,
        state: dict[str, Any] | None = None,
        peak_calc_step: float | None = None,
        lam_a: float | None = None,
        d_spacing: float | None = None,
        skip_absorption_edge: bool = True,
        apply_capillary_attenuation: bool = True,
    ) -> FpaPipelineSpec:
        """Build an ``FpaPipelineSpec`` from a parsed ``InpDocument`` AST."""
        th_val = float(th_rad) if th_rad is not None else math.radians(20.0)
        if xdd_node is None and phase_node is not None:
            cur = phase_node.parent
            while cur is not None:
                if isinstance(cur, XddNode):
                    xdd_node = cur
                    break
                cur = cur.parent
        if xdd_node is None and doc.xdds:
            xdd_node = doc.xdds[0]

        scope_chain: list[AstNode] = []
        for cand in (phase_node, xdd_node, doc.root):
            if cand is not None and all(cand is not s for s in scope_chain):
                scope_chain.append(cand)

        eff_lam = float(lam_a) if lam_a is not None else _resolve_lam_from_ast(scope_chain, doc, state, th_val)
        rs_val, rp_val = _resolve_rs_rp(scope_chain, doc, state, th_val, eff_lam)
        eff_pk_step = _resolve_peak_calc_step_from_ast(
            scope_chain, doc, state, th_val, rs_val, rp_val, eff_lam, peak_calc_step
        )
        pt_state = dict(state) if state is not None else {}
        pt_state.setdefault("Lam", eff_lam)
        pt_state.setdefault("Rs", rs_val)
        pt_state.setdefault("Rp", rp_val)
        pt_state.setdefault("Peak_Calculation_Step", eff_pk_step)
        if d_spacing is not None:
            pt_state["D_spacing"] = float(d_spacing)
        elif abs(math.sin(th_val)) > 1e-12:
            pt_state.setdefault("D_spacing", eff_lam / (2.0 * math.sin(th_val)))
        eff_state = {**(state or {}), "D_spacing": float(d_spacing)} if d_spacing is not None else state
        shared_cache: dict[int, float] = {}
        pt_tmpl = PeakTypeTemplate.compile(None, doc, phase_node=phase_node, xdd_node=xdd_node)
        bound_pt = pt_tmpl.bind_theta(
            doc, state=pt_state, lam_a=eff_lam, eval_cache=shared_cache, default_th_rad=th_val
        )
        pt_spec = bound_pt.eval_at(th_val, peak_calc_step=eff_pk_step, d_spacing=d_spacing)
        if peak_calc_step is None:
            pt_step = pt_spec.effective_peak_calculation_step()
            if pt_step is not None and pt_step > 0.0:
                eff_pk_step = pt_step

        def _find_param(key: str) -> ParamDef | None:
            for n in scope_chain:
                if key in n.node_params and isinstance(n.node_params[key], ParamDef):
                    return n.node_params[key]
            return None

        tol_p = _find_param("peak_buffer_based_on_tol")
        tol_val = (
            _eval_param_with_ctx(
                tol_p, doc, scope_node=phase_node or xdd_node, state=state, th_rad=th_val, rs=rs_val, rp=rp_val, lam_a=eff_lam, peak_calc_step=eff_pk_step
            )
            if tol_p is not None
            else None
        )
        based_on_p = _find_param("peak_buffer_based_on")
        based_on_fn: Callable[[float], float] | None = None
        if based_on_p is not None:
            def _based_on(th2_deg: float, _p: ParamDef = based_on_p) -> float:
                return _eval_param_with_ctx(
                    _p,
                    doc,
                    scope_node=_p.owner_node or phase_node or xdd_node,
                    state=state,
                    th_rad=math.radians(0.5 * th2_deg),
                    rs=rs_val,
                    rp=rp_val,
                    lam_a=eff_lam,
                    peak_calc_step=eff_pk_step,
                )
            based_on_fn = _based_on

        arca_p = _find_param("aberration_range_change_allowed")
        arca_val = (
            _eval_param_with_ctx(
                arca_p, doc, scope_node=phase_node or xdd_node, state=state, th_rad=th_val, rs=rs_val, rp=rp_val, lam_a=eff_lam, peak_calc_step=eff_pk_step
            )
            if arca_p is not None
            else None
        )

        ymin_p = _find_param("numerical_lor_ymin_on_ymax")
        ymin_val = (
            _eval_param_with_ctx(
                ymin_p, doc, scope_node=phase_node or xdd_node, state=state, th_rad=th_val, rs=rs_val, rp=rp_val, lam_a=eff_lam, peak_calc_step=eff_pk_step
            )
            if ymin_p is not None
            else None
        )

        conv_tmpl = ConvPipelineTemplate.compile(
            doc,
            phase_node=phase_node,
            xdd_node=xdd_node,
            skip_absorption_edge=skip_absorption_edge,
            apply_capillary_attenuation=apply_capillary_attenuation,
        )
        bound_conv = conv_tmpl.bind_theta(
            doc,
            state=eff_state,
            lam_a=eff_lam,
            rs=rs_val,
            rp=rp_val,
            peak_calc_step=eff_pk_step,
            eval_cache=shared_cache,
            default_th_rad=th_val,
            bound_pt=bound_pt,
        )
        ops = bound_conv.ops_at(th_val, peak_calc_step=eff_pk_step, d_spacing=d_spacing)
        if arca_val is None:
            op_arcas = [
                float(v)
                for v in (getattr(op, "aberration_range_change_allowed", None) for op in ops)
                if v is not None
            ]
            if op_arcas:
                arca_val = min(op_arcas)

        def _dyn_extract(
            cur_th_rad: float,
            cur_pk_step: float | None,
            cur_d_spacing: float | None = None,
        ) -> tuple[ConvOp, ...]:
            eff_d = cur_d_spacing if cur_d_spacing is not None else d_spacing
            return bound_conv.ops_at(
                cur_th_rad,
                peak_calc_step=cur_pk_step if cur_pk_step is not None else eff_pk_step,
                d_spacing=eff_d,
            )

        return cls(
            ops=ops,
            rs=rs_val,
            rp=rp_val,
            peak_type=pt_spec,
            peak_calc_step=eff_pk_step,
            peak_buffer_step=pt_spec.peak_buffer_step,
            aberration_range_change_allowed=arca_val,
            peak_buffer_based_on=based_on_fn,
            peak_buffer_based_on_tol=tol_val,
            lor_ymin_on_ymax=ymin_val,
            lam_a=eff_lam,
            d_spacing=d_spacing,
            _ast_extractor=_dyn_extract,
            _bound_conv=bound_conv,
            _bound_peak_type=bound_pt,
        )


__all__ = [
    "AxialConvOp",
    "CapillaryConvOp",
    "CirclesConvOp",
    "ConvOp",
    "ConvolutionKernel",
    "ExpConvConstOp",
    "FpaPipelineSpec",
    "FtConvOp",
    "GaussConvOp",
    "HatConvOp",
    "LorConvOp",
    "LpsdConvOp",
    "ModifyPeakOp",
    "OneOnXConvOp",
    "PeakBuffer",
    "RpnPeakStack",
    "StackOp",
    "StackedHatsConvOp",
    "UserDefinedConvOp",
    "axial_conv_kernel",
    "capillary_attenuation",
    "capillary_kernel",
    "circles_conv_kernel",
    "convolve_peak_pipeline",
    "convolve_with_kernel",
    "delta_kernel",
    "exp_conv_const_kernel",
    "extract_conv_ops_from_ast",
    "finger_et_al_kernel",
    "ft_conv_apply",
    "ft_conv_kernel",
    "gauss_kernel",
    "hat_kernel",
    "lor_kernel",
    "lpsd_beam_spill_factor",
    "lpsd_kernel",
    "modify_peak",
    "one_on_x_kernel",
    "stacked_hats_kernel",
    "user_defined_convolution",
    "user_defined_kernel",
]
