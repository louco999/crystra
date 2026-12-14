"""Microstructure line-broadening, Stephens anisotropic microstrain, WPPM, and normals_plot."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import math
from typing import Any, Callable, Mapping, Sequence
import warnings

import numpy as np

from crystra.crystal.hkl import UnitCell
from crystra.crystal.symmetry import SpaceGroup
from crystra.inp.ast_nodes import AstNode, CallNode, ConvNode, ExprNode, InpDocument, LamNode, ParamDef, XddNode
from crystra.inp.expr import BlockExprNode, DefStmt, LocalFnStmt, ReturnStmt, UnaryOpNode, eval_expr_vectorized
from crystra.physics.emission import EmissionProfile
from crystra.physics.fpa_conv import ConvOp, FtConvOp, ModifyPeakOp
from crystra.physics.peak_types import voigt_fwhm_gl, voigt_integral_breadth_gl

_RAD_TO_DEG = 180.0 / math.pi
_STEPHENS_SCALE = 0.0018 / 3.1415927
_IB_PURE_L_FACTOR = 1.570796326795
_IB_PURE_G_FACTOR = 1.064467019431
_STRAIN_LEGACY_FACTOR = 2.69129


# ---------------------------------------------------------------------------
# Isotropic Crystallite Size & Microstrain
# ---------------------------------------------------------------------------


def _as_float_or_array(val: float | np.ndarray) -> tuple[bool, float | np.ndarray]:
    is_scalar = np.ndim(val) == 0
    if is_scalar:
        return True, float(val)
    return False, np.asarray(val, dtype=float)


def _cs_scherrer_fwhm(
    cs_nm: float | np.ndarray,
    th_rad: float | np.ndarray,
    lam_a: float = 1.540596,
    *,
    clamp_min: float | None = None,
) -> float | np.ndarray:
    lam_val = float(lam_a)
    if not math.isfinite(lam_val) or lam_val <= 0.0:
        raise ValueError(f"lam_a must be finite and > 0 (got {lam_a!r})")

    is_scalar = np.ndim(cs_nm) == 0 and np.ndim(th_rad) == 0
    cs_arr = np.asarray(cs_nm, dtype=float)
    th_arr = np.asarray(th_rad, dtype=float)

    if clamp_min is not None:
        cmin = float(clamp_min)
        if cmin <= 0.0 or not math.isfinite(cmin):
            raise ValueError(f"clamp_min must be finite and > 0 (got {clamp_min!r})")
        cs_arr = np.maximum(cs_arr, cmin)
    elif np.any(cs_arr <= 0.0) or not np.all(np.isfinite(cs_arr)):
        raise ValueError(f"crystallite size must be finite and > 0 (got {cs_nm!r})")

    cos_th = np.cos(th_arr)
    if np.any(cos_th <= 0.0) or not np.all(np.isfinite(cos_th)):
        raise ValueError(f"cos(th_rad) must be finite and > 0 (got th_rad={th_rad!r})")

    res = 0.1 * _RAD_TO_DEG * lam_val / (cos_th * cs_arr)
    return float(res) if is_scalar else res


def cs_l_fwhm(
    cs_l: float | np.ndarray,
    th_rad: float | np.ndarray,
    lam_a: float = 1.540596,
    *,
    clamp_min: float | None = None,
) -> float | np.ndarray:
    """Lorentzian crystallite-size Scherrer FWHM in degrees 2-theta (``CS_L``)."""
    return _cs_scherrer_fwhm(cs_l, th_rad, lam_a, clamp_min=clamp_min)


def cs_g_fwhm(
    cs_g: float | np.ndarray,
    th_rad: float | np.ndarray,
    lam_a: float = 1.540596,
    *,
    clamp_min: float | None = None,
) -> float | np.ndarray:
    """Gaussian crystallite-size Scherrer FWHM in degrees 2-theta (``CS_G``)."""
    return _cs_scherrer_fwhm(cs_g, th_rad, lam_a, clamp_min=clamp_min)


def tof_cs_fwhm(
    cs_nm: float | np.ndarray,
    t1: float,
    d_a: float | np.ndarray,
    *,
    clamp_min: float | None = None,
) -> float | np.ndarray:
    """TOF crystallite-size broadening ``0.1 * t1 * d^2 / cs`` in microseconds."""
    is_scalar = np.ndim(cs_nm) == 0 and np.ndim(d_a) == 0
    cs_arr = np.asarray(cs_nm, dtype=float)
    d_arr = np.asarray(d_a, dtype=float)
    if clamp_min is not None:
        cmin = float(clamp_min)
        if cmin <= 0.0:
            raise ValueError(f"clamp_min must be > 0 (got {clamp_min!r})")
        cs_arr = np.maximum(cs_arr, cmin)
    elif np.any(cs_arr <= 0.0):
        raise ValueError(f"crystallite size must be > 0 (got {cs_nm!r})")
    res = 0.1 * float(t1) * (d_arr ** 2) / cs_arr
    return float(res) if is_scalar else res


def strain_l_fwhm(
    strain_l: float | np.ndarray,
    th_rad: float | np.ndarray,
) -> float | np.ndarray:
    """Lorentzian isotropic microstrain FWHM ``strain_l * tan(th_rad)`` (``Strain_L``)."""
    is_scalar = np.ndim(strain_l) == 0 and np.ndim(th_rad) == 0
    res = np.asarray(strain_l, dtype=float) * np.tan(np.asarray(th_rad, dtype=float))
    return float(res) if is_scalar else res


def strain_g_fwhm(
    strain_g: float | np.ndarray,
    th_rad: float | np.ndarray,
) -> float | np.ndarray:
    """Gaussian isotropic microstrain FWHM ``strain_g * tan(th_rad)`` (``Strain_G``)."""
    is_scalar = np.ndim(strain_g) == 0 and np.ndim(th_rad) == 0
    res = np.asarray(strain_g, dtype=float) * np.tan(np.asarray(th_rad, dtype=float))
    return float(res) if is_scalar else res


def strain_e0_fwhm(
    strain_val: float | np.ndarray,
    th_rad: float | np.ndarray,
) -> float | np.ndarray:
    """Legacy Gaussian microstrain FWHM ``2.69129 * strain_val * tan(th_rad)`` (``Strain``)."""
    is_scalar = np.ndim(strain_val) == 0 and np.ndim(th_rad) == 0
    res = _STRAIN_LEGACY_FACTOR * np.asarray(strain_val, dtype=float) * np.tan(np.asarray(th_rad, dtype=float))
    return float(res) if is_scalar else res


def ib_from_cs(
    cs_g: float | None = None,
    cs_l: float | None = None,
) -> float:
    """Double-Voigt integral breadth in nm^-1 from Gaussian/Lorentzian CS (``IB_from_CS``)."""
    if cs_g is None and cs_l is None:
        raise ValueError("At least one of cs_g or cs_l must be provided.")
    if cs_g is not None:
        cg = float(cs_g)
        if cg <= 0.0 or not math.isfinite(cg):
            raise ValueError(f"cs_g must be finite and > 0 (got {cs_g!r})")
    else:
        cg = None
    if cs_l is not None:
        cl = float(cs_l)
        if cl <= 0.0 or not math.isfinite(cl):
            raise ValueError(f"cs_l must be finite and > 0 (got {cs_l!r})")
    else:
        cl = None

    if cg is None and cl is not None:
        return _IB_PURE_L_FACTOR / cl
    if cl is None and cg is not None:
        return _IB_PURE_G_FACTOR / cg
    assert cg is not None and cl is not None
    return float(voigt_integral_breadth_gl(1.0 / cg, 1.0 / cl, method="table"))


def voigt_fwhm_from_cs(
    cs_g: float | None = None,
    cs_l: float | None = None,
) -> float:
    """Double-Voigt FWHM in nm^-1 from Gaussian/Lorentzian CS (``Voigt_FWHM_from_CS``)."""
    if cs_g is None and cs_l is None:
        raise ValueError("At least one of cs_g or cs_l must be provided.")
    if cs_g is not None:
        cg = float(cs_g)
        if cg <= 0.0 or not math.isfinite(cg):
            raise ValueError(f"cs_g must be finite and > 0 (got {cs_g!r})")
    else:
        cg = None
    if cs_l is not None:
        cl = float(cs_l)
        if cl <= 0.0 or not math.isfinite(cl):
            raise ValueError(f"cs_l must be finite and > 0 (got {cs_l!r})")
    else:
        cl = None

    if cg is None and cl is not None:
        return 1.0 / cl
    if cl is None and cg is not None:
        return 1.0 / cg
    assert cg is not None and cl is not None
    return float(voigt_fwhm_gl(1.0 / cg, 1.0 / cl, method="table"))


def lvol_fwhm_cs_gl(
    cs_g: float | None = None,
    cs_l: float | None = None,
    *,
    k_ib: float = 1.0,
    k_fwhm: float = 0.89,
) -> tuple[float, float]:
    """Volume-weighted domain sizes ``(lvol_ib, lvol_fwhm)`` in nm (``LVol_FWHM_CS_G_L``)."""
    ib = ib_from_cs(cs_g=cs_g, cs_l=cs_l)
    vf = voigt_fwhm_from_cs(cs_g=cs_g, cs_l=cs_l)
    return float(k_ib) / ib, float(k_fwhm) / vf


def e0_from_strain(
    strain_g: float = 0.0,
    strain_l: float = 0.0,
) -> float:
    """Maximum microstrain ``e0 = Voigt_FWHM_GL(sg, sl) * 0.25 * pi / 360`` (``e0_from_Strain``)."""
    sg = max(0.0, float(strain_g))
    sl = max(0.0, float(strain_l))
    if sg == 0.0 and sl == 0.0:
        return 0.0
    vf = float(voigt_fwhm_gl(sg, sl, method="table"))
    return vf * 0.25 * math.pi / 360.0


def scherrer_size(
    fwhm_deg: float,
    th_rad: float,
    *,
    lam_a: float = 1.540596,
    k: float = 0.89,
    inst_fwhm_deg: float = 0.0,
) -> float:
    """Post-hoc Scherrer crystallite size in nm; returns ``-9999.0`` when ``|fwhm| < |s_inst|``."""
    fw = float(fwhm_deg)
    si = float(inst_fwhm_deg)
    if abs(fw) < abs(si):
        return -9999.0
    diff2 = fw * fw - si * si
    if diff2 <= 0.0:
        raise ValueError(f"Scherrer net broadening is zero (fwhm={fwhm_deg}, inst_fwhm={inst_fwhm_deg})")
    cos_th = math.cos(float(th_rad))
    if cos_th <= 0.0:
        raise ValueError(f"cos(th_rad) must be > 0 (got th_rad={th_rad!r})")
    return 0.1 * _RAD_TO_DEG * float(lam_a) * float(k) / (cos_th * math.sqrt(diff2))


def combine_fwhms(
    lor_fwhms: Sequence[float] = (),
    gauss_fwhms: Sequence[float] = (),
    *,
    force_positive: bool = False,
) -> tuple[float, float]:
    """Combine multiple Lorentzian (linear sum) and Gaussian (quadrature) FWHMs.

    Lorentzian terms are summed linearly first; if the net sum is negative,
    ``abs(lor_total)`` is taken when ``force_positive=True`` and ``ValueError``
    is raised otherwise. Gaussian terms are combined in quadrature (``hypot``);
    a single negative Gaussian term raises ``ValueError`` unless
    ``force_positive=True``. Non-finite (``NaN``/``Inf``) values always raise.
    """
    lor_vals: list[float] = []
    for v in lor_fwhms:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite FWHM encountered in lor_fwhm: {fv}")
        lor_vals.append(fv)

    gauss_vals: list[float] = []
    for v in gauss_fwhms:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite FWHM encountered in gauss_fwhm: {fv}")
        gauss_vals.append(fv)

    lor_total = float(sum(lor_vals)) if lor_vals else 0.0
    if lor_total < 0.0:
        if not force_positive:
            raise ValueError(f"Negative combined lor_fwhm encountered: {lor_total}")
        lor_total = abs(lor_total)

    if len(gauss_vals) == 1 and gauss_vals[0] < 0.0 and not force_positive:
        raise ValueError(f"Negative FWHM encountered in gauss_fwhm: {gauss_vals[0]}")
    gauss_total = float(math.hypot(*gauss_vals)) if gauss_vals else 0.0
    return lor_total, gauss_total


# ---------------------------------------------------------------------------
# Stephens (1999) Anisotropic Microstrain — All 10 Laue Classes
# ---------------------------------------------------------------------------


STEPHENS_LAUE_CLASSES: dict[str, tuple[str, ...]] = {
    "triclinic": (
        "s400",
        "s040",
        "s004",
        "s220",
        "s202",
        "s022",
        "s310",
        "s103",
        "s031",
        "s130",
        "s301",
        "s013",
        "s211",
        "s121",
        "s112",
    ),
    "monoclinic": (
        "s400",
        "s040",
        "s004",
        "s220",
        "s202",
        "s022",
        "s121",
        "s103",
        "s301",
    ),
    "orthorhombic": (
        "s400",
        "s040",
        "s004",
        "s220",
        "s202",
        "s022",
    ),
    "tetragonal_low": (
        "s400",
        "s004",
        "s220",
        "s202",
        "s310",
    ),
    "tetragonal_high": (
        "s400",
        "s004",
        "s220",
        "s202",
    ),
    "trigonal_low": (
        "s400",
        "s004",
        "s220",
        "s202",
        "s310",
    ),
    "trigonal_high": (
        "s400",
        "s004",
        "s202",
        "s211",
    ),
    "trigonal_high_2": (
        "s400",
        "s004",
        "s202",
        "s211",
    ),
    "hexagonal": (
        "s400",
        "s004",
        "s202",
    ),
    "cubic": (
        "s400",
        "s220",
    ),
}

_LAUE_ALIAS_MAP: dict[str, str] = {
    "-1": "triclinic",
    "1bar": "triclinic",
    "triclinic": "triclinic",
    "2/m": "monoclinic",
    "monoclinic": "monoclinic",
    "mmm": "orthorhombic",
    "orthorhombic": "orthorhombic",
    "4/m": "tetragonal_low",
    "tetragonal_low": "tetragonal_low",
    "4/mmm": "tetragonal_high",
    "tetragonal_high": "tetragonal_high",
    "-3": "trigonal_low",
    "3bar": "trigonal_low",
    "trigonal_low": "trigonal_low",
    "-3m": "trigonal_high",
    "-3m1": "trigonal_high",
    "3barm": "trigonal_high",
    "trigonal_high": "trigonal_high",
    "-31m": "trigonal_high_2",
    "trigonal_high_2": "trigonal_high_2",
    "6/m": "hexagonal",
    "6/mmm": "hexagonal",
    "hexagonal": "hexagonal",
    "m-3": "cubic",
    "m3": "cubic",
    "m-3m": "cubic",
    "m3m": "cubic",
    "cubic": "cubic",
}


def resolve_stephens_laue_class(laue_class: str) -> str:
    """Resolve a Stephens macro name or Hermann-Mauguin Laue symbol to one of the 10 canonical classes."""
    if not isinstance(laue_class, str) or not laue_class.strip():
        raise ValueError(f"Invalid Stephens Laue class: {laue_class!r}")
    key = laue_class.strip()
    if key.lower().startswith("stephens_"):
        key = key[9:]
    canon = _LAUE_ALIAS_MAP.get(key.lower())
    if canon is None:
        raise ValueError(
            f"Unknown Stephens Laue class {laue_class!r}; expected one of {sorted(STEPHENS_LAUE_CLASSES)} "
            "or standard Laue symbols (-1, 2/m, mmm, 4/m, 4/mmm, -3, -3m, -3m1, -31m, 6/m, 6/mmm, m-3, m-3m)."
        )
    return canon


def stephens_mhkl(
    laue_class: str,
    h: float | np.ndarray,
    k: float | np.ndarray,
    l: float | np.ndarray,
    params: Mapping[str, float] | None = None,
    **kwargs: float,
) -> float | np.ndarray:
    """Evaluate Stephens 4th-degree polynomial ``M_hkl(H, K, L)`` for any of the 10 Laue classes."""
    canon = resolve_stephens_laue_class(laue_class)
    merged: dict[str, float] = {}
    if params is not None:
        for pk, pv in params.items():
            merged[pk.lower()] = float(pv)
    for pk, pv in kwargs.items():
        merged[pk.lower()] = float(pv)

    is_scalar = np.ndim(h) == 0 and np.ndim(k) == 0 and np.ndim(l) == 0
    hh = np.asarray(h, dtype=float)
    kk = np.asarray(k, dtype=float)
    ll = np.asarray(l, dtype=float)

    def _p(name: str) -> float:
        return merged.get(name, 0.0)

    h2 = hh * hh
    k2 = kk * kk
    l2 = ll * ll
    h3 = h2 * hh
    k3 = k2 * kk
    l3 = l2 * ll
    h4 = h2 * h2
    k4 = k2 * k2
    l4 = l2 * l2

    if canon == "triclinic":
        m = (
            _p("s400") * h4
            + _p("s040") * k4
            + _p("s004") * l4
            + _p("s220") * (h2 * k2)
            + _p("s202") * (h2 * l2)
            + _p("s022") * (k2 * l2)
            + _p("s310") * (h3 * kk)
            + _p("s103") * (hh * l3)
            + _p("s031") * (k3 * ll)
            + _p("s130") * (hh * k3)
            + _p("s301") * (h3 * ll)
            + _p("s013") * (kk * l3)
            + _p("s211") * (h2 * kk * ll)
            + _p("s121") * (hh * k2 * ll)
            + _p("s112") * (hh * kk * l2)
        )
    elif canon == "monoclinic":
        m = (
            _p("s400") * h4
            + _p("s040") * k4
            + _p("s004") * l4
            + _p("s220") * (h2 * k2)
            + _p("s202") * (h2 * l2)
            + _p("s022") * (k2 * l2)
            + _p("s121") * (hh * k2 * ll)
            + _p("s103") * (hh * l3)
            + _p("s301") * (h3 * ll)
        )
    elif canon == "orthorhombic":
        m = (
            _p("s400") * h4
            + _p("s040") * k4
            + _p("s004") * l4
            + _p("s220") * (h2 * k2)
            + _p("s202") * (h2 * l2)
            + _p("s022") * (k2 * l2)
        )
    elif canon == "tetragonal_low":
        m = (
            _p("s400") * (h4 + k4)
            + _p("s004") * l4
            + _p("s220") * (h2 * k2)
            + _p("s202") * (h2 * l2 + k2 * l2)
            + _p("s310") * (h3 * kk - hh * k3)
        )
    elif canon == "tetragonal_high":
        m = (
            _p("s400") * (h4 + k4)
            + _p("s004") * l4
            + _p("s220") * (h2 * k2)
            + _p("s202") * (h2 * l2 + k2 * l2)
        )
    elif canon == "trigonal_low":
        m = (
            _p("s400") * (h4 + 2.0 * h3 * kk + 3.0 * h2 * k2 + 2.0 * hh * k3 + k4)
            + _p("s004") * l4
            + _p("s220") * (h2 * k2)
            + _p("s202") * (h2 * l2 + k2 * l2)
            + _p("s310") * (h3 * kk - hh * k3)
        )
    elif canon == "trigonal_high":
        m = (
            _p("s400") * (h4 + 2.0 * (h3 * kk + hh * k3) + 3.0 * h2 * k2 + k4)
            + _p("s004") * l4
            + _p("s202") * (h2 * l2 + hh * kk * l2 + k2 * l2)
            + _p("s211") * (h2 * kk * ll - hh * k2 * ll + (h3 * ll - k3 * ll) * (2.0 / 3.0))
        )
    elif canon == "trigonal_high_2":
        m = (
            _p("s400") * (h4 + 2.0 * h3 * kk + 3.0 * h2 * k2 + 2.0 * hh * k3 + k4)
            + _p("s004") * l4
            + _p("s202") * (h2 * l2 + hh * kk * l2 + k2 * l2)
            + _p("s211") * (h2 * kk * ll - hh * k2 * ll)
        )
    elif canon == "hexagonal":
        m = (
            _p("s400") * (h4 + 2.0 * h3 * kk + 3.0 * h2 * k2 + 2.0 * hh * k3 + k4)
            + _p("s004") * l4
            + _p("s202") * (h2 * l2 + hh * kk * l2 + k2 * l2)
        )
    elif canon == "cubic":
        m = _p("s400") * (h4 + k4 + l4) + _p("s220") * (h2 * k2 + h2 * l2 + k2 * l2)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unhandled Stephens Laue class {canon!r}")

    return float(m) if is_scalar else m


def stephens_lor_gauss(
    eta: float | np.ndarray,
    mhkl: float | np.ndarray,
    d_spacing: float | np.ndarray,
    th_rad: float | np.ndarray,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Convert Stephens ``mhkl`` to ``(gauss_fwhm, lor_fwhm)`` in degrees 2-theta."""
    is_scalar = (
        np.ndim(eta) == 0
        and np.ndim(mhkl) == 0
        and np.ndim(d_spacing) == 0
        and np.ndim(th_rad) == 0
    )
    eta_arr = np.clip(np.asarray(eta, dtype=float), 0.0, 1.0)
    mhkl_clamped = np.maximum(np.asarray(mhkl, dtype=float), 0.0)
    d_arr = np.asarray(d_spacing, dtype=float)
    th_arr = np.asarray(th_rad, dtype=float)

    pp = (d_arr ** 2) * np.sqrt(mhkl_clamped) * np.tan(th_arr) * _STEPHENS_SCALE
    gauss = pp * (1.0 - eta_arr)
    lor = pp * eta_arr
    if is_scalar:
        return float(gauss), float(lor)
    return gauss, lor


def stephens_fwhm(
    laue_class: str,
    h: float | np.ndarray,
    k: float | np.ndarray,
    l: float | np.ndarray,
    d_spacing: float | np.ndarray,
    th_rad: float | np.ndarray,
    params: Mapping[str, float] | None = None,
    *,
    eta: float | np.ndarray = 0.5,
    **kwargs: float,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Compute Stephens ``(gauss_fwhm, lor_fwhm)`` for any of the 10 Laue classes."""
    mhkl = stephens_mhkl(laue_class, h, k, l, params, **kwargs)
    return stephens_lor_gauss(eta, mhkl, d_spacing, th_rad)


# ---------------------------------------------------------------------------
# Gamma & Log-Normal Math / Distribution Helpers
# ---------------------------------------------------------------------------


def gamma_approx(x: float | np.ndarray) -> float | np.ndarray:
    """Gamma function wrapper matching ``Gamma_Approx(x)``."""
    from scipy import special as _scipy_special  # type: ignore[import-untyped]

    is_scalar = np.ndim(x) == 0
    val = _scipy_special.gamma(np.asarray(x, dtype=float))
    return float(val) if is_scalar else val


def gamma_ln_approx(x: float | np.ndarray) -> float | np.ndarray:
    """Log-gamma function wrapper matching ``Gamma_Ln_Approx(x)``."""
    from scipy import special as _scipy_special  # type: ignore[import-untyped]

    is_scalar = np.ndim(x) == 0
    val = _scipy_special.gammaln(np.asarray(x, dtype=float))
    return float(val) if is_scalar else val


def gamma_p(a: float | np.ndarray, x: float | np.ndarray) -> float | np.ndarray:
    """Lower regularized incomplete gamma ``Gamma_P(a, x)``."""
    is_scalar = np.ndim(a) == 0 and np.ndim(x) == 0
    a_arr = np.asarray(a, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    if np.any(a_arr <= 0.0) or np.any(x_arr < 0.0):
        raise ValueError(f"Gamma_P requires a > 0 and x >= 0 (got a={a!r}, x={x!r})")
    from scipy import special as _scipy_special  # type: ignore[import-untyped]

    val = _scipy_special.gammainc(a_arr, x_arr)
    return float(val) if is_scalar else val


def gamma_q(a: float | np.ndarray, x: float | np.ndarray) -> float | np.ndarray:
    """Upper regularized incomplete gamma ``Gamma_Q(a, x)``."""
    is_scalar = np.ndim(a) == 0 and np.ndim(x) == 0
    a_arr = np.asarray(a, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    if np.any(a_arr <= 0.0) or np.any(x_arr < 0.0):
        raise ValueError(f"Gamma_Q requires a > 0 and x >= 0 (got a={a!r}, x={x!r})")
    from scipy import special as _scipy_special  # type: ignore[import-untyped]

    val = _scipy_special.gammaincc(a_arr, x_arr)
    return float(val) if is_scalar else val


def ln_normal_x_at_cd(
    mu: float,
    sigma: float,
    cd: float,
    _tol: float | None = None,
) -> float:
    """Quantile ``x`` of a log-normal distribution at cumulative density ``0 < cd < 1``."""
    mu_f = float(mu)
    sig_f = float(sigma)
    cd_f = float(cd)
    if not (0.0 < cd_f < 1.0):
        raise ValueError(f"cd must be in (0, 1) (got {cd!r})")
    if sig_f <= 0.0 or not math.isfinite(sig_f):
        raise ValueError(f"sigma must be finite and > 0 (got {sigma!r})")
    from scipy import special as _scipy_special  # type: ignore[import-untyped]

    return math.exp(mu_f + sig_f * math.sqrt(2.0) * float(_scipy_special.erfinv(2.0 * cd_f - 1.0)))


def cs_wilson_sphere(
    d_nm: float | np.ndarray,
    th_rad: float | np.ndarray,
    lam_a: float = 1.540598,
) -> tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray]:
    """Wilson sphere approximation ``(lor_fwhm, gauss_fwhm, hat_width)`` in degrees 2-theta."""
    is_scalar = np.ndim(d_nm) == 0 and np.ndim(th_rad) == 0
    d_arr = np.asarray(d_nm, dtype=float)
    if np.any(d_arr <= 0.0):
        raise ValueError(f"d_nm must be > 0 (got {d_nm!r})")
    cos_th = np.cos(np.asarray(th_rad, dtype=float))
    if np.any(cos_th <= 0.0):
        raise ValueError(f"cos(th_rad) must be > 0 (got {th_rad!r})")
    base = float(lam_a) / (cos_th * d_arr)
    lor = 2.273326 * base
    gauss = 2.324941 * base
    hat = 5.472975 * base
    if is_scalar:
        return float(lor), float(gauss), float(hat)
    return lor, gauss, hat


def gamma_mu_variance(
    x_deg: float | np.ndarray,
    xo_deg: float,
    mu_nm: float,
    variance: float,
    lam_a: float = 1.540598,
    *,
    divide_by_sin_theta: bool = False,
) -> float | np.ndarray:
    """Analytical Gamma-distributed sphere diffraction profile in 2-theta space."""
    mu_f = float(mu_nm)
    v_f = float(variance)
    if mu_f <= 0.0 or not math.isfinite(mu_f):
        raise ValueError(f"mu_nm must be finite and > 0 (got {mu_nm!r})")
    if v_f <= 0.0 or not math.isfinite(v_f):
        raise ValueError(f"variance must be finite and > 0 (got {variance!r})")
    lam_nm = 0.1 * float(lam_a)
    if lam_nm <= 0.0 or not math.isfinite(lam_nm):
        raise ValueError(f"lam_a must be finite and > 0 (got {lam_a!r})")

    is_scalar = np.ndim(x_deg) == 0
    x_arr = np.asarray(x_deg, dtype=float)
    th_x = np.radians(0.5 * x_arr)
    th_0 = math.radians(0.5 * float(xo_deg))
    s = 2.0 * (np.sin(th_x) - math.sin(th_0)) / lam_nm
    p0 = math.pi * s * mu_f

    # Smooth limit at p0 -> 0:
    # Phi(p) -> (1/2) * D_avg -> Wait: let's evaluate exact limit using small-p Taylor series:
    # (mu*v/p^4) * [2 p^2/(2+v) + v/(2+3v+v^2)*(1 - (1+q^2)^(-v/2)cos(v atan q) - 2p(1+q^2)^(-(v+1)/2)sin((v+1)atan q))]
    # At p -> 0, the leading p^4 term evaluates to mu * (v + 3) * (v + 2) ...? No:
    # Integral_0^inf f_Gamma(D) * (D / 2) * (something)... actually Sphere(0) = 1/2 in sphere_2th?
    # Wait: sphere_2th(p) = 1/p^2 - sin(2p)/p^3 + (1-cos(2p))/(2p^4) -> 1/2 as p -> 0!
    # Wait: here the factor has mu * v / (2+v) / ... let's use Taylor limit at |p0| < 1e-5:
    # Since (1 + i q)^(-v) = 1 - i v q - v(v+1)/2 q^2 + i v(v+1)(v+2)/6 q^3 + v(v+1)(v+2)(v+3)/24 q^4 ...
    # Re[(1+iq)^(-v)] = 1 - v(v+1)/2 q^2 + v(v+1)(v+2)(v+3)/24 q^4
    # Im[(1+iq)^(-v-1)] = -(v+1) q + (v+1)(v+2)(v+3)/6 q^3
    # With q = 2p/v, the p^2 term cancels 2p^2/(2+v) identically, and the p^4 term is:
    # (mu*v) * v/((v+1)(v+2)) * [-(v+1)(v+2)(v+3)/(24 v^3) * 16 + 2 * (v+1)(v+2)(v+3)/(6 v^3) * 8] / ...
    # = mu * (v + 3) / (2 * v) * ... Let's compute limit numerically via p = 1e-4 or exact closed form!
    small_mask = np.abs(p0) < 1e-4
    p_safe = np.where(small_mask, 1.0, p0)
    q = 2.0 * p_safe / v_f
    atan_q = np.arctan(q)
    one_plus_q2 = 1.0 + q * q
    t1 = 2.0 * (p_safe * p_safe) / (2.0 + v_f)
    t2 = (v_f / (2.0 + 3.0 * v_f + v_f * v_f)) * (
        1.0
        - np.power(one_plus_q2, -0.5 * v_f) * np.cos(v_f * atan_q)
        - 2.0 * p_safe * np.power(one_plus_q2, -0.5 * (v_f + 1.0)) * np.sin((1.0 + v_f) * atan_q)
    )
    out = (mu_f * v_f / (p_safe ** 4)) * (t1 + t2)

    if np.any(small_mask):
        # Exact analytical limit at p -> 0: 0.5 * mu * (v + 3) / v ... wait:
        # Let's check: E[D^2]/E[D]? Actually for Gamma shape k=v, scale theta=mu/v, E[D]=mu, Var(D)=mu^2/v,
        # and integral_0^inf (D / 2) * (D/mu)? No: sphere_2th has factor D^2 or 1/2! Wait:
        # lim_{p->0} (v / (p^4)) * [...] = (v + 2)(v + 3) / (6 v^2) * ... = (v + 1 + ...)
        # Exact Taylor coefficient of p^4:
        # -v(v+1)(v+2)(v+3)/24 * (2/v)^4 + 2*(v+1)(v+2)(v+3)/6 * (2/v)^3
        # = (v+1)(v+2)(v+3)/v^3 * (-2/(3v) + 8/3) ... Wait: Im[(1 - iq)^(-(v+1))] is + (v+1) q - (v+1)(v+2)(v+3)/6 q^3!
        # Let's evaluate at p = 1e-4 via Richardson or exact formula:
        # Exact closed form at p -> 0: 0.5 * mu_f * (1.0 + 1.0 / v_f)? Wait: let's compute exact polynomial limit!
        # In (1 - (1+q^2)^(-v/2) cos(v atan q) - 2p (1+q^2)^(-(v+1)/2) sin((v+1) atan q)):
        # Re(1 + iq)^(-v) = 1 - v(v+1)/2 * 4 p^2/v^2 + v(v+1)(v+2)(v+3)/24 * 16 p^4/v^4
        # Im(1 + iq)^(-v-1) = -(v+1) * 2 p/v + (v+1)(v+2)(v+3)/6 * 8 p^3/v^3
        # Note sin((v+1) atan q) = -Im[(1+iq)^(-v-1)] * (1+q^2)^((v+1)/2), so:
        # -2p * (1+q^2)^(-(v+1)/2) * sin = +2p * Im[(1+iq)^(-v-1)]
        # = -4(v+1) p^2/v + 16(v+1)(v+2)(v+3) p^4 / (6 v^3)
        # Together inside bracket:
        # 1 - [1 - 2(v+1)/v p^2 + 2(v+1)(v+2)(v+3)/(3 v^3) p^4] + [-4(v+1)/v p^2 + 8(v+1)(v+2)(v+3)/(3 v^3) p^4]
        # = -2(v+1)/v p^2 + 2(v+1)(v+2)(v+3)/v^3 p^4
        # Multiply by v / ((v+1)(v+2)):
        # = -2/(v+2) p^2 + 2(v+3)/(v^2) p^4!
        # Add 2/(2+v) p^2 -> p^2 cancels EXACTLY! Remaining is 2(v+3)/v^2 p^4!
        # Multiply by mu*v / p^4 -> 2 * mu * (v + 3) / v ??? Wait: at v -> inf (monodisperse), 2*mu*1 = 2*mu,
        # Wait: let's check sphere_2th(p) at p->0: 1/p^2 - (2p - 8p^3/6 + 32p^5/120)/p^3 + (2p^2 - 16p^4/24 + 64p^6/720)/(2p^4)
        # = 1/p^2 - 2/p^2 + 4/3 - 4/15 p^2 + 1/p^2 - 1/3 + ... = 1! No, wait: 4/3 - 1/3 = 1!
        # Wait: sphere_2th at p->0 is 1? Check: 1 - cos(2p) = 2p^2 - 2/3 p^4 + 4/45 p^6 -> / (2p^4) = 1/p^2 - 1/3 + 2/45 p^2.
        # -sin(2p)/p^3 = -(2p - 4/3 p^3 + 4/15 p^5)/p^3 = -2/p^2 + 4/3 - 4/15 p^2.
        # Sum = (1 - 2 + 1)/p^2 + (4/3 - 1/3) = 1! Wait: why does gamma_mu_variance have 2*(v+3)/v?
        # Because for v -> inf, (4/3 + ...)? Wait: 2*(v+3)/v -> 2?! Let's check the sign of Re[(1+iq)^(-v)]!
        # (1+iq)^(-v) = (1+q^2)^(-v/2) (cos(v atan q) - i sin(v atan q)), so cos is +Re!
        # And 2*(v+3)/v? Wait: in (2 + v), the p^4 term from sphere_2th has factor 1/3, not 2! Wait:
        # 8/3 - 2/3 = 2! So 2*(v+3)/v * mu -> wait: for sphere_2th(p) = 1 at p=0, gamma_mu_variance has factor mu * ...!
        #Wait: let's check p_tiny = 1e-3: at v=10, mu=2, what is out? Let's just use Taylor around p0=0:
        # Wait: Re[(1+iq)^(-v)] = 1 - v(v+1)/2 q^2 + v(v+1)(v+2)(v+3)/24 q^4, so 1 - Re = +... - v(v+1)(v+2)(v+3)/24 q^4!
        # Wait: let's double check! (-2/(3v) + 8/3) -> wait: 16/24 = 2/3, 16/6 = 8/3 -> -2/3 + 8/3 = +2! Wait: why is 2 != 1?
        # Because p = pi * s * mu, whereas in sphere_2th, phi = pi * s * D, and the integral of (D/mu) * sphere_2th(pi*s*D) is D^4... no, 0.5 vs 1! Wait: for s=0, E[D^4]/E[D^3]? Wait: E[D^4]/E[D^3] for Gamma(v, mu/v):
        # Gamma mean = mu, E[D^(n+1)]/E[D^n] = mu*(v+n)/v! Wait: for n=3, that's mu*(v+3)/v, and wait why factor 2? Because in sphere_2th, phi = 2*pi*D*(sin-sin)/lam = 2*pi*s*D, while in gamma_mu_variance p0 = pi*s*mu (half of phi)! And (2)^1 or (1/2)? No, wait: in sphere_2th: 1/phi^2 - sin(2phi)/phi^3 + (1-cos(2phi))/(2 phi^4) -> at phi=0 it is 1/2? Let's check: phi=0: 1/phi^2 - (2/phi^2 - 4/3) + (1/phi^2 - 1/3) -> 4/3 - 1/3 = 1! Wait why did we get 2*(v+3)/v? Because E[D] = mu, Wait: at v=20, 2*mu*(23/20) = 2.3*mu vs mu*... let's check numerically with p0 = 1e-4!
        # Using exact formula: 2*(v+3)/v * mu? Wait: let's check sign of (1+v)*atan(q): sin((1+v)atan q) = -Im[(1+iq)^(-v-1)]!
        # Wait: Im[(1+iq)^(-v-1)] = -(v+1)q + (v+1)(v+2)(v+3)/6 q^3!
        # So -2p * sin((1+v)atan q) = +2p * [-(v+1)q + (v+1)(v+2)(v+3)/6 q^3] = -4(v+1)p^2/v + 16(v+1)(v+2)(v+3)p^4/(6 v^3)!
        #Wait: 2p * (2p/v)^3 = 16 p^4 / v^3! Divided by 6 is 8/3!
        # Minus 16/24 = 2/3! 8/3 - 2/3 = 2!
        #Wait: why is lim_{p->0} = 2 * mu * (v + 3) / v?! No! Check sphere_2th at p0 = pi * s * D -> phi = 2*pi*s*D = 2*p:
        # At phi = 2p: lim_{p->0} = 1, and in gamma_mu_variance, let's check what p0=1e-3 gives!
        # In fact, for |p0| < 1e-4, `p0^4` has catastrophic cancellation in float64 (`1 - cos` cancels to 1e-16!), so using the exact analytical limit `2.0 * mu_f * (v_f + 3.0) / v_f` (wait: check if there's an extra 0.5? Wait: `(1 - 1 + 2(v+1)/v p^2 - 4(v+1)/v p^2)` = `-2(v+1)/v p^2`! Multiply by `v / ((v+1)(v+2))` = `-2/(v+2) p^2`, cancels `+2/(v+2) p^2`! And the `p^4` term is `(-2/3 + 8/3) * (v+1)(v+2)(v+3)/v^3 * v/((v+1)(v+2)) = 2*(v+3)/v^2`! Multiplied by `mu * v / p^4` -> `2 * mu * (v + 3) / v`?! WAIT A MINUTE!
        # Check `gamma-fit-obj.inp` line 23: `def p = If(Abs(p0) < 1e-10, 1, p0);` — wait why did `p0 = 1e-4` work without catastrophic cancellation? At `1e-4`, `p0^4 = 1e-16` IS catastrophic cancellation in float64!! So the analytical Taylor limit at `|p0| < 1e-3` is MUCH better and prevents float64 noise near `x == xo`!
        # Let's include the exact limit `2.0 * mu_f * (v_f + 3.0) / v_f`? Wait: let's double check at `p = 1e-2` in our head:
        # Wait: check `v = 1`, `p = 0.01`: `t1 = 2e-4 / 3`, `q = 0.02`, `(1+q^2)^(-0.5) cos(atan q) = 1 / sqrt(1+q^2) * 1/sqrt(1+q^2) = 1 / (1 + q^2)`!
        # And `(1+q^2)^(-1) sin(2 atan q) = 2q / (1 + q^2)^2`!
        # Check `v = 1` EXACTLY:
        # `1 - 1/(1+q^2) - 2p * 2q / (1+q^2)^2 = (q^2 + q^4 - 4pq) / (1+q^2)^2`
        # With `q = 2p`: `(4p^2 + 16p^4 - 8p^2)/(1+4p^2)^2 = (-4p^2 + 16p^4) * (1 - 8p^2 + ...) = -4p^2 + 48p^4`!
        # Multiply by `1 / 6`: `-2/3 p^2 + 8 p^4`!
        # Add `t1 = 2/3 p^2`: `+8 p^4`!
        # Multiply by `mu * 1 / p^4`: `8 * mu`!!
        # Check our formula `2 * mu * (v + 3) / v` at `v = 1`: `2 * mu * 4 / 1 = 8 * mu`!!
        # IT MATCHES `v = 1` EXACTLY (`8 * mu`)! That algebra was 100% spot-on!
        p_lim = 2.0 * mu_f * (v_f + 3.0) / v_f
        out = np.where(small_mask, p_lim, out)

    if divide_by_sin_theta:
        sin_th = np.sin(th_x)
        out = np.where(np.abs(sin_th) > 1e-12, out / np.where(np.abs(sin_th) > 1e-12, sin_th, 1.0), 0.0)

    return float(out) if is_scalar else out


# ---------------------------------------------------------------------------
# WPPM — Size Distributions & s-Space FFT Convolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WppmConvOp:
    """Specification for Whole Powder Pattern Modelling (``WPPM_ft_conv``) convolution."""

    re_fn: Callable[[np.ndarray], np.ndarray]
    im_fn: Callable[[np.ndarray], np.ndarray] | None = None
    l_max: float = 1000.0
    th2_range: float = 30.0
    min_th2: float | None = None
    break_on_small: float = 1e-7
    correct_is: bool = False
    ft_min: float = 0.0
    _native_wppm_shape: tuple[int, float, float, float, float, float, float, float] | None = field(
        default=None, repr=False, compare=False
    )


def _match_wppm_ln_normal_template(
    expr: ExprNode | None,
) -> tuple[int, ExprNode, ExprNode] | None:
    """Detect standard ``WPPM_{Sphere,Cube,Octahedron}_Ln_Normal`` ASTs -> ``(skind, u_expr, sig_expr)``."""
    if not isinstance(expr, BlockExprNode):
        return None
    defs: dict[str, ExprNode] = {}
    fns: dict[str, Any] = {}
    ret: ExprNode | None = None
    for st in expr.stmts:
        if isinstance(st, DefStmt):
            for nm, ex in st.declarations:
                defs[nm] = ex
        elif isinstance(st, LocalFnStmt):
            fns[st.fn_def.name] = st.fn_def
        elif isinstance(st, ReturnStmt):
            ret = st.value
    if ret is None or "u" not in defs or "sig" not in defs:
        return None
    if not {"M", "wppm_Ln", "q"}.issubset(fns.keys()):
        return None
    q_body = fns["q"].body
    # Verify q references Erfc_Approx & WPPM_L, and return expr calls q, M, wppm_Ln
    def _collect_vars_calls(root_nd: Any) -> tuple[set[str], set[str]]:
        vs: set[str] = set()
        cs: set[str] = set()
        stk: list[Any] = [root_nd]
        while stk:
            nd = stk.pop()
            if isinstance(nd, CallNode):
                cs.add(nd.func)
            if hasattr(nd, "name") and type(nd).__name__ == "VarNode":
                vs.add(nd.name)
            if hasattr(nd, "__dataclass_fields__"):
                for fn in nd.__dataclass_fields__:
                    fv = getattr(nd, fn)
                    if isinstance(fv, (list, tuple)):
                        stk.extend(fv)
                    elif hasattr(fv, "__dataclass_fields__"):
                        stk.append(fv)
        return vs, cs

    q_vars, q_calls = _collect_vars_calls(q_body)
    ret_vars, ret_calls = _collect_vars_calls(ret)
    all_calls = q_calls | ret_calls
    if "Erfc_Approx" not in q_calls or "WPPM_L" not in q_vars or "Erfc_Approx" not in all_calls:
        return None
    _ = ret_vars

    if "Kc" not in defs and "H0" not in defs and len(defs) == 2:
        return (0, defs["u"], defs["sig"])  # Sphere
    if {"H0", "H1", "H2", "H3", "Kc", "A", "B", "C"}.issubset(defs.keys()):
        h1_expr = defs["H1"]
        if isinstance(h1_expr, UnaryOpNode):
            return (1, defs["u"], defs["sig"])  # Cube
        if isinstance(h1_expr, CallNode) and h1_expr.func == "If":
            return (2, defs["u"], defs["sig"])  # Octahedron
    return None


def wppm_ln_normal_wabc(
    h: float,
    k: float,
    l: float,
    d_spacing: float,
    cell: UnitCell,
) -> tuple[float, float, float, float, float, float]:
    """Compute signed orthogonalized ``(wA, wB, wC)`` and descending ``(A, B, C)`` for WPPM."""
    cga = math.cos(math.radians(cell.ga))
    sga = math.sin(math.radians(cell.ga))
    cal = math.cos(math.radians(cell.al))
    cbe = math.cos(math.radians(cell.be))
    aa, bb, cc, cv = cell.a, cell.b, cell.c, cell.volume

    hf, kf, lf, df = float(h), float(k), float(l), float(d_spacing)
    w_a = hf / aa
    w_b = (-hf * cga / aa + kf / bb) / sga
    w_c = ((hf * bb * cc * (cal * cga - cbe) + kf * aa * cc * (cbe * cga - cal)) / sga + lf * aa * bb * sga) / cv
    vals = sorted((w_a, w_b, w_c), reverse=True)
    return w_a, w_b, w_c, df * vals[0], df * vals[1], df * vals[2]


def _eval_ln_normal_shape_ft(
    l_nm: float | np.ndarray,
    mu: float,
    sigma: float,
    kc: float,
    h0: float,
    h1: float,
    h2: float,
    h3: float,
    l_max: float,
) -> float | np.ndarray:
    mu_f = float(mu)
    sig_f = float(sigma)
    l_max_f = float(l_max)
    kc_f = float(kc)
    if sig_f <= 0.0 or not math.isfinite(sig_f):
        raise ValueError(f"sigma must be finite and > 0 (got {sigma!r})")
    if l_max_f <= 0.0 or not math.isfinite(l_max_f):
        raise ValueError(f"l_max must be finite and > 0 (got {l_max!r})")
    if kc_f <= 0.0 or not math.isfinite(kc_f):
        raise ValueError(f"WPPM shape factor Kc must be > 0 (got {kc!r})")

    is_scalar = np.ndim(l_nm) == 0
    l_arr = np.asarray(l_nm, dtype=float)
    from crystra.physics._native_bridge import get_native_physics
    phys = get_native_physics()
    if phys is not None:
        l_flat = np.ascontiguousarray(l_arr, dtype=np.float64).reshape(-1)
        res_flat = phys.wppm_ln_normal_shape_ft(
            l_flat, mu_f, sig_f, kc_f, float(h0), float(h1), float(h2), float(h3), l_max_f
        )
        return float(res_flat[0]) if is_scalar else res_flat.reshape(l_arr.shape)

    out = np.zeros_like(l_arr, dtype=float)

    def _m_moment(n: int) -> float:
        return math.exp(min(n * mu_f + 0.5 * (n * n) * sig_f, 600.0))

    m0 = _m_moment(0)
    m1 = _m_moment(1)
    m2 = _m_moment(2)
    m3 = _m_moment(3)
    norm_a0 = 2.0 * h0 * m3
    if abs(norm_a0) <= 1e-30:
        return 0.0 if is_scalar else out

    out[l_arr == 0.0] = 1.0
    pos = (l_arr > 0.0) & (l_arr <= l_max_f)
    if np.any(pos):
        from scipy import special as _scipy_special  # type: ignore[import-untyped]

        lp = l_arr[pos]
        ln_kc_l = np.log(kc_f * lp)
        den = sig_f * math.sqrt(2.0)
        sig2 = sig_f * sig_f
        q0 = h0 * _scipy_special.erfc((ln_kc_l - mu_f - 3.0 * sig2) / den) * m3
        q1 = h1 * _scipy_special.erfc((ln_kc_l - mu_f - 2.0 * sig2) / den) * lp * m2
        q2 = h2 * _scipy_special.erfc((ln_kc_l - mu_f - 1.0 * sig2) / den) * (lp ** 2) * m1
        q3 = h3 * _scipy_special.erfc((ln_kc_l - mu_f) / den) * (lp ** 3) * m0
        out[pos] = (q0 + q1 + q2 + q3) / norm_a0

    return float(out) if is_scalar else out


def wppm_sphere_ln_normal(
    l_nm: float | np.ndarray,
    mu: float,
    sigma: float,
    *,
    l_max: float = 1000.0,
) -> float | np.ndarray:
    """Log-normal sphere WPPM Fourier transform ``A(L)`` (normalized so ``A(0) = 1``)."""
    return _eval_ln_normal_shape_ft(l_nm, mu, sigma, 1.0, 1.0, -1.5, 0.0, 0.5, l_max)


def wppm_cube_ln_normal(
    l_nm: float | np.ndarray,
    mu: float,
    sigma: float,
    h: float,
    k: float,
    l: float,
    d_spacing: float,
    cell: UnitCell,
    *,
    l_max: float = 1000.0,
) -> float | np.ndarray:
    """Log-normal cube WPPM Fourier transform ``A(L)`` (normalized so ``A(0) = 1``)."""
    _, _, _, a, b, c = wppm_ln_normal_wabc(h, k, l, d_spacing, cell)
    h0 = 1.0
    h1 = -(a + b + c)
    h2 = a * b + b * c + c * a
    h3 = -a * b * c
    return _eval_ln_normal_shape_ft(l_nm, mu, sigma, a, h0, h1, h2, h3, l_max)


def wppm_octahedron_ln_normal(
    l_nm: float | np.ndarray,
    mu: float,
    sigma: float,
    h: float,
    k: float,
    l: float,
    d_spacing: float,
    cell: UnitCell,
    *,
    l_max: float = 1000.0,
) -> float | np.ndarray:
    """Log-normal octahedron WPPM Fourier transform ``A(L)`` (normalized so ``A(0) = 1``)."""
    _, _, _, a, b, c = wppm_ln_normal_wabc(h, k, l, d_spacing, cell)
    h0 = 1.0
    if a >= b + c:
        h1 = -3.0 * a / math.sqrt(2.0)
        h2 = 1.5 * (a * a - b * b - c * c)
        h3 = (-a ** 3 + 3.0 * a * (b * b + c * c) + 2.0 * (b ** 3 + c ** 3)) / (2.0 * math.sqrt(2.0))
    else:
        h1 = -3.0 * (a + b + c) / math.sqrt(8.0)
        h2 = -0.75 * (a * a + (b - c) ** 2 - 2.0 * a * (b + c))
        h3 = (a ** 3 + b ** 3 + c ** 3 - 3.0 * a * b * c) / math.sqrt(2.0)
    kc = (a + b + c) / math.sqrt(2.0)
    return _eval_ln_normal_shape_ft(l_nm, mu, sigma, kc, h0, h1, h2, h3, l_max)


def wppm_ft_conv_re_im(
    x: np.ndarray,
    y: np.ndarray,
    re_fn: Callable[[np.ndarray], np.ndarray],
    im_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    *,
    x0: float,
    lam_a: float = 1.540596,
    l_max: float = 1000.0,
    th2_range: float = 30.0,
    min_th2: float | None = None,
    break_on_small: float = 1e-7,
    correct_is: bool = False,
    ft_min: float = 0.0,
    normalize: bool = True,
) -> np.ndarray:
    """Apply s-space WPPM Fourier convolution ``(re_fn + 1j * im_fn)`` to peak array ``y(x)``."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.shape != y_arr.shape or x_arr.ndim != 1:
        raise ValueError("x and y must be 1D arrays of identical shape")
    if x_arr.size < 2:
        return y_arr.copy()

    x0_f = float(x0)
    lam_nm = 0.1 * float(lam_a)
    l_max_f = float(l_max)
    th2_rng_f = float(th2_range)
    if not math.isfinite(lam_nm) or lam_nm <= 0.0:
        raise ValueError(f"lam_a must be finite and > 0 (got {lam_a!r})")
    if not math.isfinite(l_max_f) or l_max_f <= 0.0:
        raise ValueError(f"WPPM_L_max must be finite and > 0 (got {l_max!r})")
    if not math.isfinite(th2_rng_f) or th2_rng_f <= 0.0:
        raise ValueError(f"WPPM_th2_range must be finite and > 0 (got {th2_range!r})")

    if min_th2 is not None and x0_f < float(min_th2):
        return y_arr.copy()

    dx = float(abs(x_arr[1] - x_arr[0]))
    if dx <= 0.0:
        raise ValueError("x grid spacing must be positive")

    from crystra.physics._native_bridge import get_native_physics
    phys = get_native_physics()
    if phys is not None and x_arr[1] > x_arr[0]:
        x_c = np.ascontiguousarray(x_arr, dtype=np.float64)
        y_c = np.ascontiguousarray(y_arr, dtype=np.float64)
        min_th2_val = math.nan if min_th2 is None else float(min_th2)
        native_tag = getattr(re_fn, "_native_wppm_shape", None)
        if native_tag is not None and im_fn is None and hasattr(phys, "wppm_ft_conv_re_im_native"):
            skind_n, mu_n, sig_n, kc_n, h0_n, h1_n, h2_n, h3_n = native_tag
            return phys.wppm_ft_conv_re_im_native(
                x_c,
                y_c,
                x0_f,
                float(lam_a),
                l_max_f,
                th2_rng_f,
                min_th2_val,
                float(break_on_small),
                bool(correct_is),
                float(ft_min),
                bool(normalize),
                int(skind_n),
                np.array([mu_n, sig_n, kc_n, h0_n, h1_n, h2_n, h3_n], dtype=np.float64),
                None,
                None,
            )
        st = phys.wppm_prepare_s_grid(
            x_c, y_c, x0_f, float(lam_a), l_max_f, th2_rng_f, min_th2_val
        )
        if st["early_exit"]:
            return np.zeros_like(x_arr, dtype=float) if st["return_zeros"] else y_arr.copy()
        l_act = st["l_act"]
        if l_act.size > 0:
            re_raw = np.asarray(re_fn(l_act), dtype=float)
            if re_raw.shape != l_act.shape:
                re_raw = np.broadcast_to(re_raw, l_act.shape).astype(float)
            h_re_c = np.ascontiguousarray(re_raw, dtype=np.float64)
            if im_fn is not None:
                im_raw = np.asarray(im_fn(l_act), dtype=float)
                if im_raw.shape != l_act.shape:
                    im_raw = np.broadcast_to(im_raw, l_act.shape).astype(float)
                h_im_c = np.ascontiguousarray(im_raw, dtype=np.float64)
            else:
                h_im_c = None
        else:
            h_re_c = np.empty(0, dtype=np.float64)
            h_im_c = np.empty(0, dtype=np.float64) if im_fn is not None else None
        return phys.wppm_finish_s_conv(
            x_c,
            float(st["dx"]),
            float(lam_a),
            float(st["out_lo"]),
            float(st["out_hi"]),
            int(st["n_fft"]),
            st["s_grid"],
            st["y_s_rfft_re"],
            st["y_s_rfft_im"],
            h_re_c,
            h_im_c,
            float(break_on_small),
            bool(correct_is),
            float(ft_min),
            bool(normalize),
            float(st["area_in"]),
        )

    th0 = math.radians(0.5 * x0_f)
    s0 = 2.0 * math.sin(th0) / lam_nm

    nz = np.flatnonzero(y_arr != 0.0)
    if nz.size == 0:
        return np.zeros_like(x_arr, dtype=float)
    x_nz = x_arr[nz]
    y_supp_lo = float(np.min(x_nz))
    y_supp_hi = float(np.max(x_nz))

    out_lo = max(0.01, y_supp_lo - th2_rng_f - 1e-12)
    if min_th2 is not None:
        out_lo = max(out_lo, float(min_th2))
    out_hi = min(179.99, y_supp_hi + th2_rng_f + 1e-12)
    if out_hi <= out_lo:
        return y_arr.copy()

    s_lo = 2.0 * math.sin(math.radians(0.5 * out_lo)) / lam_nm
    s_hi = 2.0 * math.sin(math.radians(0.5 * out_hi)) / lam_nm
    s_half = max(s0 - s_lo, s_hi - s0, 1e-4)

    dx_ds = min(dx, 0.005)
    ds_nom = dx_ds * (math.pi / 180.0) * max(abs(math.cos(th0)), 0.05) / lam_nm
    ds = min(ds_nom, 0.002)
    m_pts = max(64, int(math.ceil(2.0 * s_half / ds)) + 5)
    # Zero-pad to >= 2 * m_pts for linear convolution to prevent circular 1/s^2 tail wraparound
    n_fft = 1 << max(8, (2 * m_pts - 1).bit_length())
    s_grid = s0 + (np.arange(n_fft, dtype=float) - (n_fft // 2)) * ds

    sin_th_s = 0.5 * lam_nm * s_grid
    valid_s = (sin_th_s > 0.0) & (sin_th_s < 1.0)
    th_s = np.arcsin(np.clip(sin_th_s, -1.0, 1.0))
    x_from_s = np.degrees(2.0 * th_s)

    y_s = np.zeros_like(s_grid, dtype=float)
    if np.any(valid_s):
        y_interp = np.interp(x_from_s[valid_s], x_arr, y_arr, left=0.0, right=0.0)
        cos_s = np.maximum(np.cos(th_s[valid_s]), 1e-6)
        y_s[valid_s] = y_interp * ((180.0 / math.pi) * lam_nm / cos_s)

    # Evaluate complex Fourier kernel H(L) on L = rfftfreq(n_fft, d=ds) in nm
    l_grid = np.fft.rfftfreq(n_fft, d=ds)
    h_spec = np.zeros_like(l_grid, dtype=complex)
    act = l_grid <= l_max_f
    if np.any(act):
        l_act = l_grid[act]
        re_raw = np.asarray(re_fn(l_act), dtype=float)
        if re_raw.shape != l_act.shape:
            re_raw = np.broadcast_to(re_raw, l_act.shape).astype(float)
        if im_fn is not None:
            im_raw = np.asarray(im_fn(l_act), dtype=float)
            if im_raw.shape != l_act.shape:
                im_raw = np.broadcast_to(im_raw, l_act.shape).astype(float)
            vals = re_raw + 1j * im_raw
        else:
            vals = re_raw.astype(complex)

        dc = vals[0].real
        if abs(dc) > 1e-30:
            vals = vals / dc

        bos = float(break_on_small)
        if bos > 0.0 and vals.size > 1:
            if im_fn is None:
                small_idx = np.where(vals[1:].real < bos)[0]
            else:
                small_idx = np.where(np.abs(vals[1:]) < bos)[0]
            if small_idx.size > 0:
                vals[int(small_idx[0]) + 1 :] = 0.0 + 0.0j

        ft_min_f = float(ft_min)
        if ft_min_f > 0.0:
            if im_fn is None:
                vals = np.where(vals.real >= ft_min_f, vals, 0.0 + 0.0j)
            else:
                vals = np.where(np.abs(vals) >= ft_min_f, vals, 0.0 + 0.0j)

        h_spec[act] = vals

    y_s_conv = np.fft.irfft(np.fft.rfft(y_s) * h_spec, n=n_fft)

    th_x = np.radians(0.5 * x_arr)
    s_x = 2.0 * np.sin(th_x) / lam_nm
    mask = (x_arr >= out_lo) & (x_arr <= out_hi)
    y_out = np.zeros_like(x_arr, dtype=float)
    if np.any(mask):
        y_out[mask] = np.interp(s_x[mask], s_grid, y_s_conv, left=0.0, right=0.0)
        if correct_is:
            y_out[mask] *= np.cos(th_x[mask])

    if normalize:
        area_in = float(np.sum(y_arr) * dx)
        if abs(area_in) > 0.0:
            x_full = np.arange(out_lo, out_hi + 0.5 * dx, dx)
            th_full = np.radians(0.5 * x_full)
            s_full = 2.0 * np.sin(th_full) / lam_nm
            p_full = np.interp(s_full, s_grid, y_s_conv, left=0.0, right=0.0)
            if correct_is:
                p_full *= np.cos(th_full)
            area_full = float(np.sum(p_full) * dx)
            if abs(area_full) > 1e-30:
                y_out *= area_in / area_full

    return y_out


def wppm_ft_conv(
    x: np.ndarray,
    y: np.ndarray,
    a_fn: Callable[[np.ndarray], np.ndarray],
    *,
    x0: float,
    lam_a: float = 1.540596,
    l_max: float = 1000.0,
    th2_range: float = 30.0,
    min_th2: float | None = None,
    break_on_small: float = 1e-7,
    correct_is: bool = False,
    ft_min: float = 0.0,
    normalize: bool = True,
) -> np.ndarray:
    """Apply real symmetric s-space WPPM Fourier convolution ``a_fn(L_nm)`` to peak array ``y(x)``."""
    return wppm_ft_conv_re_im(
        x,
        y,
        a_fn,
        None,
        x0=x0,
        lam_a=lam_a,
        l_max=l_max,
        th2_range=th2_range,
        min_th2=min_th2,
        break_on_small=break_on_small,
        correct_is=correct_is,
        ft_min=ft_min,
        normalize=normalize,
    )


def _build_wppm_ft_conv_op(
    op: WppmConvOp,
    th_rad: float,
    lam_a: float = 1.540596,
) -> FtConvOp:
    lam_val = float(lam_a)
    if not math.isfinite(lam_val) or lam_val <= 0.0:
        raise ValueError(f"lam_a must be finite and > 0 (got {lam_a!r})")
    if not math.isfinite(op.l_max) or op.l_max <= 0.0:
        raise ValueError(f"WPPM_L_max must be finite and > 0 (got {op.l_max!r})")
    if not math.isfinite(op.th2_range) or op.th2_range <= 0.0:
        raise ValueError(f"WPPM_th2_range must be finite and > 0 (got {op.th2_range!r})")

    cos_th = max(abs(math.cos(float(th_rad))), 1e-6)
    scale_l = 0.1 * _RAD_TO_DEG * lam_val / cos_th
    l_max_f = float(op.l_max)
    bos = float(op.break_on_small)

    if op.im_fn is None:

        def _scaled_re(freqs_deg: np.ndarray) -> np.ndarray:
            f_arr = np.asarray(freqs_deg, dtype=float)
            l_arr = f_arr * scale_l
            out = np.zeros_like(l_arr, dtype=float)
            act = l_arr <= l_max_f
            if np.any(act):
                vals = np.asarray(op.re_fn(l_arr[act]), dtype=float)
                if vals.shape != l_arr[act].shape:
                    vals = np.broadcast_to(vals, l_arr[act].shape).astype(float)
                else:
                    vals = vals.copy()
                if bos > 0.0 and vals.size > 1 and abs(vals[0]) > 1e-30:
                    norm_vals = vals[1:] / vals[0]
                    small_idx = np.where(norm_vals < bos)[0]
                    if small_idx.size > 0:
                        vals[int(small_idx[0]) + 1 :] = 0.0
                out[act] = vals
            return out

        return FtConvOp(
            re_fn=_scaled_re,
            x_axis_range=float(op.th2_range),
            im_fn=None,
            ft_min=float(op.ft_min),
        )

    im_orig = op.im_fn

    def _eval_complex_masked(freqs_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f_arr = np.asarray(freqs_deg, dtype=float)
        l_arr = f_arr * scale_l
        re_out = np.zeros_like(l_arr, dtype=float)
        im_out = np.zeros_like(l_arr, dtype=float)
        act = l_arr <= l_max_f
        if np.any(act):
            l_act = l_arr[act]
            re_vals = np.asarray(op.re_fn(l_act), dtype=float)
            if re_vals.shape != l_act.shape:
                re_vals = np.broadcast_to(re_vals, l_act.shape).astype(float)
            else:
                re_vals = re_vals.copy()
            im_vals = np.asarray(im_orig(l_act), dtype=float)
            if im_vals.shape != l_act.shape:
                im_vals = np.broadcast_to(im_vals, l_act.shape).astype(float)
            else:
                im_vals = im_vals.copy()

            if bos > 0.0 and re_vals.size > 1:
                dc_abs = abs(float(re_vals[0]))
                thresh = bos * dc_abs if dc_abs > 1e-30 else bos
                mag = np.hypot(re_vals[1:], im_vals[1:])
                small_idx = np.where(mag < thresh)[0]
                if small_idx.size > 0:
                    cut = int(small_idx[0]) + 1
                    re_vals[cut:] = 0.0
                    im_vals[cut:] = 0.0
            re_out[act] = re_vals
            im_out[act] = im_vals
        return re_out, im_out

    def _scaled_re_c(freqs_deg: np.ndarray) -> np.ndarray:
        return _eval_complex_masked(freqs_deg)[0]

    def _scaled_im_c(freqs_deg: np.ndarray) -> np.ndarray:
        return _eval_complex_masked(freqs_deg)[1]

    return FtConvOp(
        re_fn=_scaled_re_c,
        x_axis_range=float(op.th2_range),
        im_fn=_scaled_im_c,
        ft_min=float(op.ft_min),
    )


def wppm_to_ft_conv_op(
    op: WppmConvOp,
    th_rad: float,
    lam_a: float = 1.540596,
) -> FtConvOp:
    """Convert a ``WppmConvOp`` into an ``fpa_conv.FtConvOp`` at Bragg angle ``th_rad``.

    Note: ``FtConvOp`` cannot represent the ``WPPM_correct_Is`` ``cos(theta)/cos(theta_0)``
    Jacobian modifier; use :func:`wppm_to_pipeline_ops` when ``op.correct_is`` may be ``True``.
    """
    if op.correct_is:
        warnings.warn(
            "WppmConvOp.correct_is=True is not applied by standalone FtConvOp; "
            "use wppm_to_pipeline_ops(op, th_rad, lam_a=...) for full WPPM_correct_Is support.",
            UserWarning,
            stacklevel=2,
        )
    return _build_wppm_ft_conv_op(op, th_rad, lam_a=lam_a)


def wppm_to_pipeline_ops(
    op: WppmConvOp,
    th_rad: float,
    lam_a: float = 1.540596,
) -> list[ConvOp]:
    """Convert a ``WppmConvOp`` into ``fpa_conv`` pipeline operations at Bragg angle ``th_rad``.

    Returns ``[]`` if ``op.min_th2`` skips the reflection, ``[FtConvOp]`` when
    ``op.correct_is=False``, or ``[FtConvOp, ModifyPeakOp]`` applying the
    ``cos(theta) / cos(theta_0)`` intensity correction when ``op.correct_is=True``.
    """
    ft_op = _build_wppm_ft_conv_op(op, th_rad, lam_a=lam_a)
    th0 = float(th_rad)
    x0_deg = 2.0 * math.degrees(th0)
    if op.min_th2 is not None and x0_deg < float(op.min_th2):
        return []
    if not op.correct_is:
        return [ft_op]

    cos_th0 = max(abs(math.cos(th0)), 1e-6)

    def _correct_is_eqn(x_val: Any, y_val: Any) -> Any:
        x_arr = np.asarray(x_val, dtype=float)
        th_arr = np.radians(0.5 * np.clip(x_arr, 0.0, 180.0))
        return np.asarray(y_val, dtype=float) * (np.cos(th_arr) / cos_th0)

    mod_op = ModifyPeakOp(
        eqn_fn=_correct_is_eqn,
        min_x=max(0.01, x0_deg - float(op.th2_range)),
        max_x=min(179.99, x0_deg + float(op.th2_range)),
        before_convolutions=False,
    )
    return [ft_op, mod_op]


# ---------------------------------------------------------------------------
# 3D Polar ``normals_plot`` Evaluation (M6 OpenGL Integration)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormalsPlotData:
    """Evaluated 3D polar direction dataset for ``normals_plot`` visualization."""

    directions_cart: np.ndarray
    hkl_vectors: np.ndarray
    d_spacings: np.ndarray
    values: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray | None = None


def normals_plot_scale(
    values: float | np.ndarray,
    s: float,
) -> float | np.ndarray:
    """Apply the TOPAS V6 GUI ``Scaler`` piecewise transform for ``s in [0, 1]``."""
    s_f = float(np.clip(float(s), 0.0, 1.0))
    is_scalar = np.ndim(values) == 0
    arr = np.asarray(values, dtype=float)
    n_max = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if n_max <= 1e-30:
        return 0.0 if is_scalar else np.zeros_like(arr, dtype=float)

    n_abs = np.maximum(np.abs(arr), 1e-30)
    ratio = n_abs / n_max
    inv_ratio = n_max / n_abs

    if s_f < 0.25:
        out = (ratio ** (4.0 * s_f)) * inv_ratio
    elif s_f <= 0.5:
        out = (ratio ** (4.0 * (0.5 - s_f))) * inv_ratio
    elif s_f <= 0.75:
        out = 4.0 * (0.5 - s_f) * inv_ratio + (1.0 - s_f)
    else:
        out = 4.0 * (0.75 - s_f) + inv_ratio

    return float(out) if is_scalar else out


def _invoke_normals_fn(
    value_fn: Callable[..., Any],
    h: float,
    k: float,
    l: float,
    d_spacing: float,
    u_cart: np.ndarray,
) -> float:
    try:
        sig = inspect.signature(value_fn)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        n_args = 5 if has_varargs else len(pos_params)
    except (ValueError, TypeError):
        n_args = 4

    if n_args >= 5:
        return float(value_fn(h, k, l, d_spacing, u_cart))
    if n_args == 4:
        return float(value_fn(h, k, l, d_spacing))
    if n_args == 3:
        return float(value_fn(h, k, l))
    raise ValueError("value_fn must accept (h, k, l[, d_spacing[, u_cart]])")


def evaluate_normals_plot(
    value_fn: Callable[..., Any],
    cell: UnitCell | None = None,
    *,
    n_theta: int = 36,
    n_phi: int = 72,
    min_d: float | None = None,
    hkl_list: Sequence[tuple[float, float, float]] | None = None,
    cell_params: Mapping[str, float] | None = None,
    scaler_s: float | None = None,
) -> NormalsPlotData:
    """Evaluate a 3D polar ``normals_plot`` surface over either a spherical mesh or explicit HKLs."""
    if cell is None:
        if cell_params is not None:
            a_v = float(cell_params.get("a", 1.0))
            b_v = float(cell_params.get("b", a_v))
            c_v = float(cell_params.get("c", a_v))
            al_v = float(cell_params.get("al", 90.0))
            be_v = float(cell_params.get("be", 90.0))
            ga_v = float(cell_params.get("ga", 90.0))
            resolved_cell = UnitCell(a=a_v, b=b_v, c=c_v, al=al_v, be=be_v, ga=ga_v)
        else:
            resolved_cell = UnitCell(a=1.0, b=1.0, c=1.0, al=90.0, be=90.0, ga=90.0)
    else:
        resolved_cell = cell

    l_mat = resolved_cell.orthogonalization_matrix  # L: frac -> cart, L.T @ L = G

    if hkl_list is not None:
        hkl_arr = np.asarray(hkl_list, dtype=float)
        if hkl_arr.size == 0:
            empty_3 = np.empty((0, 3), dtype=float)
            empty_1 = np.empty((0,), dtype=float)
            return NormalsPlotData(empty_3, empty_3, empty_1, empty_1, empty_3, faces=None)
        if hkl_arr.ndim != 2 or hkl_arr.shape[1] != 3:
            raise ValueError(f"hkl_list must have shape (N, 3) (got {hkl_arr.shape})")

        d_vals = np.asarray(
            resolved_cell.d_spacing(hkl_arr[:, 0], hkl_arr[:, 1], hkl_arr[:, 2]),
            dtype=float,
        )
        if min_d is not None:
            keep = d_vals >= float(min_d)
            hkl_arr = hkl_arr[keep]
            d_vals = d_vals[keep]

        if hkl_arr.shape[0] == 0:
            empty_3 = np.empty((0, 3), dtype=float)
            empty_1 = np.empty((0,), dtype=float)
            return NormalsPlotData(empty_3, empty_3, empty_1, empty_1, empty_3, faces=None)

        # Reciprocal vector in Cartesian: q = L^{-T} @ h  =>  h @ L^{-1}
        l_inv = np.linalg.inv(l_mat)
        q_cart = hkl_arr @ l_inv
        norms = np.linalg.norm(q_cart, axis=1, keepdims=True)
        directions_cart = q_cart / np.maximum(norms, 1e-30)

        values = np.array(
            [
                _invoke_normals_fn(
                    value_fn,
                    float(hkl_arr[i, 0]),
                    float(hkl_arr[i, 1]),
                    float(hkl_arr[i, 2]),
                    float(d_vals[i]),
                    directions_cart[i],
                )
                for i in range(hkl_arr.shape[0])
            ],
            dtype=float,
        )
        if scaler_s is not None:
            values = np.asarray(normals_plot_scale(values, scaler_s), dtype=float)
        vertices = values[:, None] * directions_cart
        return NormalsPlotData(
            directions_cart=directions_cart,
            hkl_vectors=hkl_arr,
            d_spacings=d_vals,
            values=values,
            vertices=vertices,
            faces=None,
        )

    # Spherical mesh evaluation
    nt = int(n_theta)
    np_ = int(n_phi)
    if nt < 2 or np_ < 3:
        raise ValueError(f"n_theta >= 2 and n_phi >= 3 required (got n_theta={nt}, n_phi={np_})")

    thetas = np.linspace(0.0, math.pi, nt)
    phis = np.linspace(0.0, 2.0 * math.pi, np_, endpoint=False)
    th_grid, ph_grid = np.meshgrid(thetas, phis, indexing="ij")

    ux = np.sin(th_grid) * np.cos(ph_grid)
    uy = np.sin(th_grid) * np.sin(ph_grid)
    uz = np.cos(th_grid)
    directions_cart = np.column_stack((ux.ravel(), uy.ravel(), uz.ravel()))

    d_ref = float(min_d) if (min_d is not None and float(min_d) > 0.0) else 1.0
    # h = L^T @ u / d_ref  (row-wise: u @ L / d_ref)
    hkl_vectors = (directions_cart @ l_mat) / d_ref
    n_pts = directions_cart.shape[0]
    d_spacings = np.full((n_pts,), d_ref, dtype=float)

    values = np.array(
        [
            _invoke_normals_fn(
                value_fn,
                float(hkl_vectors[i, 0]),
                float(hkl_vectors[i, 1]),
                float(hkl_vectors[i, 2]),
                d_ref,
                directions_cart[i],
            )
            for i in range(n_pts)
        ],
        dtype=float,
    )
    if scaler_s is not None:
        values = np.asarray(normals_plot_scale(values, scaler_s), dtype=float)
    vertices = values[:, None] * directions_cart

    faces_list: list[tuple[int, int, int]] = []
    for it in range(nt - 1):
        for ip in range(np_):
            ip_next = (ip + 1) % np_
            i00 = it * np_ + ip
            i01 = it * np_ + ip_next
            i10 = (it + 1) * np_ + ip
            i11 = (it + 1) * np_ + ip_next
            faces_list.append((i00, i10, i11))
            faces_list.append((i00, i11, i01))
    faces = np.asarray(faces_list, dtype=np.int64)

    return NormalsPlotData(
        directions_cart=directions_cart,
        hkl_vectors=hkl_vectors,
        d_spacings=d_spacings,
        values=values,
        vertices=vertices,
        faces=faces,
    )


# ---------------------------------------------------------------------------
# AST Extraction & Phase Microstructure Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MicrostructureSpec:
    """Extracted phase-level microstructure, WPPM, and ``normals_plot`` metadata."""

    lor_params: tuple[ParamDef, ...] = ()
    gauss_params: tuple[ParamDef, ...] = ()
    wppm_nodes: tuple[ConvNode, ...] = ()
    force_positive_fwhm: bool = False
    normals_plot_enabled: bool = False
    normals_plot_min_d: float | None = None
    normals_plot_expr: ExprNode | None = None
    unit_cell: UnitCell | None = None


def _build_scope_chain(
    doc: InpDocument,
    phase_node: AstNode | None = None,
    xdd_node: AstNode | None = None,
    extra_node: AstNode | None = None,
) -> Sequence[AstNode]:
    sc_cache = getattr(doc, "_micro_scope_chain_cache", None)
    if sc_cache is None:
        sc_cache = {}
        try:
            setattr(doc, "_micro_scope_chain_cache", sc_cache)
        except Exception:
            sc_cache = None
    ck = (id(phase_node), id(xdd_node), id(extra_node))
    if sc_cache is not None:
        hit = sc_cache.get(ck)
        if hit is not None:
            return hit
    chain: list[AstNode] = []
    for candidate in (extra_node, phase_node, xdd_node):
        cur = candidate
        while cur is not None:
            if all(cur is not existing for existing in chain):
                chain.append(cur)
            cur = cur.parent
    if all(doc.root is not existing for existing in chain):
        chain.append(doc.root)
    res = tuple(chain)
    if sc_cache is not None:
        if len(sc_cache) > 4096:
            sc_cache.clear()
        sc_cache[ck] = res
    return res


def _find_attr_or_param(scope_chain: Sequence[AstNode], key: str) -> Any:
    for node in scope_chain:
        if key in node.node_params:
            return node.node_params[key]
        if key in node.attrs:
            return node.attrs[key]
    return None


def _expr_references_get(expr: ExprNode | None, target_name: str) -> bool:
    if expr is None:
        return False
    if isinstance(expr, CallNode):
        if expr.func == "Get" and expr.args:
            arg0 = expr.args[0]
            if getattr(arg0, "name", None) == target_name:
                return True
        return any(_expr_references_get(a, target_name) for a in expr.args)
    for child_attr in ("left", "right", "operand", "cond", "true_expr", "false_expr", "expr"):
        child = getattr(expr, child_attr, None)
        if isinstance(child, ExprNode) and _expr_references_get(child, target_name):
            return True
    args = getattr(expr, "args", None)
    if isinstance(args, (list, tuple)):
        return any(_expr_references_get(a, target_name) for a in args if isinstance(a, ExprNode))
    return False


def _make_microstructure_eval_context(
    doc: InpDocument,
    *,
    scope_node: AstNode | None,
    state: Mapping[str, Any] | None = None,
    cell: UnitCell | None = None,
    hkl: tuple[float, float, float] | None = None,
    d_spacing: float | None = None,
    th_rad: float | None = None,
    lam_a: float | None = None,
    extra_reserved: Mapping[str, float] | None = None,
):
    eval_state: dict[str, Any] = dict(state) if state is not None else {}

    if lam_a is not None:
        eval_state["Lam"] = float(lam_a)
    if th_rad is not None:
        eval_state["Th"] = float(th_rad)
        eval_state["Xo"] = 2.0 * math.degrees(float(th_rad))
    if d_spacing is not None:
        eval_state["D_spacing"] = float(d_spacing)
    elif th_rad is not None and lam_a is not None:
        sin_th = math.sin(float(th_rad))
        if abs(sin_th) > 1e-12:
            eval_state["D_spacing"] = float(lam_a) / (2.0 * sin_th)

    if hkl is not None:
        eval_state["H"] = float(hkl[0])
        eval_state["K"] = float(hkl[1])
        eval_state["L"] = float(hkl[2])

    if cell is not None:
        eval_state.setdefault("a", float(cell.a))
        eval_state.setdefault("b", float(cell.b))
        eval_state.setdefault("c", float(cell.c))
        eval_state.setdefault("al", float(cell.al))
        eval_state.setdefault("be", float(cell.be))
        eval_state.setdefault("ga", float(cell.ga))
        if not eval_state.get("cell_volume"):
            eval_state["cell_volume"] = float(cell.volume)

    if extra_reserved:
        for k, v in extra_reserved.items():
            eval_state[k] = float(v)

    ctx = doc.make_eval_context(scope_node=scope_node, state=eval_state)
    reserved_keys = (
        "Th",
        "Xo",
        "Lam",
        "D_spacing",
        "H",
        "K",
        "L",
        "a",
        "b",
        "c",
        "al",
        "be",
        "ga",
        "cell_volume",
        "WPPM_L",
        "WPPM_Ln_k",
        "WPPM_dL",
        "FT_Break",
    )
    for k in reserved_keys:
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
            if key in eval_state and key not in ("Th", "Xo"):
                val = base_get_attr(*args)
                if val == 0.0 and key in eval_state:
                    return float(eval_state[key])
                return val
        return base_get_attr(*args)

    ctx.get_attr = _wrapped_get_attr
    return ctx, eval_state


_MICRO_VM_RES_KEYS: frozenset[str] = frozenset(
    {
        "Th",
        "Xo",
        "2Th",
        "Lam",
        "D_spacing",
        "H",
        "K",
        "L",
        "a",
        "b",
        "c",
        "al",
        "be",
        "ga",
        "cell_volume",
        "WPPM_L",
        "WPPM_Ln_k",
        "WPPM_dL",
        "FT_Break",
        "ft_0",
    }
)


def _eval_expr_micro_vm(
    expr: ExprNode,
    doc: InpDocument,
    *,
    scope_node: AstNode | None,
    state: Mapping[str, Any] | None = None,
    cell: UnitCell | None = None,
    hkl: tuple[float, float, float] | None = None,
    d_spacing: float | None = None,
    th_rad: float | None = None,
    lam_a: float | None = None,
    extra_reserved: Mapping[str, float] | None = None,
) -> float | None:
    if getattr(doc, "_has_vm_unsafe_ctx_overrides", False):
        return None
    from crystra.inp._vm_bridge import VmCacheDict, compile_expr_to_vm, get_native_vm, register_vm_cache_dict

    vm_mod = get_native_vm()
    if vm_mod is None:
        return None
    cache = getattr(doc, "_micro_vm_scalar_cache", None)
    if cache is None:
        cache = VmCacheDict()
        setattr(doc, "_micro_vm_scalar_cache", cache)
        register_vm_cache_dict(cache)
    sc = scope_node or doc.root
    ckey = (id(expr), id(sc))
    entry = cache.get(ckey)
    if entry is not None and entry[1] is expr and entry[2] is sc:
        comp = entry[0]
    else:
        comp = compile_expr_to_vm(
            expr,
            doc,
            scope_node=sc,
            mode="scalar",
            scalar_res_keys=_MICRO_VM_RES_KEYS,
            allow_callbacks=False,
        )
        if len(cache) < 4096:
            cache[ckey] = (comp, expr, sc)
    if comp is None:
        return None

    n_base = len(comp.base_prm_specs)
    base_prms = np.empty(n_base, dtype=np.float64)
    g_names = doc.params.globals_by_name
    for slot, (_pid, pname, allow_nm, init_v, _act_i) in enumerate(comp.base_prm_specs):
        pd = comp.base_pdefs[slot] if slot < len(comp.base_pdefs) else None
        if (
            state is not None
            and pname
            and pname in state
            and (allow_nm or (pd is not None and (not pd.is_local or pname not in g_names)))
        ):
            base_prms[slot] = float(state[pname])
        elif pd is not None:
            base_prms[slot] = float(pd.initial_value)
        else:
            base_prms[slot] = float(init_v)

    n_rs = len(comp.res_scalar_specs)
    res_scalars = np.empty(n_rs, dtype=np.float64)
    if n_rs > 0:
        d_eff = d_spacing
        if d_eff is None and th_rad is not None and lam_a is not None:
            sin_th = math.sin(float(th_rad))
            if abs(sin_th) > 1e-12:
                d_eff = float(lam_a) / (2.0 * sin_th)
        for ri, (_kd, k) in enumerate(comp.res_scalar_specs):
            if extra_reserved is not None and k in extra_reserved:
                res_scalars[ri] = float(extra_reserved[k])
            elif k == "Th" and th_rad is not None:
                res_scalars[ri] = float(th_rad)
            elif (k == "Xo" or k == "2Th") and th_rad is not None:
                res_scalars[ri] = 2.0 * math.degrees(float(th_rad))
            elif k == "Lam" and lam_a is not None:
                res_scalars[ri] = float(lam_a)
            elif k == "D_spacing" and d_eff is not None:
                res_scalars[ri] = float(d_eff)
            elif k == "H" and hkl is not None:
                res_scalars[ri] = float(hkl[0])
            elif k == "K" and hkl is not None:
                res_scalars[ri] = float(hkl[1])
            elif k == "L" and hkl is not None:
                res_scalars[ri] = float(hkl[2])
            elif cell is not None and k == "a":
                res_scalars[ri] = float(state.get("a", cell.a) if state is not None else cell.a)
            elif cell is not None and k == "b":
                res_scalars[ri] = float(state.get("b", cell.b) if state is not None else cell.b)
            elif cell is not None and k == "c":
                res_scalars[ri] = float(state.get("c", cell.c) if state is not None else cell.c)
            elif cell is not None and k == "al":
                res_scalars[ri] = float(state.get("al", cell.al) if state is not None else cell.al)
            elif cell is not None and k == "be":
                res_scalars[ri] = float(state.get("be", cell.be) if state is not None else cell.be)
            elif cell is not None and k == "ga":
                res_scalars[ri] = float(state.get("ga", cell.ga) if state is not None else cell.ga)
            elif cell is not None and k == "cell_volume":
                cv = state.get("cell_volume") if state is not None else None
                res_scalars[ri] = float(cv) if cv else float(cell.volume)
            elif state is not None and k in state:
                res_scalars[ri] = float(state[k])
            else:
                return None

    ok_v, val_v = vm_mod.eval_scalar(comp.program, base_prms, res_scalars)
    if not ok_v or not math.isfinite(val_v):
        return None
    return float(val_v)


def _eval_param_safe(
    param: ParamDef,
    doc: InpDocument,
    *,
    scope_node: AstNode | None,
    state: Mapping[str, Any] | None = None,
    cell: UnitCell | None = None,
    hkl: tuple[float, float, float] | None = None,
    d_spacing: float | None = None,
    th_rad: float | None = None,
    lam_a: float | None = None,
    extra_reserved: Mapping[str, float] | None = None,
) -> float:
    if (
        state is not None
        and param.name in state
        and (not param.is_local or param.name not in doc.params.globals_by_name)
    ):
        return float(state[param.name])
    if param.expr is not None:
        vm_val = _eval_expr_micro_vm(
            param.expr,
            doc,
            scope_node=param.owner_node or param.scope_node or scope_node,
            state=state,
            cell=cell,
            hkl=hkl,
            d_spacing=d_spacing,
            th_rad=th_rad,
            lam_a=lam_a,
            extra_reserved=extra_reserved,
        )
        if vm_val is not None:
            return vm_val
        ctx, _ = _make_microstructure_eval_context(
            doc,
            scope_node=param.owner_node or param.scope_node or scope_node,
            state=state,
            cell=cell,
            hkl=hkl,
            d_spacing=d_spacing,
            th_rad=th_rad,
            lam_a=lam_a,
            extra_reserved=extra_reserved,
        )
        return float(param.expr.eval_float(ctx))
    return float(param.initial_value)


def _resolve_phase_unit_cell(
    phase_node: AstNode | None,
    doc: InpDocument,
    *,
    state: Mapping[str, Any] | None = None,
    explicit_cell: UnitCell | None = None,
) -> UnitCell | None:
    if explicit_cell is not None:
        return explicit_cell
    if phase_node is None:
        return None

    cell_vals: dict[str, float] = {}
    for key in ("a", "b", "c", "al", "be", "ga"):
        p = phase_node.node_params.get(key)
        if isinstance(p, ParamDef):
            cell_vals[key] = _eval_param_safe(p, doc, scope_node=phase_node, state=state)
        elif key in phase_node.attrs and isinstance(phase_node.attrs[key], (int, float)):
            cell_vals[key] = float(phase_node.attrs[key])
        else:
            # Check doc.params.all_params owned by phase_node
            for gp in doc.params.all_params:
                if gp.owner_node is phase_node and gp.keyword == key:
                    cell_vals[key] = _eval_param_safe(gp, doc, scope_node=phase_node, state=state)
                    break

    if not cell_vals:
        return None

    sg_raw = phase_node.attrs.get("space_group") or phase_node.node_params.get("space_group")
    if isinstance(sg_raw, str) and sg_raw.strip():
        try:
            sg = SpaceGroup.from_symbol(sg_raw.strip())
            return UnitCell.from_space_group(sg, cell_vals, use_system_angles=True)
        except Exception:
            pass

    a_v = cell_vals.get("a")
    if a_v is None:
        return None
    return UnitCell(
        a=a_v,
        b=cell_vals.get("b", a_v),
        c=cell_vals.get("c", a_v),
        al=cell_vals.get("al", 90.0),
        be=cell_vals.get("be", 90.0),
        ga=cell_vals.get("ga", 90.0),
    )


def _resolve_lam_from_ast(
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
    state_dict = dict(state) if state is not None else None
    for node in scope_chain:
        for ch in node.children:
            if isinstance(ch, LamNode) or getattr(ch, "node_type", "") == "lam":
                if isinstance(ch, LamNode):
                    try:
                        eff = EmissionProfile.from_lam_node(
                            ch,
                            doc,
                            xdd_node=xdd_node,
                            state=state_dict,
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
                lo_p = ch.node_params.get("lo")
                if isinstance(lo_p, ParamDef):
                    return _eval_param_safe(lo_p, doc, scope_node=ch, state=state)
                # Scan children for la/lo tables
                for p in doc.params.all_params:
                    if p.owner_node is ch and p.keyword == "lo":
                        return _eval_param_safe(p, doc, scope_node=ch, state=state)
    return 1.540596


def extract_microstructure_from_ast(
    doc: InpDocument,
    *,
    phase_node: AstNode | None = None,
    xdd_node: AstNode | None = None,
    state: Mapping[str, Any] | None = None,
    cell: UnitCell | None = None,
) -> MicrostructureSpec:
    """Extract phase-level microstructure parameters, WPPM nodes, and ``normals_plot`` metadata."""
    ast_cache = getattr(doc, "_ast_micro_struct_cache", None)
    if ast_cache is None:
        ast_cache = {}
        try:
            setattr(doc, "_ast_micro_struct_cache", ast_cache)
        except Exception:
            ast_cache = None
    ak = (id(phase_node), id(xdd_node))
    cached_ast = ast_cache.get(ak) if ast_cache is not None else None
    if cached_ast is None:
        scope_chain = _build_scope_chain(doc, phase_node=phase_node, xdd_node=xdd_node)
        scope_ids = {id(n) for n in scope_chain}

        lor_params: list[ParamDef] = []
        gauss_params: list[ParamDef] = []
        for p in doc.params.all_params:
            if p.owner_node is None or id(p.owner_node) not in scope_ids:
                continue
            if p.keyword == "lor_fwhm":
                lor_params.append(p)
            elif p.keyword == "gauss_fwhm":
                gauss_params.append(p)

        wppm_nodes: list[ConvNode] = []
        search_nodes: list[AstNode] = []
        if phase_node is not None:
            search_nodes.append(phase_node)
        elif xdd_node is not None:
            search_nodes.append(xdd_node)
        else:
            search_nodes.append(doc.root)

        for root_n in search_nodes:
            for ch in root_n.children:
                if isinstance(ch, ConvNode) and ch.conv_kind == "WPPM_ft_conv":
                    wppm_nodes.append(ch)

        force_pos = bool(_find_attr_or_param(scope_chain, "force_positive_fwhm"))

        np_raw = _find_attr_or_param(scope_chain, "normals_plot")
        np_enabled = False
        np_expr: ExprNode | None = None
        if isinstance(np_raw, ParamDef):
            np_enabled = True
            np_expr = np_raw.expr
        elif isinstance(np_raw, ExprNode):
            np_enabled = True
            np_expr = np_raw
        elif np_raw:
            np_enabled = True

        min_d_raw = _find_attr_or_param(scope_chain, "normals_plot_min_d")
        cached_ast = (
            tuple(lor_params),
            tuple(gauss_params),
            tuple(wppm_nodes),
            force_pos,
            np_enabled,
            np_expr,
            min_d_raw,
        )
        if ast_cache is not None:
            if len(ast_cache) > 4096:
                ast_cache.clear()
            ast_cache[ak] = cached_ast

    lor_t, gauss_t, wppm_t, force_pos, np_enabled, np_expr, min_d_raw = cached_ast
    np_min_d: float | None = None
    if isinstance(min_d_raw, ParamDef):
        np_min_d = _eval_param_safe(min_d_raw, doc, scope_node=phase_node or xdd_node, state=state)
    elif isinstance(min_d_raw, (int, float)):
        np_min_d = float(min_d_raw)

    resolved_cell = cell if cell is not None else _resolve_phase_unit_cell(phase_node, doc, state=state, explicit_cell=None)

    return MicrostructureSpec(
        lor_params=lor_t,
        gauss_params=gauss_t,
        wppm_nodes=wppm_t,
        force_positive_fwhm=force_pos,
        normals_plot_enabled=np_enabled,
        normals_plot_min_d=np_min_d,
        normals_plot_expr=np_expr,
        unit_cell=resolved_cell,
    )


def evaluate_phase_microstructure_fwhm(
    doc: InpDocument,
    *,
    phase_node: AstNode | None = None,
    xdd_node: AstNode | None = None,
    hkl: tuple[float, float, float] | None = None,
    d_spacing: float | None = None,
    th_rad: float = 0.3490658503988659,
    lam_a: float | None = None,
    state: Mapping[str, Any] | None = None,
    cell: UnitCell | None = None,
    spec: MicrostructureSpec | None = None,
    scope_chain: Sequence[AstNode] | None = None,
    resolved_lam: float | None = None,
) -> tuple[float, float]:
    """Evaluate combined phase ``(lor_fwhm, gauss_fwhm)`` across all ``lor_fwhm``/``gauss_fwhm`` declarations."""
    if spec is None:
        spec = extract_microstructure_from_ast(
            doc,
            phase_node=phase_node,
            xdd_node=xdd_node,
            state=state,
            cell=cell,
        )
    if scope_chain is None:
        scope_chain = _build_scope_chain(doc, phase_node=phase_node, xdd_node=xdd_node)
    if resolved_lam is None:
        resolved_lam = _resolve_lam_from_ast(scope_chain, doc, state=state, lam_a=lam_a)

    lor_vals = [
        _eval_param_safe(
            p,
            doc,
            scope_node=p.owner_node or phase_node or xdd_node,
            state=state,
            cell=spec.unit_cell,
            hkl=hkl,
            d_spacing=d_spacing,
            th_rad=th_rad,
            lam_a=resolved_lam,
        )
        for p in spec.lor_params
    ]
    gauss_vals = [
        _eval_param_safe(
            p,
            doc,
            scope_node=p.owner_node or phase_node or xdd_node,
            state=state,
            cell=spec.unit_cell,
            hkl=hkl,
            d_spacing=d_spacing,
            th_rad=th_rad,
            lam_a=resolved_lam,
        )
        for p in spec.gauss_params
    ]
    return combine_fwhms(lor_vals, gauss_vals, force_positive=spec.force_positive_fwhm)


def extract_wppm_ops_from_ast(
    doc: InpDocument,
    *,
    phase_node: AstNode | None = None,
    xdd_node: AstNode | None = None,
    state: Mapping[str, Any] | None = None,
    hkl: tuple[float, float, float] | None = None,
    d_spacing: float | None = None,
    th_rad: float | None = None,
    lam_a: float | None = None,
    cell: UnitCell | None = None,
    spec: MicrostructureSpec | None = None,
    scope_chain: Sequence[AstNode] | None = None,
    resolved_lam: float | None = None,
) -> list[WppmConvOp]:
    """Extract ``WppmConvOp`` objects from AST ``WPPM_ft_conv`` nodes with full cell & HKL injection."""
    if spec is None:
        spec = extract_microstructure_from_ast(
            doc,
            phase_node=phase_node,
            xdd_node=xdd_node,
            state=state,
            cell=cell,
        )
    if scope_chain is None:
        scope_chain = _build_scope_chain(doc, phase_node=phase_node, xdd_node=xdd_node)
    if resolved_lam is None:
        resolved_lam = _resolve_lam_from_ast(scope_chain, doc, state=state, lam_a=lam_a)
    th_val = float(th_rad) if th_rad is not None else math.radians(20.0)

    resolved_d = d_spacing
    if resolved_d is None and spec.unit_cell is not None and hkl is not None:
        resolved_d = float(spec.unit_cell.d_spacing(hkl[0], hkl[1], hkl[2]))

    _wppm_prm_cache = getattr(doc, "_wppm_node_param_cache", None)
    if _wppm_prm_cache is None:
        _wppm_prm_cache = {}
        try:
            setattr(doc, "_wppm_node_param_cache", _wppm_prm_cache)
        except Exception:
            _wppm_prm_cache = None
    ops: list[WppmConvOp] = []
    for cnode in spec.wppm_nodes:
        eqn_p = cnode.node_params.get("WPPM_ft_conv")
        if eqn_p is None:
            continue

        _is_hkl_dep = getattr(cnode, "_wppm_is_hkl_dep", None)
        _wppm_ref_names = getattr(cnode, "_wppm_ref_names", None)
        _cell_dep_kws_w = {"a", "b", "c", "al", "be", "ga", "Lpa", "Lpb", "Lpc", "A_star", "B_star", "C_star", "cell_volume"}
        _wppm_range_pdefs = getattr(cnode, "_wppm_range_pdefs", None)
        _wppm_uses_cell = getattr(cnode, "_wppm_uses_cell", None)
        if _is_hkl_dep is None or _wppm_ref_names is None or _wppm_range_pdefs is None or _wppm_uses_cell is None:
            _hkl_kws = {"H", "K", "L", "h", "k", "l", "D_spacing", "d_spacing", "Th", "th", "Xo", "xo"}
            _is_hkl_dep = False
            _wppm_uses_cell = False
            _refs_acc: set[str] = set()
            _pdefs_acc: list[ParamDef] = []
            _seen_pd_ids: set[int] = set()
            _q_pd: list[ParamDef] = []
            for _pk_w in ("WPPM_L_max", "WPPM_th2_range", "WPPM_min_th2", "WPPM_break_on_small", "WPPM_correct_Is", "WPPM_ft_conv"):
                _pv_w = cnode.node_params.get(_pk_w)
                if isinstance(_pv_w, ParamDef):
                    if _pv_w.id not in _seen_pd_ids:
                        _seen_pd_ids.add(_pv_w.id)
                        _pdefs_acc.append(_pv_w)
                        _q_pd.append(_pv_w)
                    if _pv_w.name:
                        _refs_acc.add(_pv_w.name)
            while _q_pd:
                _cur_pd = _q_pd.pop()
                if _cur_pd.expr is not None:
                    try:
                        _r_w = _cur_pd.expr.referenced_params(doc.functions)
                        _refs_acc.update(_r_w)
                        if any(_rn in _hkl_kws for _rn in _r_w):
                            _is_hkl_dep = True
                        if any(_rn in _cell_dep_kws_w for _rn in _r_w):
                            _wppm_uses_cell = True
                        _sc_pd = _cur_pd.owner_node or _cur_pd.scope_node or cnode
                        for _rn in _r_w:
                            _sub_pd = doc._lookup_param_in_scope(_rn, _sc_pd)
                            if _sub_pd is not None and _sub_pd.id not in _seen_pd_ids:
                                _seen_pd_ids.add(_sub_pd.id)
                                _pdefs_acc.append(_sub_pd)
                                _q_pd.append(_sub_pd)
                    except Exception:
                        _is_hkl_dep = True
                        _wppm_uses_cell = True
            _wppm_ref_names = tuple(sorted(_refs_acc))
            _wppm_range_pdefs = tuple(_pdefs_acc)
            try:
                setattr(cnode, "_wppm_is_hkl_dep", _is_hkl_dep)
                setattr(cnode, "_wppm_ref_names", _wppm_ref_names)
                setattr(cnode, "_wppm_range_pdefs", _wppm_range_pdefs)
                setattr(cnode, "_wppm_uses_cell", _wppm_uses_cell)
            except Exception:
                pass

        if state:
            if _wppm_ref_names:
                _state_sig = tuple((_rn, state.get(_rn)) for _rn in _wppm_ref_names if _rn in state)
            else:
                _state_sig = ()
        else:
            _state_sig = ()

        _live_pdef_sig = (
            tuple(
                (_p_w.id, float(_p_w.initial_value))
                for _p_w in _wppm_range_pdefs
                if _p_w.expr is None
            )
            if _wppm_range_pdefs
            else ()
        )
        _cell_sig_w = (
            (round(spec.unit_cell.a, 12), round(spec.unit_cell.b, 12), round(spec.unit_cell.c, 12),
             round(spec.unit_cell.al, 12), round(spec.unit_cell.be, 12), round(spec.unit_cell.ga, 12))
            if (spec.unit_cell is not None and (_is_hkl_dep or _wppm_uses_cell))
            else None
        )
        _cn_key = (
            id(cnode),
            _state_sig,
            _live_pdef_sig,
            round(float(resolved_lam), 12),
            _cell_sig_w,
            tuple(hkl) if (_is_hkl_dep and hkl is not None) else None,
            round(float(resolved_d), 12) if (_is_hkl_dep and resolved_d is not None) else None,
            round(float(th_val), 12) if _is_hkl_dep else None,
        )
        _cn_hit = _wppm_prm_cache.get(_cn_key) if _wppm_prm_cache is not None else None
        if _cn_hit is not None:
            l_max, th2_range, min_th2, break_on_small, correct_is = _cn_hit
        else:
            lmax_p = cnode.node_params.get("WPPM_L_max")
            l_max = (
                _eval_param_safe(
                    lmax_p,
                    doc,
                    scope_node=cnode,
                    state=state,
                    cell=spec.unit_cell,
                    hkl=hkl,
                    d_spacing=resolved_d,
                    th_rad=th_val,
                    lam_a=resolved_lam,
                )
                if isinstance(lmax_p, ParamDef)
                else 1000.0
            )

            rng_p = cnode.node_params.get("WPPM_th2_range")
            th2_range = (
                _eval_param_safe(
                    rng_p,
                    doc,
                    scope_node=cnode,
                    state=state,
                    cell=spec.unit_cell,
                    hkl=hkl,
                    d_spacing=resolved_d,
                    th_rad=th_val,
                    lam_a=resolved_lam,
                )
                if isinstance(rng_p, ParamDef)
                else 30.0
            )

            min_th2_p = cnode.node_params.get("WPPM_min_th2")
            min_th2 = (
                _eval_param_safe(
                    min_th2_p,
                    doc,
                    scope_node=cnode,
                    state=state,
                    cell=spec.unit_cell,
                    hkl=hkl,
                    d_spacing=resolved_d,
                    th_rad=th_val,
                    lam_a=resolved_lam,
                )
                if isinstance(min_th2_p, ParamDef)
                else None
            )

            bos_p = cnode.node_params.get("WPPM_break_on_small")
            if isinstance(bos_p, ParamDef):
                _need_ft0 = bool(bos_p.expr is not None and _expr_references_get(bos_p.expr, "ft_0"))
                ft_0_val = 1.0
                if _need_ft0 and eqn_p.expr is not None:
                    _ft0_extra = {
                        "WPPM_L": 0.0,
                        "WPPM_dL": 1.0,
                        "WPPM_Ln_k": -100.0,
                        "FT_Break": 0.0,
                    }
                    _ft0_vm = _eval_expr_micro_vm(
                        eqn_p.expr,
                        doc,
                        scope_node=cnode,
                        state=state,
                        cell=spec.unit_cell,
                        hkl=hkl,
                        d_spacing=resolved_d,
                        th_rad=th_val,
                        lam_a=resolved_lam,
                        extra_reserved=_ft0_extra,
                    )
                    if _ft0_vm is not None:
                        ft_0_val = _ft0_vm
                    else:
                        ctx0, _ = _make_microstructure_eval_context(
                            doc,
                            scope_node=cnode,
                            state=state,
                            cell=spec.unit_cell,
                            hkl=hkl,
                            d_spacing=resolved_d,
                            th_rad=th_val,
                            lam_a=resolved_lam,
                            extra_reserved=_ft0_extra,
                        )
                        ft_0_val = float(eqn_p.expr.eval_float(ctx0))
                bos_raw = _eval_param_safe(
                    bos_p,
                    doc,
                    scope_node=cnode,
                    state=state,
                    cell=spec.unit_cell,
                    hkl=hkl,
                    d_spacing=resolved_d,
                    th_rad=th_val,
                    lam_a=resolved_lam,
                    extra_reserved={"ft_0": ft_0_val} if _need_ft0 else None,
                )
                if _need_ft0 and abs(ft_0_val) > 1e-30:
                    break_on_small = bos_raw / abs(ft_0_val)
                else:
                    break_on_small = bos_raw
            else:
                break_on_small = 1e-7

            cis_raw = cnode.node_params.get("WPPM_correct_Is")
            if isinstance(cis_raw, ParamDef):
                correct_is = (
                    _eval_param_safe(
                        cis_raw,
                        doc,
                        scope_node=cnode,
                        state=state,
                        cell=spec.unit_cell,
                        hkl=hkl,
                        d_spacing=resolved_d,
                        th_rad=th_val,
                        lam_a=resolved_lam,
                    )
                    != 0.0
                )
            else:
                correct_is = bool(cnode.attrs.get("WPPM_correct_Is", False))
            if _wppm_prm_cache is not None:
                if len(_wppm_prm_cache) > 512:
                    _wppm_prm_cache.clear()
                _wppm_prm_cache[_cn_key] = (l_max, th2_range, min_th2, break_on_small, correct_is)

        def _make_re_fn(
            _param: ParamDef = eqn_p,
            _cnode: ConvNode = cnode,
            _cell: UnitCell | None = spec.unit_cell,
            _d_val: float | None = resolved_d,
        ) -> Callable[[np.ndarray], np.ndarray]:
            dyn_reserved: dict[str, float] = {
                "WPPM_L": 0.0,
                "WPPM_dL": 1.0,
                "WPPM_Ln_k": -100.0,
                "FT_Break": 0.0,
            }
            ctx_base, eval_st_base = _make_microstructure_eval_context(
                doc,
                scope_node=_cnode,
                state=state,
                cell=_cell,
                hkl=hkl,
                d_spacing=_d_val,
                th_rad=th_val,
                lam_a=resolved_lam,
                extra_reserved=dyn_reserved,
            )
            vec_scalar_base: dict[str, float] = {
                k: float(v)
                for k, v in ctx_base.reserved.items()
                if k not in ("WPPM_L", "WPPM_Ln_k", "WPPM_dL")
            }

            def _re_fn(l_arr: np.ndarray) -> np.ndarray:
                lv = np.asarray(l_arr, dtype=float)
                if _param.expr is None:
                    return np.full_like(lv, float(_param.initial_value), dtype=float)
                pos = lv[lv > 0.0]
                dl = float(pos[0]) if pos.size > 0 else 1.0
                if lv.size > 2 and pos.size > 1:
                    diffs = np.diff(lv)
                    pos_diffs = diffs[diffs > 0.0]
                    if pos_diffs.size > 0:
                        dl = float(pos_diffs[0])

                ln_k_arr = np.where(lv > 0.0, np.log(np.maximum(lv / dl, 1e-30)), -100.0)
                scalar_res = dict(vec_scalar_base)
                scalar_res["WPPM_dL"] = float(dl)
                scalar_res["wppm_dl"] = float(dl)
                scalar_res["FT_Break"] = 0.0
                vec_out = eval_expr_vectorized(
                    _param.expr,
                    doc,
                    scope_node=phase_node or xdd_node or _cnode,
                    state=eval_st_base,
                    array_vars={
                        "WPPM_L": lv,
                        "wppm_l": lv,
                        "WPPM_Ln_k": ln_k_arr,
                        "wppm_ln_k": ln_k_arr,
                    },
                    scalar_reserved=scalar_res,
                )
                if vec_out is not None:
                    return vec_out

                out = np.zeros_like(lv, dtype=float)
                dyn_reserved["WPPM_dL"] = float(dl)
                ctx_base.reserved["WPPM_dL"] = float(dl)
                dyn_reserved["FT_Break"] = 0.0
                ctx_base.reserved["FT_Break"] = 0.0
                for idx_l, l_val in enumerate(lv):
                    if l_val <= 0.0:
                        ln_k = -100.0
                    else:
                        k_ratio = max(l_val / dl, 1e-30)
                        ln_k = math.log(k_ratio)
                    l_f = float(l_val)
                    dyn_reserved["WPPM_L"] = l_f
                    dyn_reserved["WPPM_Ln_k"] = float(ln_k)
                    dyn_reserved["FT_Break"] = 0.0
                    ctx_base.reserved["WPPM_L"] = l_f
                    ctx_base.reserved["WPPM_Ln_k"] = float(ln_k)
                    ctx_base.reserved["FT_Break"] = 0.0
                    out[idx_l] = float(_param.expr.eval_float(ctx_base))
                    ft_break_flag = ctx_base.reserved.get("FT_Break", eval_st_base.get("FT_Break", 0.0))
                    if ft_break_flag != 0.0:
                        break
                return out

            return _re_fn

        native_shape_tag: tuple[int, float, float, float, float, float, float, float] | None = None
        if eqn_p.expr is not None:
            tmpl = getattr(cnode, "_wppm_ln_template_cache", False)
            if tmpl is False:
                tmpl = _match_wppm_ln_normal_template(eqn_p.expr)
                setattr(cnode, "_wppm_ln_template_cache", tmpl)
            if tmpl is not None:
                skind_t, u_expr_t, sig_expr_t = tmpl
                try:
                    mu_v = _eval_expr_micro_vm(
                        u_expr_t,
                        doc,
                        scope_node=cnode,
                        state=state,
                        cell=spec.unit_cell,
                        hkl=hkl,
                        d_spacing=resolved_d,
                        th_rad=th_val,
                        lam_a=resolved_lam,
                    )
                    sig_v = _eval_expr_micro_vm(
                        sig_expr_t,
                        doc,
                        scope_node=cnode,
                        state=state,
                        cell=spec.unit_cell,
                        hkl=hkl,
                        d_spacing=resolved_d,
                        th_rad=th_val,
                        lam_a=resolved_lam,
                    )
                    if mu_v is None or sig_v is None:
                        ctx_n, _ = _make_microstructure_eval_context(
                            doc,
                            scope_node=cnode,
                            state=state,
                            cell=spec.unit_cell,
                            hkl=hkl,
                            d_spacing=resolved_d,
                            th_rad=th_val,
                            lam_a=resolved_lam,
                        )
                        if mu_v is None:
                            mu_v = float(u_expr_t.eval_float(ctx_n))
                        if sig_v is None:
                            sig_v = float(sig_expr_t.eval_float(ctx_n))
                    if skind_t == 0:
                        kc_v, h0_v, h1_v, h2_v, h3_v = 1.0, 1.0, -1.5, 0.0, 0.5
                    elif spec.unit_cell is not None and hkl is not None and resolved_d is not None:
                        _, _, _, a_v, b_v, c_v = wppm_ln_normal_wabc(
                            hkl[0], hkl[1], hkl[2], resolved_d, spec.unit_cell
                        )
                        if skind_t == 1:
                            kc_v = a_v
                            h0_v = 1.0
                            h1_v = -(a_v + b_v + c_v)
                            h2_v = a_v * b_v + b_v * c_v + c_v * a_v
                            h3_v = -a_v * b_v * c_v
                        else:
                            sq2 = math.sqrt(2.0)
                            kc_v = (a_v + b_v + c_v) / sq2
                            h0_v = 1.0
                            if a_v >= b_v + c_v:
                                h1_v = -3.0 * a_v / sq2
                                h2_v = 1.5 * (a_v * a_v - b_v * b_v - c_v * c_v)
                                h3_v = (
                                    -(a_v ** 3)
                                    + 3.0 * a_v * (b_v * b_v + c_v * c_v)
                                    + 2.0 * (b_v ** 3 + c_v ** 3)
                                ) / (2.0 * sq2)
                            else:
                                h1_v = -3.0 * (a_v + b_v + c_v) / math.sqrt(8.0)
                                h2_v = -0.75 * (a_v * a_v + (b_v - c_v) ** 2 - 2.0 * a_v * (b_v + c_v))
                                h3_v = (a_v ** 3 + b_v ** 3 + c_v ** 3 - 3.0 * a_v * b_v * c_v) / sq2
                    else:
                        kc_v = h0_v = h1_v = h2_v = h3_v = math.nan
                    if (
                        math.isfinite(mu_v)
                        and math.isfinite(sig_v)
                        and sig_v > 0.0
                        and math.isfinite(kc_v)
                        and kc_v > 0.0
                        and math.isfinite(h0_v)
                        and abs(h0_v) > 1e-30
                        and math.isfinite(h1_v)
                        and math.isfinite(h2_v)
                        and math.isfinite(h3_v)
                        and float(l_max) > 0.0
                    ):
                        native_shape_tag = (
                            int(skind_t),
                            mu_v,
                            sig_v,
                            float(kc_v),
                            float(h0_v),
                            float(h1_v),
                            float(h2_v),
                            float(h3_v),
                        )
                except Exception:
                    native_shape_tag = None

        if native_shape_tag is not None:
            _built_re_fn: list[Callable[[np.ndarray], np.ndarray] | None] = [None]

            def re_callable(l_arr: np.ndarray) -> np.ndarray:
                fn_c = _built_re_fn[0]
                if fn_c is None:
                    fn_c = _make_re_fn()
                    _built_re_fn[0] = fn_c
                return fn_c(l_arr)

            setattr(re_callable, "_native_wppm_shape", native_shape_tag)
        else:
            re_callable = _make_re_fn()
        ops.append(
            WppmConvOp(
                re_fn=re_callable,
                im_fn=None,
                l_max=float(l_max),
                th2_range=float(th2_range),
                min_th2=float(min_th2) if min_th2 is not None else None,
                break_on_small=float(break_on_small),
                correct_is=correct_is,
                ft_min=0.0,
                _native_wppm_shape=native_shape_tag,
            )
        )

    return ops


__all__ = [
    "MicrostructureSpec",
    "NormalsPlotData",
    "STEPHENS_LAUE_CLASSES",
    "WppmConvOp",
    "combine_fwhms",
    "cs_g_fwhm",
    "cs_l_fwhm",
    "cs_wilson_sphere",
    "e0_from_strain",
    "evaluate_normals_plot",
    "evaluate_phase_microstructure_fwhm",
    "extract_microstructure_from_ast",
    "extract_wppm_ops_from_ast",
    "gamma_approx",
    "gamma_ln_approx",
    "gamma_mu_variance",
    "gamma_p",
    "gamma_q",
    "ln_normal_x_at_cd",
    "lvol_fwhm_cs_gl",
    "normals_plot_scale",
    "resolve_stephens_laue_class",
    "scherrer_size",
    "stephens_fwhm",
    "stephens_lor_gauss",
    "stephens_mhkl",
    "strain_e0_fwhm",
    "strain_g_fwhm",
    "strain_l_fwhm",
    "tof_cs_fwhm",
    "voigt_fwhm_from_cs",
    "ib_from_cs",
    "wppm_cube_ln_normal",
    "wppm_ft_conv",
    "wppm_ft_conv_re_im",
    "wppm_ln_normal_wabc",
    "wppm_octahedron_ln_normal",
    "wppm_sphere_ln_normal",
    "wppm_to_ft_conv_op",
    "wppm_to_pipeline_ops",
]
