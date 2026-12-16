"""Complex crystallographic structure factors (X-ray, anomalous, Flack, neutron, iso/aniso ADPs)."""

from __future__ import annotations

from dataclasses import dataclass
import functools
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from crystra.crystal.hkl import HklTable, UnitCell
from crystra.crystal.scattering import AtomAnomOverride, ScatteringFactorProvider
from crystra.crystal.symmetry import SpaceGroup
from crystra.crystal.wyckoff import _get_sg_rt_entry, constrain_adp, constrain_site, periodic_diff, u6_to_mat
from crystra.data.registry import DataRegistry, get_default_registry


def _lazy_sf_njit(*njit_args: Any, **njit_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Defer ``import numba`` until first fallback invocation while preserving ``.py_func``."""

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        compiled: Any = None

        @functools.wraps(fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            nonlocal compiled
            if compiled is None:
                try:
                    from numba import njit as _nb_njit  # type: ignore[import-untyped]

                    compiled = _nb_njit(*njit_args, **njit_kwargs)(fn)
                except ImportError:  # pragma: no cover
                    compiled = fn
                globals()[fn.__name__] = compiled
            return compiled(*args, **kwargs)

        _wrapper.py_func = fn  # type: ignore[attr-defined]
        return _wrapper

    return _decorator


@_lazy_sf_njit(cache=True)
def _site_sf_iso_njit(
    hkl_mat: np.ndarray,
    orbit: np.ndarray,
    s2_vals: np.ndarray,
    beq: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = hkl_mat.shape[0]
    m = orbit.shape[0]
    a_out = np.empty(n, dtype=np.float64)
    b_out = np.empty(n, dtype=np.float64)
    two_pi = 6.283185307179586
    for i in range(n):
        hi = hkl_mat[i, 0]
        ki = hkl_mat[i, 1]
        li = hkl_mat[i, 2]
        ex = -beq * s2_vals[i]
        if ex > 700.0:
            ex = 700.0
        elif ex < -700.0:
            ex = -700.0
        t_iso = math.exp(ex)
        sa = 0.0
        sb = 0.0
        for e in range(m):
            ph = two_pi * (hi * orbit[e, 0] + ki * orbit[e, 1] + li * orbit[e, 2])
            sa += math.cos(ph)
            sb += math.sin(ph)
        a_out[i] = t_iso * sa
        b_out[i] = t_iso * sb
    return a_out, b_out


@_lazy_sf_njit(cache=True)
def _site_sf_aniso_njit(
    hkl_mat: np.ndarray,
    orbit: np.ndarray,
    q_cart: np.ndarray,
    u_stack: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n = hkl_mat.shape[0]
    m = orbit.shape[0]
    a_out = np.empty(n, dtype=np.float64)
    b_out = np.empty(n, dtype=np.float64)
    two_pi = 6.283185307179586
    m_2pi2 = -19.739208802178716  # -2 * pi^2
    for i in range(n):
        hi = hkl_mat[i, 0]
        ki = hkl_mat[i, 1]
        li = hkl_mat[i, 2]
        qx = q_cart[i, 0]
        qy = q_cart[i, 1]
        qz = q_cart[i, 2]
        sa = 0.0
        sb = 0.0
        for e in range(m):
            ph = two_pi * (hi * orbit[e, 0] + ki * orbit[e, 1] + li * orbit[e, 2])
            q_u_q = (
                qx * (u_stack[e, 0, 0] * qx + u_stack[e, 0, 1] * qy + u_stack[e, 0, 2] * qz)
                + qy * (u_stack[e, 1, 0] * qx + u_stack[e, 1, 1] * qy + u_stack[e, 1, 2] * qz)
                + qz * (u_stack[e, 2, 0] * qx + u_stack[e, 2, 1] * qy + u_stack[e, 2, 2] * qz)
            )
            ex = m_2pi2 * q_u_q
            if ex > 700.0:
                ex = 700.0
            elif ex < -700.0:
                ex = -700.0
            te = math.exp(ex)
            sa += te * math.cos(ph)
            sb += te * math.sin(ph)
        a_out[i] = sa
        b_out[i] = sb
    return a_out, b_out


def _get_native_sf_physics() -> Any:
    from crystra._native import get_core

    core = get_core()
    return core.physics if core is not None else None


@dataclass(frozen=True)
class SiteModel:
    """Asymmetric-unit crystallographic site for structure factor calculation."""

    xyz: tuple[float, float, float]
    occupancies: tuple[tuple[str, float], ...] = ()
    beq: float = 0.0
    u6: tuple[float, float, float, float, float, float] | None = None
    label: str = ""
    species: str | None = None
    occ: float = 1.0

    def __post_init__(self) -> None:
        raw_xyz = self.xyz
        if (
            type(raw_xyz) is tuple
            and len(raw_xyz) == 3
            and type(raw_xyz[0]) is float
            and type(raw_xyz[1]) is float
            and type(raw_xyz[2]) is float
        ):
            x0, y0, z0 = raw_xyz
            if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(z0)):
                raise ValueError(f"SiteModel xyz must be 3 finite floats, got {self.xyz!r}")
            raw_occ = self.occupancies
            if (
                raw_occ
                and type(raw_occ) is tuple
                and self.species is None
                and type(self.beq) is float
                and math.isfinite(self.beq)
                and self.u6 is None
                and type(self.label) is str
                and type(self.occ) is float
            ):
                if len(raw_occ) == 1:
                    _sp0, _ov0 = raw_occ[0]
                    if type(_sp0) is str and type(_ov0) is float and math.isfinite(_ov0):
                        return
                else:
                    ok_o = True
                    for _sp, _ov in raw_occ:
                        if type(_sp) is not str or type(_ov) is not float or not math.isfinite(_ov):
                            ok_o = False
                            break
                    if ok_o:
                        return
            xyz_tup = raw_xyz
        else:
            xyz_arr = np.asarray(raw_xyz, dtype=np.float64)
            if xyz_arr.shape != (3,) or not np.all(np.isfinite(xyz_arr)):
                raise ValueError(f"SiteModel xyz must be 3 finite floats, got {self.xyz!r}")
            xyz_tup = (float(xyz_arr[0]), float(xyz_arr[1]), float(xyz_arr[2]))

        if self.occupancies:
            if self.species is not None:
                raise ValueError("Provide either 'occupancies' or 'species', not both.")
            raw_occ = self.occupancies
            if type(raw_occ) is tuple:
                if len(raw_occ) == 1:
                    _sp0, _ov0 = raw_occ[0]
                    if type(_sp0) is str and type(_ov0) is float and math.isfinite(_ov0):
                        occ_tup = raw_occ
                    else:
                        ov_f0 = float(_ov0)
                        if not math.isfinite(ov_f0):
                            raise ValueError(f"Non-finite occupancy for {_sp0!r}: {_ov0!r}")
                        occ_tup = ((str(_sp0), ov_f0),)
                elif all(isinstance(sp, str) and type(ov) is float and math.isfinite(ov) for sp, ov in raw_occ):
                    occ_tup = raw_occ
                else:
                    occ_list: list[tuple[str, float]] = []
                    for sp, ov in raw_occ:
                        ov_f = float(ov)
                        if not math.isfinite(ov_f):
                            raise ValueError(f"Non-finite occupancy for {sp!r}: {ov!r}")
                        occ_list.append((str(sp), ov_f))
                    occ_tup = tuple(occ_list)
            else:
                occ_list = []
                for sp, ov in raw_occ:
                    ov_f = float(ov)
                    if not math.isfinite(ov_f):
                        raise ValueError(f"Non-finite occupancy for {sp!r}: {ov!r}")
                    occ_list.append((str(sp), ov_f))
                occ_tup = tuple(occ_list)
        elif self.species is not None:
            ov_f = float(self.occ)
            if not math.isfinite(ov_f):
                raise ValueError(f"Non-finite occupancy for {self.species!r}: {self.occ!r}")
            occ_tup = ((str(self.species), ov_f),)
        else:
            occ_tup = ()

        if type(self.beq) is float:
            beq_f = self.beq
        else:
            beq_f = float(self.beq)
        if not math.isfinite(beq_f):
            raise ValueError(f"SiteModel beq must be finite, got {self.beq!r}")

        u6_tup: tuple[float, float, float, float, float, float] | None = None
        if self.u6 is not None:
            u_arr = np.asarray(self.u6, dtype=np.float64)
            if u_arr.shape != (6,) or not np.all(np.isfinite(u_arr)):
                raise ValueError(f"SiteModel u6 must be 6 finite floats, got {self.u6!r}")
            u6_tup = tuple(float(v) for v in u_arr)  # type: ignore[assignment]
            object.__setattr__(self, "u6", u6_tup)

        if xyz_tup is not self.xyz:
            object.__setattr__(self, "xyz", xyz_tup)
        if occ_tup is not self.occupancies:
            object.__setattr__(self, "occupancies", occ_tup)
        if beq_f is not self.beq:
            object.__setattr__(self, "beq", beq_f)
        if type(self.label) is not str:
            object.__setattr__(self, "label", str(self.label))
        if type(self.occ) is not float:
            object.__setattr__(self, "occ", float(self.occ))

    @classmethod
    def _from_validated(
        cls,
        xyz: tuple[float, float, float],
        occupancies: tuple[tuple[str, float], ...],
        beq: float = 0.0,
        u6: tuple[float, float, float, float, float, float] | None = None,
        label: str = "",
    ) -> "SiteModel":
        obj = object.__new__(cls)
        object.__setattr__(obj, "xyz", xyz)
        object.__setattr__(obj, "occupancies", occupancies)
        object.__setattr__(obj, "beq", beq)
        object.__setattr__(obj, "u6", u6)
        object.__setattr__(obj, "label", label)
        object.__setattr__(obj, "species", None)
        object.__setattr__(obj, "occ", 1.0)
        return obj


@dataclass(frozen=True)
class StructureFactorResult:
    """Structure factor decomposition and squared amplitudes across N reflections."""

    A01: np.ndarray
    A11: np.ndarray
    B01: np.ndarray
    B11: np.ndarray
    F_real: np.ndarray
    F_imag: np.ndarray
    F2: np.ndarray
    F2_plus: np.ndarray
    F2_minus: np.ndarray
    F2_merged: np.ndarray
    F2_flack: np.ndarray | None
    Q1: np.ndarray
    Q2: np.ndarray
    phase_angles: np.ndarray

    def __len__(self) -> int:
        return int(self.F2.shape[0])


def _orbit_operator_rotations(
    sg: SpaceGroup,
    xyz_proj: np.ndarray,
    orbit: np.ndarray,
) -> np.ndarray:
    """Return (M_site, 3, 3) float64 rotation matrices R_{s,e} generating each orbit point."""
    ops = sg.ops
    m_site = orbit.shape[0]
    _, r_all, t_all, _, _, _, _ = _get_sg_rt_entry(sg)
    rot_stack = np.empty((m_site, 3, 3), dtype=np.float64)
    imgs = (r_all @ xyz_proj) + t_all  # (|G|, 3)
    diffs = imgs[None, :, :] - orbit[:, None, :]
    diffs -= np.round(diffs)
    max_abs = np.max(np.abs(diffs), axis=2)
    best_idx_arr = np.argmin(max_abs, axis=1)
    best_err_arr = max_abs[np.arange(m_site), best_idx_arr]
    if float(np.max(best_err_arr)) <= 1e-5:
        return np.array(r_all[best_idx_arr], dtype=np.float64, copy=True)

    rot_stack = np.empty((m_site, 3, 3), dtype=np.float64)
    for e_idx in range(m_site):
        best = int(best_idx_arr[e_idx])
        if float(best_err_arr[e_idx]) > 1e-5:
            # Fallback using periodic_diff loop for safety
            best_idx = 0
            best_err = float("inf")
            for g_idx, op in enumerate(ops):
                err = float(np.max(np.abs(periodic_diff(op.R @ xyz_proj + op.t, orbit[e_idx]))))
                if err < best_err:
                    best_err = err
                    best_idx = g_idx
            best = best_idx
        rot_stack[e_idx] = r_all[best]
    return rot_stack


_SF_PROVIDER_BY_REG_CACHE: dict[int, tuple[DataRegistry, ScatteringFactorProvider]] = {}
_RAD_MODE_CACHE: dict[tuple[int, str], str] = {}
_SF_ORBITS_CACHE: dict[Any, Any] = {}
_SF_STAB_ORBIT_CACHE: dict[Any, Any] = {}
_SFG_STAB_ORBIT_CACHE: dict[Any, Any] = {}


def _build_stab_orbit_plan(
    sg: SpaceGroup,
    r_all: np.ndarray,
    t_all: np.ndarray,
    xyz_mat: np.ndarray,
    stab_mask: np.ndarray,
    site_tol: float,
    *,
    with_grad: bool,
) -> tuple[Any, ...] | None:
    n_valid = int(xyz_mat.shape[0])
    n_sg_ops = len(sg.ops)
    r_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    sidx_parts: list[np.ndarray] = []
    offs: list[int] = [0]
    p_xyz_list: list[np.ndarray] | None = [] if with_grad else None
    eye3_9 = np.eye(3, dtype=np.float64).reshape(9)
    all_idx = np.arange(n_sg_ops, dtype=np.intp)
    for i in range(n_valid):
        if not bool(np.any(stab_mask[i])):
            c_idx = all_idx
            m_site = n_sg_ops
            if p_xyz_list is not None:
                p_xyz_list.append(eye3_9)
        else:
            xyz_i = (float(xyz_mat[i, 0]), float(xyz_mat[i, 1]), float(xyz_mat[i, 2]))
            sr = constrain_site(sg, xyz_i, tol=site_tol)
            orb_i = np.asarray(sr.orbit, dtype=np.float64)
            m_site = int(orb_i.shape[0])
            imgs_i = (r_all @ np.asarray(sr.xyz_projected, dtype=np.float64)) + t_all
            df_i = imgs_i[None, :, :] - orb_i[:, None, :]
            df_i -= np.round(df_i)
            ma_i = np.max(np.abs(df_i), axis=2)
            c_idx = np.argmin(ma_i, axis=1)
            if float(np.max(ma_i[np.arange(m_site), c_idx])) > 1e-12:
                return None
            if p_xyz_list is not None:
                p_m = np.zeros((3, 3), dtype=np.float64)
                for ck, fj in enumerate(sr.free_indices):
                    p_m[:, fj] = sr.basis_matrix[:, ck]
                p_xyz_list.append(np.ascontiguousarray(p_m.reshape(9), dtype=np.float64))
        r_parts.append(r_all[c_idx])
        t_parts.append(t_all[c_idx])
        sidx_parts.append(np.full(m_site, i, dtype=np.intp))
        offs.append(offs[-1] + m_site)
    plan_r = np.ascontiguousarray(np.concatenate(r_parts, axis=0), dtype=np.float64)
    plan_t = np.ascontiguousarray(np.concatenate(t_parts, axis=0), dtype=np.float64)
    plan_sidx = np.ascontiguousarray(np.concatenate(sidx_parts, axis=0), dtype=np.intp)
    m_tot = int(plan_r.shape[0])
    orbit_offs_arr = np.asarray(offs, dtype=np.int64)
    is_aniso_arr = np.zeros(n_valid, dtype=np.int8)
    all_u_stack = np.zeros((m_tot, 9), dtype=np.float64)
    if with_grad:
        assert p_xyz_list is not None
        all_rot_stack = np.ascontiguousarray(plan_r.reshape(m_tot, 9), dtype=np.float64)
        site_p_xyz = np.ascontiguousarray(np.vstack(p_xyz_list), dtype=np.float64)
        site_p_adp = np.zeros((n_valid, 36), dtype=np.float64)
        return (sg, plan_r, plan_t, plan_sidx, orbit_offs_arr, is_aniso_arr, all_u_stack, all_rot_stack, site_p_xyz, site_p_adp)
    return (sg, plan_r, plan_t, plan_sidx, orbit_offs_arr, is_aniso_arr, all_u_stack)


def _get_cached_sf_provider(data_reg: DataRegistry | None) -> ScatteringFactorProvider:
    reg = data_reg if data_reg is not None else get_default_registry()
    key = id(reg)
    hit = _SF_PROVIDER_BY_REG_CACHE.get(key)
    if hit is not None and hit[0] is reg:
        return hit[1]
    if len(_SF_PROVIDER_BY_REG_CACHE) > 32:
        _SF_PROVIDER_BY_REG_CACHE.clear()
    prov = ScatteringFactorProvider(data_reg=reg)
    _SF_PROVIDER_BY_REG_CACHE[key] = (reg, prov)
    return prov


def _validate_radiation_mode(radiation: str, provider: ScatteringFactorProvider) -> str:
    rad_s = str(radiation).strip()
    rad_low = rad_s.lower()
    if rad_low in ("xray", "neutron"):
        return rad_low
    ckey = (id(provider.data_reg), rad_s)
    hit = _RAD_MODE_CACHE.get(ckey)
    if hit is not None:
        return hit
    # Allow named characteristic radiations present in anomdisp.json (e.g. "CuKa1", "MoKa1")
    data = provider.data_reg._load_json("anomdisp.json")
    for entry in data["radiations"]:
        rname = str(entry["name"]).lower()
        if rname == rad_low or rname == f"{rad_low}ka1":
            if len(_RAD_MODE_CACHE) > 128:
                _RAD_MODE_CACHE.clear()
            _RAD_MODE_CACHE[ckey] = rad_s
            return rad_s
    raise ValueError(f"Unsupported radiation mode: {radiation!r}")


def compute_structure_factors(
    hkls: HklTable,
    sites: Sequence[SiteModel],
    cell: UnitCell,
    sg: SpaceGroup,
    radiation: str = "xray",
    wavelength: float | Sequence[float] | np.ndarray | None = None,
    data_reg: DataRegistry | None = None,
    flack: float | None = None,
    scale_occ: float = 1.0,
    no_f11: bool = False,
    nine_param: bool = False,
    use_tube_dispersion: bool = False,
    energies_ev: float | Sequence[float] | np.ndarray | None = None,
    atom_overrides: Mapping[
        str, AtomAnomOverride | tuple[float | None, float | None, float | None]
    ] | None = None,
    ignore_friedel_differences: bool | None = None,
    symmetrize_adp: bool = True,
    site_tol: float = 1e-4,
    out_of_range_mode: str = "zero",
) -> StructureFactorResult:
    """
    Compute complex structure factors (A01, A11, B01, B11, F2, F2_plus, F2_minus, F2_flack).

    Uses unique Wyckoff orbit expansion from sg.ops, TOPAS occupancy convention
    (occ * scale_occ per unique orbit copy), isotropic exp(-beq * s^2) or anisotropic
    exp(-2 * pi^2 * h^T D* (R_e U_0 R_e^T) D* h) Debye-Waller factors, and TOPAS
    A01/A11/B01/B11 Friedel decomposition.
    """
    scale_occ_f = float(scale_occ)
    if not math.isfinite(scale_occ_f):
        raise ValueError(f"scale_occ must be finite, got {scale_occ!r}")

    flack_f: float | None = None
    if flack is not None:
        flack_f = float(flack)
        if not math.isfinite(flack_f):
            raise ValueError(f"flack must be finite, got {flack!r}")

    provider = _get_cached_sf_provider(data_reg)
    rad_mode = _validate_radiation_mode(radiation, provider)

    n_refl = len(hkls)
    if wavelength is not None:
        wl_arr = np.asarray(wavelength, dtype=np.float64)
        if np.ndim(wl_arr) == 0:
            wl_val = float(wl_arr)
            if not math.isfinite(wl_val) or wl_val <= 0.0:
                raise ValueError(f"wavelength must be finite and positive, got {wavelength!r}")
        else:
            if wl_arr.shape != (n_refl,):
                raise ValueError(f"wavelength shape {wl_arr.shape} != ({n_refl},).")
            if np.any(~np.isfinite(wl_arr)) or np.any(wl_arr <= 0.0):
                raise ValueError("All wavelength entries must be finite and positive.")

    if energies_ev is not None:
        e_arr = np.asarray(energies_ev, dtype=np.float64)
        if np.ndim(e_arr) == 0:
            e_val = float(e_arr)
            if not math.isfinite(e_val) or e_val <= 0.0:
                raise ValueError(f"energies_ev must be finite and positive, got {energies_ev!r}")
        else:
            if e_arr.shape != (n_refl,):
                raise ValueError(f"energies_ev shape {e_arr.shape} != ({n_refl},).")
            if np.any(~np.isfinite(e_arr)) or np.any(e_arr <= 0.0):
                raise ValueError("All energies_ev entries must be finite and positive.")

    if n_refl == 0:
        empty = np.empty(0, dtype=np.float64)
        return StructureFactorResult(
            A01=empty,
            A11=empty.copy(),
            B01=empty.copy(),
            B11=empty.copy(),
            F_real=empty.copy(),
            F_imag=empty.copy(),
            F2=empty.copy(),
            F2_plus=empty.copy(),
            F2_minus=empty.copy(),
            F2_merged=empty.copy(),
            F2_flack=empty.copy() if flack_f is not None else None,
            Q1=empty.copy(),
            Q2=empty.copy(),
            phase_angles=empty.copy(),
        )

    _sf_ck = None
    if atom_overrides is None and not isinstance(wavelength, np.ndarray) and not isinstance(energies_ev, np.ndarray):
        try:
            _wl_k = tuple(wavelength) if isinstance(wavelength, Sequence) and not isinstance(wavelength, (str, bytes)) else wavelength
            _en_k = tuple(energies_ev) if isinstance(energies_ev, Sequence) and not isinstance(energies_ev, (str, bytes)) else energies_ev
            _sf_ck = (
                id(hkls.h),
                n_refl,
                float(cell.a), float(cell.b), float(cell.c),
                float(cell.al), float(cell.be), float(cell.ga),
                id(data_reg),
                rad_mode,
                _wl_k,
                _en_k,
                bool(nine_param),
                bool(use_tube_dispersion),
                bool(no_f11),
                out_of_range_mode,
            )
        except TypeError:
            _sf_ck = None
    _sf_entry = _SF_SCATT_CACHE.get(_sf_ck) if _sf_ck is not None else None
    if _sf_entry is not None and _sf_entry[0]() is hkls.h and _sf_entry[1] is hkls.d_spacing:
        _, _, hkl_mat, s_vals, s2_vals, q_cart, scattering_cache = _sf_entry
    else:
        _hkl_mat_cache = globals().setdefault("_SF_HKL_MAT_CACHE", {})
        _hm_entry = _hkl_mat_cache.get((id(hkls.h), n_refl))
        if _hm_entry is not None and _hm_entry[0]() is hkls.h:
            hkl_mat = _hm_entry[1]
        else:
            import weakref as _wr_hm
            hkl_mat = np.ascontiguousarray(hkls.hkl_array, dtype=np.float64)  # (N, 3)
            if len(_hkl_mat_cache) >= 256:
                _hkl_mat_cache.clear()
            try:
                _hkl_mat_cache[(id(hkls.h), n_refl)] = (_wr_hm.ref(hkls.h), hkl_mat)
            except TypeError:
                pass
        s_vals = np.ascontiguousarray(hkls.s_values, dtype=np.float64)  # (N,)
        s2_vals = np.ascontiguousarray(s_vals * s_vals, dtype=np.float64)
        D_star = np.diag(np.array(cell.reciprocal_lengths, dtype=np.float64))
        q_cart = np.ascontiguousarray(hkl_mat @ D_star, dtype=np.float64)  # (N, 3)
        if rad_mode == "neutron" and atom_overrides is None:
            _nsc_root = getattr(provider, "_neutron_scatt_cache", None)
            if _nsc_root is None:
                _nsc_root = {}
                try:
                    setattr(provider, "_neutron_scatt_cache", _nsc_root)
                except Exception:
                    pass
            _nsc_k = (n_refl, bool(no_f11), out_of_range_mode)
            scattering_cache = _nsc_root.get(_nsc_k)
            if scattering_cache is None:
                scattering_cache = {}
                if len(_nsc_root) >= 128:
                    _nsc_root.clear()
                _nsc_root[_nsc_k] = scattering_cache
        else:
            scattering_cache = {}
        if _sf_ck is not None:
            import weakref
            if len(_SF_SCATT_CACHE) >= 256:
                _SF_SCATT_CACHE.clear()
            try:
                _SF_SCATT_CACHE[_sf_ck] = (weakref.ref(hkls.h), hkls.d_spacing, hkl_mat, s_vals, s2_vals, q_cart, scattering_cache)
            except TypeError:
                pass

    phys = _get_native_sf_physics()
    if phys is not None and sites:
        orbits_list: list[np.ndarray] = []
        orbit_offs: list[int] = [0]
        is_aniso_list: list[int] = []
        beq_list: list[float] = []
        u_stack_list: list[np.ndarray] = []
        f_re_rows: list[np.ndarray] = []
        f_im_rows: list[np.ndarray] = []

        n_sg_ops, r_all_sf, t_all_sf, r_non_id_sf, t_non_id_sf, is_pure_trans_sg, _constrain_site_cache = _get_sf_sg_meta(sg, site_tol)
        t_sg = t_all_sf if is_pure_trans_sg else np.empty((0, 3), dtype=np.float64)
        occ_f_cache: dict[tuple[tuple[str, float], ...], tuple[np.ndarray, np.ndarray]] = {}

        _is_const_neutron = (rad_mode == "neutron" and atom_overrides is None and not nine_param)
        _sf_f_cache = globals().setdefault("_SF_F_CACHE", {})
        occ_sig = tuple(s.occupancies for s in sites)
        _sf_site_f_cache = globals().setdefault("_SF_SITE_F_CACHE", {})
        _ssf_k = (id(scattering_cache), float(scale_occ_f), occ_sig)
        _ssf_hit = _sf_site_f_cache.get(_ssf_k)
        if _ssf_hit is not None and _ssf_hit[0] is scattering_cache:
            _valid_idx = _ssf_hit[1]
            site_f_re, site_f_im = _ssf_hit[2], _ssf_hit[3]
            valid_sites_and_f: list[tuple[SiteModel, Any, Any]] = [(sites[s_i], None, None) for s_i in _valid_idx]
            all_no_u6 = all(s.u6 is None for s, _, _ in valid_sites_and_f)
            n_valid = len(valid_sites_and_f)
        else:
            _sf_sp_cache = globals().setdefault("_SF_SP_CACHE", {})
            _sp_sig = tuple(
                tuple(sp for sp, _ in s.occupancies) if s.occupancies else ()
                for s in sites
            )
            _sp_k = (id(scattering_cache), float(scale_occ_f), _sp_sig)
            _sp_hit = _sf_sp_cache.get(_sp_k) if scale_occ_f != 0.0 else None
            if _sp_hit is not None and _sp_hit[0] is scattering_cache:
                _sp_site_meta, _all_sp_re, _all_sp_im, _sp_single_pack = _sp_hit[1], _sp_hit[2], _sp_hit[3], _sp_hit[4]
                if _sp_single_pack is not None:
                    _sre_f, _sim_f, _sidx_f = _sp_single_pack
                    _ws_f = [float(sites[_i_s].occupancies[_sp_i_s][1]) for _i_s, _sp_i_s in enumerate(_sidx_f)]
                    if all(_w_f != 0.0 for _w_f in _ws_f):
                        _w_col_arr = np.asarray(_ws_f, dtype=np.float64)[:, None]
                        site_f_re = _sre_f * _w_col_arr
                        site_f_im = _sim_f * _w_col_arr
                        valid_sites_and_f = [(s, None, None) for s in sites]
                        all_no_u6 = all(s.u6 is None for s in sites)
                        n_valid = len(sites)
                    else:
                        _sp_single_pack = None
                if _sp_single_pack is None:
                    valid_sites_and_f = []
                    _single_rows: list[int] = []
                    _single_ws: list[float] = []
                    _multi_terms: list[tuple[int, list[tuple[int, float]]]] = []
                    all_no_u6 = True
                    for _si_m, _terms_m in _sp_site_meta:
                        _site_m = sites[_si_m]
                        _occs_m = _site_m.occupancies
                        if len(_terms_m) == 1:
                            _sp_i0, _r0 = _terms_m[0]
                            _w0 = float(_occs_m[_sp_i0][1])
                            if _w0 * scale_occ_f == 0.0:
                                continue
                            if _site_m.u6 is not None:
                                all_no_u6 = False
                            _single_rows.append(_r0)
                            _single_ws.append(_w0)
                            valid_sites_and_f.append((_site_m, None, None))
                        else:
                            _nz_t = [
                                (_r_k, float(_occs_m[_sp_ik][1]))
                                for _sp_ik, _r_k in _terms_m
                                if float(_occs_m[_sp_ik][1]) * scale_occ_f != 0.0
                            ]
                            if not _nz_t:
                                continue
                            if _site_m.u6 is not None:
                                all_no_u6 = False
                            _v_pos = len(valid_sites_and_f)
                            _single_rows.append(0)
                            _single_ws.append(0.0)
                            _multi_terms.append((_v_pos, _nz_t))
                            valid_sites_and_f.append((_site_m, None, None))
                    n_valid = len(valid_sites_and_f)
                    if n_valid > 0:
                        if not _multi_terms:
                            _r_idx_arr = np.asarray(_single_rows, dtype=np.intp)
                            _w_col_arr = np.asarray(_single_ws, dtype=np.float64)[:, None]
                            site_f_re = _all_sp_re[_r_idx_arr] * _w_col_arr
                            site_f_im = _all_sp_im[_r_idx_arr] * _w_col_arr
                        else:
                            site_f_re = np.empty((n_valid, n_refl), dtype=np.float64)
                            site_f_im = np.empty((n_valid, n_refl), dtype=np.float64)
                            for _v_i in range(n_valid):
                                _w_i = _single_ws[_v_i]
                                if _w_i != 0.0:
                                    _r_i = _single_rows[_v_i]
                                    site_f_re[_v_i] = _w_i * _all_sp_re[_r_i]
                                    site_f_im[_v_i] = _w_i * _all_sp_im[_r_i]
                            for _v_i, _nz_t in _multi_terms:
                                _r0_m, _w0_m = _nz_t[0]
                                _fre_v = _w0_m * _all_sp_re[_r0_m]
                                _fim_v = _w0_m * _all_sp_im[_r0_m]
                                for _rk_m, _wk_m in _nz_t[1:]:
                                    _fre_v = _fre_v + _wk_m * _all_sp_re[_rk_m]
                                    _fim_v = _fim_v + _wk_m * _all_sp_im[_rk_m]
                                site_f_re[_v_i] = _fre_v
                                site_f_im[_v_i] = _fim_v
                    else:
                        site_f_re = np.zeros((0, n_refl), dtype=np.float64)
                        site_f_im = np.zeros((0, n_refl), dtype=np.float64)
            else:
                valid_sites_and_f = []
                _valid_indices_f: list[int] = []
                occ_norms_all: list[tuple[tuple[str, float], ...]] = []
                _sp_meta_build: list[tuple[int, tuple[tuple[int, int], ...]]] = []
                _sp_row_map_f: dict[str, int] = {}
                _sp_re_rows_f: list[np.ndarray] = []
                _sp_im_rows_f: list[np.ndarray] = []
                all_no_u6 = True
                for s_i, site in enumerate(sites):
                    if not site.occupancies:
                        continue
                    _terms_s: list[tuple[int, int]] = []
                    _occ_items_s: list[tuple[str, float]] = []
                    for _sp_idx_s, (sp, occ_val) in enumerate(site.occupancies):
                        sp_key = sp.strip()
                        if sp_key.strip('"\'').lower() in ("", "dummy"):
                            continue
                        if sp_key not in scattering_cache:
                            scattering_cache[sp_key] = provider.resolve_atom_scattering(
                                sp_key,
                                s_vals,
                                radiation=rad_mode,
                                wavelength=wavelength,
                                energies_ev=energies_ev,
                                nine_param=nine_param,
                                use_tube_dispersion=use_tube_dispersion,
                                no_f11=no_f11,
                                out_of_range_mode=out_of_range_mode,
                                atom_overrides=atom_overrides,
                            )
                        _r_id_s = _sp_row_map_f.get(sp_key)
                        if _r_id_s is None:
                            _fre_raw, _fim_raw = scattering_cache[sp_key]
                            _r_id_s = len(_sp_re_rows_f)
                            _sp_row_map_f[sp_key] = _r_id_s
                            _sp_re_rows_f.append(np.ascontiguousarray(scale_occ_f * _fre_raw, dtype=np.float64))
                            _sp_im_rows_f.append(np.ascontiguousarray(scale_occ_f * _fim_raw, dtype=np.float64))
                        _terms_s.append((_sp_idx_s, _r_id_s))
                        if occ_val * scale_occ_f != 0.0:
                            _occ_items_s.append((sp_key, float(occ_val * scale_occ_f)))
                    if _terms_s:
                        _sp_meta_build.append((s_i, tuple(_terms_s)))
                    occ_norm = tuple(_occ_items_s)
                    if not occ_norm:
                        continue
                    if site.u6 is not None:
                        all_no_u6 = False
                    occ_norms_all.append(occ_norm)
                    valid_sites_and_f.append((site, occ_norm, None))
                    _valid_indices_f.append(s_i)
                if scale_occ_f != 0.0 and _sp_re_rows_f:
                    if len(_sf_sp_cache) > 256:
                        _sf_sp_cache.clear()
                    _all_sp_re_mat = np.ascontiguousarray(np.vstack(_sp_re_rows_f), dtype=np.float64)
                    _all_sp_im_mat = np.ascontiguousarray(np.vstack(_sp_im_rows_f), dtype=np.float64)
                    _sp_single_pack_b: Any = None
                    if len(_sp_meta_build) == len(sites) and all(len(_tm) == 1 for _, _tm in _sp_meta_build):
                        _srows_b = np.asarray([_tm[0][1] for _, _tm in _sp_meta_build], dtype=np.intp)
                        _sp_single_pack_b = (
                            np.ascontiguousarray(_all_sp_re_mat[_srows_b], dtype=np.float64),
                            np.ascontiguousarray(_all_sp_im_mat[_srows_b], dtype=np.float64),
                            tuple(_tm[0][0] for _, _tm in _sp_meta_build),
                        )
                    _sf_sp_cache[_sp_k] = (
                        scattering_cache,
                        tuple(_sp_meta_build),
                        _all_sp_re_mat,
                        _all_sp_im_mat,
                        _sp_single_pack_b,
                    )
                n_valid = len(valid_sites_and_f)
                if valid_sites_and_f:
                    _sff_key = (n_refl, tuple(occ_norms_all)) if _is_const_neutron else None
                    _sff_hit = _sf_f_cache.get(_sff_key) if _sff_key is not None else None
                    if _sff_hit is not None:
                        site_f_re, site_f_im = _sff_hit
                    else:
                        site_f_re = np.empty((n_valid, n_refl), dtype=np.float64)
                        site_f_im = np.empty((n_valid, n_refl), dtype=np.float64)
                        for idx_v, (_, occ_norm, _) in enumerate(valid_sites_and_f):
                            cached_f = occ_f_cache.get(occ_norm)
                            if cached_f is not None:
                                f_re_s, f_im_s = cached_f
                            else:
                                f_re_s = np.zeros(n_refl, dtype=np.float64)
                                f_im_s = np.zeros(n_refl, dtype=np.float64)
                                for sp_key, eff_occ in occ_norm:
                                    f_re_sp, f_im_sp = scattering_cache[sp_key]
                                    f_re_s += eff_occ * f_re_sp
                                    f_im_s += eff_occ * f_im_sp
                                occ_f_cache[occ_norm] = (f_re_s, f_im_s)
                            site_f_re[idx_v] = f_re_s
                            site_f_im[idx_v] = f_im_s
                        if _sff_key is not None:
                            if len(_sf_f_cache) > 256:
                                _sf_f_cache.clear()
                            _sf_f_cache[_sff_key] = (site_f_re, site_f_im)
                    if len(_sf_site_f_cache) > 256:
                        _sf_site_f_cache.clear()
                    _sf_site_f_cache[_ssf_k] = (
                        scattering_cache,
                        tuple(_valid_indices_f),
                        site_f_re,
                        site_f_im,
                    )

        if valid_sites_and_f:
            _orb_cache = globals().setdefault("_SF_ORBITS_CACHE", {})
            _orb_ck = (
                id(sg),
                float(site_tol),
                bool(symmetrize_adp),
                tuple(
                    (
                        s.xyz if isinstance(s.xyz, tuple) else tuple(float(v) for v in s.xyz),
                        float(s.beq),
                        (s.u6 if isinstance(s.u6, tuple) else tuple(float(v) for v in s.u6)) if s.u6 is not None else None,
                    )
                    for s, _, _ in valid_sites_and_f
                ),
            )
            _orb_hit = _orb_cache.get(_orb_ck)
            if _orb_hit is not None:
                all_orbits, all_u_stack, orbit_offs_arr, is_aniso_arr, beq_arr = _orb_hit
            else:
                if is_pure_trans_sg and all_no_u6:
                    xyz_mat = np.array([s.xyz for s, _, _ in valid_sites_and_f], dtype=np.float64)
                    all_orbits = np.ascontiguousarray((xyz_mat[:, None, :] + t_sg[None, :, :]) % 1.0, dtype=np.float64).reshape(
                        n_valid * n_sg_ops, 3
                    )
                    orbit_offs_arr = np.arange(0, (n_valid + 1) * n_sg_ops, n_sg_ops, dtype=np.int64)
                    is_aniso_arr = np.zeros(n_valid, dtype=np.int8)
                    beq_arr = np.array([float(s.beq) for s, _, _ in valid_sites_and_f], dtype=np.float64)
                    all_u_stack = np.zeros((n_valid * n_sg_ops, 9), dtype=np.float64)
                    if len(_orb_cache) > 256:
                        _orb_cache.clear()
                    _orb_cache[_orb_ck] = (all_orbits, all_u_stack, orbit_offs_arr, is_aniso_arr, beq_arr)
                else:
                    _sf_gen_fast_done = False
                    if all_no_u6 and r_non_id_sf.shape[0] > 0:
                        _rf_ni_sf, _rf_all_sf = _get_sf_sg_r_flat(sg)
                        xyz_mat = np.array([s.xyz for s, _, _ in valid_sites_and_f], dtype=np.float64)
                        _diffs_all = (xyz_mat @ _rf_ni_sf).reshape(n_valid, r_non_id_sf.shape[0], 3) + t_non_id_sf[None, :, :] - xyz_mat[:, None, :]
                        _diffs_all -= np.round(_diffs_all)
                        _max_abs_sf = np.max(np.abs(_diffs_all), axis=2)
                        if float(np.min(_max_abs_sf)) > 2.5 * site_tol:
                            all_orbits = np.mod(
                                (xyz_mat @ _rf_all_sf).reshape(n_valid, n_sg_ops, 3) + t_all_sf[None, :, :],
                                1.0,
                            ).reshape(n_valid * n_sg_ops, 3)
                            _sf_stat_cache = globals().setdefault("_SF_GEN_STATIC_CACHE", {})
                            _sf_st_k = (n_valid, n_sg_ops)
                            _sf_st_hit = _sf_stat_cache.get(_sf_st_k)
                            if _sf_st_hit is None:
                                if len(_sf_stat_cache) > 256:
                                    _sf_stat_cache.clear()
                                _sf_st_hit = (
                                    np.arange(0, (n_valid + 1) * n_sg_ops, n_sg_ops, dtype=np.int64),
                                    np.zeros(n_valid, dtype=np.int8),
                                    np.zeros((n_valid * n_sg_ops, 9), dtype=np.float64),
                                )
                                _sf_stat_cache[_sf_st_k] = _sf_st_hit
                            orbit_offs_arr, is_aniso_arr, all_u_stack = _sf_st_hit
                            beq_arr = np.array([float(s.beq) for s, _, _ in valid_sites_and_f], dtype=np.float64)
                            if len(_orb_cache) > 256:
                                _orb_cache.clear()
                            _orb_cache[_orb_ck] = (all_orbits, all_u_stack, orbit_offs_arr, is_aniso_arr, beq_arr)
                            _sf_gen_fast_done = True
                        else:
                            _stab_m_sf = _max_abs_sf <= site_tol
                            if not bool(np.any((~_stab_m_sf) & (_max_abs_sf <= 2.5 * site_tol))) and (
                                not bool(np.any(_stab_m_sf)) or float(np.max(_max_abs_sf[_stab_m_sf])) <= 1e-13
                            ):
                                _st_k_sf = (id(sg), n_valid, float(site_tol), _stab_m_sf.tobytes())
                                _st_hit_sf = _SF_STAB_ORBIT_CACHE.get(_st_k_sf)
                                if _st_hit_sf is None or _st_hit_sf[0] is not sg:
                                    _st_hit_sf = _build_stab_orbit_plan(
                                        sg, r_all_sf, t_all_sf, xyz_mat, _stab_m_sf, site_tol, with_grad=False
                                    )
                                    if _st_hit_sf is not None:
                                        if len(_SF_STAB_ORBIT_CACHE) > 256:
                                            _SF_STAB_ORBIT_CACHE.clear()
                                        _SF_STAB_ORBIT_CACHE[_st_k_sf] = _st_hit_sf
                                if _st_hit_sf is not None:
                                    _, _pr_sf, _pt_sf, _ps_sf, orbit_offs_arr, is_aniso_arr, all_u_stack = _st_hit_sf
                                    all_orbits = np.mod(
                                        np.einsum("mij,mj->mi", _pr_sf, xyz_mat[_ps_sf]) + _pt_sf, 1.0
                                    )
                                    beq_arr = np.array([float(s.beq) for s, _, _ in valid_sites_and_f], dtype=np.float64)
                                    _sf_gen_fast_done = True
                    if not _sf_gen_fast_done:
                        for idx_v, (site, f_re_s, f_im_s) in enumerate(valid_sites_and_f):
                            if is_pure_trans_sg and site.u6 is None:
                                orbit = np.ascontiguousarray((np.asarray(site.xyz, dtype=np.float64)[None, :] + t_sg) % 1.0, dtype=np.float64)
                                m_site = n_sg_ops
                                orbits_list.append(orbit)
                                orbit_offs.append(orbit_offs[-1] + m_site)
                                is_aniso_list.append(0)
                                beq_list.append(float(site.beq))
                                u_stack_list.append(np.zeros((m_site, 9), dtype=np.float64))
                                continue

                            _cs_ck_s = (site.xyz, float(site_tol))
                            _cs_hit_s = _constrain_site_cache.get(_cs_ck_s)
                            if _cs_hit_s is not None:
                                site_res = _cs_hit_s
                                orbit = np.ascontiguousarray(site_res.orbit, dtype=np.float64)
                            else:
                                _fast_gen_ok = False
                                if r_non_id_sf.shape[0] > 0:
                                    _xa_s = np.asarray(site.xyz, dtype=np.float64)
                                    _df_s = (r_non_id_sf @ _xa_s + t_non_id_sf) - _xa_s[None, :]
                                    _df_s -= np.round(_df_s)
                                    if float(np.min(np.max(np.abs(_df_s), axis=1))) > 2.5 * site_tol:
                                        _orb_g = np.mod((r_all_sf @ _xa_s) + t_all_sf, 1.0)
                                        orbit = np.ascontiguousarray(_orb_g, dtype=np.float64)
                                        m_site = n_sg_ops
                                        _fast_gen_ok = True
                                        if site.u6 is not None:
                                            _u0_g = u6_to_mat(site.u6)
                                            _u_st_g = np.einsum("eij,jk,elk->eil", r_all_sf, _u0_g, r_all_sf)
                                            is_aniso_list.append(1)
                                            beq_list.append(0.0)
                                            u_stack_list.append(np.ascontiguousarray(_u_st_g.reshape(m_site, 9), dtype=np.float64))
                                        else:
                                            is_aniso_list.append(0)
                                            beq_list.append(float(site.beq))
                                            if not all_no_u6:
                                                u_stack_list.append(np.zeros((m_site, 9), dtype=np.float64))
                                        orbits_list.append(orbit)
                                        orbit_offs.append(orbit_offs[-1] + m_site)
                                        continue
                                if not _fast_gen_ok and all_no_u6 and site_tol <= 1e-9 and site.u6 is None and n_sg_ops > 1:
                                    _xa_sp = np.asarray(site.xyz, dtype=np.float64)
                                    _orb_raw = np.mod((r_all_sf @ _xa_sp) + t_all_sf, 1.0)
                                    _stab_d = _df_s if r_non_id_sf.shape[0] > 0 else np.empty((0, 3), dtype=np.float64)
                                    _max_sd = np.max(np.abs(_stab_d), axis=1) if _stab_d.shape[0] > 0 else np.empty(0, dtype=np.float64)
                                    if not np.any((_max_sd > 1e-14) & (_max_sd <= 1e-4)):
                                        _pd = _orb_raw[:, None, :] - _orb_raw[None, :, :]
                                        _pd -= np.round(_pd)
                                        _pm = np.max(np.abs(_pd), axis=2)
                                        if not np.any((_pm > 1e-14) & (_pm <= 1e-4)):
                                            _keep_idx: list[int] = []
                                            for _oi in range(n_sg_ops):
                                                if not any(_pm[_oi, _ki] <= 1e-14 for _ki in _keep_idx):
                                                    _keep_idx.append(_oi)
                                            orbit = np.ascontiguousarray(_orb_raw[_keep_idx], dtype=np.float64)
                                            m_site = len(_keep_idx)
                                            orbits_list.append(orbit)
                                            orbit_offs.append(orbit_offs[-1] + m_site)
                                            is_aniso_list.append(0)
                                            beq_list.append(float(site.beq))
                                            continue
                                site_res = constrain_site(sg, site.xyz, tol=site_tol)
                                if len(_constrain_site_cache) > 2048:
                                    _constrain_site_cache.clear()
                                _constrain_site_cache[_cs_ck_s] = site_res
                                orbit = np.ascontiguousarray(site_res.orbit, dtype=np.float64)
                            m_site = int(orbit.shape[0])
                            orbits_list.append(orbit)
                            orbit_offs.append(orbit_offs[-1] + m_site)
                            if site.u6 is not None:
                                if symmetrize_adp:
                                    adp_res = constrain_adp(sg, site_res.xyz_projected, u6=site.u6, tol=site_tol)
                                    assert adp_res.u6_projected is not None
                                    U_0 = u6_to_mat(adp_res.u6_projected)
                                else:
                                    U_0 = u6_to_mat(site.u6)
                                rot_stack = _orbit_operator_rotations(sg, site_res.xyz_projected, orbit)
                                U_stack = np.einsum("eij,jk,elk->eil", rot_stack, U_0, rot_stack)
                                is_aniso_list.append(1)
                                beq_list.append(0.0)
                                u_stack_list.append(np.ascontiguousarray(U_stack.reshape(m_site, 9), dtype=np.float64))
                            else:
                                is_aniso_list.append(0)
                                beq_list.append(float(site.beq))
                                if not all_no_u6:
                                    u_stack_list.append(np.zeros((m_site, 9), dtype=np.float64))
                        all_orbits = np.ascontiguousarray(np.vstack(orbits_list), dtype=np.float64)
                        all_u_stack = (
                            np.zeros((all_orbits.shape[0], 9), dtype=np.float64)
                            if all_no_u6
                            else np.ascontiguousarray(np.vstack(u_stack_list), dtype=np.float64)
                        )
                        orbit_offs_arr = np.asarray(orbit_offs, dtype=np.int64)
                        is_aniso_arr = (
                            np.zeros(len(beq_list), dtype=np.int8)
                            if all_no_u6
                            else np.asarray(is_aniso_list, dtype=np.int8)
                        )
                        beq_arr = np.asarray(beq_list, dtype=np.float64)
                        if len(_orb_cache) > 256:
                            _orb_cache.clear()
                        _orb_cache[_orb_ck] = (all_orbits, all_u_stack, orbit_offs_arr, is_aniso_arr, beq_arr)

            ign_mode = -1 if ignore_friedel_differences is None else (1 if ignore_friedel_differences else 0)
            res_dict = phys.compute_structure_factors_batch(
                hkl_mat,
                s2_vals,
                q_cart,
                all_orbits,
                orbit_offs_arr,
                is_aniso_arr,
                beq_arr,
                all_u_stack,
                site_f_re,
                site_f_im,
                float("nan") if flack_f is None else float(flack_f),
                bool(hkls.merge_friedel),
                int(ign_mode),
                False,
            )
            return StructureFactorResult(
                A01=res_dict["A01"],
                A11=res_dict["A11"],
                B01=res_dict["B01"],
                B11=res_dict["B11"],
                F_real=res_dict["F_real"],
                F_imag=res_dict["F_imag"],
                F2=res_dict["F2"],
                F2_plus=res_dict["F2_plus"],
                F2_minus=res_dict["F2_minus"],
                F2_merged=res_dict["F2_merged"],
                F2_flack=res_dict["F2_flack"],
                Q1=res_dict["Q1"],
                Q2=res_dict["Q2"],
                phase_angles=res_dict["phase_angles"],
            )

    A01 = np.zeros(n_refl, dtype=np.float64)
    A11 = np.zeros(n_refl, dtype=np.float64)
    B01 = np.zeros(n_refl, dtype=np.float64)
    B11 = np.zeros(n_refl, dtype=np.float64)

    for site in sites:
        a01_s, a11_s, b01_s, b11_s = compute_site_sf_components(
            site,
            hkl_mat=hkl_mat,
            s_vals=s_vals,
            s2_vals=s2_vals,
            q_cart=q_cart,
            sg=sg,
            provider=provider,
            rad_mode=rad_mode,
            wavelength=wavelength,
            energies_ev=energies_ev,
            scale_occ_f=scale_occ_f,
            nine_param=nine_param,
            use_tube_dispersion=use_tube_dispersion,
            no_f11=no_f11,
            out_of_range_mode=out_of_range_mode,
            atom_overrides=atom_overrides,
            site_tol=site_tol,
            symmetrize_adp=symmetrize_adp,
            scattering_cache=scattering_cache,
        )
        A01 += a01_s
        A11 += a11_s
        B01 += b01_s
        B11 += b11_s

    return assemble_sf_result(
        A01,
        A11,
        B01,
        B11,
        flack_f=flack_f,
        merge_friedel=hkls.merge_friedel,
        ignore_friedel_differences=ignore_friedel_differences,
    )


def compute_structure_factors_with_grad(
    hkls: HklTable,
    sites: Sequence[SiteModel],
    cell: UnitCell,
    sg: SpaceGroup,
    radiation: str = "xray",
    wavelength: float | Sequence[float] | np.ndarray | None = None,
    data_reg: DataRegistry | None = None,
    flack: float | None = None,
    scale_occ: float = 1.0,
    no_f11: bool = False,
    nine_param: bool = False,
    use_tube_dispersion: bool = False,
    energies_ev: float | Sequence[float] | np.ndarray | None = None,
    atom_overrides: Mapping[
        str, AtomAnomOverride | tuple[float | None, float | None, float | None]
    ] | None = None,
    ignore_friedel_differences: bool | None = None,
    symmetrize_adp: bool = True,
    site_tol: float = 1e-4,
    out_of_range_mode: str = "zero",
) -> tuple[StructureFactorResult, dict[str, Any]] | None:
    """Native batched SF + analytic site derivatives (A_sites, B_sites, dF2_d*, P_site, P_adp)."""
    phys = _get_native_sf_physics()
    if phys is None:
        return None
    n_refl = len(hkls)
    if n_refl == 0 or not sites:
        return None

    scale_occ_f = float(scale_occ)
    flack_f: float | None = float(flack) if flack is not None else None
    provider = _get_cached_sf_provider(data_reg)
    rad_mode = _validate_radiation_mode(radiation, provider)

    _sf_ck_g = None
    if atom_overrides is None and not isinstance(wavelength, np.ndarray) and not isinstance(energies_ev, np.ndarray):
        try:
            _wl_kg = tuple(wavelength) if isinstance(wavelength, Sequence) and not isinstance(wavelength, (str, bytes)) else wavelength
            _en_kg = tuple(energies_ev) if isinstance(energies_ev, Sequence) and not isinstance(energies_ev, (str, bytes)) else energies_ev
            _sf_ck_g = (
                "grad",
                id(hkls),
                n_refl,
                float(cell.a), float(cell.b), float(cell.c),
                float(cell.al), float(cell.be), float(cell.ga),
                id(data_reg),
                rad_mode,
                _wl_kg,
                _en_kg,
                bool(nine_param),
                bool(use_tube_dispersion),
                bool(no_f11),
                out_of_range_mode,
            )
        except TypeError:
            _sf_ck_g = None
    _sf_entry_g = _SF_SCATT_CACHE.get(_sf_ck_g) if _sf_ck_g is not None else None
    if _sf_entry_g is not None and _sf_entry_g[0]() is hkls:
        _, hkl_mat, s_vals, s2_vals, q_cart, scattering_cache = _sf_entry_g
    else:
        hkl_mat = np.ascontiguousarray(hkls.hkl_array, dtype=np.float64)
        s_vals = np.ascontiguousarray(hkls.s_values, dtype=np.float64)
        s2_vals = np.ascontiguousarray(s_vals * s_vals, dtype=np.float64)
        D_star = np.diag(np.array(cell.reciprocal_lengths, dtype=np.float64))
        q_cart = np.ascontiguousarray(hkl_mat @ D_star, dtype=np.float64)
        if rad_mode == "neutron" and atom_overrides is None:
            _nsc_root = getattr(provider, "_neutron_scatt_cache", None)
            if _nsc_root is None:
                _nsc_root = {}
                try:
                    setattr(provider, "_neutron_scatt_cache", _nsc_root)
                except Exception:
                    pass
            _nsc_k = (n_refl, bool(no_f11), out_of_range_mode)
            scattering_cache = _nsc_root.get(_nsc_k)
            if scattering_cache is None:
                scattering_cache = {}
                if len(_nsc_root) >= 32:
                    _nsc_root.clear()
                _nsc_root[_nsc_k] = scattering_cache
        else:
            scattering_cache = {}
        if _sf_ck_g is not None:
            import weakref
            if len(_SF_SCATT_CACHE) >= 256:
                _SF_SCATT_CACHE.clear()
            try:
                _SF_SCATT_CACHE[_sf_ck_g] = (weakref.ref(hkls), hkl_mat, s_vals, s2_vals, q_cart, scattering_cache)
            except TypeError:
                pass

    n_sg_ops, r_all_g, t_all_g, r_non_id_g, t_non_id_g, is_pure_trans_sg, _constrain_site_cache_g = _get_sf_sg_meta(sg, site_tol)
    t_sg = t_all_g if is_pure_trans_sg else np.empty((0, 3), dtype=np.float64)
    occ_f_cache: dict[tuple[tuple[str, float], ...], tuple[np.ndarray, np.ndarray]] = {}
    sp_row_cache: dict[str, int] = {}

    site_to_sf_idx: list[int] = [-1] * len(sites)
    sp_to_row: dict[tuple[int, int], int] = {}
    f_re_sp_rows: list[np.ndarray] = []
    f_im_sp_rows: list[np.ndarray] = []

    occ_sig_g = tuple(s.occupancies for s in sites)
    _sfg_cache = globals().setdefault("_SFG_SITE_F_CACHE", {})
    _sfg_k = (id(scattering_cache), float(scale_occ_f), occ_sig_g)
    _sfg_hit = _sfg_cache.get(_sfg_k)
    f_re_sp_mat: np.ndarray | None = None
    f_im_sp_mat: np.ndarray | None = None
    if _sfg_hit is not None and _sfg_hit[0] is scattering_cache:
        _valid_idx_g, sp_to_row, f_re_sp_rows, f_im_sp_rows, f_re_sp_mat, f_im_sp_mat, site_f_re, site_f_im = _sfg_hit[1:]
        valid_entries: list[tuple[int, SiteModel, np.ndarray, np.ndarray]] = [
            (s_idx, sites[s_idx], None, None) for s_idx in _valid_idx_g  # type: ignore[misc]
        ]
        all_no_u6 = all(sites[s_idx].u6 is None for s_idx in _valid_idx_g)
        n_valid = len(valid_entries)
    else:
        _sfg_sp_cache = globals().setdefault("_SFG_SP_CACHE", {})
        _spg_sig = tuple(
            tuple(sp for sp, _ in s.occupancies) if s.occupancies else ()
            for s in sites
        )
        _spg_k = (id(scattering_cache), float(scale_occ_f), _spg_sig)
        _spg_hit = _sfg_sp_cache.get(_spg_k)
        if _spg_hit is not None and _spg_hit[0] is scattering_cache:
            (
                _valid_idx_g,
                sp_to_row,
                f_re_sp_rows,
                f_im_sp_rows,
                f_re_sp_mat,
                f_im_sp_mat,
                _site_sp_terms,
                _single_rows_g,
                _single_sp_idx_g,
                _single_f_re_g,
                _single_f_im_g,
            ) = _spg_hit[1:]
            valid_entries = [
                (s_idx, sites[s_idx], None, None) for s_idx in _valid_idx_g  # type: ignore[misc]
            ]
            all_no_u6 = all(sites[s_idx].u6 is None for s_idx in _valid_idx_g)
            n_valid = len(valid_entries)
            if _single_rows_g is not None:
                _occ_vec_g = np.asarray(
                    [float(sites[s_idx].occupancies[sp_i0][1]) for s_idx, sp_i0 in zip(_valid_idx_g, _single_sp_idx_g)],
                    dtype=np.float64,
                )[:, None]
                site_f_re = _single_f_re_g * _occ_vec_g
                site_f_im = _single_f_im_g * _occ_vec_g
            else:
                site_f_re = np.empty((n_valid, n_refl), dtype=np.float64)
                site_f_im = np.empty((n_valid, n_refl), dtype=np.float64)
                for _sf_i, (_s_idx_g, _terms_g) in enumerate(zip(_valid_idx_g, _site_sp_terms)):
                    _occs_g = sites[_s_idx_g].occupancies
                    _fre_acc = np.zeros(n_refl, dtype=np.float64)
                    _fim_acc = np.zeros(n_refl, dtype=np.float64)
                    for _sp_i_g, _r_i_g in _terms_g:
                        _w_g = float(_occs_g[_sp_i_g][1])
                        if _w_g != 0.0:
                            _fre_acc += _w_g * f_re_sp_mat[_r_i_g]
                            _fim_acc += _w_g * f_im_sp_mat[_r_i_g]
                    site_f_re[_sf_i] = _fre_acc
                    site_f_im[_sf_i] = _fim_acc
        else:
            valid_entries = []
            _site_sp_terms_build: list[tuple[tuple[int, int], ...]] = []
            all_no_u6 = True
            for s_idx, site in enumerate(sites):
                if not site.occupancies:
                    continue
                occ_norm_list: list[tuple[str, float]] = []
                _terms_g_build: list[tuple[int, int]] = []
                any_valid_species = False
                for sp_idx, (species_sym, occ_val) in enumerate(site.occupancies):
                    sp_key = species_sym.strip()
                    if sp_key.strip('"\'').lower() in ("", "dummy"):
                        continue
                    any_valid_species = True
                    if sp_key not in scattering_cache:
                        scattering_cache[sp_key] = provider.resolve_atom_scattering(
                            sp_key,
                            s_vals,
                            radiation=rad_mode,
                            wavelength=wavelength,
                            energies_ev=energies_ev,
                            nine_param=nine_param,
                            use_tube_dispersion=use_tube_dispersion,
                            no_f11=no_f11,
                            out_of_range_mode=out_of_range_mode,
                            atom_overrides=atom_overrides,
                        )
                    row_id = sp_row_cache.get(sp_key)
                    if row_id is None:
                        f_re_sp, f_im_sp = scattering_cache[sp_key]
                        row_id = len(f_re_sp_rows)
                        sp_row_cache[sp_key] = row_id
                        f_re_sp_rows.append(np.ascontiguousarray(scale_occ_f * f_re_sp, dtype=np.float64))
                        f_im_sp_rows.append(np.ascontiguousarray(scale_occ_f * f_im_sp, dtype=np.float64))
                    sp_to_row[(s_idx, sp_idx)] = row_id
                    _terms_g_build.append((sp_idx, row_id))
                    eff_occ = float(occ_val * scale_occ_f)
                    if eff_occ != 0.0:
                        occ_norm_list.append((sp_key, eff_occ))
                if not any_valid_species:
                    continue
                occ_key = tuple(occ_norm_list)
                cached_f = occ_f_cache.get(occ_key)
                if cached_f is not None:
                    f_re_s, f_im_s = cached_f
                else:
                    f_re_s = np.zeros(n_refl, dtype=np.float64)
                    f_im_s = np.zeros(n_refl, dtype=np.float64)
                    for sp_key, eff_occ in occ_key:
                        f_re_sp, f_im_sp = scattering_cache[sp_key]
                        f_re_s += eff_occ * f_re_sp
                        f_im_s += eff_occ * f_im_sp
                    occ_f_cache[occ_key] = (f_re_s, f_im_s)
                if site.u6 is not None:
                    all_no_u6 = False
                valid_entries.append((s_idx, site, f_re_s, f_im_s))
                _site_sp_terms_build.append(tuple(_terms_g_build))
            if not valid_entries:
                return None
            n_valid = len(valid_entries)
            site_f_re = np.empty((n_valid, n_refl), dtype=np.float64)
            site_f_im = np.empty((n_valid, n_refl), dtype=np.float64)
            for sf_idx, (_si, _st, f_re_s, f_im_s) in enumerate(valid_entries):
                site_f_re[sf_idx] = f_re_s
                site_f_im[sf_idx] = f_im_s
            f_re_sp_mat = np.ascontiguousarray(np.vstack(f_re_sp_rows), dtype=np.float64) if f_re_sp_rows else np.zeros((0, n_refl), dtype=np.float64)
            f_im_sp_mat = np.ascontiguousarray(np.vstack(f_im_sp_rows), dtype=np.float64) if f_im_sp_rows else np.zeros((0, n_refl), dtype=np.float64)
            _valid_idx_tuple = tuple(s_idx for s_idx, _, _, _ in valid_entries)
            _all_single_g = all(len(_tg) == 1 for _tg in _site_sp_terms_build)
            _single_rows_arr = np.asarray([_tg[0][1] for _tg in _site_sp_terms_build], dtype=np.intp) if _all_single_g else None
            _single_sp_idx_tuple = tuple(_tg[0][0] for _tg in _site_sp_terms_build) if _all_single_g else ()
            _single_f_re_g_b = np.ascontiguousarray(f_re_sp_mat[_single_rows_arr], dtype=np.float64) if _single_rows_arr is not None else None
            _single_f_im_g_b = np.ascontiguousarray(f_im_sp_mat[_single_rows_arr], dtype=np.float64) if _single_rows_arr is not None else None
            if len(_sfg_sp_cache) > 128:
                _sfg_sp_cache.clear()
            _sfg_sp_cache[_spg_k] = (
                scattering_cache,
                _valid_idx_tuple,
                sp_to_row,
                f_re_sp_rows,
                f_im_sp_rows,
                f_re_sp_mat,
                f_im_sp_mat,
                tuple(_site_sp_terms_build),
                _single_rows_arr,
                _single_sp_idx_tuple,
                _single_f_re_g_b,
                _single_f_im_g_b,
            )
            if len(_sfg_cache) > 128:
                _sfg_cache.clear()
            _sfg_cache[_sfg_k] = (
                scattering_cache,
                _valid_idx_tuple,
                sp_to_row,
                f_re_sp_rows,
                f_im_sp_rows,
                f_re_sp_mat,
                f_im_sp_mat,
                site_f_re,
                site_f_im,
            )

    if is_pure_trans_sg and all_no_u6:
        for sf_idx, (s_idx, site, f_re_s, f_im_s) in enumerate(valid_entries):
            site_to_sf_idx[s_idx] = sf_idx
        xyz_mat = np.array([sm.xyz for _, sm, _, _ in valid_entries], dtype=np.float64)
        all_orbits = np.ascontiguousarray((xyz_mat[:, None, :] + t_sg[None, :, :]) % 1.0, dtype=np.float64).reshape(
            n_valid * n_sg_ops, 3
        )
        orbit_offs_arr = np.arange(0, (n_valid + 1) * n_sg_ops, n_sg_ops, dtype=np.int64)
        is_aniso_arr = np.zeros(n_valid, dtype=np.int8)
        beq_arr = np.array([float(sm.beq) for _, sm, _, _ in valid_entries], dtype=np.float64)
        all_u_stack = np.zeros((n_valid * n_sg_ops, 9), dtype=np.float64)
        rot_eye_9 = np.eye(3, dtype=np.float64).reshape(1, 9)
        all_rot_stack = np.ascontiguousarray(np.broadcast_to(rot_eye_9, (n_valid * n_sg_ops, 9)), dtype=np.float64)
        site_p_xyz = np.ascontiguousarray(np.broadcast_to(rot_eye_9, (n_valid, 9)), dtype=np.float64)
        site_p_adp = np.zeros((n_valid, 36), dtype=np.float64)
    else:
        _sfg_gen_fast_done = False
        if all_no_u6 and r_non_id_g.shape[0] > 0:
            _rf_ni_g, _rf_all_g = _get_sf_sg_r_flat(sg)
            xyz_mat = np.array([sm.xyz for _, sm, _, _ in valid_entries], dtype=np.float64)
            _diffs_g_all = (xyz_mat @ _rf_ni_g).reshape(n_valid, r_non_id_g.shape[0], 3) + t_non_id_g[None, :, :] - xyz_mat[:, None, :]
            _diffs_g_all -= np.round(_diffs_g_all)
            _max_abs_g = np.max(np.abs(_diffs_g_all), axis=2)
            if float(np.min(_max_abs_g)) > 2.5 * site_tol:
                for sf_idx, (s_idx, _site, _fr, _fi) in enumerate(valid_entries):
                    site_to_sf_idx[s_idx] = sf_idx
                all_orbits = np.mod(
                    (xyz_mat @ _rf_all_g).reshape(n_valid, n_sg_ops, 3) + t_all_g[None, :, :],
                    1.0,
                ).reshape(n_valid * n_sg_ops, 3)
                _sfg_stat_cache = globals().setdefault("_SFG_GEN_STATIC_CACHE", {})
                _sfg_st_k = (id(sg), n_valid, n_sg_ops)
                _sfg_st_hit = _sfg_stat_cache.get(_sfg_st_k)
                if _sfg_st_hit is None or _sfg_st_hit[0] is not sg:
                    if len(_sfg_stat_cache) > 64:
                        _sfg_stat_cache.clear()
                    _rot_eye_9 = np.eye(3, dtype=np.float64).reshape(1, 9)
                    _sfg_st_hit = (
                        sg,
                        np.arange(0, (n_valid + 1) * n_sg_ops, n_sg_ops, dtype=np.int64),
                        np.zeros(n_valid, dtype=np.int8),
                        np.zeros((n_valid * n_sg_ops, 9), dtype=np.float64),
                        np.ascontiguousarray(np.tile(r_all_g.reshape(n_sg_ops, 9), (n_valid, 1)), dtype=np.float64),
                        np.ascontiguousarray(np.broadcast_to(_rot_eye_9, (n_valid, 9)), dtype=np.float64),
                        np.zeros((n_valid, 36), dtype=np.float64),
                    )
                    _sfg_stat_cache[_sfg_st_k] = _sfg_st_hit
                _, orbit_offs_arr, is_aniso_arr, all_u_stack, all_rot_stack, site_p_xyz, site_p_adp = _sfg_st_hit
                beq_arr = np.array([float(sm.beq) for _, sm, _, _ in valid_entries], dtype=np.float64)
                _sfg_gen_fast_done = True
            else:
                _stab_m_g = _max_abs_g <= site_tol
                if not bool(np.any((~_stab_m_g) & (_max_abs_g <= 2.5 * site_tol))) and (
                    not bool(np.any(_stab_m_g)) or float(np.max(_max_abs_g[_stab_m_g])) <= 1e-13
                ):
                    _st_k_g = (id(sg), n_valid, float(site_tol), _stab_m_g.tobytes())
                    _st_hit_g = _SFG_STAB_ORBIT_CACHE.get(_st_k_g)
                    if _st_hit_g is None or _st_hit_g[0] is not sg:
                        _st_hit_g = _build_stab_orbit_plan(
                            sg, r_all_g, t_all_g, xyz_mat, _stab_m_g, site_tol, with_grad=True
                        )
                        if _st_hit_g is not None:
                            if len(_SFG_STAB_ORBIT_CACHE) > 256:
                                _SFG_STAB_ORBIT_CACHE.clear()
                            _SFG_STAB_ORBIT_CACHE[_st_k_g] = _st_hit_g
                    if _st_hit_g is not None:
                        _, _pr_g, _pt_g, _ps_g, orbit_offs_arr, is_aniso_arr, all_u_stack, all_rot_stack, site_p_xyz, site_p_adp = _st_hit_g
                        for sf_idx, (s_idx, _site, _fr, _fi) in enumerate(valid_entries):
                            site_to_sf_idx[s_idx] = sf_idx
                        all_orbits = np.mod(
                            np.einsum("mij,mj->mi", _pr_g, xyz_mat[_ps_g]) + _pt_g, 1.0
                        )
                        beq_arr = np.array([float(sm.beq) for _, sm, _, _ in valid_entries], dtype=np.float64)
                        _sfg_gen_fast_done = True
        if not _sfg_gen_fast_done:
            orbits_list: list[np.ndarray] = []
            orbit_offs: list[int] = [0]
            is_aniso_list: list[int] = []
            beq_list: list[float] = []
            u_stack_list: list[np.ndarray] = []
            rot_stack_list: list[np.ndarray] = []
            p_xyz_list: list[np.ndarray] = []
            p_adp_list: list[np.ndarray] = []

            rot_eye_9_g = np.eye(3, dtype=np.float64).reshape(9)
            eye6_36_g = np.eye(6, dtype=np.float64).reshape(36)
            zeros_m_9_g = np.zeros((n_sg_ops, 9), dtype=np.float64)
            zeros_36_g = np.zeros(36, dtype=np.float64)
            rot_all_flat_g = np.ascontiguousarray(r_all_g.reshape(n_sg_ops, 9), dtype=np.float64)
            gen_u6_batch: list[tuple[int, tuple[float, float, float, float, float, float]]] = []

            for sf_idx, (s_idx, site, f_re_s, f_im_s) in enumerate(valid_entries):
                site_to_sf_idx[s_idx] = sf_idx

                if is_pure_trans_sg and site.u6 is None:
                    orbit = np.ascontiguousarray((np.asarray(site.xyz, dtype=np.float64)[None, :] + t_sg) % 1.0, dtype=np.float64)
                    m_site = n_sg_ops
                    rot_stack = np.broadcast_to(np.eye(3, dtype=np.float64), (m_site, 3, 3))
                    rot_stack_list.append(np.ascontiguousarray(rot_stack.reshape(m_site, 9), dtype=np.float64))
                    p_xyz_list.append(rot_eye_9_g)
                    orbits_list.append(orbit)
                    orbit_offs.append(orbit_offs[-1] + m_site)
                    is_aniso_list.append(0)
                    beq_list.append(float(site.beq))
                    u_stack_list.append(np.zeros((m_site, 9), dtype=np.float64))
                    p_adp_list.append(zeros_36_g)
                    continue

                _cs_ck_g = (site.xyz, float(site_tol))
                site_res = _constrain_site_cache_g.get(_cs_ck_g)
                if site_res is None and r_non_id_g.shape[0] > 0:
                    _xa_g = np.asarray(site.xyz, dtype=np.float64)
                    _df_g = (r_non_id_g @ _xa_g + t_non_id_g) - _xa_g[None, :]
                    _df_g -= np.round(_df_g)
                    if float(np.min(np.max(np.abs(_df_g), axis=1))) > 2.5 * site_tol:
                        orbit = np.ascontiguousarray(np.mod((r_all_g @ _xa_g) + t_all_g, 1.0), dtype=np.float64)
                        m_site = n_sg_ops
                        rot_stack_list.append(rot_all_flat_g)
                        p_xyz_list.append(rot_eye_9_g)
                        orbits_list.append(orbit)
                        orbit_offs.append(orbit_offs[-1] + m_site)
                        if site.u6 is not None:
                            is_aniso_list.append(1)
                            beq_list.append(0.0)
                            gen_u6_batch.append((len(u_stack_list), site.u6))
                            u_stack_list.append(zeros_m_9_g)
                            p_adp_list.append(eye6_36_g)
                        else:
                            is_aniso_list.append(0)
                            beq_list.append(float(site.beq))
                            if not all_no_u6:
                                u_stack_list.append(zeros_m_9_g)
                                p_adp_list.append(zeros_36_g)
                        continue
                if site_res is None:
                    site_res = constrain_site(sg, site.xyz, tol=site_tol)
                    if len(_constrain_site_cache_g) > 2048:
                        _constrain_site_cache_g.clear()
                    _constrain_site_cache_g[_cs_ck_g] = site_res
                orbit = np.ascontiguousarray(site_res.orbit, dtype=np.float64)
                m_site = int(orbit.shape[0])
                if not site_res.is_special and m_site == len(sg.ops):
                    rot_stack = _get_sg_rt_entry(sg)[1]
                else:
                    rot_stack = _orbit_operator_rotations(sg, site_res.xyz_projected, orbit)
                rot_stack_list.append(np.ascontiguousarray(rot_stack.reshape(m_site, 9), dtype=np.float64))
                p_xyz_s = np.zeros((3, 3), dtype=np.float64)
                if site_res.free_indices:
                    for col_k, free_j in enumerate(site_res.free_indices):
                        p_xyz_s[:, free_j] = site_res.basis_matrix[:, col_k]
                p_xyz_list.append(np.ascontiguousarray(p_xyz_s.reshape(9), dtype=np.float64))

                orbits_list.append(orbit)
                orbit_offs.append(orbit_offs[-1] + m_site)

                if site.u6 is not None:
                    adp_res = constrain_adp(sg, site_res.xyz_projected, u6=site.u6, tol=site_tol)
                    assert adp_res.u6_projected is not None
                    U_0 = u6_to_mat(adp_res.u6_projected if symmetrize_adp else site.u6)
                    U_stack = np.einsum("eij,jk,elk->eil", rot_stack, U_0, rot_stack)
                    is_aniso_list.append(1)
                    beq_list.append(0.0)
                    u_stack_list.append(np.ascontiguousarray(U_stack.reshape(m_site, 9), dtype=np.float64))
                    p_adp_list.append(np.ascontiguousarray(adp_res.projection_matrix.reshape(36), dtype=np.float64))
                else:
                    is_aniso_list.append(0)
                    beq_list.append(float(site.beq))
                    if not all_no_u6:
                        u_stack_list.append(np.zeros((m_site, 9), dtype=np.float64))
                        p_adp_list.append(np.zeros(36, dtype=np.float64))

            if gen_u6_batch:
                _u_mat_gen = np.empty((len(gen_u6_batch), 3, 3), dtype=np.float64)
                for _gi, (_ui, _u6v) in enumerate(gen_u6_batch):
                    _u_mat_gen[_gi, 0, 0] = _u6v[0]
                    _u_mat_gen[_gi, 1, 1] = _u6v[1]
                    _u_mat_gen[_gi, 2, 2] = _u6v[2]
                    _u_mat_gen[_gi, 0, 1] = _u_mat_gen[_gi, 1, 0] = _u6v[3]
                    _u_mat_gen[_gi, 0, 2] = _u_mat_gen[_gi, 2, 0] = _u6v[4]
                    _u_mat_gen[_gi, 1, 2] = _u_mat_gen[_gi, 2, 1] = _u6v[5]
                _u_stk_gen = np.einsum("eij,njk,elk->neil", r_all_g, _u_mat_gen, r_all_g).reshape(len(gen_u6_batch), n_sg_ops, 9)
                for _gi, (_ui, _u6v) in enumerate(gen_u6_batch):
                    u_stack_list[_ui] = _u_stk_gen[_gi]

            all_orbits = np.ascontiguousarray(np.vstack(orbits_list), dtype=np.float64)
            orbit_offs_arr = np.asarray(orbit_offs, dtype=np.int64)
            is_aniso_arr = np.zeros(len(beq_list), dtype=np.int8) if all_no_u6 else np.asarray(is_aniso_list, dtype=np.int8)
            beq_arr = np.asarray(beq_list, dtype=np.float64)
            all_u_stack = np.zeros((all_orbits.shape[0], 9), dtype=np.float64) if all_no_u6 else np.ascontiguousarray(np.vstack(u_stack_list), dtype=np.float64)
            all_rot_stack = np.ascontiguousarray(np.vstack(rot_stack_list), dtype=np.float64)
            site_p_xyz = np.ascontiguousarray(np.vstack(p_xyz_list), dtype=np.float64)
            site_p_adp = np.zeros((len(beq_list), 36), dtype=np.float64) if all_no_u6 else np.ascontiguousarray(np.vstack(p_adp_list), dtype=np.float64)

    ign_mode = -1 if ignore_friedel_differences is None else (1 if ignore_friedel_differences else 0)
    ign_eff = bool(hkls.merge_friedel) if ignore_friedel_differences is None else bool(ignore_friedel_differences)

    res_dict = phys.compute_structure_factors_batch(
        hkl_mat,
        s2_vals,
        q_cart,
        all_orbits,
        orbit_offs_arr,
        is_aniso_arr,
        beq_arr,
        all_u_stack,
        site_f_re,
        site_f_im,
        float("nan") if flack_f is None else float(flack_f),
        bool(hkls.merge_friedel),
        int(ign_mode),
        True,
        all_rot_stack,
        site_p_xyz,
        site_p_adp,
        not all_no_u6,
    )
    sf_res = StructureFactorResult(
        A01=res_dict["A01"],
        A11=res_dict["A11"],
        B01=res_dict["B01"],
        B11=res_dict["B11"],
        F_real=res_dict["F_real"],
        F_imag=res_dict["F_imag"],
        F2=res_dict["F2"],
        F2_plus=res_dict["F2_plus"],
        F2_minus=res_dict["F2_minus"],
        F2_merged=res_dict["F2_merged"],
        F2_flack=res_dict["F2_flack"],
        Q1=res_dict["Q1"],
        Q2=res_dict["Q2"],
        phase_angles=res_dict["phase_angles"],
    )
    if f_re_sp_mat is None:
        f_re_sp_mat = np.ascontiguousarray(np.vstack(f_re_sp_rows), dtype=np.float64) if f_re_sp_rows else np.zeros((0, n_refl), dtype=np.float64)
    if f_im_sp_mat is None:
        f_im_sp_mat = np.ascontiguousarray(np.vstack(f_im_sp_rows), dtype=np.float64) if f_im_sp_rows else np.zeros((0, n_refl), dtype=np.float64)
    grad_info: dict[str, Any] = {
        "A01": res_dict["A01"],
        "A11": res_dict["A11"],
        "B01": res_dict["B01"],
        "B11": res_dict["B11"],
        "A_sites": res_dict["A_sites"],
        "B_sites": res_dict["B_sites"],
        "dF2_dxyz": res_dict["dF2_dxyz"],
        "dF2_dbeq": res_dict["dF2_dbeq"],
        "dF2_du6": res_dict["dF2_du6"],
        "dF2_dflack": res_dict["dF2_dflack"],
        "f_re_sp": f_re_sp_mat,
        "f_im_sp": f_im_sp_mat,
        "site_to_sf_idx": site_to_sf_idx,
        "sp_to_row": sp_to_row,
        "has_flack": flack_f is not None,
        "flack": float(flack_f) if flack_f is not None else 0.0,
        "ignore_friedel": ign_eff,
        "has_site_grad": True,
    }
    return sf_res, grad_info


_PURE_TRANS_SG_CACHE: dict[tuple[int, float], bool] = {}
_SG_T_CACHE: dict[int, tuple[Any, np.ndarray]] = {}


def is_pure_translation_space_group(sg: SpaceGroup, site_tol: float = 1e-4) -> bool:
    """Return True if all space group operations have R == I and distinct translations."""
    _ck = (id(sg), float(site_tol))
    _hit = _PURE_TRANS_SG_CACHE.get(_ck)
    if _hit is not None:
        return _hit
    _eye_int = np.eye(3, dtype=np.int64)
    n_sg_ops = len(sg.ops)
    res = True
    if n_sg_ops < 1 or not all(np.array_equal(op.R, _eye_int) for op in sg.ops):
        res = False
    elif n_sg_ops > 1:
        t_sg = np.asarray([op.t for op in sg.ops], dtype=np.float64)
        for ti_idx in range(n_sg_ops):
            for tj_idx in range(ti_idx + 1, n_sg_ops):
                dt = t_sg[ti_idx] - t_sg[tj_idx]
                dt = dt - np.round(dt)
                if float(np.max(np.abs(dt))) <= 2.0 * site_tol:
                    res = False
                    break
            if not res:
                break
    if len(_PURE_TRANS_SG_CACHE) < 256:
        _PURE_TRANS_SG_CACHE[_ck] = res
    return res


def _get_sf_sg_meta(sg: SpaceGroup, site_tol: float) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, dict[Any, Any]]:
    _rt = _get_sg_rt_entry(sg)
    r_all = _rt[1]
    t_all = _rt[2]
    eye_idx = _rt[3]
    cache_d = _rt[5]
    meta_k = ("_sf_meta", float(site_tol))
    hit = cache_d.get(meta_k)
    if hit is not None:
        return hit
    n_ops = int(r_all.shape[0])
    if eye_idx >= 0 and n_ops > 1:
        keep_ni = np.ones(n_ops, dtype=bool)
        keep_ni[eye_idx] = False
        r_ni = np.ascontiguousarray(r_all[keep_ni], dtype=np.float64)
        t_ni = np.ascontiguousarray(t_all[keep_ni], dtype=np.float64)
    elif eye_idx < 0 and n_ops > 0:
        r_ni = r_all
        t_ni = t_all
    else:
        r_ni = np.empty((0, 3, 3), dtype=np.float64)
        t_ni = np.empty((0, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    is_pt = bool(n_ops >= 1 and np.all(r_all == eye3[None, :, :]))
    if is_pt and n_ops > 1:
        dt = t_all[:, None, :] - t_all[None, :, :]
        dt -= np.round(dt)
        max_dt = np.max(np.abs(dt), axis=2)
        np.fill_diagonal(max_dt, 1.0)
        if float(np.min(max_dt)) <= 2.0 * site_tol:
            is_pt = False
    constrain_c: dict[Any, Any] = {}
    val = (n_ops, r_all, t_all, r_ni, t_ni, is_pt, constrain_c)
    cache_d[meta_k] = val
    return val


def _get_sf_sg_r_flat(sg: SpaceGroup) -> tuple[np.ndarray, np.ndarray]:
    _rt = _get_sg_rt_entry(sg)
    r_all = _rt[1]
    eye_idx = _rt[3]
    cache_d = _rt[5]
    hit = cache_d.get("_sf_r_flat")
    if hit is not None:
        return hit
    n_ops = int(r_all.shape[0])
    if eye_idx >= 0 and n_ops > 1:
        keep_ni = np.ones(n_ops, dtype=bool)
        keep_ni[eye_idx] = False
        r_ni = r_all[keep_ni]
    elif eye_idx < 0 and n_ops > 0:
        r_ni = r_all
    else:
        r_ni = np.empty((0, 3, 3), dtype=np.float64)
    r_flat_ni = np.ascontiguousarray(r_ni.transpose(2, 0, 1).reshape(3, -1), dtype=np.float64)
    r_flat_all = np.ascontiguousarray(r_all.transpose(2, 0, 1).reshape(3, -1), dtype=np.float64)
    res = (r_flat_ni, r_flat_all)
    cache_d["_sf_r_flat"] = res
    return res


_SF_SCATT_CACHE: dict[Any, tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]] = {}
_FACT_STATIC_BUF_CACHE: dict[tuple[int, int, bool], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]] = {}
_FACT_SCATT_CACHE: dict[Any, tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]], dict[str, tuple[Any, ...]]]] = {}
_FACT_SF_RESULT_CACHE: dict[Any, tuple[Any, StructureFactorResult, dict[str, Any] | None]] = {}
_FACT_BASE_CACHE: dict[Any, tuple[Any, np.ndarray]] = {}
_FACT_STACK_CACHE: dict[Any, tuple[Any, np.ndarray]] = {}


def _get_factored_static_buffers(
    n_valid: int, n_sg_ops: int, compute_grad: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    key = (int(n_valid), int(n_sg_ops), bool(compute_grad))
    cached = _FACT_STATIC_BUF_CACHE.get(key)
    if cached is not None:
        return cached
    orbit_offs_arr = np.arange(0, (n_valid + 1) * n_sg_ops, n_sg_ops, dtype=np.int64)
    is_aniso_arr = np.zeros(n_valid, dtype=np.int8)
    all_u_stack = np.zeros((n_valid * n_sg_ops, 9), dtype=np.float64)
    rot_eye_9 = np.eye(3, dtype=np.float64).reshape(1, 9)
    all_rot_stack = (
        np.ascontiguousarray(np.broadcast_to(rot_eye_9, (n_valid * n_sg_ops, 9)), dtype=np.float64)
        if compute_grad
        else None
    )
    site_p_xyz = (
        np.ascontiguousarray(np.broadcast_to(rot_eye_9, (n_valid, 9)), dtype=np.float64)
        if compute_grad
        else None
    )
    site_p_adp = np.zeros((n_valid, 36), dtype=np.float64) if compute_grad else None
    for arr in (orbit_offs_arr, is_aniso_arr, all_u_stack, all_rot_stack, site_p_xyz, site_p_adp):
        if arr is not None:
            arr.setflags(write=False)
    val = (orbit_offs_arr, is_aniso_arr, all_u_stack, all_rot_stack, site_p_xyz, site_p_adp)
    if len(_FACT_STATIC_BUF_CACHE) > 64:
        _FACT_STATIC_BUF_CACHE.clear()
    _FACT_STATIC_BUF_CACHE[key] = val
    return val


def compute_factored_stack_structure_factors(
    hkls: HKLTable,
    sites: Sequence[SiteModel],
    site_groups: Sequence[int],
    stack_shifts: Sequence[tuple[float, float, float]],
    stack_groups: Sequence[int],
    n_groups: int,
    cell: UnitCell,
    sg: SpaceGroup,
    *,
    radiation: str = "xray",
    wavelength: float | Sequence[float] | np.ndarray | None = None,
    data_reg: DataRegistry | None = None,
    flack: float | None = None,
    scale_occ: float = 1.0,
    no_f11: bool = False,
    nine_param: bool = False,
    use_tube_dispersion: bool = False,
    energies_ev: float | Sequence[float] | np.ndarray | None = None,
    atom_overrides: Mapping[
        str, AtomAnomOverride | tuple[float | None, float | None, float | None]
    ] | None = None,
    ignore_friedel_differences: bool | None = None,
    symmetrize_adp: bool = True,
    site_tol: float = 1e-4,
    out_of_range_mode: str = "zero",
    compute_grad: bool = False,
    compute_site_grad: bool = True,
) -> StructureFactorResult | tuple[StructureFactorResult, dict[str, Any]] | None:
    """Exact factored structure-factor evaluation for explicit_stacks under pure-translation SGs."""
    phys = _get_native_sf_physics()
    if phys is None or not is_pure_translation_space_group(sg, site_tol=site_tol):
        if compute_grad:
            return None
        exp_sites: list[SiteModel] = []
        for s, grp in zip(sites, site_groups):
            if grp < 0:
                exp_sites.append(s)
        for (sx, sy, sz), sgrp in zip(stack_shifts, stack_groups):
            for s, grp in zip(sites, site_groups):
                if grp == sgrp:
                    exp_sites.append(
                        SiteModel(
                            xyz=(float(s.xyz[0]) + float(sx), float(s.xyz[1]) + float(sy), float(s.xyz[2]) + float(sz)),
                            occupancies=s.occupancies,
                            beq=s.beq,
                            u6=s.u6,
                            label=s.label,
                        )
                    )
        return compute_structure_factors(
            hkls,
            exp_sites,
            cell,
            sg,
            radiation=radiation,
            wavelength=wavelength,
            data_reg=data_reg,
            flack=flack,
            scale_occ=scale_occ,
            no_f11=no_f11,
            nine_param=nine_param,
            use_tube_dispersion=use_tube_dispersion,
            energies_ev=energies_ev,
            atom_overrides=atom_overrides,
            ignore_friedel_differences=ignore_friedel_differences,
            symmetrize_adp=symmetrize_adp,
            site_tol=site_tol,
            out_of_range_mode=out_of_range_mode,
        )

    n_refl = len(hkls)
    if n_refl == 0 or not sites:
        if compute_grad:
            return None
        return StructureFactorResult(
            A01=np.zeros(n_refl, dtype=np.float64),
            A11=np.zeros(n_refl, dtype=np.float64),
            B01=np.zeros(n_refl, dtype=np.float64),
            B11=np.zeros(n_refl, dtype=np.float64),
            F_real=np.zeros(n_refl, dtype=np.float64),
            F_imag=np.zeros(n_refl, dtype=np.float64),
            F2=np.zeros(n_refl, dtype=np.float64),
            F2_plus=np.zeros(n_refl, dtype=np.float64),
            F2_minus=np.zeros(n_refl, dtype=np.float64),
            F2_merged=np.zeros(n_refl, dtype=np.float64),
            F2_flack=np.zeros(n_refl, dtype=np.float64) if flack is not None else None,
            Q1=np.zeros(n_refl, dtype=np.float64),
            Q2=np.zeros(n_refl, dtype=np.float64),
            phase_angles=np.zeros(n_refl, dtype=np.float64),
        )

    scale_occ_f = float(scale_occ)
    flack_f: float | None = float(flack) if flack is not None else None
    provider = _get_cached_sf_provider(data_reg)
    rad_mode = _validate_radiation_mode(radiation, provider)

    can_cache_scatt = (
        atom_overrides is None
        and not isinstance(wavelength, np.ndarray)
        and not isinstance(energies_ev, np.ndarray)
    )
    scatt_key = None
    if can_cache_scatt:
        try:
            wl_k = tuple(wavelength) if isinstance(wavelength, Sequence) and not isinstance(wavelength, (str, bytes)) else wavelength
            en_k = tuple(energies_ev) if isinstance(energies_ev, Sequence) and not isinstance(energies_ev, (str, bytes)) else energies_ev
            scatt_key = (
                id(hkls),
                n_refl,
                float(cell.a),
                float(cell.b),
                float(cell.c),
                float(cell.al),
                float(cell.be),
                float(cell.ga),
                id(data_reg),
                rad_mode,
                wl_k,
                en_k,
                bool(nine_param),
                bool(use_tube_dispersion),
                bool(no_f11),
                out_of_range_mode,
                scale_occ_f,
            )
        except TypeError:
            scatt_key = None
    sc_entry = _FACT_SCATT_CACHE.get(scatt_key) if scatt_key is not None else None
    if sc_entry is not None and sc_entry[0]() is hkls:
        _, hkl_mat, s_vals, s2_vals, q_cart, scattering_cache, occ_site_cache = sc_entry
    else:
        hkl_mat = np.ascontiguousarray(hkls.hkl_array, dtype=np.float64)
        s_vals = np.ascontiguousarray(hkls.s_values, dtype=np.float64)
        s2_vals = np.ascontiguousarray(s_vals * s_vals, dtype=np.float64)
        D_star = np.diag(np.array(cell.reciprocal_lengths, dtype=np.float64))
        q_cart = np.ascontiguousarray(hkl_mat @ D_star, dtype=np.float64)
        if rad_mode == "neutron" and atom_overrides is None:
            _nsc_root = getattr(provider, "_neutron_scatt_cache", None)
            if _nsc_root is None:
                _nsc_root = {}
                try:
                    setattr(provider, "_neutron_scatt_cache", _nsc_root)
                except Exception:
                    pass
            _nsc_k = (n_refl, bool(no_f11), out_of_range_mode)
            scattering_cache = _nsc_root.get(_nsc_k)
            if scattering_cache is None:
                scattering_cache = {}
                if len(_nsc_root) >= 32:
                    _nsc_root.clear()
                _nsc_root[_nsc_k] = scattering_cache
        else:
            scattering_cache = {}
        occ_site_cache = {}
        if scatt_key is not None:
            import weakref
            if len(_FACT_SCATT_CACHE) >= 16:
                _FACT_SCATT_CACHE.clear()
            try:
                _FACT_SCATT_CACHE[scatt_key] = (weakref.ref(hkls), hkl_mat, s_vals, s2_vals, q_cart, scattering_cache, occ_site_cache)
            except TypeError:
                pass
    n_sg_ops = len(sg.ops)
    _tsg_hit = _SG_T_CACHE.get(id(sg))
    if _tsg_hit is not None and _tsg_hit[0] is sg:
        t_sg = _tsg_hit[1]
    else:
        t_sg = np.asarray([op.t for op in sg.ops], dtype=np.float64)
        if len(_SG_T_CACHE) < 256:
            _SG_T_CACHE[id(sg)] = (sg, t_sg)

    need_site_grad_eff = bool(compute_grad and compute_site_grad)
    site_occ_sig: Any = None
    if scatt_key is not None:
        try:
            site_occ_sig = (
                tuple((tuple(site.occupancies), int(grp_i)) for site, grp_i in zip(sites, site_groups)),
                need_site_grad_eff,
            )
        except TypeError:
            site_occ_sig = None

    cached_site_pack = occ_site_cache.get(site_occ_sig) if site_occ_sig is not None else None
    if cached_site_pack is not None:
        (
            valid_meta,
            site_to_sf_idx,
            site_f_re,
            site_f_im,
            site_grp_arr,
            sp_to_row,
            f_re_sp_mat,
            f_im_sp_mat,
        ) = cached_site_pack
        valid_entries_fast = [(s_i, sites[s_i]) for s_i in valid_meta]
        all_no_u6 = all(sm.u6 is None for _, sm in valid_entries_fast)
        n_valid = len(valid_entries_fast)
    else:
        occ_f_cache: dict[tuple[tuple[str, float], ...], tuple[np.ndarray, np.ndarray]] = {}
        sp_row_cache: dict[str, int] = {}

        site_to_sf_idx = [-1] * len(sites)
        sp_to_row = {}
        f_re_sp_rows: list[np.ndarray] = []
        f_im_sp_rows: list[np.ndarray] = []

        valid_entries: list[tuple[int, int, SiteModel, np.ndarray, np.ndarray]] = []
        all_no_u6 = True

        for s_idx, (site, grp_i) in enumerate(zip(sites, site_groups)):
            if not site.occupancies:
                continue
            occ_norm_list: list[tuple[str, float]] = []
            any_valid_species = False
            for sp_idx, (species_sym, occ_val) in enumerate(site.occupancies):
                sp_key = species_sym.strip()
                if sp_key.strip('"\'').lower() in ("", "dummy"):
                    continue
                any_valid_species = True
                if sp_key not in scattering_cache:
                    scattering_cache[sp_key] = provider.resolve_atom_scattering(
                        sp_key,
                        s_vals,
                        radiation=rad_mode,
                        wavelength=wavelength,
                        energies_ev=energies_ev,
                        nine_param=nine_param,
                        use_tube_dispersion=use_tube_dispersion,
                        no_f11=no_f11,
                        out_of_range_mode=out_of_range_mode,
                        atom_overrides=atom_overrides,
                    )
                if need_site_grad_eff:
                    row_id = sp_row_cache.get(sp_key)
                    if row_id is None:
                        f_re_sp, f_im_sp = scattering_cache[sp_key]
                        row_id = len(f_re_sp_rows)
                        sp_row_cache[sp_key] = row_id
                        f_re_sp_rows.append(np.ascontiguousarray(scale_occ_f * f_re_sp, dtype=np.float64))
                        f_im_sp_rows.append(np.ascontiguousarray(scale_occ_f * f_im_sp, dtype=np.float64))
                    sp_to_row[(s_idx, sp_idx)] = row_id
                eff_occ = float(occ_val * scale_occ_f)
                if eff_occ != 0.0:
                    occ_norm_list.append((sp_key, eff_occ))
            if not any_valid_species:
                continue
            occ_key = tuple(occ_norm_list)
            cached_f = occ_f_cache.get(occ_key)
            if cached_f is not None:
                f_re_s, f_im_s = cached_f
            else:
                f_re_s = np.zeros(n_refl, dtype=np.float64)
                f_im_s = np.zeros(n_refl, dtype=np.float64)
                for sp_key, eff_occ in occ_key:
                    f_re_sp, f_im_sp = scattering_cache[sp_key]
                    f_re_s += eff_occ * f_re_sp
                    f_im_s += eff_occ * f_im_sp
                occ_f_cache[occ_key] = (f_re_s, f_im_s)
            if site.u6 is not None:
                all_no_u6 = False
            valid_entries.append((s_idx, int(grp_i), site, f_re_s, f_im_s))

        if not valid_entries:
            if compute_grad:
                return None
            return compute_factored_stack_structure_factors(
                hkls, (), (), (), (), 0, cell, sg, flack=flack, compute_grad=False
            )

        n_valid = len(valid_entries)
        site_f_re = np.empty((n_valid, n_refl), dtype=np.float64)
        site_f_im = np.empty((n_valid, n_refl), dtype=np.float64)
        site_grp_arr = np.empty(n_valid, dtype=np.int32)
        for sf_idx, (s_idx, grp_i, _sm, f_re_s, f_im_s) in enumerate(valid_entries):
            site_to_sf_idx[s_idx] = sf_idx
            site_grp_arr[sf_idx] = grp_i
            site_f_re[sf_idx] = f_re_s
            site_f_im[sf_idx] = f_im_s
        f_re_sp_mat = (
            np.ascontiguousarray(np.vstack(f_re_sp_rows), dtype=np.float64)
            if (need_site_grad_eff and f_re_sp_rows)
            else np.zeros((0, n_refl), dtype=np.float64)
        )
        f_im_sp_mat = (
            np.ascontiguousarray(np.vstack(f_im_sp_rows), dtype=np.float64)
            if (need_site_grad_eff and f_im_sp_rows)
            else np.zeros((0, n_refl), dtype=np.float64)
        )
        valid_meta = tuple(s_i for s_i, _, _, _, _ in valid_entries)
        valid_entries_fast = [(s_i, sm) for s_i, _, sm, _, _ in valid_entries]
        if site_occ_sig is not None and len(occ_site_cache) < 32:
            occ_site_cache[site_occ_sig] = (
                valid_meta,
                site_to_sf_idx,
                site_f_re,
                site_f_im,
                site_grp_arr,
                sp_to_row,
                f_re_sp_mat,
                f_im_sp_mat,
            )

    if n_valid == 0:
        if compute_grad:
            return None
        return compute_factored_stack_structure_factors(
            hkls, (), (), (), (), 0, cell, sg, flack=flack, compute_grad=False
        )

    xyz_mat = np.array([sm.xyz for _, sm in valid_entries_fast], dtype=np.float64)
    all_orbits = np.ascontiguousarray((xyz_mat[:, None, :] + t_sg[None, :, :]) % 1.0, dtype=np.float64).reshape(
        n_valid * n_sg_ops, 3
    )
    beq_arr = np.array([float(sm.beq) for _, sm in valid_entries_fast], dtype=np.float64)
    _rot_eye_9 = np.eye(3, dtype=np.float64).reshape(1, 9)
    if all_no_u6:
        (
            orbit_offs_arr,
            is_aniso_arr,
            all_u_stack,
            all_rot_stack,
            site_p_xyz,
            site_p_adp,
        ) = _get_factored_static_buffers(n_valid, n_sg_ops, need_site_grad_eff)
    else:
        orbit_offs_arr = np.arange(0, (n_valid + 1) * n_sg_ops, n_sg_ops, dtype=np.int64)
        is_aniso_list: list[int] = []
        u_stack_list: list[np.ndarray] = []
        p_adp_list: list[np.ndarray] = []
        rot_eye_sg = np.broadcast_to(np.eye(3, dtype=np.float64), (n_sg_ops, 3, 3))
        for _s_i, sm in valid_entries_fast:
            if sm.u6 is not None:
                adp_res = constrain_adp(sg, sm.xyz, u6=sm.u6, tol=site_tol)
                assert adp_res.u6_projected is not None
                U_0 = u6_to_mat(adp_res.u6_projected if symmetrize_adp else sm.u6)
                U_stack = np.einsum("eij,jk,elk->eil", rot_eye_sg, U_0, rot_eye_sg)
                is_aniso_list.append(1)
                u_stack_list.append(np.ascontiguousarray(U_stack.reshape(n_sg_ops, 9), dtype=np.float64))
                p_adp_list.append(np.ascontiguousarray(adp_res.projection_matrix.reshape(36), dtype=np.float64))
            else:
                is_aniso_list.append(0)
                u_stack_list.append(np.zeros((n_sg_ops, 9), dtype=np.float64))
                p_adp_list.append(np.zeros(36, dtype=np.float64))
        is_aniso_arr = np.asarray(is_aniso_list, dtype=np.int8)
        all_u_stack = np.ascontiguousarray(np.vstack(u_stack_list), dtype=np.float64)
        site_p_adp = np.ascontiguousarray(np.vstack(p_adp_list), dtype=np.float64) if compute_grad else None
        all_rot_stack = (
            np.ascontiguousarray(np.broadcast_to(_rot_eye_9, (n_valid * n_sg_ops, 9)), dtype=np.float64)
            if compute_grad
            else None
        )
        site_p_xyz = (
            np.ascontiguousarray(np.broadcast_to(_rot_eye_9, (n_valid, 9)), dtype=np.float64)
            if compute_grad
            else None
        )
    stk_xyz_arr = np.ascontiguousarray(stack_shifts, dtype=np.float64).reshape(-1, 3)
    stk_grp_arr = np.ascontiguousarray(stack_groups, dtype=np.int32)
    ign_mode = -1 if ignore_friedel_differences is None else (1 if ignore_friedel_differences else 0)
    ign_eff = bool(hkls.merge_friedel) if ignore_friedel_differences is None else bool(ignore_friedel_differences)

    sf_res_key: Any = None
    if all_no_u6 and scatt_key is not None and site_occ_sig is not None:
        try:
            sf_res_key = (
                scatt_key,
                site_occ_sig[0],
                id(sg),
                int(n_groups),
                flack_f,
                ign_mode,
                xyz_mat.tobytes(),
                beq_arr.tobytes(),
                stk_xyz_arr.tobytes(),
                stk_grp_arr.tobytes(),
            )
        except Exception:
            sf_res_key = None

    if sf_res_key is not None:
        _hit_sf = _FACT_SF_RESULT_CACHE.get(sf_res_key)
        if _hit_sf is not None and _hit_sf[0]() is hkls:
            _, _c_sf_res, _c_grad_info = _hit_sf
            if not compute_grad:
                _FACT_SF_RESULT_CACHE[sf_res_key] = _FACT_SF_RESULT_CACHE.pop(sf_res_key)
                return _c_sf_res
            if _c_grad_info is not None and (not need_site_grad_eff or _c_grad_info.get("has_site_grad", True)):
                _FACT_SF_RESULT_CACHE[sf_res_key] = _FACT_SF_RESULT_CACHE.pop(sf_res_key)
                return _c_sf_res, dict(_c_grad_info)

    base_key: Any = None
    in_base_cache_arr: np.ndarray | None = None
    want_return_base_cache = False
    if (not compute_grad or not compute_site_grad) and scatt_key is not None and site_occ_sig is not None:
        try:
            base_key = (
                scatt_key,
                site_occ_sig[0],
                id(sg),
                int(n_groups),
                bool(all_no_u6),
                xyz_mat.tobytes(),
                beq_arr.tobytes(),
                None if all_no_u6 else all_u_stack.tobytes(),
            )
        except Exception:
            base_key = None
    if base_key is not None:
        _hit_b = _FACT_BASE_CACHE.get(base_key)
        if _hit_b is not None and _hit_b[0]() is hkls:
            _FACT_BASE_CACHE[base_key] = _FACT_BASE_CACHE.pop(base_key)
            in_base_cache_arr = _hit_b[1]
        else:
            want_return_base_cache = True

    stack_key: Any = None
    in_stack_cache_arr: np.ndarray | None = None
    want_return_stack_cache = False
    try:
        stack_key = (
            id(hkls),
            int(n_refl),
            int(n_groups),
            stk_xyz_arr.tobytes(),
            stk_grp_arr.tobytes(),
        )
    except Exception:
        stack_key = None
    if stack_key is not None:
        _hit_s = _FACT_STACK_CACHE.get(stack_key)
        if _hit_s is not None and _hit_s[0]() is hkls:
            _FACT_STACK_CACHE[stack_key] = _FACT_STACK_CACHE.pop(stack_key)
            if not compute_grad or not compute_site_grad:
                in_stack_cache_arr = _hit_s[1]
        else:
            want_return_stack_cache = True

    res_dict = phys.compute_factored_stack_sf_batch(
        hkl_mat,
        s2_vals,
        q_cart,
        all_orbits,
        orbit_offs_arr,
        is_aniso_arr,
        beq_arr,
        all_u_stack,
        site_f_re,
        site_f_im,
        site_grp_arr,
        stk_xyz_arr,
        stk_grp_arr,
        int(n_groups),
        float("nan") if flack_f is None else float(flack_f),
        bool(hkls.merge_friedel),
        int(ign_mode),
        bool(compute_grad),
        all_rot_stack,
        site_p_xyz,
        site_p_adp if need_site_grad_eff else None,
        not all_no_u6,
        in_base_cache_arr,
        want_return_base_cache,
        in_stack_cache_arr,
        want_return_stack_cache,
        bool(compute_site_grad),
    )
    if base_key is not None and want_return_base_cache and "base_cache" in res_dict:
        import weakref
        _FACT_BASE_CACHE.pop(base_key, None)
        _FACT_BASE_CACHE[base_key] = (weakref.ref(hkls), res_dict["base_cache"])
        while len(_FACT_BASE_CACHE) > 16:
            _FACT_BASE_CACHE.pop(next(iter(_FACT_BASE_CACHE)))
    if stack_key is not None and want_return_stack_cache and "stack_cache" in res_dict:
        import weakref
        _FACT_STACK_CACHE.pop(stack_key, None)
        _FACT_STACK_CACHE[stack_key] = (weakref.ref(hkls), res_dict["stack_cache"])
        while len(_FACT_STACK_CACHE) > 16:
            _FACT_STACK_CACHE.pop(next(iter(_FACT_STACK_CACHE)))
    sf_res = StructureFactorResult(
        A01=res_dict["A01"],
        A11=res_dict["A11"],
        B01=res_dict["B01"],
        B11=res_dict["B11"],
        F_real=res_dict["F_real"],
        F_imag=res_dict["F_imag"],
        F2=res_dict["F2"],
        F2_plus=res_dict["F2_plus"],
        F2_minus=res_dict["F2_minus"],
        F2_merged=res_dict["F2_merged"],
        F2_flack=res_dict["F2_flack"],
        Q1=res_dict["Q1"],
        Q2=res_dict["Q2"],
        phase_angles=res_dict["phase_angles"],
    )
    if not compute_grad:
        if sf_res_key is not None:
            import weakref
            _FACT_SF_RESULT_CACHE.pop(sf_res_key, None)
            _FACT_SF_RESULT_CACHE[sf_res_key] = (weakref.ref(hkls), sf_res, None)
            while len(_FACT_SF_RESULT_CACHE) > 16:
                _FACT_SF_RESULT_CACHE.pop(next(iter(_FACT_SF_RESULT_CACHE)))
        return sf_res
    grad_info: dict[str, Any] = {
        "A01": res_dict["A01"],
        "A11": res_dict["A11"],
        "B01": res_dict["B01"],
        "B11": res_dict["B11"],
        "A_sites": res_dict["A_sites"],
        "B_sites": res_dict["B_sites"],
        "dF2_dxyz": res_dict["dF2_dxyz"],
        "dF2_dbeq": res_dict["dF2_dbeq"],
        "dF2_du6": res_dict["dF2_du6"],
        "dF2_dflack": res_dict["dF2_dflack"],
        "dF2_dstack": res_dict["dF2_dstack"],
        "f_re_sp": f_re_sp_mat,
        "f_im_sp": f_im_sp_mat,
        "site_to_sf_idx": site_to_sf_idx,
        "sp_to_row": sp_to_row,
        "has_flack": flack_f is not None,
        "flack": float(flack_f) if flack_f is not None else 0.0,
        "ignore_friedel": ign_eff,
        "has_site_grad": bool(need_site_grad_eff),
    }
    if sf_res_key is not None:
        import weakref
        _FACT_SF_RESULT_CACHE.pop(sf_res_key, None)
        _FACT_SF_RESULT_CACHE[sf_res_key] = (weakref.ref(hkls), sf_res, dict(grad_info))
        while len(_FACT_SF_RESULT_CACHE) > 16:
            _FACT_SF_RESULT_CACHE.pop(next(iter(_FACT_SF_RESULT_CACHE)))
    return sf_res, grad_info


def compute_site_sf_components(
    site: SiteModel,
    *,
    hkl_mat: np.ndarray,
    s_vals: np.ndarray,
    s2_vals: np.ndarray,
    q_cart: np.ndarray,
    sg: SpaceGroup,
    provider: ScatteringFactorProvider,
    rad_mode: str,
    wavelength: float | None,
    energies_ev: np.ndarray | float | None,
    scale_occ_f: float,
    nine_param: bool,
    use_tube_dispersion: bool,
    no_f11: bool,
    out_of_range_mode: str,
    atom_overrides: Mapping[str, AtomAnomOverride | tuple[float | None, float | None, float | None]] | None,
    site_tol: float,
    symmetrize_adp: bool,
    scattering_cache: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-site `(A01, A11, B01, B11)` arrays using a shared `scattering_cache`."""
    n_refl = hkl_mat.shape[0]
    a01_s = np.zeros(n_refl, dtype=np.float64)
    a11_s = np.zeros(n_refl, dtype=np.float64)
    b01_s = np.zeros(n_refl, dtype=np.float64)
    b11_s = np.zeros(n_refl, dtype=np.float64)
    if not site.occupancies:
        return a01_s, a11_s, b01_s, b11_s

    site_res = constrain_site(sg, site.xyz, tol=site_tol)
    orbit = np.ascontiguousarray(site_res.orbit, dtype=np.float64)  # (M_site, 3)
    m_site = int(orbit.shape[0])
    hkl_c = np.ascontiguousarray(hkl_mat, dtype=np.float64)
    q_cart_c = np.ascontiguousarray(q_cart, dtype=np.float64)
    s2_c = np.ascontiguousarray(s2_vals, dtype=np.float64)

    phys = _get_native_sf_physics()
    if site.u6 is not None:
        if symmetrize_adp:
            adp_res = constrain_adp(sg, site_res.xyz_projected, u6=site.u6, tol=site_tol)
            assert adp_res.u6_projected is not None
            U_0 = u6_to_mat(adp_res.u6_projected)
        else:
            U_0 = u6_to_mat(site.u6)
        rot_stack = _orbit_operator_rotations(sg, site_res.xyz_projected, orbit)  # (M_site, 3, 3)
        U_stack = np.einsum("eij,jk,elk->eil", rot_stack, U_0, rot_stack)  # R_e U_0 R_e^T
        if phys is not None and n_refl * m_site >= 64:
            sf_d = phys.compute_structure_factors_batch(
                hkl_c,
                s2_c,
                q_cart_c,
                orbit,
                np.array([0, m_site], dtype=np.int64),
                np.array([1], dtype=np.int8),
                np.array([0.0], dtype=np.float64),
                np.ascontiguousarray(U_stack.reshape(m_site, 9), dtype=np.float64),
                np.ones((1, n_refl), dtype=np.float64),
                np.zeros((1, n_refl), dtype=np.float64),
                float("nan"),
                True,
                -1,
                False,
            )
            A_site = sf_d["A01"]
            B_site = sf_d["B01"]
        elif n_refl * m_site >= 256:
            A_site, B_site = _site_sf_aniso_njit(
                hkl_c,
                orbit,
                q_cart_c,
                np.ascontiguousarray(U_stack, dtype=np.float64),
            )
        else:
            phases = (2.0 * np.pi) * (hkl_mat @ orbit.T)  # (N, M_site)
            cos_ph = np.cos(phases)
            sin_ph = np.sin(phases)
            exponent = -2.0 * (np.pi ** 2) * np.einsum("ni,eij,nj->ne", q_cart, U_stack, q_cart)
            T_ne = np.exp(np.clip(exponent, -700.0, 700.0))
            A_site = np.sum(T_ne * cos_ph, axis=1)
            B_site = np.sum(T_ne * sin_ph, axis=1)
    else:
        if phys is not None and n_refl * m_site >= 64:
            sf_d = phys.compute_structure_factors_batch(
                hkl_c,
                s2_c,
                q_cart_c,
                orbit,
                np.array([0, m_site], dtype=np.int64),
                np.array([0], dtype=np.int8),
                np.array([float(site.beq)], dtype=np.float64),
                np.zeros((m_site, 9), dtype=np.float64),
                np.ones((1, n_refl), dtype=np.float64),
                np.zeros((1, n_refl), dtype=np.float64),
                float("nan"),
                True,
                -1,
                False,
            )
            A_site = sf_d["A01"]
            B_site = sf_d["B01"]
        elif n_refl * m_site >= 256:
            A_site, B_site = _site_sf_iso_njit(
                hkl_c,
                orbit,
                s2_c,
                float(site.beq),
            )
        else:
            phases = (2.0 * np.pi) * (hkl_mat @ orbit.T)  # (N, M_site)
            cos_ph = np.cos(phases)
            sin_ph = np.sin(phases)
            T_iso = np.exp(np.clip(-site.beq * s2_vals, -700.0, 700.0))
            A_site = T_iso * np.sum(cos_ph, axis=1)
            B_site = T_iso * np.sum(sin_ph, axis=1)

    for species_sym, occ_val in site.occupancies:
        eff_occ = occ_val * scale_occ_f
        if eff_occ == 0.0:
            continue
        sp_key = species_sym.strip()
        if sp_key.strip('"\'').lower() in ("", "dummy"):
            continue
        if sp_key not in scattering_cache:
            scattering_cache[sp_key] = provider.resolve_atom_scattering(
                sp_key,
                s_vals,
                radiation=rad_mode,
                wavelength=wavelength,
                energies_ev=energies_ev,
                nine_param=nine_param,
                use_tube_dispersion=use_tube_dispersion,
                no_f11=no_f11,
                out_of_range_mode=out_of_range_mode,
                atom_overrides=atom_overrides,
            )
        f_re, f_im = scattering_cache[sp_key]
        a01_s += eff_occ * f_re * A_site
        a11_s += eff_occ * f_im * A_site
        b01_s += eff_occ * f_re * B_site
        b11_s += eff_occ * f_im * B_site

    return a01_s, a11_s, b01_s, b11_s


def assemble_sf_result(
    A01: np.ndarray,
    A11: np.ndarray,
    B01: np.ndarray,
    B11: np.ndarray,
    *,
    flack_f: float | None = None,
    merge_friedel: bool = True,
    ignore_friedel_differences: bool | None = None,
) -> StructureFactorResult:
    """Assemble `StructureFactorResult` from summed `(A01, A11, B01, B11)` arrays."""
    F_real = A01 - B11
    F_imag = A11 + B01
    F2_plus = F_real * F_real + F_imag * F_imag
    F_real_neg = A01 + B11
    F_imag_neg = A11 - B01
    F2_minus = F_real_neg * F_real_neg + F_imag_neg * F_imag_neg

    Q1 = A01 * A01 + B01 * B01 + A11 * A11 + B11 * B11
    Q2 = 2.0 * (B01 * A11 - A01 * B11)
    F2_merged = Q1

    F2_flack: np.ndarray | None = None
    if flack_f is not None:
        F2_flack = (1.0 - flack_f) * F2_plus + flack_f * F2_minus

    ignore_friedel = (
        merge_friedel
        if ignore_friedel_differences is None
        else bool(ignore_friedel_differences)
    )
    if F2_flack is not None and not ignore_friedel:
        F2 = F2_flack
    elif ignore_friedel:
        F2 = F2_merged
    else:
        F2 = F2_plus

    im_for_phase = np.where(np.abs(F_imag) <= 1e-13 * np.abs(F_real), 0.0, F_imag)
    phase_angles = np.arctan2(im_for_phase, F_real)
    phase_angles = np.where((F_real == 0.0) & (im_for_phase == 0.0), 0.0, phase_angles)
    phase_angles = np.where(phase_angles == -0.0, 0.0, phase_angles)

    return StructureFactorResult(
        A01=A01,
        A11=A11,
        B01=B01,
        B11=B11,
        F_real=F_real,
        F_imag=F_imag,
        F2=F2,
        F2_plus=F2_plus,
        F2_minus=F2_minus,
        F2_merged=F2_merged,
        F2_flack=F2_flack,
        Q1=Q1,
        Q2=Q2,
        phase_angles=phase_angles,
    )


def clear_structure_factor_caches() -> None:
    """Clear module-level structure-factor caches at session boundaries."""
    for _cname in (
        "_SF_PROVIDER_BY_REG_CACHE",
        "_RAD_MODE_CACHE",
        "_SF_ORBITS_CACHE",
        "_PURE_TRANS_SG_CACHE",
        "_SG_T_CACHE",
        "_SF_SCATT_CACHE",
        "_FACT_STATIC_BUF_CACHE",
        "_FACT_SCATT_CACHE",
        "_FACT_SF_RESULT_CACHE",
        "_FACT_BASE_CACHE",
        "_FACT_STACK_CACHE",
        "_SFG_SITE_F_CACHE",
        "_SFG_SP_CACHE",
        "_SFG_GEN_STATIC_CACHE",
    ):
        _cd = globals().get(_cname)
        if isinstance(_cd, dict):
            _cd.clear()
