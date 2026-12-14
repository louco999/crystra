"""Unit cell geometry, reciprocal metric, and space-group HKL reflection generator."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import operator
import threading
from typing import Any, Mapping, Sequence

import numpy as np

from crystra.crystal.symmetry import LatticeConstraints, SpaceGroup


def _canonical_hkl_key(hkl: tuple[int, int, int]) -> tuple[int, int, int, int, int]:
    """Sort key preferring all-nonnegative indices and larger (h, k, l)."""
    h, k, l = hkl
    neg_count = int(h < 0) + int(k < 0) + int(l < 0)
    pos_count = int(h > 0) + int(k > 0) + int(l > 0)
    return (neg_count, -pos_count, -h, -k, -l)


@dataclass(frozen=True)
class UnitCell:
    """Crystallographic unit cell with direct/reciprocal metrics and d-spacing helpers."""

    a: float
    b: float
    c: float
    al: float = 90.0
    be: float = 90.0
    ga: float = 90.0

    def __post_init__(self) -> None:
        a = float(self.a)
        b = float(self.b)
        c = float(self.c)
        al = float(self.al)
        be = float(self.be)
        ga = float(self.ga)
        LatticeConstraints.validate_cell(a, b, c, al, be, ga)
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "c", c)
        object.__setattr__(self, "al", al)
        object.__setattr__(self, "be", be)
        object.__setattr__(self, "ga", ga)

    @classmethod
    def from_space_group(
        cls,
        sg: SpaceGroup,
        cell_params: Mapping[str, float],
        use_system_angles: bool = True,
    ) -> UnitCell:
        """Construct a UnitCell applying space-group lattice constraints and defaults."""
        resolved = sg.apply_lattice_defaults(cell_params, use_system_angles=use_system_angles)
        return cls(
            a=resolved["a"],
            b=resolved["b"],
            c=resolved["c"],
            al=resolved["al"],
            be=resolved["be"],
            ga=resolved["ga"],
        )

    @property
    def metric_tensor(self) -> np.ndarray:
        """Direct-space 3x3 metric tensor G (Angstrom^2)."""
        cached = getattr(self, "_cached_metric_tensor", None)
        if cached is None:
            ca = math.cos(math.radians(self.al))
            cb = math.cos(math.radians(self.be))
            cg = math.cos(math.radians(self.ga))
            a, b, c = self.a, self.b, self.c
            cached = np.array(
                [
                    [a * a, a * b * cg, a * c * cb],
                    [a * b * cg, b * b, b * c * ca],
                    [a * c * cb, b * c * ca, c * c],
                ],
                dtype=np.float64,
            )
            cached.setflags(write=False)
            object.__setattr__(self, "_cached_metric_tensor", cached)
        return cached

    @property
    def reciprocal_metric_tensor(self) -> np.ndarray:
        """Reciprocal-space 3x3 metric tensor G* = G^{-1} (Angstrom^-2)."""
        cached = getattr(self, "_cached_recip_metric_tensor", None)
        if cached is None:
            G_star = np.linalg.inv(self.metric_tensor)
            cached = 0.5 * (G_star + G_star.T)
            cached.setflags(write=False)
            object.__setattr__(self, "_cached_recip_metric_tensor", cached)
        return cached

    @property
    def volume(self) -> float:
        """Unit-cell volume V in Angstrom^3."""
        cached = getattr(self, "_cached_volume", None)
        if cached is None:
            ca = math.cos(math.radians(self.al))
            cb = math.cos(math.radians(self.be))
            cg = math.cos(math.radians(self.ga))
            det_norm = 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg
            cached = float(self.a * self.b * self.c * math.sqrt(det_norm))
            object.__setattr__(self, "_cached_volume", cached)
        return cached

    @property
    def reciprocal_lengths(self) -> tuple[float, float, float]:
        """Reciprocal axis lengths (a*, b*, c*) = (sqrt(G*_00), sqrt(G*_11), sqrt(G*_22))."""
        cached = getattr(self, "_cached_recip_lengths", None)
        if cached is None:
            G_star = self.reciprocal_metric_tensor
            cached = (
                float(math.sqrt(G_star[0, 0])),
                float(math.sqrt(G_star[1, 1])),
                float(math.sqrt(G_star[2, 2])),
            )
            object.__setattr__(self, "_cached_recip_lengths", cached)
        return cached

    @property
    def orthogonalization_matrix(self) -> np.ndarray:
        """3x3 matrix L mapping fractional coordinates x to Cartesian r = L @ x (L.T @ L = G)."""
        cached = getattr(self, "_cached_ortho_mat", None)
        if cached is None:
            ca = math.cos(math.radians(self.al))
            cb = math.cos(math.radians(self.be))
            cg = math.cos(math.radians(self.ga))
            sg = math.sin(math.radians(self.ga))
            a, b, c = self.a, self.b, self.c
            vol = self.volume
            cached = np.array(
                [
                    [a, b * cg, c * cb],
                    [0.0, b * sg, c * (ca - cb * cg) / sg],
                    [0.0, 0.0, vol / (a * b * sg)],
                ],
                dtype=np.float64,
            )
            cached.setflags(write=False)
            object.__setattr__(self, "_cached_ortho_mat", cached)
        return cached

    def d_spacing(
        self,
        h: int | Sequence[int] | np.ndarray,
        k: int | Sequence[int] | np.ndarray,
        l: int | Sequence[int] | np.ndarray,
    ) -> float | np.ndarray:
        """Compute d-spacing (Angstrom) from 1/d^2 = h^T G* h."""
        G_star = self.reciprocal_metric_tensor
        is_scalar = np.ndim(h) == 0 and np.ndim(k) == 0 and np.ndim(l) == 0
        h_arr = np.asarray(h, dtype=np.float64)
        k_arr = np.asarray(k, dtype=np.float64)
        l_arr = np.asarray(l, dtype=np.float64)
        hkl = np.stack(np.broadcast_arrays(h_arr, k_arr, l_arr), axis=-1)
        if np.any(np.all(hkl == 0.0, axis=-1)):
            raise ValueError("d_spacing is undefined for (0, 0, 0).")
        inv_d2 = np.einsum("...i,ij,...j->...", hkl, G_star, hkl)
        if np.any(inv_d2 <= 0.0):
            raise ValueError("Invalid non-positive 1/d^2 encountered.")
        d_val = 1.0 / np.sqrt(inv_d2)
        if is_scalar:
            return float(d_val)
        return d_val

    def s_value(
        self,
        h: int | Sequence[int] | np.ndarray,
        k: int | Sequence[int] | np.ndarray,
        l: int | Sequence[int] | np.ndarray,
    ) -> float | np.ndarray:
        """Compute s = sin(theta) / lambda = 1 / (2 * d) in Angstrom^-1."""
        d_val = self.d_spacing(h, k, l)
        if np.ndim(d_val) == 0:
            return 0.5 / float(d_val)
        return 0.5 / np.asarray(d_val, dtype=np.float64)


@dataclass(frozen=True)
class HklTable:
    """Generated symmetry-unique crystallographic reflection list."""

    h: np.ndarray
    k: np.ndarray
    l: np.ndarray
    mult: np.ndarray
    d_spacing: np.ndarray
    is_centric: np.ndarray
    phase_angles: tuple[tuple[float, float] | None, ...]
    eq_hkls: tuple[np.ndarray, ...]
    merge_friedel: bool = True

    def __post_init__(self) -> None:
        h_arr = np.asarray(self.h, dtype=np.int64)
        k_arr = np.asarray(self.k, dtype=np.int64)
        l_arr = np.asarray(self.l, dtype=np.int64)
        m_arr = np.asarray(self.mult, dtype=np.int64)
        d_arr = np.asarray(self.d_spacing, dtype=np.float64)
        c_arr = np.asarray(self.is_centric, dtype=bool)
        n = h_arr.shape[0]
        for name, arr in (
            ("h", h_arr),
            ("k", k_arr),
            ("l", l_arr),
            ("mult", m_arr),
            ("d_spacing", d_arr),
            ("is_centric", c_arr),
        ):
            if arr.shape != (n,):
                raise ValueError(f"HklTable field {name!r} has shape {arr.shape}, expected ({n},).")
        if len(self.phase_angles) != n:
            raise ValueError(f"phase_angles length {len(self.phase_angles)} != {n}.")
        if len(self.eq_hkls) != n:
            raise ValueError(f"eq_hkls length {len(self.eq_hkls)} != {n}.")
        object.__setattr__(self, "h", h_arr)
        object.__setattr__(self, "k", k_arr)
        object.__setattr__(self, "l", l_arr)
        object.__setattr__(self, "mult", m_arr)
        object.__setattr__(self, "d_spacing", d_arr)
        object.__setattr__(self, "is_centric", c_arr)
        object.__setattr__(self, "phase_angles", tuple(self.phase_angles))
        object.__setattr__(self, "eq_hkls", tuple(self.eq_hkls))
        object.__setattr__(self, "merge_friedel", bool(self.merge_friedel))

    def __len__(self) -> int:
        return int(self.h.shape[0])

    @property
    def hkl_array(self) -> np.ndarray:
        """Return (N, 3) int64 array of canonical (h, k, l) indices."""
        if len(self) == 0:
            return np.empty((0, 3), dtype=np.int64)
        return np.column_stack((self.h, self.k, self.l))

    @property
    def s_values(self) -> np.ndarray:
        """Return s = sin(theta) / lambda = 1 / (2 * d) array in Angstrom^-1."""
        return 0.5 / self.d_spacing

    def two_theta(self, wavelength: float) -> np.ndarray:
        """Compute Bragg 2*theta angles in degrees (NaN when lambda / (2d) > 1)."""
        lam = float(wavelength)
        if not math.isfinite(lam) or lam <= 0.0:
            raise ValueError(f"wavelength must be finite and positive, got {wavelength!r}")
        if len(self) == 0:
            return np.empty(0, dtype=np.float64)
        _tc = getattr(self, "_th2_cache", None)
        if _tc is not None and _tc[0] == lam and _tc[1] is self.d_spacing:
            return _tc[2].copy()
        ratio = lam / (2.0 * self.d_spacing)
        valid = ratio <= 1.0
        out = np.full(len(self), np.nan, dtype=np.float64)
        out[valid] = np.degrees(2.0 * np.arcsin(np.clip(ratio[valid], -1.0, 1.0)))
        try:
            object.__setattr__(self, "_th2_cache", (lam, self.d_spacing, out.copy()))
        except Exception:
            pass
        return out

    def to_rows(self) -> list[dict[str, Any]]:
        """Convert reflection table to list of row dicts."""
        rows: list[dict[str, Any]] = []
        for idx in range(len(self)):
            rows.append(
                {
                    "H": int(self.h[idx]),
                    "K": int(self.k[idx]),
                    "L": int(self.l[idx]),
                    "M": int(self.mult[idx]),
                    "D_spacing": float(self.d_spacing[idx]),
                    "is_centric": bool(self.is_centric[idx]),
                    "phase_angles": self.phase_angles[idx],
                }
            )
        return rows


def _empty_hkl_table(merge_friedel: bool) -> HklTable:
    return HklTable(
        h=np.empty(0, dtype=np.int64),
        k=np.empty(0, dtype=np.int64),
        l=np.empty(0, dtype=np.int64),
        mult=np.empty(0, dtype=np.int64),
        d_spacing=np.empty(0, dtype=np.float64),
        is_centric=np.empty(0, dtype=bool),
        phase_angles=(),
        eq_hkls=(),
        merge_friedel=merge_friedel,
    )


def _enumerate_ellipsoid_candidates(G_star: np.ndarray, d_min: float) -> np.ndarray:
    """
    Enumerate all integer (h, k, l) != (0, 0, 0) satisfying h^T G* h <= (1/d_min)^2 * (1 + 1e-12).
    """
    r2 = (1.0 / (d_min * d_min)) * (1.0 + 1e-11)
    g00, g01, g02 = float(G_star[0, 0]), float(G_star[0, 1]), float(G_star[0, 2])
    g11, g12, g22 = float(G_star[1, 1]), float(G_star[1, 2]), float(G_star[2, 2])

    # Schur complement of G* after eliminating l: M2 * [h, k]^T <= r2
    m00 = g00 - (g02 * g02) / g22
    m01 = g01 - (g02 * g12) / g22
    m11 = g11 - (g12 * g12) / g22
    # Schur complement eliminating k as well: s0 * h^2 <= r2
    s0 = m00 - (m01 * m01) / m11
    h_lim = int(math.floor(math.sqrt(max(0.0, r2 / s0)) + 1e-9))

    h_vals = np.arange(-h_lim, h_lim + 1, dtype=np.int64)
    h_f = h_vals.astype(np.float64)
    b_k = m01 * h_f
    c_k = m00 * (h_f * h_f) - r2
    disc_k = b_k * b_k - m11 * c_k
    valid_h = disc_k >= -1e-12
    if not np.any(valid_h):
        return np.empty((0, 3), dtype=np.int64)

    h_v = h_vals[valid_h]
    bk_v = b_k[valid_h]
    sqrt_dk = np.sqrt(np.maximum(0.0, disc_k[valid_h]))
    k_lo_v = np.ceil((-bk_v - sqrt_dk) / m11 - 1e-9).astype(np.int64)
    k_hi_v = np.floor((-bk_v + sqrt_dk) / m11 + 1e-9).astype(np.int64)
    k_cnt = np.maximum(0, k_hi_v - k_lo_v + 1)
    nz_k = k_cnt > 0
    if not np.any(nz_k):
        return np.empty((0, 3), dtype=np.int64)
    h_v = h_v[nz_k]
    k_lo_v = k_lo_v[nz_k]
    k_cnt = k_cnt[nz_k]
    tot_hk = int(np.sum(k_cnt))
    k_off = np.cumsum(k_cnt) - k_cnt
    h_hk = np.repeat(h_v, k_cnt)
    k_hk = np.arange(tot_hk, dtype=np.int64) - np.repeat(k_off, k_cnt) + np.repeat(k_lo_v, k_cnt)

    hf_hk = h_hk.astype(np.float64)
    kf_hk = k_hk.astype(np.float64)
    b_l = g02 * hf_hk + g12 * kf_hk
    c_l = g00 * (hf_hk * hf_hk) + 2.0 * g01 * hf_hk * kf_hk + g11 * (kf_hk * kf_hk) - r2
    disc_l = b_l * b_l - g22 * c_l
    valid_l = disc_l >= -1e-12
    if not np.any(valid_l):
        return np.empty((0, 3), dtype=np.int64)

    h_ok = h_hk[valid_l]
    k_ok = k_hk[valid_l]
    bl_v = b_l[valid_l]
    sqrt_dl = np.sqrt(np.maximum(0.0, disc_l[valid_l]))
    l_lo_v = np.ceil((-bl_v - sqrt_dl) / g22 - 1e-9).astype(np.int64)
    l_hi_v = np.floor((-bl_v + sqrt_dl) / g22 + 1e-9).astype(np.int64)
    l_cnt = np.maximum(0, l_hi_v - l_lo_v + 1)
    nz_l = l_cnt > 0
    if not np.any(nz_l):
        return np.empty((0, 3), dtype=np.int64)
    h_ok = h_ok[nz_l]
    k_ok = k_ok[nz_l]
    l_lo_v = l_lo_v[nz_l]
    l_cnt = l_cnt[nz_l]
    tot_hkl = int(np.sum(l_cnt))
    l_off = np.cumsum(l_cnt) - l_cnt
    H_all = np.empty((tot_hkl, 3), dtype=np.int64)
    H_all[:, 0] = np.repeat(h_ok, l_cnt)
    H_all[:, 1] = np.repeat(k_ok, l_cnt)
    H_all[:, 2] = np.arange(tot_hkl, dtype=np.int64) - np.repeat(l_off, l_cnt) + np.repeat(l_lo_v, l_cnt)
    origin_mask = (H_all[:, 0] == 0) & (H_all[:, 1] == 0) & (H_all[:, 2] == 0)
    if np.any(origin_mask):
        H_all = H_all[~origin_mask]
    return H_all


def _filter_systematic_absences(H: np.ndarray, sg: SpaceGroup) -> np.ndarray:
    """
    Filter out reflections systematically absent under sg.ops.

    h is absent iff exists (R, t) in sg.ops with R^T h == h and h . t not in Z.
    """
    if H.shape[0] == 0:
        return H

    keep = np.ones(H.shape[0], dtype=bool)

    # Fast centering pre-filter
    cvecs = sg.centering_vectors
    if cvecs.shape[0] > 1:
        for cv in cvecs[1:]:
            c12 = np.rint(cv * 12.0).astype(np.int64)
            if np.allclose(cv * 12.0, c12, atol=1e-8):
                dot12 = (H[:, 0] * int(c12[0]) + H[:, 1] * int(c12[1]) + H[:, 2] * int(c12[2])) % 12
                keep &= dot12 == 0
            else:
                dot = H @ cv
                keep &= np.abs(dot - np.rint(dot)) <= 1e-6
        H = H[keep]
        if H.shape[0] == 0:
            return H
        keep = np.ones(H.shape[0], dtype=bool)

    # Full space-group operator absence check grouped by unique R (eliminates centering repeats)
    rot_groups: dict[bytes, tuple[np.ndarray, list[Any]]] = {}
    for op in sg.ops:
        t12 = op.t_twelfths
        if t12 is not None and t12 == (0, 0, 0):
            continue
        if t12 is None and np.all(np.abs(op.t) < 1e-9):
            continue
        rk = op.R.tobytes()
        grp = rot_groups.get(rk)
        if grp is None:
            rot_groups[rk] = (op.R, [op])
        else:
            grp[1].append(op)
    for r_mat, ops_grp in rot_groups.values():
        fixed = np.all((H @ r_mat) == H, axis=1)
        if not np.any(fixed):
            continue
        H_fix = H[fixed]
        bad_any = np.zeros(H_fix.shape[0], dtype=bool)
        for op in ops_grp:
            t12 = op.t_twelfths
            if t12 is not None:
                dot12 = (
                    H_fix[:, 0] * int(t12[0])
                    + H_fix[:, 1] * int(t12[1])
                    + H_fix[:, 2] * int(t12[2])
                ) % 12
                bad_any |= dot12 != 0
            else:
                dot = H_fix @ op.t
                bad_any |= np.abs(dot - np.rint(dot)) > 1e-6
        if np.any(bad_any):
            fixed_idx = np.flatnonzero(fixed)
            keep[fixed_idx[bad_any]] = False

    return H[keep]


_HKL_GEN_CACHE: OrderedDict[tuple[Any, ...], HklTable] = OrderedDict()
_HKL_GEN_CACHE_MAX = 1024
_HKL_ORBIT_SUPERSET_CACHE: OrderedDict[
    tuple[Any, ...],
    list[tuple[np.ndarray, float, np.ndarray, HklTable]],
] = OrderedDict()
_HKL_ORBIT_SUPERSET_CACHE_MAX = 64
_HKL_GEN_CACHE_LOCK = threading.RLock()


def _sg_preserves_gstar(sg: SpaceGroup, G_star: np.ndarray) -> bool:
    scale = max(float(np.max(np.abs(G_star))), 1.0)
    tol = 1e-9 * scale
    for op in sg.ops:
        rt = op.R.T
        diff = op.R @ G_star @ rt - G_star
        if float(np.max(np.abs(diff))) > tol:
            return False
    return True


def generate_hkls(
    sg: SpaceGroup,
    cell: UnitCell,
    d_min: float,
    merge_friedel: bool = True,
    omit_hkls: Sequence[tuple[int, int, int]] | None = None,
    d_max: float | None = None,
) -> HklTable:
    """
    Generate symmetry-unique reflections (HklTable) with d >= d_min (and optional d <= d_max).

    Uses reciprocal action R^T @ h, exact group-theoretic systematic absences,
    Laue-group (merge_friedel=True) or point-group (merge_friedel=False) orbit grouping,
    centric phase restrictions, and canonical representative selection.
    """
    d_min_f = float(d_min)
    if not math.isfinite(d_min_f) or d_min_f <= 0.0:
        raise ValueError(f"d_min must be finite and positive, got {d_min!r}")

    d_max_f: float | None = None
    if d_max is not None:
        d_max_f = float(d_max)
        if not math.isfinite(d_max_f) or d_max_f <= 0.0:
            raise ValueError(f"d_max must be finite and positive, got {d_max!r}")
        if d_max_f < d_min_f:
            return _empty_hkl_table(merge_friedel=merge_friedel)

    omit_set: set[tuple[int, int, int]] = set()
    if omit_hkls is not None:
        for item in omit_hkls:
            if len(item) != 3:
                raise ValueError(f"omit_hkls entry must have length 3, got {item!r}")
            omit_set.add((int(item[0]), int(item[1]), int(item[2])))

    sg_key = getattr(sg, "_hkl_cache_key", None)
    if sg_key is None:
        sg_key = tuple(
            (op.R.tobytes(), op.t_twelfths, tuple(float(x) for x in op.t))
            for op in sg.ops
        )
        try:
            object.__setattr__(sg, "_hkl_cache_key", sg_key)
        except Exception:
            pass
    omit_tuple = tuple(sorted(omit_set)) if omit_set else ()
    cache_key = (
        sg_key,
        float(cell.a),
        float(cell.b),
        float(cell.c),
        float(cell.al),
        float(cell.be),
        float(cell.ga),
        d_min_f,
        d_max_f,
        bool(merge_friedel),
        omit_tuple,
    )
    with _HKL_GEN_CACHE_LOCK:
        cached_tbl = _HKL_GEN_CACHE.get(cache_key)
        if cached_tbl is not None:
            _HKL_GEN_CACHE.move_to_end(cache_key)
            return cached_tbl

    G_star = cell.reciprocal_metric_tensor
    sup_key = (sg_key, bool(merge_friedel), omit_tuple)
    can_use_sup = _sg_preserves_gstar(sg, G_star)
    inv_G_star: np.ndarray | None = None
    if can_use_sup:
        try:
            inv_G_star = np.linalg.inv(G_star)
        except np.linalg.LinAlgError:
            can_use_sup = False

    def _slice_from_sup(sup_tbl: HklTable) -> HklTable:
        if len(sup_tbl) == 0:
            return _empty_hkl_table(merge_friedel=merge_friedel)
        _g_key = (
            float(G_star[0, 0]),
            float(G_star[1, 1]),
            float(G_star[2, 2]),
            float(G_star[0, 1]),
            float(G_star[0, 2]),
            float(G_star[1, 2]),
            float(d_min_f),
            float(d_max_f) if d_max_f is not None else None,
            bool(merge_friedel),
        )
        _g_cache = getattr(sup_tbl, "_slice_g_cache", None)
        if _g_cache is not None:
            _g_hit = _g_cache.get(_g_key)
            if _g_hit is not None:
                return _g_hit
        else:
            _g_cache = {}
            try:
                object.__setattr__(sup_tbl, "_slice_g_cache", _g_cache)
            except Exception:
                _g_cache = None
        q_terms = getattr(sup_tbl, "_cached_q_terms", None)
        if q_terms is None:
            hf = np.asarray(sup_tbl.h, dtype=np.float64)
            kf = np.asarray(sup_tbl.k, dtype=np.float64)
            lf = np.asarray(sup_tbl.l, dtype=np.float64)
            q_terms = (hf * hf, kf * kf, lf * lf, 2.0 * hf * kf, 2.0 * hf * lf, 2.0 * kf * lf)
            try:
                object.__setattr__(sup_tbl, "_cached_q_terms", q_terms)
            except Exception:
                pass
        h2, k2, l2, hk2, hl2, kl2 = q_terms
        inv_d2 = (
            float(G_star[0, 0]) * h2
            + float(G_star[1, 1]) * k2
            + float(G_star[2, 2]) * l2
            + float(G_star[0, 1]) * hk2
            + float(G_star[0, 2]) * hl2
            + float(G_star[1, 2]) * kl2
        )
        d_vals = 1.0 / np.sqrt(inv_d2)
        mask = d_vals >= d_min_f * (1.0 - 1e-12)
        if d_max_f is not None:
            mask &= d_vals <= d_max_f * (1.0 + 1e-12)
        idx_m = np.flatnonzero(mask)
        if idx_m.size == 0:
            _res_empty = _empty_hkl_table(merge_friedel=merge_friedel)
            if _g_cache is not None:
                if len(_g_cache) >= 64:
                    _g_cache.clear()
                _g_cache[_g_key] = _res_empty
            return _res_empty
        d_m = d_vals[idx_m]
        _d_round = np.round(d_m, 11)
        if _d_round.size <= 1 or bool(np.all(_d_round[:-1] > _d_round[1:])):
            sel = idx_m
        else:
            h_m = sup_tbl.h[idx_m]
            k_m = sup_tbl.k[idx_m]
            l_m = sup_tbl.l[idx_m]
            order = np.lexsort((-l_m, -k_m, -h_m, -_d_round))
            sel = idx_m[order]
        sel_bytes = sel.tobytes()
        _slice_cache = getattr(sup_tbl, "_slice_sel_cache", None)
        if _slice_cache is None:
            _slice_cache = {}
            try:
                object.__setattr__(sup_tbl, "_slice_sel_cache", _slice_cache)
            except Exception:
                _slice_cache = None
        _sl_hit = _slice_cache.get(sel_bytes) if _slice_cache is not None else None
        if _sl_hit is not None:
            _h_out, _k_out, _l_out, _m_out, _ic_out, _pa_out, _eq_out = _sl_hit
        else:
            sel_list = sel.tolist()
            pa_sup = sup_tbl.phase_angles
            eq_sup = sup_tbl.eq_hkls
            if len(sel_list) == 1:
                _i0 = sel_list[0]
                _pa_out = (pa_sup[_i0],)
                _eq_out = (eq_sup[_i0],)
            else:
                _ig = operator.itemgetter(*sel_list)
                _pa_out = _ig(pa_sup)
                _eq_out = _ig(eq_sup)
            _h_out = sup_tbl.h[sel]
            _k_out = sup_tbl.k[sel]
            _l_out = sup_tbl.l[sel]
            _m_out = sup_tbl.mult[sel]
            _ic_out = sup_tbl.is_centric[sel]
            if _slice_cache is not None:
                if len(_slice_cache) >= 64:
                    _slice_cache.clear()
                _slice_cache[sel_bytes] = (_h_out, _k_out, _l_out, _m_out, _ic_out, _pa_out, _eq_out)
        _res_tbl = HklTable(
            h=_h_out,
            k=_k_out,
            l=_l_out,
            mult=_m_out,
            d_spacing=d_vals[sel],
            is_centric=_ic_out,
            phase_angles=_pa_out,
            eq_hkls=_eq_out,
            merge_friedel=merge_friedel,
        )
        if _g_cache is not None:
            if len(_g_cache) >= 64:
                _g_cache.clear()
            _g_cache[_g_key] = _res_tbl
        return _res_tbl

    tbl: HklTable | None = None
    if can_use_sup and inv_G_star is not None:
        req_rhs = 1.0 / ((d_min_f * (1.0 - 1e-9)) ** 2)
        matched_sup: HklTable | None = None
        with _HKL_GEN_CACHE_LOCK:
            sup_list = _HKL_ORBIT_SUPERSET_CACHE.get(sup_key)
            if sup_list is not None:
                for sup_G_star, sup_rhs, _sup_H, sup_tbl in sup_list:
                    eigs = np.linalg.eigvals(inv_G_star @ sup_G_star)
                    lam_max = float(np.max(np.real(eigs)))
                    if math.isfinite(lam_max) and lam_max * req_rhs <= sup_rhs:
                        matched_sup = sup_tbl
                        _HKL_ORBIT_SUPERSET_CACHE.move_to_end(sup_key)
                        break
        if matched_sup is not None:
            tbl = _slice_from_sup(matched_sup)

    if tbl is None:
        if can_use_sup:
            vol_est = (cell.a * cell.b * cell.c) / max(d_min_f ** 3, 1e-6)
            sup_margin = 0.82 if vol_est <= 25000.0 else 0.93
            sup_d_min = d_min_f * sup_margin
            sup_tbl = _generate_hkls_uncached(
                sg=sg,
                cell=cell,
                d_min_f=sup_d_min,
                d_max_f=None,
                merge_friedel=merge_friedel,
                omit_set=omit_set,
            )
            sup_rhs = 1.0 / ((sup_d_min * (1.0 - 1e-12)) ** 2)
            with _HKL_GEN_CACHE_LOCK:
                sup_list = _HKL_ORBIT_SUPERSET_CACHE.setdefault(sup_key, [])
                sup_list.insert(0, (G_star.copy(), sup_rhs, np.empty(0), sup_tbl))
                if len(sup_list) > 4:
                    sup_list.pop()
                _HKL_ORBIT_SUPERSET_CACHE.move_to_end(sup_key)
                if len(_HKL_ORBIT_SUPERSET_CACHE) > _HKL_ORBIT_SUPERSET_CACHE_MAX:
                    _HKL_ORBIT_SUPERSET_CACHE.popitem(last=False)
            tbl = _slice_from_sup(sup_tbl)
        else:
            tbl = _generate_hkls_uncached(
                sg=sg,
                cell=cell,
                d_min_f=d_min_f,
                d_max_f=d_max_f,
                merge_friedel=merge_friedel,
                omit_set=omit_set,
            )
    with _HKL_GEN_CACHE_LOCK:
        _HKL_GEN_CACHE[cache_key] = tbl
        _HKL_GEN_CACHE.move_to_end(cache_key)
        if len(_HKL_GEN_CACHE) > _HKL_GEN_CACHE_MAX:
            _HKL_GEN_CACHE.popitem(last=False)
    return tbl


def _generate_hkls_uncached(
    *,
    sg: SpaceGroup,
    cell: UnitCell,
    d_min_f: float,
    d_max_f: float | None,
    merge_friedel: bool,
    omit_set: set[tuple[int, int, int]],
) -> HklTable:

    G_star = cell.reciprocal_metric_tensor
    H_cand = _enumerate_ellipsoid_candidates(G_star, d_min_f)
    if H_cand.shape[0] == 0:
        return _empty_hkl_table(merge_friedel=merge_friedel)

    inv_d2 = np.einsum("ni,ij,nj->n", H_cand.astype(np.float64), G_star, H_cand.astype(np.float64))
    d_cand = 1.0 / np.sqrt(inv_d2)
    mask = d_cand >= d_min_f * (1.0 - 1e-12)
    if d_max_f is not None:
        mask &= d_cand <= d_max_f * (1.0 + 1e-12)
    H_cand = H_cand[mask]
    if H_cand.shape[0] == 0:
        return _empty_hkl_table(merge_friedel=merge_friedel)

    H_allowed = _filter_systematic_absences(H_cand, sg)
    if H_allowed.shape[0] == 0:
        return _empty_hkl_table(merge_friedel=merge_friedel)

    # Extract unique reciprocal rotation matrices R^T (and -R^T if merging Friedel mates)
    rot_map: dict[tuple[int, ...], np.ndarray] = {}
    for op in sg.ops:
        rt = op.R.T
        key_p = tuple(int(v) for v in rt.ravel())
        if key_p not in rot_map:
            rot_map[key_p] = rt
        if merge_friedel and not sg.is_centrosymmetric:
            rt_neg = -rt
            key_m = tuple(int(v) for v in rt_neg.ravel())
            if key_m not in rot_map:
                rot_map[key_m] = rt_neg

    group_mats = np.stack(list(rot_map.values()), axis=0)  # (G_pg, 3, 3)

    # Fast path for P1 / P-1 (group_mats is {I} or {I, -I})
    eye3 = np.eye(3, dtype=np.int64)
    is_triv_1 = group_mats.shape[0] == 1 and np.array_equal(group_mats[0], eye3)
    is_triv_2 = (
        group_mats.shape[0] == 2
        and np.array_equal(group_mats[0], eye3)
        and np.array_equal(group_mats[1], -eye3)
    )
    if is_triv_1 or is_triv_2:
        if is_triv_1:
            H_c = H_allowed
        else:
            h_col = H_allowed[:, 0]
            k_col = H_allowed[:, 1]
            l_col = H_allowed[:, 2]
            neg_v = (h_col < 0).astype(np.int64) + (k_col < 0).astype(np.int64) + (l_col < 0).astype(np.int64)
            pos_v = (h_col > 0).astype(np.int64) + (k_col > 0).astype(np.int64) + (l_col > 0).astype(np.int64)
            lex_pos = (h_col > 0) | ((h_col == 0) & ((k_col > 0) | ((k_col == 0) & (l_col >= 0))))
            is_canon = (neg_v < pos_v) | ((neg_v == pos_v) & lex_pos)
            H_c = H_allowed[is_canon]
            if H_c.shape[0] * 2 != H_allowed.shape[0]:
                # Fallback if H_allowed was not full-hemisphere symmetric
                is_triv_2 = False
                H_c = np.empty((0, 3), dtype=np.int64)
        if (is_triv_1 or is_triv_2) and H_c.shape[0] > 0:
            if omit_set:
                keep_om = np.array(
                    [(int(r[0]), int(r[1]), int(r[2])) not in omit_set for r in H_c],
                    dtype=bool,
                )
                H_c = H_c[keep_om]
            if H_c.shape[0] == 0:
                return _empty_hkl_table(merge_friedel=merge_friedel)
            Hf_c = H_c.astype(np.float64)
            d_vals = 1.0 / np.sqrt(np.einsum("ni,ij,nj->n", Hf_c, G_star, Hf_c))
            s_idx = np.lexsort((-H_c[:, 2], -H_c[:, 1], -H_c[:, 0], -np.round(d_vals, 11)))
            H_s = H_c[s_idx]
            d_out = d_vals[s_idx]
            n_refl = int(H_s.shape[0])
            h_out = np.ascontiguousarray(H_s[:, 0], dtype=np.int64)
            k_out = np.ascontiguousarray(H_s[:, 1], dtype=np.int64)
            l_out = np.ascontiguousarray(H_s[:, 2], dtype=np.int64)
            if is_triv_1:
                m_out = np.ones(n_refl, dtype=np.int64)
                eq_out = tuple(np.vsplit(H_s, n_refl))
            else:
                m_out = np.full(n_refl, 2, dtype=np.int64)
                H_pair = np.stack([H_s, -H_s], axis=1)  # (N, 2, 3)
                eq_out = tuple(H_pair[i] for i in range(n_refl))
            centric_out = np.zeros(n_refl, dtype=bool)
            phases_out: list[tuple[float, float] | None] = [None] * n_refl
            if len(sg.ops) == 1 and np.array_equal(sg.ops[0].R, eye3):
                return HklTable(
                    h=h_out,
                    k=k_out,
                    l=l_out,
                    mult=m_out,
                    d_spacing=d_out,
                    is_centric=centric_out,
                    phase_angles=tuple(phases_out),
                    eq_hkls=tuple(eq_out),
                    merge_friedel=merge_friedel,
                )
            ops_list = sg.ops
            r_mats = np.stack([op.R for op in ops_list], axis=0)
            for idx in range(n_refl):
                c_vec = H_s[idx]
                mapped = np.einsum("i,gij->gj", c_vec, r_mats)
                neg_matches = np.flatnonzero(np.all(mapped == -c_vec, axis=1))
                if neg_matches.size > 0:
                    centric_out[idx] = True
                    op_inv = ops_list[int(neg_matches[0])]
                    if op_inv.t_twelfths is not None:
                        t12 = op_inv.t_twelfths
                        h_dot_t = ((int(c_vec[0]) * t12[0] + int(c_vec[1]) * t12[1] + int(c_vec[2]) * t12[2]) % 12) / 12.0
                    else:
                        h_dot_t = float(np.dot(c_vec, op_inv.t)) % 1.0
                    phi0 = (math.pi * h_dot_t) % math.pi
                    if abs(phi0) < 1e-12 or abs(phi0 - math.pi) < 1e-12:
                        phi0 = 0.0
                    phi1 = (phi0 + math.pi) % (2.0 * math.pi)
                    if abs(phi1 - 2.0 * math.pi) < 1e-12:
                        phi1 = 0.0
                    phases_out[idx] = (float(phi0), float(phi1))
            return HklTable(
                h=h_out,
                k=k_out,
                l=l_out,
                mult=m_out,
                d_spacing=d_out,
                is_centric=centric_out,
                phase_angles=tuple(phases_out),
                eq_hkls=tuple(eq_out),
                merge_friedel=merge_friedel,
            )

    # Group into orbits using vectorized matrix multiplication
    records: list[tuple[float, tuple[int, int, int], int, np.ndarray]] = []
    gm_flat = np.ascontiguousarray(group_mats.transpose(2, 0, 1).reshape(3, -1))
    all_orbits = (H_allowed @ gm_flat).reshape(H_allowed.shape[0], group_mats.shape[0], 3)

    max_abs_h = int(np.max(np.abs(all_orbits))) if all_orbits.size > 0 else 0
    if all_orbits.shape[0] > 0 and max_abs_h <= 2048:
        base_k = 2 * (max_abs_h + 2)
        b_off = max_abs_h + 2
        h_o = all_orbits[..., 0]
        k_o = all_orbits[..., 1]
        l_o = all_orbits[..., 2]
        neg_c = (h_o < 0).astype(np.int64) + (k_o < 0).astype(np.int64) + (l_o < 0).astype(np.int64)
        pos_c = (h_o > 0).astype(np.int64) + (k_o > 0).astype(np.int64) + (l_o > 0).astype(np.int64)
        key_o = ((neg_c * 7 + (3 - pos_c)) * base_k + (b_off - h_o)) * (base_k * base_k) + (b_off - k_o) * base_k + (b_off - l_o)
        row_idx_a = np.arange(all_orbits.shape[0])
        best_g = np.argmin(key_o, axis=1)
        canon_keys = key_o[row_idx_a, best_g]
        _, uniq_pos = np.unique(canon_keys, return_index=True)
        canon_uniq = all_orbits[uniq_pos, best_g[uniq_pos]]
        if omit_set:
            keep_u = np.array(
                [(int(r[0]), int(r[1]), int(r[2])) not in omit_set for r in canon_uniq],
                dtype=bool,
            )
            canon_uniq = canon_uniq[keep_u]
            uniq_pos = uniq_pos[keep_u]
        if canon_uniq.shape[0] > 0:
            cf_u = canon_uniq.astype(np.float64)
            d_vals_u = 1.0 / np.sqrt(np.einsum("ni,ij,nj->n", cf_u, G_star, cf_u))
            orbits_u = all_orbits[uniq_pos]
            keys_u = key_o[uniq_pos]
            order_u = np.argsort(keys_u, axis=1, kind="mergesort")
            keys_sorted = np.take_along_axis(keys_u, order_u, axis=1)
            orbits_sorted = np.ascontiguousarray(
                np.take_along_axis(orbits_u, order_u[:, :, None], axis=1), dtype=np.int64
            )
            keep_first = np.empty_like(keys_sorted, dtype=bool)
            keep_first[:, 0] = True
            if keys_sorted.shape[1] > 1:
                keep_first[:, 1:] = keys_sorted[:, 1:] != keys_sorted[:, :-1]
            all_full_u = keep_first.all(axis=1)
            d_list_u = d_vals_u.tolist()
            cu_list_u = canon_uniq.tolist()
            n_g_u = int(keys_sorted.shape[1])
            for u_i in range(canon_uniq.shape[0]):
                cu = cu_list_u[u_i]
                canon = (int(cu[0]), int(cu[1]), int(cu[2]))
                if all_full_u[u_i]:
                    eq_sorted = orbits_sorted[u_i]
                    mult_u = n_g_u
                else:
                    eq_sorted = np.ascontiguousarray(orbits_sorted[u_i][keep_first[u_i]], dtype=np.int64)
                    mult_u = int(eq_sorted.shape[0])
                records.append((float(d_list_u[u_i]), canon, mult_u, eq_sorted))
    else:
        visited: set[tuple[int, int, int]] = set()
        for idx_row, row in enumerate(H_allowed):
            h_tup = (int(row[0]), int(row[1]), int(row[2]))
            if h_tup in visited:
                continue
            orbit_arr = all_orbits[idx_row]
            orbit_set = {(int(r[0]), int(r[1]), int(r[2])) for r in orbit_arr}
            visited.update(orbit_set)
            canon = min(orbit_set, key=_canonical_hkl_key)
            if canon in omit_set:
                continue
            c_arr = np.array(canon, dtype=np.float64)
            d_val = 1.0 / math.sqrt(float(c_arr @ G_star @ c_arr))
            eq_sorted = np.array(sorted(orbit_set, key=_canonical_hkl_key), dtype=np.int64)
            records.append((d_val, canon, len(orbit_set), eq_sorted))

    if not records:
        return _empty_hkl_table(merge_friedel=merge_friedel)

    # Sort descending by d_spacing (deterministic tie-break by canonical index)
    records.sort(key=lambda rec: (-round(rec[0], 11), -rec[1][0], -rec[1][1], -rec[1][2]))

    # Pre-collect unique (R.T, t_twelfths, t) ops for centric/phase checks
    n_refl = len(records)
    h_out = np.empty(n_refl, dtype=np.int64)
    k_out = np.empty(n_refl, dtype=np.int64)
    l_out = np.empty(n_refl, dtype=np.int64)
    m_out = np.empty(n_refl, dtype=np.int64)
    d_out = np.empty(n_refl, dtype=np.float64)
    centric_out = np.zeros(n_refl, dtype=bool)
    phases_out: list[tuple[float, float] | None] = [None] * n_refl
    eq_out: list[np.ndarray] = []

    # Group sg.ops by R.T for fast centric lookup
    ops_list = sg.ops
    r_mats = np.stack([op.R for op in ops_list], axis=0)  # (|G|, 3, 3)

    for idx, (d_val, canon, mult, eq_sorted) in enumerate(records):
        h_out[idx] = canon[0]
        k_out[idx] = canon[1]
        l_out[idx] = canon[2]
        m_out[idx] = mult
        d_out[idx] = d_val
        eq_out.append(eq_sorted)

        c_vec = np.array(canon, dtype=np.int64)
        # Check if exists op in sg.ops with R^T @ h == -h (equivalently h @ R == -h)
        mapped = np.einsum("i,gij->gj", c_vec, r_mats)
        neg_matches = np.flatnonzero(np.all(mapped == -c_vec, axis=1))
        if neg_matches.size > 0:
            centric_out[idx] = True
            op_inv = ops_list[int(neg_matches[0])]
            if op_inv.t_twelfths is not None:
                t12 = op_inv.t_twelfths
                h_dot_t = ((canon[0] * t12[0] + canon[1] * t12[1] + canon[2] * t12[2]) % 12) / 12.0
            else:
                h_dot_t = float(np.dot(c_vec, op_inv.t)) % 1.0
            phi0 = (math.pi * h_dot_t) % math.pi
            if abs(phi0) < 1e-12 or abs(phi0 - math.pi) < 1e-12:
                phi0 = 0.0
            phi1 = (phi0 + math.pi) % (2.0 * math.pi)
            if abs(phi1 - 2.0 * math.pi) < 1e-12:
                phi1 = 0.0
            phases_out[idx] = (float(phi0), float(phi1))

    return HklTable(
        h=h_out,
        k=k_out,
        l=l_out,
        mult=m_out,
        d_spacing=d_out,
        is_centric=centric_out,
        phase_angles=tuple(phases_out),
        eq_hkls=tuple(eq_out),
        merge_friedel=merge_friedel,
    )
