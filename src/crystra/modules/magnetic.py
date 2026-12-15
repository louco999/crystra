"""Magnetic structure scattering, Shubnikov HKL generation, and refinement mode (#19)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import math
import operator
import threading
from typing import Any, Mapping, Sequence

import numpy as np

from crystra.crystal.hkl import (
    HklTable,
    UnitCell,
    _canonical_hkl_key,
    _empty_hkl_table,
    _enumerate_ellipsoid_candidates,
)
from crystra.crystal.scattering import AtomAnomOverride
from crystra.crystal.structure_factor import (
    SiteModel,
    StructureFactorResult,
    compute_structure_factors,
)
from crystra.crystal.symmetry import (
    MagSymOp,
    ShubnikovGroup,
    SpaceGroup,
    SymOp,
    cartesian_moment,
    crystal_axis_moment,
)
from crystra.crystal.wyckoff import constrain_adp, constrain_moment, u6_to_mat
from crystra.data.registry import DataRegistry, MagneticFormFactorData, get_default_registry
from crystra.inp.ast_nodes import AstNode, InpDocument, ParamDef, SiteNode, StrNode
from crystra.solver.problem import build_scoped_eval_context
from crystra.solver.runner import RefinementResult, SessionContext, register_mode

# Neutron magnetic scattering interaction constant: (gamma * r_0 / 2)^2 = (0.2695)^2
C_MAG: float = 0.07263025


@dataclass(frozen=True)
class MagneticSiteSpec:
    """Resolved magnetic and structural properties for a single site in a magnetic phase."""

    site_idx: int
    label: str
    xyz: tuple[float, float, float]
    occupancies: tuple[tuple[str, float], ...]
    beq: float = 0.0
    u6: tuple[float, float, float, float, float, float] | None = None
    m_frac_raw: tuple[float, float, float] = (0.0, 0.0, 0.0)
    m_frac: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mg: float = 2.0
    is_mag_only: bool = False
    is_magnetic: bool = False
    m_crystal_axis: tuple[float, float, float] = (0.0, 0.0, 0.0)
    m_cartesian: tuple[float, float, float] = (0.0, 0.0, 0.0)
    free_moment_axes: tuple[str, ...] = ()
    moment_constraints: dict[str, str] = field(default_factory=dict)
    stabilizer_size: int = 1


@dataclass(frozen=True)
class MagneticPhaseSpec:
    """Complete magnetic phase specification extracted from AST and runtime state."""

    phase_idx: int
    phase_name: str
    mag_sg: ShubnikovGroup
    spatial_sg: SpaceGroup
    cell: UnitCell
    radiation: str
    phase_mag_only: bool = False
    mag_only_for_mag_sites: bool = False
    sites: tuple[MagneticSiteSpec, ...] = ()


@dataclass
class MagneticResult:
    """Typed summary of magnetic phase scattering and constrained moments."""

    phases: list[MagneticPhaseSpec] = field(default_factory=list)
    phase_by_idx: dict[int, MagneticPhaseSpec] = field(default_factory=dict)
    f2_nuc_by_phase: dict[int, np.ndarray] = field(default_factory=dict)
    f2_mag_by_phase: dict[int, np.ndarray] = field(default_factory=dict)
    hkls_by_phase: dict[int, HklTable] = field(default_factory=dict)
    site_moments: dict[int, list[dict[str, Any]]] = field(default_factory=dict)


def spatial_space_group_from_shubnikov(
    mag_sg: ShubnikovGroup,
    data_reg: DataRegistry | None = None,
) -> SpaceGroup:
    """Build the underlying spatial ``SpaceGroup`` from all operators of ``mag_sg``."""
    sym_ops = [SymOp(R=op.R, t=op.t, t_twelfths=op.t_twelfths) for op in mag_sg.ops]
    return SpaceGroup.from_sym_ops(sym_ops, hm_symbol=mag_sg.symbol, data_reg=data_reg)


def _is_identity_rot(R: np.ndarray) -> bool:
    return bool(
        R[0, 0] == 1 and R[0, 1] == 0 and R[0, 2] == 0
        and R[1, 0] == 0 and R[1, 1] == 1 and R[1, 2] == 0
        and R[2, 0] == 0 and R[2, 1] == 0 and R[2, 2] == 1
    )


def _is_nonzero_translation(op: MagSymOp) -> bool:
    if op.t_twelfths is not None:
        return op.t_twelfths != (0, 0, 0)
    return bool(np.any(np.abs(op.t) > 1e-9))


def _filter_magnetic_absences(
    H: np.ndarray,
    mag_sg: ShubnikovGroup,
    *,
    mag_only: bool = False,
) -> np.ndarray:
    """Filter reflections using ONLY pure ``tr == +1`` lattice centerings (and anti-translations when ``mag_only``)."""
    if H.shape[0] == 0:
        return H

    keep = np.ones(H.shape[0], dtype=bool)
    anti_trans: list[MagSymOp] = []

    for op in mag_sg.ops:
        if not _is_identity_rot(op.R):
            continue
        if not _is_nonzero_translation(op):
            continue
        if op.time_reversal == 1:
            if op.t_twelfths is not None:
                c12 = op.t_twelfths
                dot12 = (H[:, 0] * int(c12[0]) + H[:, 1] * int(c12[1]) + H[:, 2] * int(c12[2])) % 12
                keep &= dot12 == 0
            else:
                dot = H @ op.t
                keep &= np.abs(dot - np.rint(dot)) <= 1e-6
        elif mag_only and op.time_reversal == -1:
            anti_trans.append(op)

    H_kept = H[keep]
    if H_kept.shape[0] == 0 or not anti_trans:
        return H_kept

    # For purely magnetic phases with Type IV anti-translations, reflections with h . t_anti in Z have F_mag == 0
    anti_allowed = np.zeros(H_kept.shape[0], dtype=bool)
    for op in anti_trans:
        if op.t_twelfths is not None:
            a12 = op.t_twelfths
            dot12 = (H_kept[:, 0] * int(a12[0]) + H_kept[:, 1] * int(a12[1]) + H_kept[:, 2] * int(a12[2])) % 12
            anti_allowed |= dot12 != 0
        else:
            dot = H_kept @ op.t
            anti_allowed |= np.abs(dot - np.rint(dot)) > 1e-6
    return H_kept[anti_allowed]


_MAG_HKL_CACHE: OrderedDict[tuple[Any, ...], HklTable] = OrderedDict()
_MAG_HKL_ORBIT_SUPERSET_CACHE: OrderedDict[
    tuple[Any, ...],
    list[tuple[np.ndarray, float, HklTable]],
] = OrderedDict()
_MAG_HKL_ORBIT_SUPERSET_CACHE_MAX = 64
_MAG_HKL_CACHE_LOCK = threading.RLock()
_MAG_HKL_CACHE_MAX = 128


def _mag_sg_preserves_gstar(mag_sg: ShubnikovGroup, G_star: np.ndarray) -> bool:
    scale = max(float(np.max(np.abs(G_star))), 1.0)
    tol = 1e-9 * scale
    for op in mag_sg.ops:
        rt = op.R.T
        diff = op.R @ G_star @ rt - G_star
        if float(np.max(np.abs(diff))) > tol:
            return False
    return True


def _generate_magnetic_hkls_uncached(
    *,
    mag_sg: ShubnikovGroup,
    G_star: np.ndarray,
    d_min_f: float,
    d_max_f: float | None,
    merge_friedel: bool,
    omit_set: set[tuple[int, int, int]],
    mag_only: bool,
) -> HklTable:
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

    H_allowed = _filter_magnetic_absences(H_cand, mag_sg, mag_only=mag_only)
    if H_allowed.shape[0] == 0:
        return _empty_hkl_table(merge_friedel=merge_friedel)

    rot_map: dict[tuple[int, ...], np.ndarray] = {}
    for op in mag_sg.ops:
        rt = op.R.T
        key_p = tuple(int(v) for v in rt.ravel())
        if key_p not in rot_map:
            rot_map[key_p] = rt
        if merge_friedel and not mag_sg.is_centrosymmetric:
            rt_neg = -rt
            key_m = tuple(int(v) for v in rt_neg.ravel())
            if key_m not in rot_map:
                rot_map[key_m] = rt_neg

    group_mats = np.stack(list(rot_map.values()), axis=0)
    all_orbits = np.einsum("gij,nj->ngi", group_mats, H_allowed)

    visited: set[tuple[int, int, int]] = set()
    records: list[tuple[float, tuple[int, int, int], int, np.ndarray]] = []

    h_list = H_allowed.tolist()
    for n_i, row_l in enumerate(h_list):
        h_tup = (row_l[0], row_l[1], row_l[2])
        if h_tup in visited:
            continue
        orbit_arr = all_orbits[n_i]
        orbit_set = {(r[0], r[1], r[2]) for r in orbit_arr.tolist()}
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

    records.sort(key=lambda rec: (-round(rec[0], 11), -rec[1][0], -rec[1][1], -rec[1][2]))

    n_refl = len(records)
    h_out = np.empty(n_refl, dtype=np.int64)
    k_out = np.empty(n_refl, dtype=np.int64)
    l_out = np.empty(n_refl, dtype=np.int64)
    m_out = np.empty(n_refl, dtype=np.int64)
    d_out = np.empty(n_refl, dtype=np.float64)
    centric_out = np.zeros(n_refl, dtype=bool)
    phases_out: list[tuple[float, float] | None] = [None] * n_refl
    eq_out: list[np.ndarray] = []

    ops_list = mag_sg.ops
    r_mats = np.stack([op.R for op in ops_list], axis=0)
    c_mat = np.empty((n_refl, 3), dtype=np.int64)

    for idx, (d_val, canon, mult, eq_sorted) in enumerate(records):
        h_out[idx] = canon[0]
        k_out[idx] = canon[1]
        l_out[idx] = canon[2]
        m_out[idx] = mult
        d_out[idx] = d_val
        c_mat[idx, 0] = canon[0]
        c_mat[idx, 1] = canon[1]
        c_mat[idx, 2] = canon[2]
        eq_out.append(eq_sorted)

    mapped_all = np.einsum("ni,gij->ngj", c_mat, r_mats)
    inv_mask = np.all(mapped_all == -c_mat[:, None, :], axis=2)
    centric_indices = np.flatnonzero(np.any(inv_mask, axis=1))
    if centric_indices.size > 0:
        centric_out[centric_indices] = True
        first_op_idx = np.argmax(inv_mask[centric_indices], axis=1)
        for idx_i, g_i in zip(centric_indices.tolist(), first_op_idx.tolist()):
            op_inv = ops_list[g_i]
            if op_inv.t_twelfths is not None:
                t12 = op_inv.t_twelfths
                h_dot_t = (
                    (int(h_out[idx_i]) * t12[0] + int(k_out[idx_i]) * t12[1] + int(l_out[idx_i]) * t12[2]) % 12
                ) / 12.0
            else:
                h_dot_t = float(np.dot(c_mat[idx_i], op_inv.t)) % 1.0
            phi0 = (math.pi * h_dot_t) % math.pi
            if abs(phi0) < 1e-12 or abs(phi0 - math.pi) < 1e-12:
                phi0 = 0.0
            phi1 = (phi0 + math.pi) % (2.0 * math.pi)
            if abs(phi1 - 2.0 * math.pi) < 1e-12:
                phi1 = 0.0
            phases_out[idx_i] = (float(phi0), float(phi1))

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


def generate_magnetic_hkls(
    mag_sg: ShubnikovGroup,
    cell: UnitCell,
    d_min: float,
    *,
    merge_friedel: bool = True,
    omit_hkls: Sequence[tuple[int, int, int]] | None = None,
    d_max: float | None = None,
    mag_only: bool = False,
) -> HklTable:
    """Generate symmetry-unique reflections for a magnetic phase (Shubnikov Types I-IV).

    Unlike nuclear ``generate_hkls``, screw and glide operators do NOT extinguish
    magnetic reflections because axial-vector moment transformations
    ``B_j = s_j * det(R_j) * R_j`` can flip moment components. Only pure
    ``tr == +1`` lattice centerings extinguish all reflections; Type IV
    anti-translations extinguish ``F_mag`` where ``h . t_anti in Z`` when
    ``mag_only=True``.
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

    if mag_only and mag_sg.has_time_reversal_inv:
        return _empty_hkl_table(merge_friedel=merge_friedel)

    omit_set: set[tuple[int, int, int]] = set()
    if omit_hkls is not None:
        for item in omit_hkls:
            if len(item) != 3:
                raise ValueError(f"omit_hkls entry must have length 3, got {item!r}")
            omit_set.add((int(item[0]), int(item[1]), int(item[2])))

    G_star = cell.reciprocal_metric_tensor
    ops_sig = getattr(mag_sg, "_ops_cache_sig", None)
    if ops_sig is None:
        ops_sig = (
            tuple(
                (tuple(int(v) for v in op.R.ravel()), tuple(round(float(v), 9) for v in op.t), int(op.time_reversal))
                for op in mag_sg.ops
            ),
            bool(mag_sg.is_centrosymmetric),
            bool(mag_sg.has_time_reversal_inv),
        )
        try:
            object.__setattr__(mag_sg, "_ops_cache_sig", ops_sig)
        except Exception:
            pass
    omit_tup = tuple(sorted(omit_set)) if omit_set else ()
    cache_key = (
        ops_sig,
        tuple(round(float(v), 12) for v in G_star.ravel()),
        round(d_min_f, 12),
        round(d_max_f, 12) if d_max_f is not None else None,
        bool(merge_friedel),
        omit_tup,
        bool(mag_only),
    )
    with _MAG_HKL_CACHE_LOCK:
        cached = _MAG_HKL_CACHE.get(cache_key)
        if cached is not None:
            _MAG_HKL_CACHE.move_to_end(cache_key)
            return cached

    sup_key = (ops_sig, bool(merge_friedel), omit_tup, bool(mag_only))
    can_use_sup = _mag_sg_preserves_gstar(mag_sg, G_star)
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

    res_tbl: HklTable | None = None
    if can_use_sup and inv_G_star is not None:
        req_rhs = 1.0 / ((d_min_f * (1.0 - 1e-9)) ** 2)
        matched_sup: HklTable | None = None
        with _MAG_HKL_CACHE_LOCK:
            sup_list = _MAG_HKL_ORBIT_SUPERSET_CACHE.get(sup_key)
            if sup_list is not None:
                for sup_G_star, sup_rhs, sup_tbl in sup_list:
                    eigs = np.linalg.eigvals(inv_G_star @ sup_G_star)
                    lam_max = float(np.max(np.real(eigs)))
                    if math.isfinite(lam_max) and lam_max * req_rhs <= sup_rhs:
                        matched_sup = sup_tbl
                        _MAG_HKL_ORBIT_SUPERSET_CACHE.move_to_end(sup_key)
                        break
        if matched_sup is not None:
            res_tbl = _slice_from_sup(matched_sup)

    if res_tbl is None:
        if can_use_sup:
            vol_est = (cell.a * cell.b * cell.c) / max(d_min_f ** 3, 1e-6)
            sup_margin = 0.82 if vol_est <= 25000.0 else 0.93
            sup_d_min = d_min_f * sup_margin
            sup_tbl = _generate_magnetic_hkls_uncached(
                mag_sg=mag_sg,
                G_star=G_star,
                d_min_f=sup_d_min,
                d_max_f=None,
                merge_friedel=merge_friedel,
                omit_set=omit_set,
                mag_only=mag_only,
            )
            sup_rhs = 1.0 / ((sup_d_min * (1.0 - 1e-12)) ** 2)
            with _MAG_HKL_CACHE_LOCK:
                sup_list = _MAG_HKL_ORBIT_SUPERSET_CACHE.setdefault(sup_key, [])
                sup_list.insert(0, (G_star.copy(), sup_rhs, sup_tbl))
                if len(sup_list) > 4:
                    sup_list.pop()
                _MAG_HKL_ORBIT_SUPERSET_CACHE.move_to_end(sup_key)
                if len(_MAG_HKL_ORBIT_SUPERSET_CACHE) > _MAG_HKL_ORBIT_SUPERSET_CACHE_MAX:
                    _MAG_HKL_ORBIT_SUPERSET_CACHE.popitem(last=False)
            res_tbl = _slice_from_sup(sup_tbl)
        else:
            res_tbl = _generate_magnetic_hkls_uncached(
                mag_sg=mag_sg,
                G_star=G_star,
                d_min_f=d_min_f,
                d_max_f=d_max_f,
                merge_friedel=merge_friedel,
                omit_set=omit_set,
                mag_only=mag_only,
            )

    with _MAG_HKL_CACHE_LOCK:
        _MAG_HKL_CACHE[cache_key] = res_tbl
        if len(_MAG_HKL_CACHE) > _MAG_HKL_CACHE_MAX:
            _MAG_HKL_CACHE.popitem(last=False)
    return res_tbl


def _site_has_magnetic_moment_attrs(snode: SiteNode) -> bool:
    return any(k in snode.node_params or k in snode.attrs for k in ("mlx", "mly", "mlz", "mg"))


def _lookup_magdata_safe(reg: DataRegistry, species: str) -> MagneticFormFactorData | None:
    try:
        return reg.get_magdata(species)
    except KeyError:
        return None


def validate_magnetic_inp(doc: InpDocument, data_reg: DataRegistry | None = None) -> None:
    """Validate Shubnikov symbols, magnetic ion species, and Lande g values in ``doc``."""
    reg = data_reg if data_reg is not None else get_default_registry()
    for node in doc.root.iter_subtree():
        if not isinstance(node, StrNode) or node.is_dummy:
            continue
        mag_sym = str(node.mag_space_group or node.attrs.get("mag_space_group") or "").strip()
        if mag_sym:
            ShubnikovGroup.from_symbol(mag_sym, data_reg=reg)

        for ch in node.children:
            if not isinstance(ch, SiteNode):
                continue
            has_active_or_nonzero_moment = False
            for mk in ("mlx", "mly", "mlz"):
                mp = ch.node_params.get(mk)
                if isinstance(mp, ParamDef):
                    if mp.is_refined or mp.expr is not None or abs(float(mp.initial_value)) > 0.0:
                        has_active_or_nonzero_moment = True
                        break
                elif mk in ch.attrs and isinstance(ch.attrs[mk], (int, float)) and not isinstance(ch.attrs[mk], bool):
                    if abs(float(ch.attrs[mk])) > 0.0:
                        has_active_or_nonzero_moment = True
                        break

            if has_active_or_nonzero_moment:
                occ_species = [sp for sp, _ in ch.occupancies]
                if occ_species and not any(_lookup_magdata_safe(reg, sp) is not None for sp in occ_species):
                    raise ValueError(
                        f"Non-magnetic species on site {ch.site_name!r} ({occ_species}) "
                        "cannot carry a non-zero or refined magnetic moment."
                    )

            mg_p = ch.node_params.get("mg")
            if isinstance(mg_p, ParamDef) and mg_p.expr is None:
                if float(mg_p.initial_value) <= 0.0:
                    raise ValueError(f"Magnetic Lande factor mg on site {ch.site_name!r} must be > 0.")
            elif "mg" in ch.attrs and isinstance(ch.attrs["mg"], (int, float)) and not isinstance(ch.attrs["mg"], bool):
                if float(ch.attrs["mg"]) <= 0.0:
                    raise ValueError(f"Magnetic Lande factor mg on site {ch.site_name!r} must be > 0.")


def _eval_site_scalar(
    snode: SiteNode,
    key: str,
    doc: InpDocument | None,
    id_values: Mapping[int, float] | None,
    extra_state: Mapping[str, Any] | None,
    *,
    cell: UnitCell | None = None,
    default: float = 0.0,
) -> float:
    raw = snode.node_params.get(key)
    if raw is None:
        raw_attr = snode.attrs.get(key)
        if isinstance(raw_attr, ParamDef):
            raw = raw_attr
        elif isinstance(raw_attr, (int, float)) and not isinstance(raw_attr, bool):
            return float(raw_attr)
        else:
            return float(default)

    if isinstance(raw, ParamDef):
        if raw.expr is not None and doc is not None:
            eff_ids = dict(id_values) if id_values is not None else {
                p.id: float(p.initial_value)
                for p in doc.params.all_params
                if p.expr is None
            }
            name_ov: dict[str, float] = {}
            if extra_state:
                for k, v in extra_state.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        name_ov[k] = float(v)
            reserved: dict[str, float] = {}
            if cell is not None:
                reserved["a"] = float(cell.a)
                reserved["b"] = float(cell.b)
                reserved["c"] = float(cell.c)
                reserved["al"] = float(cell.al)
                reserved["be"] = float(cell.be)
                reserved["ga"] = float(cell.ga)
                reserved["cell_volume"] = float(cell.volume)
            ctx = build_scoped_eval_context(
                doc,
                eff_ids,
                name_overrides=name_ov or None,
                scope_node=raw.owner_node or snode,
                reserved=reserved or None,
            )
            return float(raw.expr.eval_float(ctx))
        if id_values is not None and raw.id in id_values:
            return float(id_values[raw.id])
        return float(raw.initial_value)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    return float(default)


def _combine_nuclear_and_magnetic_sf(
    sf_nuc: StructureFactorResult,
    i_mag: np.ndarray,
    *,
    flack: float | None = None,
) -> StructureFactorResult:
    """Add magnetic intensity ``i_mag`` to nuclear ``StructureFactorResult``."""
    f2_total = sf_nuc.F2 + i_mag
    f2_plus = sf_nuc.F2_plus + i_mag
    f2_minus = sf_nuc.F2_minus + i_mag
    f2_merged = sf_nuc.F2_merged + i_mag
    f2_flack = (sf_nuc.F2_flack + i_mag) if sf_nuc.F2_flack is not None else (
        ((1.0 - float(flack)) * f2_plus + float(flack) * f2_minus) if flack is not None else None
    )
    return StructureFactorResult(
        A01=sf_nuc.A01,
        A11=sf_nuc.A11,
        B01=sf_nuc.B01,
        B11=sf_nuc.B11,
        F_real=sf_nuc.F_real,
        F_imag=sf_nuc.F_imag,
        F2=f2_total,
        F2_plus=f2_plus,
        F2_minus=f2_minus,
        F2_merged=f2_merged,
        F2_flack=f2_flack,
        Q1=sf_nuc.Q1,
        Q2=sf_nuc.Q2,
        phase_angles=sf_nuc.phase_angles,
    )


class MagneticScatteringEngine:
    """Computes magnetic structure factors (Types I-IV), Shubnikov constraints, and moments."""

    def __init__(self, data_reg: DataRegistry | None = None) -> None:
        self.data_reg: DataRegistry = data_reg if data_reg is not None else get_default_registry()
        self._magdata_cache: dict[str, MagneticFormFactorData | None] = {}

    def _get_magdata(self, species: str) -> MagneticFormFactorData | None:
        key = species.strip()
        if key not in self._magdata_cache:
            self._magdata_cache[key] = _lookup_magdata_safe(self.data_reg, key)
        return self._magdata_cache[key]

    def extract_phase_spec(
        self,
        phase_ctx: Any,
        doc: InpDocument | None,
        phase_node: AstNode,
        *,
        phase_idx: int = 0,
        id_values: Mapping[int, float] | None = None,
        extra_state: Mapping[str, Any] | None = None,
        sites_override: Sequence[SiteModel] | None = None,
        site_node_indices: Sequence[int] | None = None,
        occ_by_site: Mapping[int, float] | None = None,
        occ_merge_indices: frozenset[int] = frozenset(),
    ) -> MagneticPhaseSpec:
        """Build a ``MagneticPhaseSpec`` with Shubnikov-projected moments and cell transforms."""
        mag_sg: ShubnikovGroup | None = getattr(phase_ctx, "mag_sg", None)
        if mag_sg is None:
            mag_sym = str(getattr(phase_node, "mag_space_group", None) or phase_node.attrs.get("mag_space_group") or "").strip()
            if not mag_sym:
                raise ValueError("Phase does not define mag_space_group.")
            mag_sg = ShubnikovGroup.from_symbol(mag_sym, data_reg=self.data_reg)

        cell: UnitCell | None = getattr(phase_ctx, "cell", None)
        if cell is None:
            raise ValueError("Magnetic phase requires a valid UnitCell.")

        spatial_sg: SpaceGroup | None = getattr(phase_ctx, "sg", None)
        if spatial_sg is None:
            spatial_sg = spatial_space_group_from_shubnikov(mag_sg, data_reg=self.data_reg)

        phase_mag_only = bool(phase_node.attrs.get("mag_only") or "mag_only" in phase_node.node_params)
        mag_only_for_mag_sites = bool(
            phase_node.attrs.get("mag_only_for_mag_sites") or "mag_only_for_mag_sites" in phase_node.node_params
        )
        site_tol = float(getattr(phase_ctx, "site_tol", 1e-4))
        eff_state = extra_state if extra_state is not None else getattr(phase_ctx, "state", None)
        site_nodes = [ch for ch in phase_node.children if isinstance(ch, SiteNode)]

        raw_models = list(sites_override) if sites_override is not None else list(getattr(phase_ctx, "sites", ()))
        if site_node_indices is not None:
            pairs: list[tuple[int, SiteModel, SiteNode | None]] = [
                (int(s_i), sm, site_nodes[s_i] if 0 <= s_i < len(site_nodes) else None)
                for sm, s_i in zip(raw_models, site_node_indices)
            ]
        elif raw_models and len(raw_models) == len(site_nodes):
            pairs = [(idx, sm, site_nodes[idx]) for idx, sm in enumerate(raw_models)]
        elif raw_models:
            pairs = [(idx, sm, site_nodes[idx] if idx < len(site_nodes) else None) for idx, sm in enumerate(raw_models)]
        else:
            pairs = []
            for idx, snode in enumerate(site_nodes):
                xv = _eval_site_scalar(snode, "x", doc, id_values, eff_state, cell=cell, default=0.0)
                yv = _eval_site_scalar(snode, "y", doc, id_values, eff_state, cell=cell, default=0.0)
                zv = _eval_site_scalar(snode, "z", doc, id_values, eff_state, cell=cell, default=0.0)
                bv = _eval_site_scalar(snode, "beq", doc, id_values, eff_state, cell=cell, default=0.0)
                occs = tuple(
                    (sp, _eval_site_scalar(snode, "occ", doc, id_values, eff_state, cell=cell, default=float(op.initial_value)) if isinstance(op, ParamDef) and op.expr is not None else float(id_values.get(op.id, op.initial_value) if (isinstance(op, ParamDef) and id_values is not None) else (op.initial_value if isinstance(op, ParamDef) else float(op or 1.0))))
                    for sp, op in snode.occupancies
                )
                sm = SiteModel(xyz=(xv, yv, zv), occupancies=occs, beq=bv, label=snode.site_name)
                pairs.append((idx, sm, snode))

        mag_sites: list[MagneticSiteSpec] = []
        seen_occ_merge_site: set[int] = set()
        for s_idx, sm, snode in pairs:
            if snode is not None:
                mx_raw = _eval_site_scalar(snode, "mlx", doc, id_values, eff_state, cell=cell, default=0.0)
                my_raw = _eval_site_scalar(snode, "mly", doc, id_values, eff_state, cell=cell, default=0.0)
                mz_raw = _eval_site_scalar(snode, "mlz", doc, id_values, eff_state, cell=cell, default=0.0)
                mg_val = _eval_site_scalar(snode, "mg", doc, id_values, eff_state, cell=cell, default=2.0)
                if mg_val <= 0.0:
                    raise ValueError(f"Magnetic Lande factor mg on site {snode.site_name!r} must be > 0, got {mg_val}.")
                has_mag_attrs = _site_has_magnetic_moment_attrs(snode)
                site_mag_flag = bool(snode.attrs.get("mag_only") or "mag_only" in snode.node_params)
            else:
                mx_raw = my_raw = mz_raw = 0.0
                mg_val = 2.0
                has_mag_attrs = False
                site_mag_flag = False

            m_raw_tup = (float(mx_raw), float(my_raw), float(mz_raw))
            is_occ_merged = s_idx in occ_merge_indices

            if is_occ_merged:
                m_proj_tup = m_raw_tup
                stab_size = 1
                free_axes: tuple[str, ...] = ("mx", "my", "mz")
                constraints: dict[str, str] = {}
            else:
                m_res = constrain_moment(mag_sg, sm.xyz, m_raw_tup, tol=site_tol)
                assert m_res.m_projected is not None
                m_proj_arr = np.where(np.abs(m_res.m_projected) < 1e-12, 0.0, m_res.m_projected)
                m_proj_tup = (float(m_proj_arr[0]), float(m_proj_arr[1]), float(m_proj_arr[2]))
                stab_size = max(1, len(m_res.stabilizer_ops))
                free_axes = m_res.free_axes
                constraints = dict(m_res.constraints)

            occs_use = sm.occupancies
            if occ_by_site is not None and s_idx in occ_by_site:
                is_first_copy = s_idx not in seen_occ_merge_site
                seen_occ_merge_site.add(s_idx)
                ov = float(occ_by_site[s_idx])
                occs_use = tuple(
                    (sp, ov if (is_first_copy and sp_i == 0) else orig_ov)
                    for sp_i, (sp, orig_ov) in enumerate(sm.occupancies)
                )

            nonzero_m = any(abs(v) > 1e-12 for v in m_proj_tup)
            is_magnetic = has_mag_attrs or any(abs(v) > 1e-12 for v in m_raw_tup)
            if nonzero_m and occs_use:
                if not any(self._get_magdata(sp) is not None for sp, _ in occs_use):
                    raise ValueError(
                        f"Non-magnetic species on site {sm.label!r} ({[sp for sp, _ in occs_use]}) "
                        "cannot carry a non-zero magnetic moment."
                    )

            is_mag_only = phase_mag_only or site_mag_flag or (mag_only_for_mag_sites and is_magnetic)
            m_crys = crystal_axis_moment(m_proj_tup, cell.a, cell.b, cell.c)
            m_cart = cartesian_moment(m_proj_tup, cell.a, cell.b, cell.c, cell.al, cell.be, cell.ga)

            mag_sites.append(
                MagneticSiteSpec(
                    site_idx=s_idx,
                    label=sm.label or (snode.site_name if snode is not None else f"site_{s_idx}"),
                    xyz=sm.xyz,
                    occupancies=occs_use,
                    beq=float(sm.beq),
                    u6=sm.u6,
                    m_frac_raw=m_raw_tup,
                    m_frac=m_proj_tup,
                    mg=float(mg_val),
                    is_mag_only=is_mag_only,
                    is_magnetic=is_magnetic,
                    m_crystal_axis=tuple(float(v) for v in m_crys),  # type: ignore[arg-type]
                    m_cartesian=tuple(float(v) for v in m_cart),  # type: ignore[arg-type]
                    free_moment_axes=free_axes,
                    moment_constraints=constraints,
                    stabilizer_size=stab_size,
                )
            )

        pname = str(
            getattr(phase_ctx, "phase_name", "")
            or getattr(phase_node, "phase_name", None)
            or phase_node.attrs.get("phase_name")
            or ""
        )
        rad = str(getattr(phase_ctx, "radiation", "xray") or "xray").lower()
        return MagneticPhaseSpec(
            phase_idx=phase_idx,
            phase_name=pname,
            mag_sg=mag_sg,
            spatial_sg=spatial_sg,
            cell=cell,
            radiation=rad,
            phase_mag_only=phase_mag_only,
            mag_only_for_mag_sites=mag_only_for_mag_sites,
            sites=tuple(mag_sites),
        )

    def compute_magnetic_f2(
        self,
        hkls: HklTable,
        spec: MagneticPhaseSpec,
        *,
        site_tol: float = 1e-4,
        occ_merge_indices: frozenset[int] = frozenset(),
    ) -> np.ndarray:
        """Compute magnetic squared structure factors ``I_mag`` (in ``10^-24 cm^2``) for ``hkls``."""
        n_refl = len(hkls)
        if n_refl == 0:
            return np.empty(0, dtype=np.float64)
        if spec.radiation != "neutron":
            return np.zeros(n_refl, dtype=np.float64)
        if spec.mag_sg.has_time_reversal_inv:
            return np.zeros(n_refl, dtype=np.float64)
        if not any(any(abs(v) > 1e-12 for v in st.m_frac) for st in spec.sites):
            return np.zeros(n_refl, dtype=np.float64)

        ops = spec.mag_sg.ops
        n_ops = len(ops)
        if n_ops == 0:
            return np.zeros(n_refl, dtype=np.float64)

        _stack_cache = getattr(self, "_mag_sg_stack_cache", None)
        if _stack_cache is None:
            _stack_cache = {}
            self._mag_sg_stack_cache = _stack_cache
        _sg_key = (id(spec.mag_sg), n_ops)
        _sg_hit = _stack_cache.get(_sg_key)
        if _sg_hit is not None and _sg_hit[0] is spec.mag_sg:
            _, r_stack, t_stack, b_stack = _sg_hit
        else:
            r_stack = np.stack([op.R for op in ops], axis=0).astype(np.float64)  # (G, 3, 3)
            t_stack = np.stack([op.t for op in ops], axis=0).astype(np.float64)  # (G, 3)
            b_stack = np.empty((n_ops, 3, 3), dtype=np.float64)
            for g_idx, op in enumerate(ops):
                det_r = int(round(float(np.linalg.det(op.R))))
                b_stack[g_idx] = float(op.time_reversal * det_r) * r_stack[g_idx]
            if len(_stack_cache) < 64:
                _stack_cache[_sg_key] = (spec.mag_sg, r_stack, t_stack, b_stack)

        _geom_cache = getattr(self, "_mag_geom_cache", None)
        if _geom_cache is None:
            _geom_cache = {}
            self._mag_geom_cache = _geom_cache
        _cell_sig = (
            float(spec.cell.a), float(spec.cell.b), float(spec.cell.c),
            float(spec.cell.al), float(spec.cell.be), float(spec.cell.ga),
        )
        _geom_key = (id(hkls), n_refl, _cell_sig)
        _geom_hit = _geom_cache.get(_geom_key)
        if _geom_hit is not None and _geom_hit[0] is hkls:
            _, hkl_mat, s_vals, s2_vals, q_cart_adp, L_mat, Q_hat, ff_cache, site_w_cache = _geom_hit
        else:
            hkl_mat = hkls.hkl_array.astype(np.float64)  # (N, 3)
            s_vals = hkls.s_values  # (N,)
            s2_vals = s_vals * s_vals
            D_star = np.diag(np.array(spec.cell.reciprocal_lengths, dtype=np.float64))
            q_cart_adp = hkl_mat @ D_star  # (N, 3)
            L_mat = spec.cell.orthogonalization_matrix
            L_inv = np.linalg.inv(L_mat)
            Q_cart = hkl_mat @ L_inv  # (N, 3)
            q_norms = np.linalg.norm(Q_cart, axis=1, keepdims=True)
            Q_hat = np.where(q_norms > 1e-15, Q_cart / np.maximum(q_norms, 1e-15), 0.0)
            ff_cache = {}
            site_w_cache = {}
            if len(_geom_cache) >= 32:
                _geom_cache.clear()
            _geom_cache[_geom_key] = (hkls, hkl_mat, s_vals, s2_vals, q_cart_adp, L_mat, Q_hat, ff_cache, site_w_cache)

        F_mag_frac = np.zeros((n_refl, 3), dtype=np.complex128)

        for st in spec.sites:
            m_vec = np.asarray(st.m_frac, dtype=np.float64)
            if not np.any(np.abs(m_vec) > 1e-12):
                continue

            # Weighted magnetic form factor summed over magnetic species on this site
            f_mag_site = np.zeros(n_refl, dtype=np.float64)
            for sp_sym, occ_val in st.occupancies:
                occ_f = float(occ_val)
                if occ_f == 0.0:
                    continue
                md = self._get_magdata(sp_sym)
                if md is None:
                    continue
                cache_k = (md.ion_symbol, round(float(st.mg), 12))
                if cache_k not in ff_cache:
                    j0 = np.asarray(md.eval_j0(s_vals), dtype=np.float64)
                    j2 = np.asarray(md.eval_j2(s_vals), dtype=np.float64)
                    g_coeff = (2.0 / float(st.mg)) - 1.0
                    ff_cache[cache_k] = j0 + g_coeff * j2
                f_mag_site += occ_f * ff_cache[cache_k]

            if not np.any(np.abs(f_mag_site) > 1e-18):
                continue

            _sw_key = (
                id(spec.mag_sg), id(spec.spatial_sg),
                int(st.site_idx), float(st.xyz[0]), float(st.xyz[1]), float(st.xyz[2]),
                float(st.beq), tuple(st.u6) if st.u6 is not None else None,
                st.site_idx in occ_merge_indices, float(site_tol),
            )
            w_ng = site_w_cache.get(_sw_key)
            if w_ng is None:
                xyz_arr = np.asarray(st.xyz, dtype=np.float64)
                x_ops = np.einsum("gij,j->gi", r_stack, xyz_arr) + t_stack  # (G, 3)
                phases = (2.0 * np.pi) * (hkl_mat @ x_ops.T)  # (N, G)
                exp_ph = np.cos(phases) + 1j * np.sin(phases)  # (N, G)

                if st.u6 is not None:
                    if st.site_idx in occ_merge_indices:
                        U_0 = u6_to_mat(st.u6)
                    else:
                        adp_res = constrain_adp(spec.spatial_sg, xyz_arr, u6=st.u6, tol=site_tol)
                        assert adp_res.u6_projected is not None
                        U_0 = u6_to_mat(adp_res.u6_projected)
                    U_stack = np.einsum("gij,jk,glk->gil", r_stack, U_0, r_stack)
                    exponent = -4.0 * (np.pi ** 2) * np.einsum("ni,gij,nj->ng", q_cart_adp, U_stack, q_cart_adp)
                    T_ng = np.exp(np.clip(exponent, -700.0, 700.0))
                    w_ng = T_ng * exp_ph
                else:
                    T_iso = np.exp(np.clip(-st.beq * s2_vals, -700.0, 700.0))
                    w_ng = T_iso[:, None] * exp_ph
                if len(site_w_cache) < 256:
                    site_w_cache[_sw_key] = w_ng

            m_ops = np.einsum("gij,j->gi", b_stack, m_vec)  # (G, 3)
            stab_div = 1.0 if st.site_idx in occ_merge_indices else float(max(1, st.stabilizer_size))
            site_sum_frac = np.einsum("ng,gd->nd", w_ng, m_ops) / stab_div  # (N, 3)
            F_mag_frac += f_mag_site[:, None] * site_sum_frac

        F_mag_c = F_mag_frac @ L_mat.T  # (N, 3) complex
        proj_q = np.sum(F_mag_c * Q_hat, axis=1, keepdims=True)
        F_mag_perp = F_mag_c - proj_q * Q_hat
        f_perp2 = np.sum(np.real(F_mag_perp) ** 2 + np.imag(F_mag_perp) ** 2, axis=1)
        return C_MAG * f_perp2

    def compute_phase_structure_factors(
        self,
        hkls: HklTable,
        phase_ctx: Any,
        doc: InpDocument | None,
        phase_node: AstNode,
        *,
        phase_idx: int = 0,
        id_values: Mapping[int, float] | None = None,
        extra_state: Mapping[str, Any] | None = None,
        sites_override: Sequence[SiteModel] | None = None,
        site_node_indices: Sequence[int] | None = None,
        occ_by_site: Mapping[int, float] | None = None,
        occ_merge_coord: Any = None,
        energies_ev: float | Sequence[float] | np.ndarray | None = None,
    ) -> tuple[StructureFactorResult, MagneticPhaseSpec, np.ndarray, np.ndarray]:
        """Compute combined nuclear + magnetic ``StructureFactorResult`` for a phase."""
        occ_merge_indices: frozenset[int] = (
            occ_merge_coord.merged_site_indices
            if occ_merge_coord is not None
            else frozenset()
        )
        spec = self.extract_phase_spec(
            phase_ctx,
            doc,
            phase_node,
            phase_idx=phase_idx,
            id_values=id_values,
            extra_state=extra_state,
            sites_override=sites_override,
            site_node_indices=site_node_indices,
            occ_by_site=occ_by_site,
            occ_merge_indices=occ_merge_indices,
        )

        wavelength = getattr(phase_ctx, "wavelength", None)
        if wavelength is None and getattr(phase_ctx, "emission", None) is not None:
            wavelength = phase_ctx.emission.effective_wavelength()
        if wavelength is not None and (not math.isfinite(float(wavelength)) or float(wavelength) <= 0.0):
            wavelength = None
        flack = getattr(phase_ctx, "flack", None)
        scale_occ = float(getattr(phase_ctx, "scale_occ", 1.0))
        no_f11 = bool(getattr(phase_ctx, "no_f11", False))
        nine_param = bool(getattr(phase_ctx, "nine_param", False))
        use_tube_disp = bool(getattr(phase_ctx, "use_tube_dispersion", False))
        atom_overrides: Mapping[str, AtomAnomOverride | tuple[float | None, float | None, float | None]] | None = getattr(
            phase_ctx, "atom_overrides", None
        )
        ignore_friedel = getattr(phase_ctx, "ignore_friedel_differences", None)
        site_tol = float(getattr(phase_ctx, "site_tol", 1e-4))

        nuc_sites_raw: list[SiteModel] = []
        nuc_s_indices: list[int] = []
        for s_spec in spec.sites:
            if s_spec.is_mag_only:
                continue
            nuc_sites_raw.append(
                SiteModel(
                    xyz=s_spec.xyz,
                    occupancies=s_spec.occupancies,
                    beq=s_spec.beq,
                    u6=s_spec.u6,
                    label=s_spec.label,
                )
            )
            nuc_s_indices.append(s_spec.site_idx)

        if not nuc_sites_raw:
            sf_nuc = compute_structure_factors(
                hkls,
                (),
                spec.cell,
                spec.spatial_sg,
                radiation=spec.radiation,
                wavelength=wavelength,
                data_reg=self.data_reg,
                flack=flack,
                scale_occ=scale_occ,
                no_f11=no_f11,
                nine_param=nine_param,
                use_tube_dispersion=use_tube_disp,
                energies_ev=energies_ev,
                atom_overrides=atom_overrides,
                ignore_friedel_differences=ignore_friedel,
                site_tol=site_tol,
            )
        elif occ_merge_coord is not None and occ_by_site:
            non_merged, merged_sf = occ_merge_coord.expand_site_models_for_sf(
                nuc_sites_raw,
                nuc_s_indices,
                occ_by_site,
                site_tol=1e-12,
            )
            from crystra.solver.rietveld import _combine_sf_results

            sf_parts: list[StructureFactorResult] = []
            if non_merged:
                sf_parts.append(
                    compute_structure_factors(
                        hkls,
                        non_merged,
                        spec.cell,
                        spec.spatial_sg,
                        radiation=spec.radiation,
                        wavelength=wavelength,
                        data_reg=self.data_reg,
                        flack=flack,
                        scale_occ=scale_occ,
                        no_f11=no_f11,
                        nine_param=nine_param,
                        use_tube_dispersion=use_tube_disp,
                        energies_ev=energies_ev,
                        atom_overrides=atom_overrides,
                        ignore_friedel_differences=ignore_friedel,
                        site_tol=site_tol,
                    )
                )
            if merged_sf:
                sf_parts.append(
                    compute_structure_factors(
                        hkls,
                        merged_sf,
                        spec.cell,
                        spec.spatial_sg,
                        radiation=spec.radiation,
                        wavelength=wavelength,
                        data_reg=self.data_reg,
                        flack=flack,
                        scale_occ=scale_occ,
                        no_f11=no_f11,
                        nine_param=nine_param,
                        use_tube_dispersion=use_tube_disp,
                        energies_ev=energies_ev,
                        atom_overrides=atom_overrides,
                        ignore_friedel_differences=ignore_friedel,
                        site_tol=1e-12,
                    )
                )
            if len(sf_parts) == 2:
                sf_nuc = _combine_sf_results(
                    sf_parts[0],
                    sf_parts[1],
                    merge_friedel=hkls.merge_friedel,
                    flack=flack,
                    ignore_friedel_differences=ignore_friedel,
                )
            elif len(sf_parts) == 1:
                sf_nuc = sf_parts[0]
            else:
                sf_nuc = compute_structure_factors(
                    hkls, (), spec.cell, spec.spatial_sg, radiation=spec.radiation, wavelength=wavelength, data_reg=self.data_reg
                )
        else:
            sf_nuc = compute_structure_factors(
                hkls,
                nuc_sites_raw,
                spec.cell,
                spec.spatial_sg,
                radiation=spec.radiation,
                wavelength=wavelength,
                data_reg=self.data_reg,
                flack=flack,
                scale_occ=scale_occ,
                no_f11=no_f11,
                nine_param=nine_param,
                use_tube_dispersion=use_tube_disp,
                energies_ev=energies_ev,
                atom_overrides=atom_overrides,
                ignore_friedel_differences=ignore_friedel,
                site_tol=site_tol,
            )

        i_mag = self.compute_magnetic_f2(
            hkls,
            spec,
            site_tol=site_tol,
            occ_merge_indices=occ_merge_indices,
        )
        sf_total = _combine_nuclear_and_magnetic_sf(sf_nuc, i_mag, flack=flack)
        return sf_total, spec, sf_nuc.F2, i_mag


def handle_magnetic(session_ctx: SessionContext) -> RefinementResult:
    """Mode handler for Shubnikov magnetic structure refinement."""
    from crystra.solver.rietveld import solve_rietveld

    _solve_res, ref_res = solve_rietveld(
        session_ctx.doc,
        base_dir=session_ctx.base_dir,
        config=session_ctx.config,
        zoomed_range=session_ctx.zoomed_range,
        on_iteration=session_ctx.on_iteration_snapshot,
        data_reg=session_ctx.data_reg,
        control_token=session_ctx.control_token,
    )
    ref_res.mode = session_ctx.mode or "magnetic"
    return ref_res


register_mode("magnetic", handle_magnetic)


__all__ = [
    "C_MAG",
    "MagneticPhaseSpec",
    "MagneticResult",
    "MagneticScatteringEngine",
    "MagneticSiteSpec",
    "generate_magnetic_hkls",
    "handle_magnetic",
    "spatial_space_group_from_shubnikov",
    "validate_magnetic_inp",
]
