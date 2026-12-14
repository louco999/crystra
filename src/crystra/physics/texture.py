"""Preferred orientation (March-Dollase and symmetrized Spherical Harmonics) models."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
import math
import re
import threading
from typing import Any, Mapping, Sequence

import numpy as np

from crystra.crystal.hkl import HklTable, UnitCell
from crystra.crystal.symmetry import SpaceGroup
from crystra.inp.ast_nodes import AstNode, DirectiveNode, InpDocument, ParamDef

_RAD_TO_DEG = 180.0 / math.pi

SH_LAUE_CLASSES: tuple[str, ...] = (
    "-1",
    "2/m",
    "mmm",
    "4/m",
    "4/mmm",
    "-3",
    "-3m1",
    "-31m",
    "6/m",
    "6/mmm",
    "m-3",
    "m-3m",
)

# TOPAS V6 signs on y_{lm} relative to positive-near-pole Ferrers P_l^m(cos theta)
_SH_NEGATIVE_LM: frozenset[tuple[int, int]] = frozenset(
    {(6, 1), (6, 3), (8, 1), (8, 3), (8, 5)}
)

_SH_TERM_RE = re.compile(
    r"^(?:[a-zA-Z0-9_]+_)?[yc](\d+)([pm]?)$", re.IGNORECASE
)
_CUBIC_TERM_RE = re.compile(r"^(?:[a-zA-Z0-9_]+_)?c?(k\d+)$", re.IGNORECASE)

_MD_CACHE_LOCK = threading.RLock()
_MD_BASE_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
_MD_COS2_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = OrderedDict()
_MD_CACHE_MAX = 1024


def _ferrers_plm_vec(l_deg: int, m_ord: int, uz: np.ndarray) -> np.ndarray:
    """Evaluate Ferrers associated Legendre polynomial P_l^m(z) (without Condon-Shortley phase)."""
    z = np.clip(np.asarray(uz, dtype=np.float64), -1.0, 1.0)
    if m_ord < 0 or m_ord > l_deg:
        return np.zeros_like(z, dtype=np.float64)
    pmm = np.ones_like(z, dtype=np.float64)
    if m_ord > 0:
        somx2 = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        fact = 1.0
        for _ in range(m_ord):
            pmm = pmm * (fact * somx2)
            fact += 2.0
    if l_deg == m_ord:
        return pmm
    pmmp1 = z * ((2.0 * m_ord + 1.0) * pmm)
    if l_deg == m_ord + 1:
        return pmmp1
    p_prev2 = pmm
    p_prev1 = pmmp1
    for ll in range(m_ord + 2, l_deg + 1):
        p_cur = ((2.0 * ll - 1.0) * z * p_prev1 - (ll + m_ord - 1.0) * p_prev2) / float(ll - m_ord)
        p_prev2 = p_prev1
        p_prev1 = p_cur
    return p_prev1


def _compute_plm_max_abs(l_deg: int, m_ord: int) -> float:
    """Compute exact max_{z in [-1, 1]} |P_l^m(z)| for Ferrers associated Legendre polynomial."""
    if l_deg == 0 and m_ord == 0:
        return 1.0
    if m_ord == 0:
        return 1.0

    z_grid = np.linspace(-1.0, 1.0, 2049)
    vals = np.abs(_ferrers_plm_vec(l_deg, m_ord, z_grid))
    idx_max = int(np.argmax(vals))
    best = float(vals[idx_max])
    lo = float(z_grid[max(0, idx_max - 2)])
    hi = float(z_grid[min(len(z_grid) - 1, idx_max + 2)])
    if hi > lo:
        phi_g = 0.5 * (math.sqrt(5.0) - 1.0)
        x1 = hi - phi_g * (hi - lo)
        x2 = lo + phi_g * (hi - lo)
        f1 = abs(float(_ferrers_plm_vec(l_deg, m_ord, np.array([x1]))[0]))
        f2 = abs(float(_ferrers_plm_vec(l_deg, m_ord, np.array([x2]))[0]))
        for _ in range(60):
            if hi - lo <= 1e-13:
                break
            if f1 < f2:
                lo = x1
                x1, f1 = x2, f2
                x2 = lo + phi_g * (hi - lo)
                f2 = abs(float(_ferrers_plm_vec(l_deg, m_ord, np.array([x2]))[0]))
            else:
                hi = x2
                x2, f2 = x1, f1
                x1 = hi - phi_g * (hi - lo)
                f1 = abs(float(_ferrers_plm_vec(l_deg, m_ord, np.array([x1]))[0]))
        xm = 0.5 * (lo + hi)
        best = max(best, f1, f2, abs(float(_ferrers_plm_vec(l_deg, m_ord, np.array([xm]))[0])))
    return best


_PLM_MAX_ABS: dict[tuple[int, int], float] = {}


def _get_plm_max_abs(l_deg: int, m_ord: int) -> float:
    key = (l_deg, m_ord)
    val = _PLM_MAX_ABS.get(key)
    if val is None:
        val = _compute_plm_max_abs(l_deg, m_ord)
        _PLM_MAX_ABS[key] = val
    return val

# Exact max on S^2 for cubic k102 = (x^2-y^2)(x^2-z^2)(y^2-z^2)*(17*I4 - 11)
_K102_INV_MAX = 1.0 / 0.2166301090972737


def _as_hkl_matrix(hkl: Sequence[float] | np.ndarray | HklTable) -> tuple[bool, np.ndarray]:
    if isinstance(hkl, HklTable):
        return False, np.asarray(hkl.hkl_array, dtype=np.float64)
    arr = np.asarray(hkl, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (3,):
            raise ValueError(f"Expected 3-element (h, k, l) vector, got shape {arr.shape}")
        return True, arr.reshape(1, 3)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return False, arr
    raise ValueError(f"Expected (3,) or (N, 3) HKL array, got shape {arr.shape}")


_LAUE_ORBIT_CACHE: OrderedDict[tuple[str, bytes], np.ndarray] = OrderedDict()
_LAUE_ORBIT_CACHE_MAX = 512


def _laue_orbit_matrices(sg: SpaceGroup | None) -> np.ndarray | None:
    if sg is None or not sg.ops:
        return None
    cache_key = (
        getattr(sg, "hall_symbol", "") or "",
        b"".join(np.asarray(op.R, dtype=np.int8).tobytes() for op in sg.ops),
    )
    cached = _LAUE_ORBIT_CACHE.get(cache_key)
    if cached is not None:
        _LAUE_ORBIT_CACHE.move_to_end(cache_key)
        return cached
    mats: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    for op in sg.ops:
        rt = np.asarray(op.R, dtype=np.int64).T
        for cand in (rt, -rt):
            key = tuple(int(v) for v in cand.reshape(-1))
            if key not in seen:
                seen.add(key)
                mats.append(cand.astype(np.float64))
    res = np.stack(mats, axis=0)
    res.setflags(write=False)
    _LAUE_ORBIT_CACHE[cache_key] = res
    if len(_LAUE_ORBIT_CACHE) > _LAUE_ORBIT_CACHE_MAX:
        _LAUE_ORBIT_CACHE.popitem(last=False)
    return res


def _unique_hkl_orbit(h_vec: np.ndarray, orbit_mats: np.ndarray | None) -> np.ndarray:
    if np.allclose(h_vec, 0.0, atol=1e-12):
        return h_vec.reshape(1, 3)
    if orbit_mats is None:
        return h_vec.reshape(1, 3)
    eq = np.einsum("gij,j->gi", orbit_mats, h_vec)
    rounded = np.round(eq, 8)
    _, idx = np.unique(rounded, axis=0, return_index=True)
    return eq[np.sort(idx)]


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


def _eval_param_with_state(
    param: ParamDef,
    doc: InpDocument,
    *,
    scope_node: AstNode | None,
    state: Mapping[str, Any] | None = None,
) -> float:
    if (
        state is not None
        and param.name in state
        and (not param.is_local or param.name not in doc.params.globals_by_name)
    ):
        return float(state[param.name])
    if param.expr is not None:
        eval_state = dict(state) if state is not None else {}
        ctx = doc.make_eval_context(
            scope_node=param.owner_node or param.scope_node or scope_node,
            state=eval_state,
        )
        return float(param.expr.eval_float(ctx))
    return float(param.initial_value)


def _resolve_cell_and_sg(
    doc: InpDocument,
    *,
    phase_node: AstNode | None,
    state: Mapping[str, Any] | None = None,
    cell: UnitCell | None = None,
    sg: SpaceGroup | None = None,
) -> tuple[UnitCell | None, SpaceGroup | None]:
    resolved_sg = sg
    if resolved_sg is None and phase_node is not None:
        sg_raw = phase_node.attrs.get("space_group") or phase_node.node_params.get("space_group")
        if isinstance(sg_raw, str) and sg_raw.strip():
            try:
                resolved_sg = SpaceGroup.from_symbol(sg_raw.strip())
            except Exception:
                resolved_sg = None

    resolved_cell = cell
    if resolved_cell is None and phase_node is not None:
        cell_vals: dict[str, float] = {}
        for key in ("a", "b", "c", "al", "be", "ga"):
            p = phase_node.node_params.get(key)
            if isinstance(p, ParamDef):
                cell_vals[key] = _eval_param_with_state(p, doc, scope_node=phase_node, state=state)
            elif key in phase_node.attrs and isinstance(phase_node.attrs[key], (int, float)):
                cell_vals[key] = float(phase_node.attrs[key])
            else:
                for gp in doc.params.all_params:
                    if gp.owner_node is phase_node and gp.keyword == key:
                        cell_vals[key] = _eval_param_with_state(gp, doc, scope_node=phase_node, state=state)
                        break
        if cell_vals:
            if resolved_sg is not None:
                try:
                    resolved_cell = UnitCell.from_space_group(resolved_sg, cell_vals, use_system_angles=True)
                except Exception:
                    resolved_cell = None
            if resolved_cell is None and "a" in cell_vals:
                a_v = cell_vals["a"]
                resolved_cell = UnitCell(
                    a=a_v,
                    b=cell_vals.get("b", a_v),
                    c=cell_vals.get("c", a_v),
                    al=cell_vals.get("al", 90.0),
                    be=cell_vals.get("be", 90.0),
                    ga=cell_vals.get("ga", 90.0),
                )
    return resolved_cell, resolved_sg


# ---------------------------------------------------------------------------
# March-Dollase Preferred Orientation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MarchDollaseDirection:
    """Single March-Dollase preferred orientation component."""

    pref_dir: tuple[float, float, float]
    r: float
    weight: float = 1.0
    name: str | None = None
    allow_zero: bool = False

    def __post_init__(self) -> None:
        if len(self.pref_dir) != 3:
            raise ValueError(f"pref_dir must have 3 components, got {self.pref_dir!r}")
        p = (float(self.pref_dir[0]), float(self.pref_dir[1]), float(self.pref_dir[2]))
        if not all(math.isfinite(v) for v in p):
            raise ValueError(f"pref_dir must be finite, got {self.pref_dir!r}")
        if abs(p[0]) <= 1e-12 and abs(p[1]) <= 1e-12 and abs(p[2]) <= 1e-12:
            raise ValueError("March-Dollase preferred orientation vector cannot be (0, 0, 0).")
        r_val = float(self.r)
        if not math.isfinite(r_val) or (r_val < 0.0 if self.allow_zero else r_val <= 0.0):
            raise ValueError(f"March-Dollase r parameter must be finite and > 0 (got {self.r!r}).")
        w_val = float(self.weight)
        if not math.isfinite(w_val):
            raise ValueError(f"March-Dollase weight must be finite (got {self.weight!r}).")
        object.__setattr__(self, "pref_dir", p)
        object.__setattr__(self, "r", r_val)
        object.__setattr__(self, "weight", w_val)


@dataclass(frozen=True)
class MarchDollaseSpec:
    """AST-extracted March-Dollase preferred orientation specification."""

    directions: tuple[MarchDollaseDirection, ...]
    param_names: tuple[str, ...]
    scale_pks_params: tuple[ParamDef, ...] = ()
    raw_directives: tuple[tuple[str, tuple[float, float, float], ParamDef], ...] = ()


def str_hkl_angle_deg(
    hkl: Sequence[float] | np.ndarray | HklTable,
    pref_dir: Sequence[float],
    cell: UnitCell,
) -> float | np.ndarray:
    """Compute inter-plane angle (degrees, in [0, 180]) between reflection(s) and ``pref_dir``."""
    p = np.asarray(pref_dir, dtype=np.float64)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError(f"pref_dir must be a finite 3-vector (got {pref_dir!r})")
    if np.allclose(p, 0.0, atol=1e-12):
        raise ValueError("pref_dir cannot be (0, 0, 0).")

    is_scalar, h_mat = _as_hkl_matrix(hkl)
    g_star = cell.reciprocal_metric_tensor
    gp = g_star @ p
    p_norm = math.sqrt(max(0.0, float(p @ gp)))
    if p_norm <= 1e-15:
        raise ValueError("pref_dir has zero reciprocal-space norm.")

    h_g = h_mat @ g_star
    h_norms = np.sqrt(np.maximum(0.0, np.sum(h_g * h_mat, axis=1)))
    dots = h_mat @ gp

    angles = np.zeros(h_mat.shape[0], dtype=np.float64)
    nonzero = h_norms > 1e-15
    cos_a = np.clip(dots[nonzero] / (h_norms[nonzero] * p_norm), -1.0, 1.0)
    angles[nonzero] = np.degrees(np.arccos(cos_a))
    return float(angles[0]) if is_scalar else angles


def _normalize_pref_dirs(
    pref_dirs: (
        MarchDollaseDirection
        | Sequence[MarchDollaseDirection]
        | Sequence[tuple[Sequence[float], float]]
        | Sequence[tuple[Sequence[float], float, float]]
        | Sequence[float]
    ),
    r: float | None = None,
) -> list[MarchDollaseDirection]:
    if isinstance(pref_dirs, MarchDollaseDirection):
        return [pref_dirs]

    # Single vector form: march_dollase_factor(hkl, (0, 0, 1), cell, r=0.7)
    if r is not None:
        items_r = list(pref_dirs)  # type: ignore[arg-type]
        if len(items_r) == 3 and all(isinstance(v, (int, float, np.number)) for v in items_r):
            vec = (float(items_r[0]), float(items_r[1]), float(items_r[2]))
            return [MarchDollaseDirection(pref_dir=vec, r=float(r), weight=1.0)]
        # Sequence of direction vectors paired with r, e.g. ((0, 0, 1),) with r=1.0
        out_r: list[MarchDollaseDirection] = []
        for entry in items_r:
            if isinstance(entry, MarchDollaseDirection):
                out_r.append(entry)
            elif isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)) and len(entry) == 3:
                out_r.append(
                    MarchDollaseDirection(
                        pref_dir=(float(entry[0]), float(entry[1]), float(entry[2])),
                        r=float(r),
                        weight=1.0,
                    )
                )
            else:
                raise ValueError(f"Invalid March-Dollase direction entry: {entry!r}")
        if not out_r:
            raise ValueError("At least one March-Dollase direction must be provided.")
        return out_r

    items = list(pref_dirs)  # type: ignore[arg-type]
    if not items:
        raise ValueError("At least one March-Dollase direction must be provided.")

    if len(items) == 3 and all(isinstance(v, (int, float, np.number)) for v in items):
        raise ValueError("When passing a single (h, k, l) preference direction, parameter r must be specified.")

    out: list[MarchDollaseDirection] = []
    for entry in items:
        if isinstance(entry, MarchDollaseDirection):
            out.append(entry)
        elif isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
            if len(entry) == 2:
                vec_raw, r_val = entry
                out.append(
                    MarchDollaseDirection(
                        pref_dir=(float(vec_raw[0]), float(vec_raw[1]), float(vec_raw[2])),
                        r=float(r_val),
                        weight=1.0,
                    )
                )
            elif len(entry) == 3:
                vec_raw, r_val, w_val = entry
                out.append(
                    MarchDollaseDirection(
                        pref_dir=(float(vec_raw[0]), float(vec_raw[1]), float(vec_raw[2])),
                        r=float(r_val),
                        weight=float(w_val),
                    )
                )
            else:
                raise ValueError(f"Invalid March-Dollase direction entry: {entry!r}")
        else:
            raise ValueError(f"Invalid March-Dollase direction entry: {entry!r}")
    return out


def march_dollase_factor(
    hkl: Sequence[float] | np.ndarray | HklTable,
    pref_dirs: (
        MarchDollaseDirection
        | Sequence[MarchDollaseDirection]
        | Sequence[tuple[Sequence[float], float]]
        | Sequence[tuple[Sequence[float], float, float]]
        | Sequence[float]
    ),
    cell: UnitCell,
    *,
    r: float | None = None,
    sg: SpaceGroup | None = None,
    eq_hkls: Sequence[np.ndarray] | None = None,
) -> float | np.ndarray:
    """Evaluate orbit-averaged March-Dollase preferred orientation factor ``P(h; p, r)``.

    Supports single-direction ``((h, k, l), r)`` or weighted multi-direction
    (``PO_Two_Directions``: ``sum_d w_d * P_MD_d``) models using exact reciprocal
    metric inner products over the Laue symmetry orbit of each reflection.
    """
    dirs = _normalize_pref_dirs(pref_dirs, r=r)
    is_scalar, h_mat = _as_hkl_matrix(hkl)
    if eq_hkls is None and isinstance(hkl, HklTable):
        eq_hkls = hkl.eq_hkls

    if eq_hkls is not None and len(eq_hkls) != h_mat.shape[0]:
        raise ValueError(f"eq_hkls length ({len(eq_hkls)}) != number of reflections ({h_mat.shape[0]}).")

    g_star = cell.reciprocal_metric_tensor
    orbit_mats = _laue_orbit_matrices(sg) if eq_hkls is None else None
    n_h = int(h_mat.shape[0])
    total = np.zeros(n_h, dtype=np.float64)

    if eq_hkls is None and n_h > 0:
        sg_key_md = getattr(sg, "_hkl_cache_key", None) if sg is not None else None
        if sg_key_md is None and sg is not None:
            sg_key_md = tuple(
                (op.R.tobytes(), op.t_twelfths, tuple(float(x) for x in op.t))
                for op in sg.ops
            )
            try:
                object.__setattr__(sg, "_hkl_cache_key", sg_key_md)
            except Exception:
                pass
        h_bytes = np.ascontiguousarray(h_mat, dtype=np.float64).tobytes()
        base_key = (
            h_bytes,
            h_mat.shape,
            float(cell.a),
            float(cell.b),
            float(cell.c),
            float(cell.al),
            float(cell.be),
            float(cell.ga),
            sg_key_md,
        )
        with _MD_CACHE_LOCK:
            cached_base = _MD_BASE_CACHE.get(base_key)
            if cached_base is not None:
                _MD_BASE_CACHE.move_to_end(base_key)
        if cached_base is not None:
            all_orbs, safe_norms, is_zero = cached_base
        else:
            if orbit_mats is not None:
                all_orbs = np.einsum("gij,nj->ngi", orbit_mats, h_mat)  # (N, G, 3)
            else:
                all_orbs = h_mat[:, None, :]  # (N, 1, 3)
            orb_g = np.einsum("ngi,ij->ngj", all_orbs, g_star)
            norms = np.sqrt(np.maximum(0.0, np.sum(orb_g * all_orbs, axis=2)))  # (N, G)
            is_zero = np.all(norms <= 1e-15, axis=1)
            safe_norms = np.where(norms > 1e-15, norms, 1.0)
            with _MD_CACHE_LOCK:
                _MD_BASE_CACHE[base_key] = (all_orbs, safe_norms, is_zero)
                _MD_BASE_CACHE.move_to_end(base_key)
                if len(_MD_BASE_CACHE) > _MD_CACHE_MAX:
                    _MD_BASE_CACHE.popitem(last=False)

        for d_spec in dirs:
            if d_spec.r == 0.0:
                continue
            dir_key = (base_key, d_spec.pref_dir)
            with _MD_CACHE_LOCK:
                cached_c2 = _MD_COS2_CACHE.get(dir_key)
                if cached_c2 is not None:
                    _MD_COS2_CACHE.move_to_end(dir_key)
            if cached_c2 is not None:
                cos2, om_cos2 = cached_c2
            else:
                p = np.asarray(d_spec.pref_dir, dtype=np.float64)
                gp = g_star @ p
                p_norm = math.sqrt(max(0.0, float(p @ gp)))
                if p_norm <= 1e-15:
                    raise ValueError("March-Dollase preferred direction has zero reciprocal norm.")
                dots = all_orbs @ gp  # (N, G)
                cos_a = np.clip(dots / (safe_norms * p_norm), -1.0, 1.0)
                cos2 = np.minimum(1.0, cos_a * cos_a)
                om_cos2 = 1.0 - cos2
                with _MD_CACHE_LOCK:
                    _MD_COS2_CACHE[dir_key] = (cos2, om_cos2)
                    _MD_COS2_CACHE.move_to_end(dir_key)
                    if len(_MD_COS2_CACHE) > _MD_CACHE_MAX:
                        _MD_COS2_CACHE.popitem(last=False)
            r2 = d_spec.r * d_spec.r
            inv_r = 1.0 / d_spec.r
            vals = (r2 * cos2 + om_cos2 * inv_r) ** (-1.5)
            comp = np.mean(vals, axis=1)
            if np.any(is_zero):
                comp[is_zero] = d_spec.r ** (-3.0)
            total += d_spec.weight * comp
        return float(total[0]) if is_scalar else total

    orbits: list[np.ndarray] = []
    for idx in range(n_h):
        assert eq_hkls is not None
        orb = np.asarray(eq_hkls[idx], dtype=np.float64)
        if orb.ndim == 1:
            orb = orb.reshape(1, 3)
        orbits.append(orb)

    for d_spec in dirs:
        if d_spec.r == 0.0:
            continue
        p = np.asarray(d_spec.pref_dir, dtype=np.float64)
        gp = g_star @ p
        p_norm = math.sqrt(max(0.0, float(p @ gp)))
        if p_norm <= 1e-15:
            raise ValueError("March-Dollase preferred direction has zero reciprocal norm.")
        r2 = d_spec.r * d_spec.r
        inv_r = 1.0 / d_spec.r

        comp = np.zeros(n_h, dtype=np.float64)
        for idx, orb in enumerate(orbits):
            orb_g = orb @ g_star
            norms = np.sqrt(np.maximum(0.0, np.sum(orb_g * orb, axis=1)))
            if np.all(norms <= 1e-15):
                # Reflection (0, 0, 0) corresponds to alpha = 0 -> r^(-3)
                comp[idx] = d_spec.r ** (-3.0)
                continue
            valid = norms > 1e-15
            dots = orb[valid] @ gp
            cos_a = np.clip(dots / (norms[valid] * p_norm), -1.0, 1.0)
            cos2 = np.minimum(1.0, cos_a * cos_a)
            sin2 = 1.0 - cos2
            vals = (r2 * cos2 + sin2 * inv_r) ** (-1.5)
            comp[idx] = float(np.mean(vals))
        total += d_spec.weight * comp

    return float(total[0]) if is_scalar else total


def extract_march_dollase_from_ast(
    doc: InpDocument,
    *,
    phase_node: AstNode | None = None,
    xdd_node: AstNode | None = None,
    state: Mapping[str, Any] | None = None,
    cell: UnitCell | None = None,
    sg: SpaceGroup | None = None,
) -> MarchDollaseSpec | None:
    """Extract March-Dollase directives and ``scale_pks`` expressions from an AST phase."""
    search_root = phase_node or xdd_node or doc.root
    md_nodes = [
        ch
        for ch in search_root.children
        if isinstance(ch, DirectiveNode) and ch.keyword == "march_dollase"
    ]
    if not md_nodes:
        return None

    directions: list[MarchDollaseDirection] = []
    param_names: list[str] = []
    raw_directives: list[tuple[str, tuple[float, float, float], ParamDef]] = []

    for dnode in md_nodes:
        if len(dnode.args) < 5:
            raise ValueError(f"Malformed march_dollase directive on line {dnode.source_line}")
        md_name = str(dnode.name or dnode.args[0])
        hkl_vec = (float(dnode.args[1]), float(dnode.args[2]), float(dnode.args[3]))
        r_param = dnode.args[4]
        if not isinstance(r_param, ParamDef):
            raise ValueError(f"march_dollase '{md_name}' missing parameter definition")

        # Evaluate r BEFORE injecting md_name into eval_state
        r_val = _eval_param_with_state(
            r_param,
            doc,
            scope_node=search_root,
            state=state,
        )
        directions.append(
            MarchDollaseDirection(
                pref_dir=hkl_vec,
                r=r_val,
                weight=1.0,
                name=md_name,
                allow_zero=(r_val == 0.0),
            )
        )
        param_names.append(md_name)
        raw_directives.append((md_name, hkl_vec, r_param))

    scope_chain = _build_scope_chain(doc, phase_node=phase_node, xdd_node=xdd_node)
    scope_ids = {id(n) for n in scope_chain}
    _all_p = doc.params.all_params
    _sp_pairs = [
        (ip, _all_p[ip])
        for sid in scope_ids
        for ip in doc.params.param_indices_by_owner_id(sid)
        if _all_p[ip].keyword == "scale_pks"
    ]
    if len(_sp_pairs) > 1:
        _sp_pairs.sort(key=lambda item: item[0])
    scale_pks_params = tuple(p for _ip, p in _sp_pairs)
    return MarchDollaseSpec(
        directions=tuple(directions),
        param_names=tuple(param_names),
        scale_pks_params=scale_pks_params,
        raw_directives=tuple(raw_directives),
    )


def evaluate_march_dollase_values(
    spec: MarchDollaseSpec,
    hkl: Sequence[float] | np.ndarray | HklTable,
    cell: UnitCell,
    *,
    sg: SpaceGroup | None = None,
    eq_hkls: Sequence[np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate each named ``march_dollase`` variable across reflections."""
    results: dict[str, np.ndarray] = {}
    for d_spec in spec.directions:
        key = d_spec.name or "md"
        val = march_dollase_factor(hkl, [d_spec], cell, sg=sg, eq_hkls=eq_hkls)
        results[key] = np.atleast_1d(np.asarray(val, dtype=np.float64))
    return results


# ---------------------------------------------------------------------------
# Symmetrized Spherical Harmonics
# ---------------------------------------------------------------------------


def _detect_trigonal_mirror_setting(sg: SpaceGroup) -> str:
    """Distinguish '-3m1' vs '-31m' from point group symbol and symmetry operators."""
    pg_low = sg.point_group.lower().strip()
    if pg_low in ("-31m", "312", "31m"):
        return "-31m"
    if pg_low in ("-3m1", "321", "3m1"):
        return "-3m1"

    # Check operators directly: 2 along [100] (or m perp [100]) indicates -3m1
    for op in sg.ops:
        r = np.asarray(op.R, dtype=np.int64)
        if np.array_equal(r, np.array([[1, -1, 0], [0, -1, 0], [0, 0, -1]], dtype=np.int64)) or np.array_equal(
            r, np.array([[-1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int64)
        ):
            return "-3m1"
    return "-31m"


def resolve_sh_laue_class(
    laue_or_sg: SpaceGroup | str,
    *,
    unique_axis: str | None = None,
    strict_topas: bool = False,
) -> tuple[str, str | None]:
    """Resolve a SpaceGroup or Laue string to ``(sh_laue_key, unique_axis)``."""
    if isinstance(laue_or_sg, SpaceGroup):
        sg = laue_or_sg
        if sg.rhombohedral_hexagonal == "r":
            if strict_topas:
                raise ValueError(
                    f"Space group {sg.hm_symbol!r} uses rhombohedral ':r' axes, which is not supported "
                    "for spherical_harmonics_hkl in strict TOPAS V6 mode; use hexagonal axes."
                )
            if sg.laue_class == "-3":
                return "-3", None
            return "-3m1", None

        laue = sg.laue_class
        if laue == "-3m":
            return _detect_trigonal_mirror_setting(sg), None
        if laue == "2/m":
            ua = unique_axis or sg.unique_axis or "y"
            return "2/m", ua.lower()
        if laue in SH_LAUE_CLASSES:
            return laue, None
        raise ValueError(f"Unsupported Laue class {laue!r} from space group {sg.hm_symbol!r}.")

    raw = str(laue_or_sg).strip()
    low = raw.lower()
    alias_map: dict[str, str] = {
        "-1": "-1",
        "triclinic": "-1",
        "2/m": "2/m",
        "monoclinic": "2/m",
        "mmm": "mmm",
        "orthorhombic": "mmm",
        "4/m": "4/m",
        "tetragonal_low": "4/m",
        "4/mmm": "4/mmm",
        "tetragonal_high": "4/mmm",
        "-3": "-3",
        "trigonal_low": "-3",
        "-3m": "-3m1",
        "-3m1": "-3m1",
        "trigonal_high": "-3m1",
        "-31m": "-31m",
        "6/m": "6/m",
        "hexagonal_low": "6/m",
        "6/mmm": "6/mmm",
        "hexagonal_high": "6/mmm",
        "m-3": "m-3",
        "cubic_low": "m-3",
        "m-3m": "m-3m",
        "cubic_high": "m-3m",
    }
    if low in alias_map:
        key = alias_map[low]
        ua = (unique_axis or ("y" if key == "2/m" else None))
        return key, (ua.lower() if ua is not None else None)

    # Fallback: resolve as space-group symbol
    sg = SpaceGroup.from_symbol(raw)
    return resolve_sh_laue_class(sg, unique_axis=unique_axis, strict_topas=strict_topas)


def _validate_sh_order(order: int, *, strict_topas: bool = False) -> int:
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)):
        raise ValueError(f"sh_order must be an integer, got {order!r}")
    order_i = int(order)
    allowed = (2, 4, 6, 8) if strict_topas else (2, 4, 6, 8, 10)
    if order_i not in allowed:
        raise ValueError(
            f"sh_order must be an even integer in {allowed} (got {order_i})."
        )
    return order_i


def spherical_harmonics_terms(
    laue_or_sg: SpaceGroup | str,
    order: int = 4,
    *,
    unique_axis: str | None = None,
    strict_topas: bool = False,
) -> tuple[str, ...]:
    """Return ordered TOPAS spherical-harmonics basis term labels for a Laue class and order."""
    order_i = _validate_sh_order(order, strict_topas=strict_topas)
    laue_key, _ = resolve_sh_laue_class(
        laue_or_sg, unique_axis=unique_axis, strict_topas=strict_topas
    )

    if laue_key == "m-3":
        terms = ["k00"]
        if order_i >= 4:
            terms.append("k41")
        if order_i >= 6:
            terms.extend(["k61", "k62"])
        if order_i >= 8:
            terms.append("k81")
        if order_i >= 10:
            terms.extend(["k101", "k102"])
        return tuple(terms)

    if laue_key == "m-3m":
        terms = ["k00"]
        if order_i >= 4:
            terms.append("k41")
        if order_i >= 6:
            terms.append("k61")
        if order_i >= 8:
            terms.append("k81")
        if order_i >= 10:
            terms.append("k101")
        return tuple(terms)

    terms = ["y00"]
    for l_deg in range(2, order_i + 1, 2):
        if laue_key == "-1":
            terms.append(f"y{l_deg}0")
            for m_ord in range(1, l_deg + 1):
                terms.append(f"y{l_deg}{m_ord}p")
                terms.append(f"y{l_deg}{m_ord}m")
        elif laue_key == "2/m":
            terms.append(f"y{l_deg}0")
            for m_ord in range(2, l_deg + 1, 2):
                terms.append(f"y{l_deg}{m_ord}p")
                terms.append(f"y{l_deg}{m_ord}m")
        elif laue_key == "mmm":
            terms.append(f"y{l_deg}0")
            for m_ord in range(2, l_deg + 1, 2):
                terms.append(f"y{l_deg}{m_ord}p")
        elif laue_key == "4/m":
            terms.append(f"y{l_deg}0")
            for m_ord in range(4, l_deg + 1, 4):
                terms.append(f"y{l_deg}{m_ord}p")
                terms.append(f"y{l_deg}{m_ord}m")
        elif laue_key == "4/mmm":
            terms.append(f"y{l_deg}0")
            for m_ord in range(4, l_deg + 1, 4):
                terms.append(f"y{l_deg}{m_ord}p")
        elif laue_key == "-3":
            terms.append(f"y{l_deg}0")
            for m_ord in range(3, l_deg + 1, 3):
                terms.append(f"y{l_deg}{m_ord}p")
                terms.append(f"y{l_deg}{m_ord}m")
        elif laue_key == "-3m1":
            terms.append(f"y{l_deg}0")
            for m_ord in range(3, l_deg + 1, 3):
                if m_ord % 2 == 1:
                    terms.append(f"y{l_deg}{m_ord}m")
                else:
                    terms.append(f"y{l_deg}{m_ord}p")
        elif laue_key == "-31m":
            terms.append(f"y{l_deg}0")
            for m_ord in range(3, l_deg + 1, 3):
                terms.append(f"y{l_deg}{m_ord}p")
        elif laue_key == "6/m":
            terms.append(f"y{l_deg}0")
            for m_ord in range(6, l_deg + 1, 6):
                terms.append(f"y{l_deg}{m_ord}p")
                terms.append(f"y{l_deg}{m_ord}m")
        elif laue_key == "6/mmm":
            terms.append(f"y{l_deg}0")
            for m_ord in range(6, l_deg + 1, 6):
                terms.append(f"y{l_deg}{m_ord}p")
        else:
            raise ValueError(f"Unhandled Laue key {laue_key!r}")

    return tuple(terms)


def _eval_ylm(
    l_deg: int,
    m_ord: int,
    parity: str,
    u_vec: np.ndarray,
) -> np.ndarray:
    """Evaluate Jarvinen max-1 normalized real spherical harmonic y_{lm}^{p/m} on unit vectors."""
    if l_deg == 0:
        return np.ones(u_vec.shape[0], dtype=np.float64)

    ferrers = _ferrers_plm_vec(l_deg, m_ord, u_vec[:, 2])
    sign = -1.0 if (l_deg, m_ord) in _SH_NEGATIVE_LM else 1.0
    norm = _get_plm_max_abs(l_deg, m_ord)
    radial = (sign / norm) * ferrers

    if m_ord == 0:
        return radial

    phi = np.arctan2(u_vec[:, 1], u_vec[:, 0])
    if parity == "p":
        return radial * np.cos(m_ord * phi)
    return radial * np.sin(m_ord * phi)


def _eval_cubic_basis(term: str, u_vec: np.ndarray) -> np.ndarray:
    x = u_vec[:, 0]
    y = u_vec[:, 1]
    z = u_vec[:, 2]
    x2 = x * x
    y2 = y * y
    z2 = z * z
    i4 = x2 * x2 + y2 * y2 + z2 * z2
    i6 = x2 * y2 * z2

    if term == "k00":
        return np.ones(u_vec.shape[0], dtype=np.float64)
    if term == "k41":
        return 2.5 * i4 - 1.5
    if term == "k61":
        return (9.0 / 64.0) * (21.0 * i4 + 462.0 * i6 - 17.0)
    if term == "k62":
        return 6.0 * math.sqrt(3.0) * (x2 - y2) * (x2 - z2) * (y2 - z2)
    if term == "k81":
        return 0.25 * (65.0 * i4 * i4 - 208.0 * i6 - 94.0 * i4 + 33.0)
    if term == "k101":
        x4 = x2 * x2
        y4 = y2 * y2
        z4 = z2 * z2
        s500 = x4 * x4 * x2 + y4 * y4 * y2 + z4 * z4 * z2
        s410 = x4 * x4 * (y2 + z2) + y4 * y4 * (x2 + z2) + z4 * z4 * (x2 + y2)
        s320 = x4 * x2 * (y4 + z4) + y4 * y2 * (x4 + z4) + z4 * z2 * (x4 + y4)
        s311 = i6 * i4
        s221 = i6 * 0.5 * (1.0 - i4)
        raw = s500 - 22.5 * s410 + 21.0 * s320 + 504.0 * s311 - 630.0 * s221
        return -(81.0 / 128.0) * raw
    if term == "k102":
        raw2 = (x2 - y2) * (x2 - z2) * (y2 - z2) * (17.0 * i4 - 11.0)
        return _K102_INV_MAX * raw2
    raise ValueError(f"Unknown cubic harmonic term: {term!r}")


@lru_cache(maxsize=512)
def _parse_sh_term_label(label: str) -> tuple[str, int, int, str]:
    """Parse term label like 'y42m', 'c42m', 'sh_c42m', or 'k61' into (kind, l, m, parity)."""
    low = label.strip().lower()
    m_cub = _CUBIC_TERM_RE.match(low)
    if m_cub:
        k_name = m_cub.group(1)
        if k_name == "k00":
            return ("k", 0, 0, "")
        l_deg = int(k_name[:-1][1:])
        return ("k", l_deg, 0, k_name)

    m_ylm = _SH_TERM_RE.match(low)
    if m_ylm:
        # Regex matches the rightmost _[yc](\d+)([pm]?)$ token, avoiding prefix ambiguity
        # when sh_name is "y" or ends with "_y" (e.g., "po_y_c20", "y_c20").
        digits = m_ylm.group(1)
        parity = m_ylm.group(2)
        if digits == "00":
            return ("y", 0, 0, "")
        for l_str in ("10", "8", "6", "4", "2"):
            if digits.startswith(l_str) and len(digits) > len(l_str):
                l_deg = int(l_str)
                m_ord = int(digits[len(l_str) :])
                if 0 <= m_ord <= l_deg:
                    return ("y", l_deg, m_ord, parity)
    raise ValueError(f"Unrecognized spherical harmonics term label: {label!r}")


def _canonical_term_key(label: str) -> str:
    kind, l_deg, m_ord, parity = _parse_sh_term_label(label)
    if kind == "k":
        return "k00" if l_deg == 0 else parity
    if l_deg == 0:
        return "y00"
    if m_ord == 0:
        return f"y{l_deg}0"
    return f"y{l_deg}{m_ord}{parity}"


def _rhombohedral_alignment_matrix() -> np.ndarray:
    """Orthonormal 3x3 rotation mapping [1, 1, 1]/sqrt(3) to +z for non-strict :r handling."""
    e3 = np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)
    e1 = np.array([1.0, -1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
    e2 = np.cross(e3, e1)
    return np.vstack([e1, e2, e3])


def _hkl_unit_vectors(
    h_mat: np.ndarray,
    cell: UnitCell,
    *,
    rhombohedral_r: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert Miller vectors to crystal Cartesian unit vectors ``u = (L^{-T} h) / ||L^{-T} h||``."""
    L = cell.orthogonalization_matrix
    B = np.linalg.inv(L).T
    q = h_mat @ B.T
    if rhombohedral_r:
        rot = _rhombohedral_alignment_matrix()
        q = q @ rot.T
    norms = np.linalg.norm(q, axis=1)
    u = np.zeros_like(q)
    nz = norms > 1e-15
    u[nz] = q[nz] / norms[nz, None]
    u[~nz, 2] = 1.0
    return u, nz


_SH_BASIS_CACHE: OrderedDict[tuple[Any, ...], dict[str, np.ndarray]] = OrderedDict()
_SH_BASIS_CACHE_MAX = 512
_SH_PARSED_TERMS_CACHE: dict[tuple[Any, ...], tuple[tuple[str, ...], list[tuple[str, int, int, str]], int, bool]] = {}
_SH_BYTES_CACHE: OrderedDict[int, tuple[np.ndarray, bytes]] = OrderedDict()


def spherical_harmonics_basis(
    hkl: Sequence[float] | np.ndarray | HklTable,
    cell: UnitCell,
    laue_or_sg: SpaceGroup | str,
    order: int = 4,
    *,
    unique_axis: str | None = None,
    strict_topas: bool = False,
) -> dict[str, float | np.ndarray]:
    """Evaluate all symmetrized spherical harmonic basis functions for a Laue class and order."""
    is_scalar, h_mat = _as_hkl_matrix(hkl)
    laue_key, ua = resolve_sh_laue_class(
        laue_or_sg, unique_axis=unique_axis, strict_topas=strict_topas
    )
    rhombohedral_r = isinstance(laue_or_sg, SpaceGroup) and laue_or_sg.rhombohedral_hexagonal == "r"
    if not is_scalar and h_mat.shape[0] > 0:
        if isinstance(hkl, np.ndarray) and hkl is h_mat and h_mat.flags.c_contiguous and h_mat.dtype == np.float64:
            _hk_id = id(hkl)
            _bc_entry = _SH_BYTES_CACHE.get(_hk_id)
            if _bc_entry is not None and _bc_entry[0] is hkl:
                h_bytes = _bc_entry[1]
                _SH_BYTES_CACHE.move_to_end(_hk_id)
            else:
                h_bytes = h_mat.tobytes()
                if len(_SH_BYTES_CACHE) >= 64:
                    _SH_BYTES_CACHE.popitem(last=False)
                _SH_BYTES_CACHE[_hk_id] = (hkl, h_bytes)
        else:
            h_c = np.ascontiguousarray(h_mat, dtype=np.float64)
            h_bytes = h_c.tobytes()
        cache_key = (
            h_mat.shape,
            h_bytes,
            (
                float(cell.a),
                float(cell.b),
                float(cell.c),
                float(cell.al),
                float(cell.be),
                float(cell.ga),
            ),
            laue_key,
            ua,
            rhombohedral_r,
            bool(strict_topas),
            int(order),
        )
        cached = _SH_BASIS_CACHE.get(cache_key)
        if cached is not None:
            _SH_BASIS_CACHE.move_to_end(cache_key)
            return dict(cached)
    else:
        cache_key = None

    _pt_key = (laue_key, ua, rhombohedral_r, bool(strict_topas), int(order))
    _pt_entry = _SH_PARSED_TERMS_CACHE.get(_pt_key)
    if _pt_entry is None:
        terms_l = spherical_harmonics_terms(
            laue_or_sg, order, unique_axis=unique_axis, strict_topas=strict_topas
        )
        parsed_terms = [_parse_sh_term_label(t) for t in terms_l]
        max_m = max((m_o for k, _, m_o, _ in parsed_terms if k != "k"), default=0)
        has_non_k = any(k != "k" for k, _, _, _ in parsed_terms)
        _pt_entry = (tuple(terms_l), parsed_terms, max_m, has_non_k)
        if len(_SH_PARSED_TERMS_CACHE) < 256:
            _SH_PARSED_TERMS_CACHE[_pt_key] = _pt_entry
    terms, parsed_terms, max_m, has_non_k = _pt_entry
    u_vec, nz = _hkl_unit_vectors(h_mat, cell, rhombohedral_r=rhombohedral_r)

    if laue_key == "2/m":
        if ua == "y":
            u_vec = u_vec[:, [0, 2, 1]]
        elif ua == "x":
            u_vec = u_vec[:, [1, 2, 0]]

    basis: dict[str, float | np.ndarray] = {}
    if has_non_k:
        az_c: dict[int, np.ndarray] = {}
        az_s: dict[int, np.ndarray] = {}
        if max_m > 0:
            r_xy = np.hypot(u_vec[:, 0], u_vec[:, 1])
            nz_xy = r_xy > 1e-15
            c1 = np.ones_like(r_xy)
            s1 = np.zeros_like(r_xy)
            c1[nz_xy] = u_vec[nz_xy, 0] / r_xy[nz_xy]
            s1[nz_xy] = u_vec[nz_xy, 1] / r_xy[nz_xy]
            az_c[1], az_s[1] = c1, s1
            for mk in range(2, max_m + 1):
                az_c[mk] = c1 * az_c[mk - 1] - s1 * az_s[mk - 1]
                az_s[mk] = s1 * az_c[mk - 1] + c1 * az_s[mk - 1]
        plm_cache: dict[tuple[int, int], np.ndarray] = {}
        for term, (kind, l_deg, m_ord, parity) in zip(terms, parsed_terms):
            if kind == "k":
                vals = _eval_cubic_basis(term, u_vec)
            elif l_deg == 0:
                vals = np.ones(u_vec.shape[0], dtype=np.float64)
            else:
                plm = plm_cache.get((l_deg, m_ord))
                if plm is None:
                    plm = _ferrers_plm_vec(l_deg, m_ord, u_vec[:, 2])
                    plm_cache[(l_deg, m_ord)] = plm
                sign = -1.0 if (l_deg, m_ord) in _SH_NEGATIVE_LM else 1.0
                radial = (sign / _get_plm_max_abs(l_deg, m_ord)) * plm
                if m_ord == 0:
                    vals = radial
                elif parity == "p":
                    vals = radial * az_c[m_ord]
                else:
                    vals = radial * az_s[m_ord]
            if l_deg >= 2:
                vals = np.where(nz, vals, 0.0)
            if not is_scalar:
                vals = np.ascontiguousarray(vals, dtype=np.float64)
                vals.setflags(write=False)
            basis[term] = float(vals[0]) if is_scalar else vals
    else:
        for term, (kind, l_deg, m_ord, parity) in zip(terms, parsed_terms):
            vals = _eval_cubic_basis(term, u_vec)
            if l_deg >= 2:
                vals = np.where(nz, vals, 0.0)
            if not is_scalar:
                vals = np.ascontiguousarray(vals, dtype=np.float64)
                vals.setflags(write=False)
            basis[term] = float(vals[0]) if is_scalar else vals
    if cache_key is not None:
        _SH_BASIS_CACHE[cache_key] = basis  # type: ignore[assignment]
        if len(_SH_BASIS_CACHE) > _SH_BASIS_CACHE_MAX:
            _SH_BASIS_CACHE.popitem(last=False)
    return dict(basis) if cache_key is not None else basis


def _sh_alpha_legendre(l_deg: int, sh_alpha_deg: float) -> float:
    if l_deg <= 0 or sh_alpha_deg == 0.0:
        return 1.0
    x = math.cos(math.radians(float(sh_alpha_deg)))
    if l_deg == 1:
        return x
    p0, p1 = 1.0, x
    for n in range(2, l_deg + 1):
        p0, p1 = p1, ((2 * n - 1) * x * p1 - (n - 1) * p0) / float(n)
    return float(p1)


def spherical_harmonics_factor(
    hkl: Sequence[float] | np.ndarray | HklTable,
    cell: UnitCell,
    laue_or_sg: SpaceGroup | str,
    order: int = 4,
    coeffs: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    *,
    sh_alpha: float = 0.0,
    unique_axis: str | None = None,
    strict_topas: bool = False,
    clamp_non_negative: bool = False,
    default_c00: float = 0.0,
) -> float | np.ndarray:
    """Evaluate symmetrized spherical-harmonics texture factor ``sh(hkl)``.

    Parameters
    ----------
    coeffs:
        If ``None``, initializes default identity (``c00 = 1.0``).
        If an explicit mapping is provided and omits ``y00``/``k00``, ``c00`` defaults
        to ``default_c00`` (``0.0`` by default, matching TOPAS V6 behavior).
    sh_alpha:
        Tilt angle in degrees; order-``l`` (``l >= 2``) terms are scaled by
        ``P_l(cos(radians(sh_alpha)))``. (Note: in TOPAS V6 ``tc``, exact ``90.0``
        is silently ignored as ``1.0``; this function evaluates the continuous
        Legendre value for all angles.)
    """
    is_scalar, h_mat = _as_hkl_matrix(hkl)
    terms = spherical_harmonics_terms(
        laue_or_sg, order, unique_axis=unique_axis, strict_topas=strict_topas
    )
    basis = spherical_harmonics_basis(
        h_mat, cell, laue_or_sg, order, unique_axis=unique_axis, strict_topas=strict_topas
    )

    resolved_coeffs: dict[str, float] = {t: 0.0 for t in terms}
    c00_key = terms[0]  # "y00" or "k00"
    if coeffs is None:
        resolved_coeffs[c00_key] = 1.0
    elif isinstance(coeffs, Mapping):
        resolved_coeffs[c00_key] = float(default_c00)
        for k, v in coeffs.items():
            canon = _canonical_term_key(k)
            if canon in resolved_coeffs:
                resolved_coeffs[canon] = float(v)
    else:
        seq = list(coeffs)
        if len(seq) != len(terms):
            raise ValueError(
                f"Expected {len(terms)} spherical harmonics coefficients for terms {terms}, got {len(seq)}."
            )
        for t, v in zip(terms, seq):
            resolved_coeffs[t] = float(v)

    total = np.zeros(h_mat.shape[0], dtype=np.float64)
    alpha_val = float(sh_alpha)
    if not math.isfinite(alpha_val):
        raise ValueError(f"sh_alpha must be finite, got {sh_alpha!r}")

    p_cache: dict[int, float] = {}
    if not is_scalar and terms:
        _first_b = basis[terms[0]]
        if isinstance(_first_b, np.ndarray):
            _mat_cache = getattr(spherical_harmonics_factor, "_mat_cache", None)
            if _mat_cache is None:
                _mat_cache = {}
                spherical_harmonics_factor._mat_cache = _mat_cache  # type: ignore[attr-defined]
            _ckey = (id(_first_b), terms)
            _entry = _mat_cache.get(_ckey)
            if _entry is None or _entry[0] is not _first_b:
                _bmat = np.vstack([np.asarray(basis[t], dtype=np.float64) for t in terms])
                _ldegs = tuple(_parse_sh_term_label(t)[1] for t in terms)
                _entry = (_first_b, _bmat, _ldegs)
                if len(_mat_cache) > 256:
                    _mat_cache.clear()
                _mat_cache[_ckey] = _entry
            _, _bmat, _ldegs = _entry
            _w = np.empty(len(terms), dtype=np.float64)
            _any_nz = False
            for _ti, (_term, _l_deg) in enumerate(zip(terms, _ldegs)):
                _cv = resolved_coeffs[_term]
                if _cv == 0.0:
                    _w[_ti] = 0.0
                else:
                    _any_nz = True
                    _pl = p_cache.get(_l_deg)
                    if _pl is None:
                        _pl = _sh_alpha_legendre(_l_deg, alpha_val)
                        p_cache[_l_deg] = _pl
                    _w[_ti] = _cv * _pl
            if _any_nz:
                total += _w @ _bmat
        else:
            for term in terms:
                c_val = resolved_coeffs[term]
                if c_val == 0.0:
                    continue
                _, l_deg, _, _ = _parse_sh_term_label(term)
                if l_deg not in p_cache:
                    p_cache[l_deg] = _sh_alpha_legendre(l_deg, alpha_val)
                total += (c_val * p_cache[l_deg]) * np.asarray(basis[term], dtype=np.float64)
    else:
        for term in terms:
            c_val = resolved_coeffs[term]
            if c_val == 0.0:
                continue
            _, l_deg, _, _ = _parse_sh_term_label(term)
            if l_deg not in p_cache:
                p_cache[l_deg] = _sh_alpha_legendre(l_deg, alpha_val)
            total += (c_val * p_cache[l_deg]) * np.asarray(basis[term], dtype=np.float64)

    if clamp_non_negative:
        total = np.maximum(total, 0.0)

    return float(total[0]) if is_scalar else total


def texture_index(
    coeffs: Mapping[str, float] | Sequence[float] | np.ndarray,
    *,
    laue_or_sg: SpaceGroup | str | None = None,
    order: int | None = None,
    unique_axis: str | None = None,
) -> float:
    """Compute TOPAS-compatible texture index ``J = 1 + sum_{l>=2} (1/(2l+1)) sum_m c_{lm}^2``.

    Accepts a mapping of term/parameter names (e.g. ``{"y20": 0.3, "sh_c40": -0.1}``
    or ``{"k41": 0.2}``) or a coefficient sequence paired with ``laue_or_sg`` and ``order``.
    """
    if isinstance(coeffs, Mapping):
        j_val = 1.0
        for key, raw_v in coeffs.items():
            _, l_deg, _, _ = _parse_sh_term_label(key)
            if l_deg >= 2:
                val = float(raw_v)
                j_val += (val * val) / float(2 * l_deg + 1)
        return float(j_val)

    if laue_or_sg is None or order is None:
        raise ValueError(
            "laue_or_sg and order must be provided when coeffs is passed as a sequence."
        )
    terms = spherical_harmonics_terms(laue_or_sg, order, unique_axis=unique_axis)
    seq = list(coeffs)
    if len(seq) != len(terms):
        raise ValueError(f"Expected {len(terms)} coefficients for {terms}, got {len(seq)}.")
    return texture_index(dict(zip(terms, seq)))


@dataclass(frozen=True)
class SphericalHarmonicsSpec:
    """AST-extracted spherical harmonics specification and parameter mapping."""

    sh_name: str
    order: int
    sh_alpha: float
    laue_key: str
    unique_axis: str | None
    terms: tuple[str, ...]
    coeffs: dict[str, float]
    param_defs: dict[str, ParamDef] = field(default_factory=dict)
    generated_params: tuple[dict[str, Any], ...] = ()
    scale_pks_params: tuple[ParamDef, ...] = ()
    fixed: bool = False


def _sh_param_name(sh_name: str, term: str) -> str:
    if term.startswith("y"):
        return f"{sh_name}_c{term[1:]}"
    return f"{sh_name}_{term}"


def extract_spherical_harmonics_from_ast(
    doc: InpDocument,
    *,
    phase_node: AstNode | None = None,
    xdd_node: AstNode | None = None,
    state: Mapping[str, Any] | None = None,
    cell: UnitCell | None = None,
    sg: SpaceGroup | None = None,
    strict_topas: bool = False,
    include_generated_params: bool = True,
) -> SphericalHarmonicsSpec | None:
    """Extract ``spherical_harmonics_hkl`` configuration and term coefficients from an AST phase."""
    _sh_cache = getattr(doc, "_sh_extract_schema_cache", None)
    if _sh_cache is None:
        _sh_cache = {}
        try:
            setattr(doc, "_sh_extract_schema_cache", _sh_cache)
        except Exception:
            _sh_cache = None
    _k1 = (
        id(phase_node) if phase_node is not None else 0,
        id(xdd_node) if xdd_node is not None else 0,
        bool(strict_topas),
    )
    _sc1 = _sh_cache.get(_k1) if _sh_cache is not None else None
    if _sc1 is not None and _sc1["phase_node"] is phase_node and _sc1["xdd_node"] is xdd_node:
        dnode = _sc1["dnode"]
        if dnode is None:
            return None
        sh_name = _sc1["sh_name"]
        sh_fixed = _sc1["sh_fixed"]
        order_p = _sc1["order_p"]
        alpha_p = _sc1["alpha_p"]
        explicit_entries = _sc1["explicit_entries"]
        has_explicit_cij = _sc1["has_explicit_cij"]
        best_by_name = _sc1["best_by_name"]
        scale_pks_params = _sc1["scale_pks_params"]
        sub_cache = _sc1["sub_cache"]
    else:
        search_root = phase_node or xdd_node or doc.root
        sh_nodes = [
            ch
            for ch in search_root.children
            if isinstance(ch, DirectiveNode) and ch.keyword == "spherical_harmonics_hkl"
        ]
        if not sh_nodes:
            if _sh_cache is not None:
                _sh_cache[_k1] = {"phase_node": phase_node, "xdd_node": xdd_node, "dnode": None}
            return None
        dnode = sh_nodes[-1]
        sh_name = str(dnode.name or "sh")
        sh_fixed = bool(dnode.attrs.get("fixed", False))
        order_p = dnode.node_params.get("sh_order")
        alpha_p = dnode.node_params.get("sh_alpha")
        explicit_entries = tuple(dnode.attrs.get("sh_Cij_prm", []))
        has_explicit_cij = len(explicit_entries) > 0

        target_xdd = xdd_node
        if target_xdd is None and phase_node is not None:
            cur = phase_node.parent
            while cur is not None:
                if getattr(cur, "node_type", "") == "xdd":
                    target_xdd = cur
                    break
                cur = cur.parent
        if target_xdd is None:
            target_xdd = next(
                (ch for ch in doc.root.children if getattr(ch, "node_type", "") == "xdd"),
                None,
            )

        scope_chain = _build_scope_chain(doc, phase_node=phase_node, xdd_node=target_xdd)
        scope_ids = {id(n) for n in scope_chain}

        prm_scope_chain: list[AstNode] = []
        seen_prm_scopes: set[int] = set()
        for node in (dnode, *scope_chain):
            nid = id(node)
            if nid not in seen_prm_scopes:
                seen_prm_scopes.add(nid)
                prm_scope_chain.append(node)
        scope_rank = {id(node): idx for idx, node in enumerate(prm_scope_chain)}
        best_by_name = {}
        best_rank_by_name: dict[str, int] = {}
        max_rk = len(prm_scope_chain) + 1
        for p in doc.params.all_params:
            p_scope = p.scope_node or p.owner_node
            rk = max_rk
            if p_scope is not None and id(p_scope) in scope_rank:
                rk = scope_rank[id(p_scope)]
            elif p.owner_node is not None and id(p.owner_node) in scope_rank:
                rk = scope_rank[id(p.owner_node)]
            if rk < best_rank_by_name.get(p.name, max_rk):
                best_rank_by_name[p.name] = rk
                best_by_name[p.name] = p

        scale_pks_params = tuple(
            p
            for p in doc.params.all_params
            if p.owner_node is not None and id(p.owner_node) in scope_ids and p.keyword == "scale_pks"
        )
        sub_cache = {}
        if _sh_cache is not None:
            _sh_cache[_k1] = {
                "phase_node": phase_node,
                "xdd_node": xdd_node,
                "dnode": dnode,
                "sh_name": sh_name,
                "sh_fixed": sh_fixed,
                "order_p": order_p,
                "alpha_p": alpha_p,
                "explicit_entries": explicit_entries,
                "has_explicit_cij": has_explicit_cij,
                "best_by_name": best_by_name,
                "scale_pks_params": scale_pks_params,
                "sub_cache": sub_cache,
            }

    _, resolved_sg = _resolve_cell_and_sg(
        doc, phase_node=phase_node, state=state, cell=cell, sg=sg
    )
    if resolved_sg is None:
        resolved_sg = SpaceGroup.from_symbol("P-1")

    order_val = (
        int(round(_eval_param_with_state(order_p, doc, scope_node=dnode, state=state)))
        if isinstance(order_p, ParamDef)
        else 4
    )
    order_val = _validate_sh_order(order_val, strict_topas=strict_topas)

    alpha_val = (
        float(_eval_param_with_state(alpha_p, doc, scope_node=dnode, state=state))
        if isinstance(alpha_p, ParamDef)
        else 0.0
    )

    _k2 = (resolved_sg.hall_symbol, resolved_sg.hm_symbol, int(order_val))
    _sc2 = sub_cache.get(_k2)
    if _sc2 is None:
        laue_key, ua = resolve_sh_laue_class(resolved_sg, strict_topas=strict_topas)
        terms = spherical_harmonics_terms(
            resolved_sg, order_val, strict_topas=strict_topas
        )
        swap_pm_map: dict[str, str] = {}
        if laue_key == "2/m":
            entry_positions = {
                _canonical_term_key(str(lbl)): idx for idx, (lbl, _pd) in enumerate(explicit_entries)
            }
            for canon_k, idx_k in entry_positions.items():
                if canon_k.endswith("p"):
                    mate = canon_k[:-1] + "m"
                    idx_m = entry_positions.get(mate)
                    if idx_m is not None and idx_k < idx_m:
                        swap_pm_map[canon_k] = mate
                        swap_pm_map[mate] = canon_k
        explicit_canon = tuple(
            (swap_pm_map.get(_canonical_term_key(str(lbl)), _canonical_term_key(str(lbl))), pdef)
            for lbl, pdef in explicit_entries
        )
        term_prm_items: list[tuple[str, str, ParamDef | None, bool]] = []
        for term in terms:
            prm_name = _sh_param_name(sh_name, term)
            scoped_p = best_by_name.get(prm_name)
            if scoped_p is None:
                scoped_p = doc._lookup_param_in_scope(prm_name, dnode)
            if scoped_p is None:
                scoped_p = doc.params.globals_by_name.get(prm_name)
            term_prm_items.append((term, prm_name, scoped_p, term == terms[0]))
        _sc2 = (laue_key, ua, terms, explicit_canon, tuple(term_prm_items))
        sub_cache[_k2] = _sc2
    else:
        laue_key, ua, terms, explicit_canon, term_prm_items = _sc2

    coeffs: dict[str, float] = {t: 0.0 for t in terms}
    param_defs: dict[str, ParamDef] = {}
    if not has_explicit_cij:
        coeffs[terms[0]] = 1.0

    for canon, pdef in explicit_canon:
        val = _eval_param_with_state(pdef, doc, scope_node=dnode, state=state)
        if canon in coeffs:
            coeffs[canon] = val
            param_defs[canon] = pdef

    generated_params: list[dict[str, Any]] = []
    if include_generated_params:
        for term, prm_name, scoped_p, is_c00 in term_prm_items:
            if term not in param_defs:
                if scoped_p is not None:
                    coeffs[term] = _eval_param_with_state(
                        scoped_p, doc, scope_node=dnode, state=state
                    )
                    param_defs[term] = scoped_p
                elif state is not None and prm_name in state:
                    coeffs[term] = float(state[prm_name])
            generated_params.append(
                {
                    "term": term,
                    "param_name": prm_name,
                    "default_value": 1.0 if is_c00 else 0.0,
                    "value": coeffs[term],
                    "is_refined": (not sh_fixed) and (not is_c00) and (term not in param_defs),
                }
            )
    else:
        for term, prm_name, scoped_p, _is_c00 in term_prm_items:
            if term not in param_defs:
                if scoped_p is not None:
                    coeffs[term] = _eval_param_with_state(
                        scoped_p, doc, scope_node=dnode, state=state
                    )
                    param_defs[term] = scoped_p
                elif state is not None and prm_name in state:
                    coeffs[term] = float(state[prm_name])

    return SphericalHarmonicsSpec(
        sh_name=sh_name,
        order=order_val,
        sh_alpha=alpha_val,
        laue_key=laue_key,
        unique_axis=ua,
        terms=terms,
        coeffs=coeffs,
        param_defs=param_defs,
        generated_params=tuple(generated_params),
        scale_pks_params=scale_pks_params,
        fixed=sh_fixed,
    )


def evaluate_spherical_harmonics_values(
    spec: SphericalHarmonicsSpec,
    hkl: Sequence[float] | np.ndarray | HklTable,
    cell: UnitCell,
    sg: SpaceGroup | str | None = None,
    *,
    strict_topas: bool = False,
    clamp_non_negative: bool = False,
) -> dict[str, np.ndarray]:
    """Evaluate named ``spherical_harmonics_hkl`` values across reflections for ``eval_state``."""
    target_sg: SpaceGroup | str = sg if sg is not None else spec.laue_key
    vals = spherical_harmonics_factor(
        hkl,
        cell,
        target_sg,
        spec.order,
        spec.coeffs,
        sh_alpha=spec.sh_alpha,
        unique_axis=spec.unique_axis,
        strict_topas=strict_topas,
        clamp_non_negative=clamp_non_negative,
    )
    return {spec.sh_name: np.atleast_1d(np.asarray(vals, dtype=np.float64))}


__all__ = [
    "SH_LAUE_CLASSES",
    "MarchDollaseDirection",
    "MarchDollaseSpec",
    "SphericalHarmonicsSpec",
    "evaluate_march_dollase_values",
    "evaluate_spherical_harmonics_values",
    "extract_march_dollase_from_ast",
    "extract_spherical_harmonics_from_ast",
    "march_dollase_factor",
    "resolve_sh_laue_class",
    "spherical_harmonics_basis",
    "spherical_harmonics_factor",
    "spherical_harmonics_terms",
    "str_hkl_angle_deg",
    "texture_index",
]
