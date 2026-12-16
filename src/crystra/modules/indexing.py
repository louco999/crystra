"""Powder diffraction peak search, Coelho reciprocal-space indexing, and `lp_search` (#15)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d, percentile_filter

from crystra.crystal.hkl import HklTable, UnitCell, generate_hkls
from crystra.crystal.symmetry import SpaceGroup
from crystra.data.registry import DataRegistry, get_default_registry
from crystra.inp.ast_nodes import (
    AstNode,
    DIsNode,
    HklIsNode,
    IndexingNode,
    InpDocument,
    ParamDef,
    RestraintNode,
    RigidNode,
)
from crystra.inp.expr import ExprEvalError, VarNode
from crystra.solver.problem import (
    IterationSnapshot,
    ParamResult,
    SolverConfig,
    SolverConfigError,
    SolverError,
    build_scoped_eval_context,
    compute_fit_stats,
)
from crystra.solver.runner import RefinementResult, SessionContext, emit_feature_warning, register_mode


class IndexingError(SolverError):
    """Domain, configuration, or validation error during indexing or `lp_search`."""


@dataclass(frozen=True)
class DetectedPeak:
    """Single peak detected in a 1D diffraction scan."""

    two_theta: float
    intensity: float
    d_spacing: float | None = None
    fwhm_est: float | None = None
    prominence: float = 0.0


@dataclass(frozen=True)
class IndexingSolution:
    """Single candidate unit-cell solution matching TOPAS `.ndx` structure."""

    rank: int
    space_group: str
    status: int
    uni: int
    volume: float
    gof: float
    zero: float | None
    a: float
    b: float
    c: float
    al: float
    be: float
    ga: float
    nc: int | None = None
    no: int | None = None
    axis_counts: tuple[int, ...] = ()
    reflection_rows: tuple[dict[str, Any], ...] = ()


@dataclass
class IndexingConfig:
    """Parsed indexing parameters and observed reflection list."""

    wavelength: float = 1.540596
    zero_error_active: bool = False
    max_zero_error: float = 0.5
    min_lp: float = 2.0
    max_lp: float = 40.0
    max_nc: int | None = None
    max_nc_on_no: float = 8.0
    max_solutions: int = 200
    max_th2_error: float = 0.05
    th2_resolution: float = 0.02
    try_space_groups: tuple[str, ...] = ()
    file_name_for_best_solutions: str | None = None
    seed: int = 12345
    obs_q: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    obs_th2: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    obs_d: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    obs_i: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    obs_good: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    input_solutions: list[dict[str, Any]] = field(default_factory=list)
    max_uni_fraction: float | None = None


@dataclass
class IndexingResult:
    """Complete indexing run result including formatted `.ndx` and `.det` outputs."""

    solutions: list[IndexingSolution]
    elapsed_seconds: float
    has_zero_error: bool
    wavelength: float
    n_observed: int
    ndx_text: str = ""
    det_text: str = ""
    ndx_path: Path | None = None
    det_path: Path | None = None
    messages: list[str] = field(default_factory=list)


@dataclass
class LpSearchResult:
    """Best unit-cell result discovered by `LpSearchEngine` for an `HklIsNode`."""

    best_cell: dict[str, float]
    best_volume: float
    best_r_wp: float
    best_zero_error: float | None = None
    candidates_tested: int = 0


# ---------------------------------------------------------------------------
# Space-Group Bravais / Extinction Group Tables (mirrors standard macros)
# ---------------------------------------------------------------------------

_BRAVAIS_MINIMAL_NUMS = frozenset({2, 3, 5, 16, 21, 22, 23, 75, 79, 143, 146, 195, 196, 197})

_UNIQUE_SGS_BY_FAMILY: dict[tuple[str, str], tuple[int, ...]] = {
    ("cubic", "F"): (228, 219, 203, 210, 196),
    ("cubic", "I"): (230, 220, 206, 214, 197),
    ("cubic", "P"): (222, 218, 201, 205, 212, 198, 195),
    ("trigonal", "R"): (161, 146),
    ("trigonal", "P"): (184, 159, 158, 169, 144, 173, 143),
    ("hexagonal", "P"): (184, 159, 158, 169, 144, 173, 143),
    ("tetragonal", "I"): (142, 110, 141, 109, 108, 88, 80, 79),
    ("tetragonal", "P"): (
        130, 126, 133, 103, 104, 106, 137, 138, 134, 125,
        114, 105, 102, 101, 100, 86, 85, 92, 94, 76, 77, 90, 75,
    ),
    ("orthorhombic", "F"): (70, 43, 22),
    ("orthorhombic", "I"): (73, 45, 46, 23),
    ("orthorhombic", "C"): (68, 37, 41, 36, 39, 20, 21),
    ("orthorhombic", "P"): (
        52, 56, 60, 61, 48, 54, 50, 33, 34, 32,
        30, 29, 27, 31, 26, 19, 18, 17, 16,
    ),
    ("monoclinic", "C"): (9, 5),
    ("monoclinic", "P"): (14, 7, 4, 3),
    ("triclinic", "P"): (2,),
}


def _format_sg_symbol(sg: SpaceGroup) -> str:
    sym = str(sg.hm_symbol or sg.canonical_symbol or f"SG{sg.number}").replace(" ", "").strip()
    if not sym:
        return "P1"
    return sym[0].upper() + sym[1:]


def _eval_scalar(
    raw: Any,
    doc: InpDocument,
    node: AstNode,
    reserved: Mapping[str, float] | None = None,
) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, ParamDef):
        if raw.expr is None:
            return float(raw.initial_value)
        id_values = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
        ctx = build_scoped_eval_context(
            doc,
            id_values,
            scope_node=raw.owner_node or node,
            reserved=dict(reserved) if reserved else None,
        )
        return float(raw.expr.eval_float(ctx))
    return None


def _indexing_nodes(doc: InpDocument) -> list[AstNode]:
    nodes: list[AstNode] = []
    idx_keys = (
        "index_d",
        "index_th2",
        "index_peaks",
        "index_x0",
        "index_x0_list",
        "try_space_groups",
        "try_space_groups_list",
        "index_lam",
        "index_zero_error",
        "indexing_solutions_input",
    )
    for n in doc.root.iter_subtree():
        if isinstance(n, IndexingNode) or n.node_type == "indexing":
            nodes.append(n)
        elif any(k in n.attrs for k in idx_keys) or any(
            k in n.node_params for k in ("index_lam", "index_zero_error", "index_x0")
        ):
            nodes.append(n)
    return nodes


def has_lp_search(doc: InpDocument) -> bool:
    """Return True if any `HklIsNode` has an enabled `lp_search` directive."""
    for node in doc.root.iter_subtree():
        if not isinstance(node, HklIsNode):
            continue
        raw = node.node_params.get("lp_search", node.attrs.get("lp_search"))
        if raw is None:
            continue
        if isinstance(raw, bool):
            if raw:
                return True
            continue
        val = _eval_scalar(raw, doc, node)
        if val is not None and val > 0.0:
            return True
    return False


# ---------------------------------------------------------------------------
# Peak Search Engine
# ---------------------------------------------------------------------------


class PeakSearchEngine:
    """Savitzky-Golay + robust MAD noise peak finder for 1D powder scans."""

    def search_peaks(
        self,
        x: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        wavelength: float | None = 1.540596,
        noise_multiplier: float = 4.0,
        min_prominence: float | None = None,
        min_distance_deg: float = 0.05,
        max_peaks: int = 100,
    ) -> list[DetectedPeak]:
        x_arr = np.asarray(x, dtype=np.float64).ravel()
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if x_arr.size != y_arr.size or x_arr.size < 3:
            return []

        finite_mask = np.isfinite(x_arr) & np.isfinite(y_arr)
        x_arr = x_arr[finite_mask]
        y_arr = y_arr[finite_mask]
        if x_arr.size < 3:
            return []

        if np.any(np.diff(x_arr) < 0.0):
            order = np.argsort(x_arr, kind="mergesort")
            x_arr = x_arr[order]
            y_arr = y_arr[order]

        y_span = float(np.ptp(y_arr))
        if not math.isfinite(y_span) or y_span <= 1e-12:
            return []

        n = int(x_arr.size)
        if n >= 7:
            kernel = np.array([-2.0, 3.0, 6.0, 7.0, 6.0, 3.0, -2.0], dtype=np.float64) / 21.0
            pad = 3
        elif n >= 5:
            kernel = np.array([-3.0, 12.0, 17.0, 12.0, -3.0], dtype=np.float64) / 35.0
            pad = 2
        else:
            kernel = np.array([1.0], dtype=np.float64)
            pad = 0

        if pad > 0:
            y_pad = np.pad(y_arr, pad, mode="edge")
            y_smooth = np.convolve(y_pad, kernel, mode="valid")
        else:
            y_smooth = y_arr.copy()

        # Robust rolling low-percentile baseline
        win = max(9, min(max(9, n // 10), 101))
        if win % 2 == 0:
            win += 1
        win = min(win, n if n % 2 == 1 else n - 1)
        if win >= 3:
            bkg = percentile_filter(y_smooth, percentile=15, size=win, mode="nearest")
            bkg = gaussian_filter1d(bkg, sigma=max(1.0, win / 6.0), mode="nearest")
            bkg = np.minimum(bkg, y_smooth)
        else:
            bkg = np.full_like(y_smooth, float(np.min(y_arr)))

        resid_hf = y_arr - y_smooth
        med_hf = float(np.median(resid_hf))
        sigma_noise = 1.4826 * float(np.median(np.abs(resid_hf - med_hf)))
        if not math.isfinite(sigma_noise) or sigma_noise <= 1e-12:
            net_all = np.maximum(0.0, y_smooth - bkg)
            med_net = float(np.median(net_all))
            sigma_noise = 1.4826 * float(np.median(np.abs(net_all - med_net)))

        eff_thresh = max(
            float(noise_multiplier) * max(sigma_noise, 0.0),
            float(min_prominence) if min_prominence is not None else 0.015 * y_span,
        )

        net_smooth = y_smooth - bkg
        net_raw = y_arr - bkg

        # Find local maxima on y_smooth
        cand_indices: list[int] = []
        i = 1
        while i < n - 1:
            if y_smooth[i] >= y_smooth[i - 1] and y_smooth[i] > y_smooth[i + 1]:
                cand_indices.append(i)
            elif y_smooth[i] > y_smooth[i - 1] and y_smooth[i] == y_smooth[i + 1]:
                j = i + 1
                while j < n - 1 and y_smooth[j] == y_smooth[i]:
                    j += 1
                if j < n and y_smooth[i] > y_smooth[j]:
                    cand_indices.append((i + j - 1) // 2)
                i = j
                continue
            i += 1

        if not cand_indices:
            return []

        dx_med = float(np.median(np.diff(x_arr)))
        dx_med = max(dx_med, 1e-6)
        prom_half_pts = max(3, int(round(1.5 / dx_med)))

        raw_peaks: list[DetectedPeak] = []
        for idx in cand_indices:
            height = float(max(net_smooth[idx], net_raw[idx]))
            if height < eff_thresh:
                continue

            lo_i = max(0, idx - prom_half_pts)
            hi_i = min(n, idx + prom_half_pts + 1)
            left_min = float(np.min(y_smooth[lo_i:idx])) if idx > lo_i else float(y_smooth[idx])
            right_min = float(np.min(y_smooth[idx + 1 : hi_i])) if idx + 1 < hi_i else float(y_smooth[idx])
            prominence = float(y_smooth[idx]) - max(left_min, right_min)
            if prominence < max(0.5 * eff_thresh, 1e-12):
                continue

            # 3-point parabolic refinement on y_raw if sharpest, else y_smooth
            y_ref = y_arr if (0 < idx < n - 1 and y_arr[idx] >= y_arr[idx - 1] and y_arr[idx] >= y_arr[idx + 1]) else y_smooth
            x_pk = float(x_arr[idx])
            y_pk = float(y_ref[idx])
            denom = float(y_ref[idx - 1] - 2.0 * y_ref[idx] + y_ref[idx + 1])
            if denom < -1e-12:
                delta = float(np.clip(0.5 * (y_ref[idx - 1] - y_ref[idx + 1]) / denom, -0.5, 0.5))
                step_l = float(x_arr[idx] - x_arr[idx - 1])
                step_r = float(x_arr[idx + 1] - x_arr[idx])
                step_local = step_r if delta >= 0.0 else step_l
                x_pk = float(x_arr[idx] + delta * step_local)
                y_pk = float(y_ref[idx] - 0.125 * ((y_ref[idx - 1] - y_ref[idx + 1]) ** 2) / denom)

            # Estimate FWHM at half-maximum above baseline
            half_level = float(bkg[idx]) + 0.5 * max(height, y_pk - float(bkg[idx]))
            l_pos = x_pk
            for li in range(idx - 1, max(-1, idx - prom_half_pts - 1), -1):
                if y_smooth[li] <= half_level:
                    dy = float(y_smooth[li + 1] - y_smooth[li])
                    frac = (half_level - float(y_smooth[li])) / dy if abs(dy) > 1e-12 else 0.0
                    l_pos = float(x_arr[li] + frac * (x_arr[li + 1] - x_arr[li]))
                    break
            r_pos = x_pk
            for ri in range(idx + 1, min(n, idx + prom_half_pts + 1)):
                if y_smooth[ri] <= half_level:
                    dy = float(y_smooth[ri - 1] - y_smooth[ri])
                    frac = (half_level - float(y_smooth[ri])) / dy if abs(dy) > 1e-12 else 0.0
                    r_pos = float(x_arr[ri] - frac * (x_arr[ri] - x_arr[ri - 1]))
                    break
            fwhm_est = max(dx_med, r_pos - l_pos) if r_pos > l_pos else None

            d_val: float | None = None
            if wavelength is not None and wavelength > 0.0 and 0.0 < x_pk < 180.0:
                s_th = math.sin(math.radians(0.5 * x_pk))
                if s_th > 1e-9:
                    d_val = float(wavelength / (2.0 * s_th))

            raw_peaks.append(
                DetectedPeak(
                    two_theta=float(x_pk),
                    intensity=float(max(0.0, y_pk - float(bkg[idx]))),
                    d_spacing=d_val,
                    fwhm_est=fwhm_est,
                    prominence=float(prominence),
                )
            )

        # Merge peaks closer than min_distance_deg keeping stronger prominence
        raw_peaks.sort(key=lambda p: p.prominence, reverse=True)
        merged: list[DetectedPeak] = []
        for pk in raw_peaks:
            if any(abs(pk.two_theta - kept.two_theta) < min_distance_deg for kept in merged):
                continue
            merged.append(pk)
            if len(merged) >= max_peaks:
                break

        merged.sort(key=lambda p: p.two_theta)
        return merged


# ---------------------------------------------------------------------------
# Reciprocal Metric, Lattice Reduction & Systematic Absence Helpers
# ---------------------------------------------------------------------------


def _niggli_reduce_g(G: np.ndarray, *, max_iter: int = 80) -> np.ndarray:
    """Apply 3D Gauss/Niggli reduction to direct metric tensor G = B^T B, preserving det(G)."""
    # Extract upper-triangular Cholesky basis B such that G = B.T @ B
    eigvals = np.linalg.eigvalsh(0.5 * (G + G.T))
    if np.min(eigvals) <= 1e-12:
        return G
    try:
        B = np.linalg.cholesky(0.5 * (G + G.T)).T  # columns are v0, v1, v2
    except np.linalg.LinAlgError:
        return G

    V = B.copy()  # shape (3, 3), columns are lattice vectors
    for _ in range(max_iter):
        norms = np.sum(V * V, axis=0)
        order = np.argsort(norms)
        V = V[:, order]

        changed = False
        for i in range(3):
            for j in range(i + 1, 3):
                vi = V[:, i]
                vj = V[:, j]
                ni = float(np.dot(vi, vi))
                if ni <= 1e-14:
                    continue
                mu = round(float(np.dot(vi, vj)) / ni)
                if mu != 0:
                    V[:, j] = vj - mu * vi
                    changed = True
        # Also test +/- combinations of (v0, v1) against v2
        v0, v1, v2 = V[:, 0], V[:, 1], V[:, 2]
        n2_cur = float(np.dot(v2, v2))
        best_v2 = v2
        for s0 in (-1, 0, 1):
            for s1 in (-1, 0, 1):
                if s0 == 0 and s1 == 0:
                    continue
                cand = v2 + s0 * v0 + s1 * v1
                nc = float(np.dot(cand, cand))
                if nc < n2_cur - 1e-10:
                    n2_cur = nc
                    best_v2 = cand
                    changed = True
        V[:, 2] = best_v2
        if not changed:
            break

    norms = np.sum(V * V, axis=0)
    V = V[:, np.argsort(norms)]
    # Canonical sign choice: make dot products all <= 0 (obtuse) or all >= 0 (acute) where possible
    G_red = V.T @ V
    d12 = float(G_red[1, 2])
    d02 = float(G_red[0, 2])
    d01 = float(G_red[0, 1])
    # Flip signs to prefer obtuse (angles >= 90) or acute (all <= 90) cleanly
    if d12 * d02 * d01 > 0.0:
        # Can make all three positive (acute)
        if d12 < 0.0:
            V[:, 1] = -V[:, 1]
            V[:, 2] = -V[:, 2]
        G_red = V.T @ V
        if G_red[0, 1] < 0.0:
            V[:, 0] = -V[:, 0]
    else:
        # Prefer all three <= 0 (all angles >= 90, standard Type II Niggli)
        signs = [1.0, 1.0, 1.0]
        best_neg = -1
        best_V = V
        for s0 in (-1.0, 1.0):
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    Vt = V * np.array([s0, s1, s2])[None, :]
                    Gt = Vt.T @ Vt
                    n_nonpos = int(Gt[0, 1] <= 1e-10) + int(Gt[0, 2] <= 1e-10) + int(Gt[1, 2] <= 1e-10)
                    if n_nonpos > best_neg:
                        best_neg = n_nonpos
                        best_V = Vt
        V = best_V
    return 0.5 * (V.T @ V + (V.T @ V).T)


def _cell_from_g_star(G_star: np.ndarray) -> tuple[float, float, float, float, float, float, float] | None:
    """Convert positive-definite 3x3 G* to (a, b, c, al, be, ga, vol)."""
    Gs = 0.5 * (G_star + G_star.T)
    try:
        eigs = np.linalg.eigvalsh(Gs)
        if not np.all(np.isfinite(eigs)) or np.min(eigs) <= 1e-12:
            return None
        G = np.linalg.inv(Gs)
    except np.linalg.LinAlgError:
        return None
    G = 0.5 * (G + G.T)
    a2, b2, c2 = float(G[0, 0]), float(G[1, 1]), float(G[2, 2])
    if a2 <= 1e-12 or b2 <= 1e-12 or c2 <= 1e-12:
        return None
    a, b, c = math.sqrt(a2), math.sqrt(b2), math.sqrt(c2)
    cal = max(-0.99999, min(0.99999, float(G[1, 2]) / (b * c)))
    cbe = max(-0.99999, min(0.99999, float(G[0, 2]) / (a * c)))
    cga = max(-0.99999, min(0.99999, float(G[0, 1]) / (a * b)))
    al = math.degrees(math.acos(cal))
    be = math.degrees(math.acos(cbe))
    ga = math.degrees(math.acos(cga))
    det_g = float(np.linalg.det(G))
    if det_g <= 1e-14 or not all(math.isfinite(x) for x in (a, b, c, al, be, ga)):
        return None
    return (a, b, c, al, be, ga, math.sqrt(det_g))


def _param_kind_for_sg(sg: SpaceGroup) -> str:
    cs = sg.crystal_system.lower()
    if cs == "cubic":
        return "cubic"
    if cs == "tetragonal":
        return "tetragonal"
    if cs in ("hexagonal", "trigonal"):
        return "rhombohedral" if sg.rhombohedral_hexagonal == "r" else "hexagonal"
    if cs == "orthorhombic":
        return "orthorhombic"
    if cs == "monoclinic":
        ua = (sg.unique_axis or "y").lower()
        return f"monoclinic_{ua}"
    return "triclinic"


def _p_to_g_star(p: np.ndarray, kind: str) -> np.ndarray:
    if kind == "cubic":
        a = float(p[0])
        return np.diag([a, a, a])
    if kind == "tetragonal":
        a, c = float(p[0]), float(p[1])
        return np.diag([a, a, c])
    if kind == "hexagonal":
        a, c = float(p[0]), float(p[1])
        return np.array(
            [
                [a, 0.5 * a, 0.0],
                [0.5 * a, a, 0.0],
                [0.0, 0.0, c],
            ],
            dtype=np.float64,
        )
    if kind == "rhombohedral":
        a, d = float(p[0]), float(p[1])
        hd = 0.5 * d
        return np.array(
            [
                [a, hd, hd],
                [hd, a, hd],
                [hd, hd, a],
            ],
            dtype=np.float64,
        )
    if kind == "orthorhombic":
        return np.diag([float(p[0]), float(p[1]), float(p[2])])
    if kind == "monoclinic_y":
        a, b, c, e = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        return np.array(
            [
                [a, 0.0, 0.5 * e],
                [0.0, b, 0.0],
                [0.5 * e, 0.0, c],
            ],
            dtype=np.float64,
        )
    if kind == "monoclinic_z":
        a, b, c, f = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        return np.array(
            [
                [a, 0.5 * f, 0.0],
                [0.5 * f, b, 0.0],
                [0.0, 0.0, c],
            ],
            dtype=np.float64,
        )
    if kind == "monoclinic_x":
        a, b, c, d = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        return np.array(
            [
                [a, 0.0, 0.0],
                [0.0, b, 0.5 * d],
                [0.0, 0.5 * d, c],
            ],
            dtype=np.float64,
        )
    a, b, c, d, e, f = [float(v) for v in p[:6]]
    return np.array(
        [
            [a, 0.5 * f, 0.5 * e],
            [0.5 * f, b, 0.5 * d],
            [0.5 * e, 0.5 * d, c],
        ],
        dtype=np.float64,
    )


def _g_star_to_p(Gs: np.ndarray, kind: str) -> np.ndarray:
    if kind == "cubic":
        return np.array([float(Gs[0, 0])], dtype=np.float64)
    if kind in ("tetragonal", "hexagonal"):
        return np.array([float(Gs[0, 0]), float(Gs[2, 2])], dtype=np.float64)
    if kind == "rhombohedral":
        return np.array([float(Gs[0, 0]), 2.0 * float(Gs[1, 2])], dtype=np.float64)
    if kind == "orthorhombic":
        return np.array([float(Gs[0, 0]), float(Gs[1, 1]), float(Gs[2, 2])], dtype=np.float64)
    if kind == "monoclinic_y":
        return np.array([float(Gs[0, 0]), float(Gs[1, 1]), float(Gs[2, 2]), 2.0 * float(Gs[0, 2])], dtype=np.float64)
    if kind == "monoclinic_z":
        return np.array([float(Gs[0, 0]), float(Gs[1, 1]), float(Gs[2, 2]), 2.0 * float(Gs[0, 1])], dtype=np.float64)
    if kind == "monoclinic_x":
        return np.array([float(Gs[0, 0]), float(Gs[1, 1]), float(Gs[2, 2]), 2.0 * float(Gs[1, 2])], dtype=np.float64)
    return np.array(
        [
            float(Gs[0, 0]),
            float(Gs[1, 1]),
            float(Gs[2, 2]),
            2.0 * float(Gs[1, 2]),
            2.0 * float(Gs[0, 2]),
            2.0 * float(Gs[0, 1]),
        ],
        dtype=np.float64,
    )


def _hkl_design_matrix(H: np.ndarray, kind: str) -> np.ndarray:
    """Return M such that Q = M @ p for `(N, 3)` integer array H."""
    h = H[:, 0].astype(np.float64)
    k = H[:, 1].astype(np.float64)
    l = H[:, 2].astype(np.float64)
    if kind == "cubic":
        return (h * h + k * k + l * l)[:, None]
    if kind == "tetragonal":
        return np.column_stack([h * h + k * k, l * l])
    if kind == "hexagonal":
        return np.column_stack([h * h + h * k + k * k, l * l])
    if kind == "rhombohedral":
        return np.column_stack([h * h + k * k + l * l, k * l + h * l + h * k])
    if kind == "orthorhombic":
        return np.column_stack([h * h, k * k, l * l])
    if kind == "monoclinic_y":
        return np.column_stack([h * h, k * k, l * l, h * l])
    if kind == "monoclinic_z":
        return np.column_stack([h * h, k * k, l * l, h * k])
    if kind == "monoclinic_x":
        return np.column_stack([h * h, k * k, l * l, k * l])
    return np.column_stack([h * h, k * k, l * l, k * l, h * l, h * k])


def _allowed_hkl_mask(H: np.ndarray, sg: SpaceGroup) -> np.ndarray:
    """Vectorized systematic absence filter for `(N, 3)` HKL matrix."""
    n = H.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    keep = np.ones(n, dtype=bool)
    cvecs = sg.centering_vectors
    if cvecs.shape[0] > 1:
        for cv in cvecs[1:]:
            c12 = np.rint(cv * 12.0).astype(np.int64)
            dot12 = (H[:, 0] * int(c12[0]) + H[:, 1] * int(c12[1]) + H[:, 2] * int(c12[2])) % 12
            keep &= dot12 == 0
    for op in sg.ops:
        t12 = op.t_twelfths
        if t12 is not None and t12 == (0, 0, 0):
            continue
        if t12 is None and np.all(np.abs(op.t) < 1e-9):
            continue
        fixed = np.all((H @ op.R) == H, axis=1)
        if not np.any(fixed):
            continue
        if t12 is not None:
            dot12 = (
                H[fixed, 0] * int(t12[0])
                + H[fixed, 1] * int(t12[1])
                + H[fixed, 2] * int(t12[2])
            ) % 12
            bad = dot12 != 0
        else:
            dot = H[fixed] @ op.t
            bad = np.abs(dot - np.rint(dot)) > 1e-6
        if np.any(bad):
            keep[np.flatnonzero(fixed)[bad]] = False
    return keep


def _build_low_order_hkl_pool(sg: SpaceGroup, kind: str, max_idx: int = 3) -> np.ndarray:
    """Build symmetry-allowed unique low-index (h, k, l) pool for trial basis generation."""
    rng = np.arange(-max_idx, max_idx + 1, dtype=np.int64)
    hh, kk, ll = np.meshgrid(rng, rng, rng, indexing="ij")
    H = np.column_stack([hh.ravel(), kk.ravel(), ll.ravel()])
    # Half-sphere canonical hemisphere (avoid duplicate Friedel mates)
    nonneg = (H[:, 0] > 0) | ((H[:, 0] == 0) & (H[:, 1] > 0)) | ((H[:, 0] == 0) & (H[:, 1] == 0) & (H[:, 2] > 0))
    if kind in ("cubic", "tetragonal", "orthorhombic"):
        nonneg = (H[:, 0] >= 0) & (H[:, 1] >= 0) & (H[:, 2] >= 0) & (np.sum(H, axis=1) > 0)
    elif kind == "hexagonal":
        nonneg = (H[:, 0] >= 0) & (H[:, 1] >= 0) & (H[:, 2] >= 0) & (np.sum(H, axis=1) > 0)
    elif kind == "monoclinic_y":
        nonneg = (H[:, 1] >= 0) & ((H[:, 0] > 0) | ((H[:, 0] == 0) & (H[:, 2] > 0)) | ((H[:, 0] == 0) & (H[:, 2] == 0) & (H[:, 1] > 0)))
    H = H[nonneg]
    H = H[_allowed_hkl_mask(H, sg)]
    # Sort by L1/L2 norm ascending so lowest-order reflections come first
    order = np.argsort(np.sum(H * H, axis=1), kind="mergesort")
    H = H[order]
    # Deduplicate rows that produce identical design-matrix row (e.g. (1,0,0) vs (0,1,0) in cubic/tetragonal)
    M = _hkl_design_matrix(H, kind)
    seen: set[tuple[int, ...]] = set()
    uniq_idx: list[int] = []
    for i in range(H.shape[0]):
        key = tuple(int(round(v)) for v in M[i])
        if key not in seen:
            seen.add(key)
            uniq_idx.append(i)
    return H[uniq_idx]


def _cell_in_bounds(
    cell_tuple: tuple[float, float, float, float, float, float, float] | None,
    min_lp: float,
    max_lp: float,
    *,
    min_angle: float = 40.0,
    max_angle: float = 140.0,
) -> bool:
    if cell_tuple is None:
        return False
    a, b, c, al, be, ga, vol = cell_tuple
    if not (min_lp <= a <= max_lp and min_lp <= b <= max_lp and min_lp <= c <= max_lp):
        return False
    if not (min_angle <= al <= max_angle and min_angle <= be <= max_angle and min_angle <= ga <= max_angle):
        return False
    if vol < max(1.0, 0.25 * (min_lp**3)):
        return False
    return True


def _standardize_solution_cell(Gs: np.ndarray, sg: SpaceGroup, kind: str) -> tuple[np.ndarray, tuple[float, float, float, float, float, float, float] | None]:
    """Canonicalize reduced cell for triclinic/monoclinic without breaking symmetry."""
    if kind == "triclinic":
        ct = _cell_from_g_star(Gs)
        if ct is None:
            return Gs, None
        G_raw = np.linalg.inv(0.5 * (Gs + Gs.T))
        G_red = _niggli_reduce_g(G_raw)
        try:
            Gs_red = np.linalg.inv(G_red)
            Gs_red = 0.5 * (Gs_red + Gs_red.T)
        except np.linalg.LinAlgError:
            return Gs, ct
        ct_red = _cell_from_g_star(Gs_red)
        return (Gs_red, ct_red) if ct_red is not None else (Gs, ct)

    if kind in ("monoclinic_x", "monoclinic_y", "monoclinic_z"):
        Gs = _p_to_g_star(_g_star_to_p(Gs, kind), kind)
        ct = _cell_from_g_star(Gs)
        if ct is None:
            return Gs, None
        # Unique axis index (0=x, 1=y, 2=z) and complementary plane axes (i1, i2)
        if kind == "monoclinic_y":
            u_ax, i1, i2, ang_idx = 1, 0, 2, 4
        elif kind == "monoclinic_z":
            u_ax, i1, i2, ang_idx = 2, 0, 1, 5
        else:
            u_ax, i1, i2, ang_idx = 0, 1, 2, 3
        ang_val = ct[ang_idx]
        g1 = any(abs(float(op.t[i1]) - round(float(op.t[i1]))) > 1e-4 for op in sg.ops)
        g2 = any(abs(float(op.t[i2]) - round(float(op.t[i2]))) > 1e-4 for op in sg.ops)
        if sg.centering == "P" and not g1 and not g2:
            G = np.linalg.inv(Gs)
            try:
                V2 = np.linalg.cholesky(np.array([[G[i1, i1], G[i1, i2]], [G[i1, i2], G[i2, i2]]])).T
            except np.linalg.LinAlgError:
                return Gs, ct
            for _ in range(20):
                if float(np.dot(V2[:, 0], V2[:, 0])) > float(np.dot(V2[:, 1], V2[:, 1])):
                    V2 = V2[:, [1, 0]]
                n0 = float(np.dot(V2[:, 0], V2[:, 0]))
                if n0 <= 1e-14:
                    break
                mu = round(float(np.dot(V2[:, 0], V2[:, 1])) / n0)
                if mu == 0:
                    break
                V2[:, 1] -= mu * V2[:, 0]
            if float(np.dot(V2[:, 0], V2[:, 1])) > 0.0:
                V2[:, 1] = -V2[:, 1]
            G2 = V2.T @ V2
            G_new = np.zeros((3, 3), dtype=np.float64)
            G_new[u_ax, u_ax] = G[u_ax, u_ax]
            G_new[i1, i1] = G2[0, 0]
            G_new[i2, i2] = G2[1, 1]
            G_new[i1, i2] = G_new[i2, i1] = G2[0, 1]
            try:
                Gs_new = 0.5 * (np.linalg.inv(G_new) + np.linalg.inv(G_new).T)
                ct_new = _cell_from_g_star(Gs_new)
                if ct_new is not None and 89.9 <= ct_new[ang_idx] <= 135.0:
                    return Gs_new, ct_new
            except np.linalg.LinAlgError:
                pass
        elif sg.centering == "P" and (g1 != g2):
            i_fix, i_free = (i1, i2) if g1 else (i2, i1)
            try:
                G = np.linalg.inv(Gs)
                g_fix = float(G[i_fix, i_fix])
                if g_fix > 1e-12:
                    mu = round(float(G[i_fix, i_free]) / g_fix)
                    g_ff_new = float(G[i_free, i_free]) - 2.0 * mu * float(G[i_fix, i_free]) + (mu * mu) * g_fix
                    g_xf_new = float(G[i_fix, i_free]) - mu * g_fix
                    if g_xf_new > 0.0:
                        g_xf_new = -g_xf_new
                    if g_ff_new > 1e-12:
                        G_new = G.copy()
                        G_new[i_free, i_free] = g_ff_new
                        G_new[i_fix, i_free] = G_new[i_free, i_fix] = g_xf_new
                        Gs_new = 0.5 * (np.linalg.inv(G_new) + np.linalg.inv(G_new).T)
                        ct_new = _cell_from_g_star(Gs_new)
                        if ct_new is not None and 89.9 <= ct_new[ang_idx] <= 135.0:
                            return Gs_new, ct_new
            except np.linalg.LinAlgError:
                pass
        if ang_val < 90.0:
            p = _g_star_to_p(Gs, kind)
            p[3] = -p[3]
            Gs_new = _p_to_g_star(p, kind)
            ct_new = _cell_from_g_star(Gs_new)
            if ct_new is not None:
                return Gs_new, ct_new
        elif sg.centering != "P":
            cvecs = sg.centering_vectors
            c1_zero = bool(np.allclose(cvecs[:, i1], 0.0))
            c2_zero = bool(np.allclose(cvecs[:, i2], 0.0))
            if c1_zero != c2_zero:
                i_fix, i_free = (i2, i1) if c1_zero else (i1, i2)
                try:
                    G = np.linalg.inv(Gs)
                    g_fix = float(G[i_fix, i_fix])
                    if g_fix > 1e-12:
                        mu = round(float(G[i_fix, i_free]) / g_fix)
                        g_ff_new = float(G[i_free, i_free]) - 2.0 * mu * float(G[i_fix, i_free]) + (mu * mu) * g_fix
                        g_xf_new = float(G[i_fix, i_free]) - mu * g_fix
                        if g_xf_new > 0.0:
                            g_xf_new = -g_xf_new
                        if g_ff_new > 1e-12:
                            G_new = G.copy()
                            G_new[i_free, i_free] = g_ff_new
                            G_new[i_fix, i_free] = G_new[i_free, i_fix] = g_xf_new
                            Gs_new = 0.5 * (np.linalg.inv(G_new) + np.linalg.inv(G_new).T)
                            ct_new = _cell_from_g_star(Gs_new)
                            if ct_new is not None and 89.9 <= ct_new[ang_idx] <= 135.0:
                                return Gs_new, ct_new
                except np.linalg.LinAlgError:
                    pass
        return Gs, ct

    return Gs, _cell_from_g_star(Gs)


_INDEX2_DIRECT_SUBCELL_MATS: tuple[np.ndarray, ...] = (
    np.array([[0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.5]], dtype=np.float64),
    np.array([[0.5, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.5, 1.0]], dtype=np.float64),
    np.array([[0.5, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, 0.0, 1.0]], dtype=np.float64),
)


def _generate_index2_subcell_p(Gs: np.ndarray, sg: SpaceGroup, kind: str) -> list[np.ndarray]:
    """Generate symmetry-compatible index-2 primitive subcell `p` vectors from metric `Gs`."""
    try:
        G = np.linalg.inv(0.5 * (Gs + Gs.T))
    except np.linalg.LinAlgError:
        return []
    out: list[np.ndarray] = []
    for idx_m, U in enumerate(_INDEX2_DIRECT_SUBCELL_MATS):
        if kind == "orthorhombic" and idx_m >= 3:
            continue
        if kind == "monoclinic_y" and idx_m not in (0, 1, 2, 4):
            continue
        if kind == "monoclinic_z" and idx_m not in (0, 1, 2, 3):
            continue
        if kind == "monoclinic_x" and idx_m not in (0, 1, 2, 5):
            continue
        if kind not in ("triclinic", "orthorhombic", "monoclinic_x", "monoclinic_y", "monoclinic_z"):
            continue
        if sg.centering != "P" and idx_m >= 3:
            continue
        G_sub = U.T @ G @ U
        if kind == "triclinic":
            G_sub = _niggli_reduce_g(G_sub)
        try:
            Gs_sub = 0.5 * (np.linalg.inv(G_sub) + np.linalg.inv(G_sub).T)
        except np.linalg.LinAlgError:
            continue
        out.append(_g_star_to_p(Gs_sub, kind))
    return out


_INDEX2_DIRECT_SUPERCELL_MATS: tuple[np.ndarray, ...] = (
    np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.float64),
    np.array([[1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, -1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 1.0, -1.0]], dtype=np.float64),
    np.array([[2.0, 1.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
)


def _generate_index2_supercell_p(Gs: np.ndarray, sg: SpaceGroup, kind: str) -> list[np.ndarray]:
    """Generate symmetry-compatible index-2 primitive supercell `p` vectors from metric `Gs`."""
    if sg.centering != "P":
        return []
    try:
        G = np.linalg.inv(0.5 * (Gs + Gs.T))
    except np.linalg.LinAlgError:
        return []
    out: list[np.ndarray] = []
    for idx_m, U in enumerate(_INDEX2_DIRECT_SUPERCELL_MATS):
        if kind == "orthorhombic" and idx_m >= 3:
            continue
        if kind == "monoclinic_y" and idx_m not in (0, 1, 2, 4):
            continue
        if kind == "monoclinic_z" and idx_m not in (0, 1, 2, 3):
            continue
        if kind == "monoclinic_x" and idx_m not in (0, 1, 2, 5):
            continue
        if kind not in ("triclinic", "orthorhombic", "monoclinic_x", "monoclinic_y", "monoclinic_z"):
            continue
        G_sup = U.T @ G @ U
        if kind == "triclinic":
            G_sup = _niggli_reduce_g(G_sup)
        try:
            Gs_sup = 0.5 * (np.linalg.inv(G_sup) + np.linalg.inv(G_sup).T)
        except np.linalg.LinAlgError:
            continue
        out.append(_g_star_to_p(Gs_sup, kind))
    return out


# ---------------------------------------------------------------------------
# Indexing Engine
# ---------------------------------------------------------------------------


class IndexingEngine:
    """Coelho (2003) reciprocal-space Monte-Carlo / SVD / LS indexing engine."""

    def __init__(self, data_reg: DataRegistry | None = None) -> None:
        self.data_reg = data_reg or get_default_registry()

    def parse_config(
        self,
        doc: InpDocument,
        *,
        config: SolverConfig | None = None,
    ) -> IndexingConfig:
        nodes = _indexing_nodes(doc)
        if not nodes:
            nodes = [doc.root]
        else:
            if doc.root not in nodes:
                nodes = [doc.root, *nodes]

        lam = 1.540596
        for n in nodes:
            raw_lam = n.node_params.get("index_lam", n.attrs.get("index_lam"))
            if raw_lam is not None:
                v = _eval_scalar(raw_lam, doc, n)
                if v is not None:
                    lam = float(v)
                    break

        res_env = {"index_lam": lam}

        zero_active = False
        max_ze = 0.5
        min_lp = 2.0
        max_lp_user: float | None = None
        max_nc: int | None = None
        max_nc_on_no = 8.0
        max_solutions = 200
        max_th2_error = 0.05
        th2_res = 0.02
        best_file: str | None = None
        try_sgs: list[str] = []
        input_sols: list[dict[str, Any]] = []

        d_list: list[float] = []
        th2_list: list[float] = []
        i_list: list[float] = []
        good_list: list[bool] = []

        for n in nodes:
            if bool(n.attrs.get("index_zero_error")) or "index_zero_error" in n.node_params:
                zero_active = True
            v = _eval_scalar(n.node_params.get("index_max_zero_error", n.attrs.get("index_max_zero_error")), doc, n, res_env)
            if v is not None:
                max_ze = float(v)
            v = _eval_scalar(n.node_params.get("index_min_lp", n.attrs.get("index_min_lp")), doc, n, res_env)
            if v is not None:
                min_lp = float(v)
            v = _eval_scalar(n.node_params.get("index_max_lp", n.attrs.get("index_max_lp")), doc, n, res_env)
            if v is not None:
                max_lp_user = float(v)
            v = _eval_scalar(n.node_params.get("index_max_Nc", n.attrs.get("index_max_Nc")), doc, n, res_env)
            if v is not None:
                max_nc = int(round(v))
            v = _eval_scalar(n.node_params.get("index_max_Nc_on_No", n.attrs.get("index_max_Nc_on_No")), doc, n, res_env)
            if v is not None:
                max_nc_on_no = float(v)
            v = _eval_scalar(n.node_params.get("index_max_number_of_solutions", n.attrs.get("index_max_number_of_solutions")), doc, n, res_env)
            if v is not None:
                max_solutions = max(1, int(round(v)))
            v = _eval_scalar(n.node_params.get("index_max_th2_error", n.attrs.get("index_max_th2_error")), doc, n, res_env)
            if v is not None:
                max_th2_error = float(v)
            v = _eval_scalar(n.node_params.get("index_th2_resolution", n.attrs.get("index_th2_resolution")), doc, n, res_env)
            if v is not None:
                th2_res = float(v)
            if n.attrs.get("file_name_for_best_solutions"):
                best_file = str(n.attrs["file_name_for_best_solutions"]).strip()

            sg_list_raw = n.attrs.get("try_space_groups_list")
            if isinstance(sg_list_raw, list) and sg_list_raw:
                for item in sg_list_raw:
                    try_sgs.extend(str(item).split())
            elif "try_space_groups" in n.attrs:
                try_sgs.extend(str(n.attrs["try_space_groups"]).split())

            if isinstance(n.attrs.get("indexing_solutions_input"), list):
                input_sols.extend(n.attrs["indexing_solutions_input"])

            for row in n.attrs.get("index_d", []) or []:
                if isinstance(row, Mapping) and "index_d" in row:
                    dv = float(row["index_d"])
                    d_list.append(dv)
                    s = min(0.999999, lam / (2.0 * dv)) if dv > 0 else 0.5
                    th2_list.append(2.0 * math.degrees(math.asin(s)))
                    i_list.append(float(row.get("index_I", 100.0)))
                    good_list.append(bool(row.get("good", False)))

            for row in n.attrs.get("index_th2", []) or []:
                if isinstance(row, Mapping) and "index_th2" in row:
                    tv = float(row["index_th2"])
                    th2_list.append(tv)
                    s = math.sin(math.radians(0.5 * tv))
                    d_list.append(lam / (2.0 * max(s, 1e-9)))
                    i_list.append(float(row.get("index_I", 100.0)))
                    good_list.append(bool(row.get("good", False)))

            for row in n.attrs.get("index_peaks", []) or []:
                if isinstance(row, Mapping):
                    if "index_d" in row:
                        dv = float(row["index_d"])
                        d_list.append(dv)
                        s = min(0.999999, lam / (2.0 * dv)) if dv > 0 else 0.5
                        th2_list.append(2.0 * math.degrees(math.asin(s)))
                        i_list.append(float(row.get("index_I", 100.0)))
                        good_list.append(bool(row.get("good", False)))
                    elif "index_th2" in row:
                        tv = float(row["index_th2"])
                        th2_list.append(tv)
                        s = math.sin(math.radians(0.5 * tv))
                        d_list.append(lam / (2.0 * max(s, 1e-9)))
                        i_list.append(float(row.get("index_I", 100.0)))
                        good_list.append(bool(row.get("good", False)))

            x0_items = n.attrs.get("index_x0_list")
            if not x0_items and "index_x0" in n.attrs:
                x0_items = [n.attrs["index_x0"]]
            for x0_raw in x0_items or ():
                qv = _eval_scalar(x0_raw, doc, n, res_env)
                if qv is not None and qv > 0.0:
                    dv = 1.0 / math.sqrt(qv)
                    d_list.append(dv)
                    s = min(0.999999, lam / (2.0 * dv))
                    th2_list.append(2.0 * math.degrees(math.asin(s)))
                    i_list.append(100.0)
                    good_list.append(False)

        if d_list:
            d_arr = np.asarray(d_list, dtype=np.float64)
            th2_arr = np.asarray(th2_list, dtype=np.float64)
            i_arr = np.asarray(i_list, dtype=np.float64)
            g_arr = np.asarray(good_list, dtype=bool)
            q_arr = 1.0 / np.maximum(d_arr * d_arr, 1e-12)
            order = np.argsort(q_arr, kind="mergesort")
            q_arr = q_arr[order]
            th2_arr = th2_arr[order]
            d_arr = d_arr[order]
            i_arr = i_arr[order]
            g_arr = g_arr[order]
            max_d = float(np.max(d_arr))
        else:
            q_arr = np.zeros(0, dtype=np.float64)
            th2_arr = np.zeros(0, dtype=np.float64)
            d_arr = np.zeros(0, dtype=np.float64)
            i_arr = np.zeros(0, dtype=np.float64)
            g_arr = np.zeros(0, dtype=bool)
            max_d = 10.0

        max_lp = max_lp_user if max_lp_user is not None else max(40.0, 4.0 * max_d)
        run_idx = int(getattr(doc, "_run_idx", 0) or 0)
        seed_val = int(config.seed) if (config is not None and config.seed is not None) else (12345 + run_idx)

        return IndexingConfig(
            wavelength=lam,
            zero_error_active=zero_active,
            max_zero_error=max_ze,
            min_lp=min_lp,
            max_lp=max_lp,
            max_nc=max_nc,
            max_nc_on_no=max_nc_on_no,
            max_solutions=max_solutions,
            max_th2_error=max(1e-4, max_th2_error),
            th2_resolution=max(1e-4, th2_res),
            try_space_groups=tuple(try_sgs),
            file_name_for_best_solutions=best_file,
            seed=seed_val,
            obs_q=q_arr,
            obs_th2=th2_arr,
            obs_d=d_arr,
            obs_i=i_arr,
            obs_good=g_arr,
            input_solutions=input_sols,
        )

    @staticmethod
    def _fast_hkl_candidates(
        sg: SpaceGroup,
        Gs: np.ndarray,
        ct: tuple[float, float, float, float, float, float, float],
        q_max_cut: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast vectorized hemisphere HKL enumeration + absence check returning `(H, d_spacing)`."""
        a, b, c, al, be, ga, _vol = ct
        min_ang = min(al, be, ga, 180.0 - al, 180.0 - be, 180.0 - ga)
        sin_min = max(0.35, math.sin(math.radians(min_ang)))
        sqrt_q = math.sqrt(max(q_max_cut, 1e-8))
        h_lim = min(30, max(1, int(math.floor(a * sqrt_q / sin_min)) + 1))
        k_lim = min(30, max(1, int(math.floor(b * sqrt_q / sin_min)) + 1))
        l_lim = min(30, max(1, int(math.floor(c * sqrt_q / sin_min)) + 1))
        ha = np.arange(-h_lim, h_lim + 1, dtype=np.int64)
        ka = np.arange(-k_lim, k_lim + 1, dtype=np.int64)
        la = np.arange(-l_lim, l_lim + 1, dtype=np.int64)
        hh, kk, ll = np.meshgrid(ha, ka, la, indexing="ij")
        H = np.column_stack([hh.ravel(), kk.ravel(), ll.ravel()])
        hemi = (H[:, 0] > 0) | ((H[:, 0] == 0) & (H[:, 1] > 0)) | ((H[:, 0] == 0) & (H[:, 1] == 0) & (H[:, 2] > 0))
        H = H[hemi]
        Hf = H.astype(np.float64)
        q = np.einsum("ni,ij,nj->n", Hf, Gs, Hf)
        keep_q = (q > 1e-12) & (q <= q_max_cut)
        H = H[keep_q]
        q = q[keep_q]
        if H.shape[0] == 0:
            return H, np.zeros(0, dtype=np.float64)
        keep_sg = _allowed_hkl_mask(H, sg)
        H = H[keep_sg]
        q = q[keep_sg]
        return H, 1.0 / np.sqrt(q)

    def _refine_candidate_svd(
        self,
        p_init: np.ndarray,
        z0_init: float,
        sg: SpaceGroup,
        kind: str,
        cfg: IndexingConfig,
        *,
        hkl_pool: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, tuple[float, float, float, float, float, float, float], np.ndarray, np.ndarray, int, float] | None:
        """Iteratively match observed lines and refine reciprocal parameters + zero shift via SVD."""
        p = p_init.astype(np.float64).copy()
        z0 = float(z0_init) if cfg.zero_error_active else 0.0
        lam = cfg.wavelength
        obs_th2 = cfg.obs_th2
        n_obs = obs_th2.size
        q_max_obs = (2.0 * math.sin(math.radians(min(89.5, 0.5 * (float(np.max(obs_th2)) + cfg.max_zero_error + 1.0)))) / lam) ** 2

        med_gap = float(np.median(np.diff(np.sort(obs_th2)))) if n_obs >= 3 else 1.0
        if med_gap < 0.6:
            c0 = min(0.35, max(cfg.max_th2_error * 2.5, 0.8 * med_gap))
            c1 = max(cfg.max_th2_error * 1.6, 0.65 * c0)
            c2 = max(cfg.max_th2_error * 1.3, 0.65 * c1)
            tol_schedule = (c0, c1, c2, cfg.max_th2_error * 1.15, cfg.max_th2_error)
        else:
            tol_schedule = (
                max(0.35, 6.0 * cfg.max_th2_error),
                max(0.18, 3.0 * cfg.max_th2_error),
                max(0.09, 1.5 * cfg.max_th2_error),
                cfg.max_th2_error * 1.15,
                cfg.max_th2_error,
            )

        for pass_i, win in enumerate(tol_schedule):
            n_sub_irls = 2 if win <= 1.15 * cfg.max_th2_error else 1
            for _sub_it in range(n_sub_irls):
                Gs = _p_to_g_star(p, kind)
                ct = _cell_from_g_star(Gs)
                if not _cell_in_bounds(ct, cfg.min_lp * 0.85, cfg.max_lp * 1.15):
                    return None
                assert ct is not None

                H_cand, d_cand = self._fast_hkl_candidates(sg, Gs, ct, q_max_obs * 1.08)
                if H_cand.shape[0] == 0:
                    return None

                sin_th = np.clip(0.5 * lam / np.maximum(d_cand, 1e-9), -0.999999, 0.999999)
                th2_calc = 2.0 * np.degrees(np.arcsin(sin_th)) + z0

                # Match each observed 2theta to nearest calculated reflection within win
                diffs = np.abs(obs_th2[:, None] - th2_calc[None, :])
                best_c = np.argmin(diffs, axis=1)
                min_d = diffs[np.arange(n_obs), best_c]
                hit = min_d <= win
                if int(np.sum(hit)) < p.size:
                    return None

                obs_idx = np.flatnonzero(hit)
                c_matched = best_c[obs_idx]
                H_m = H_cand[c_matched]
                y_obs_m = obs_th2[obs_idx]
                y_calc_m = th2_calc[c_matched]

                # Linearized Jacobian d(2theta)/d(p, z0)
                M = _hkl_design_matrix(H_m, kind)
                q_m = M @ p
                valid_q = q_m > 1e-12
                if int(np.sum(valid_q)) < 1:
                    return None
                M = M[valid_q]
                q_m = q_m[valid_q]
                res = (y_obs_m - y_calc_m)[valid_q]
                row_w = np.where(cfg.obs_good[obs_idx][valid_q], 1.5, 1.0)

                if win <= 1.5 * cfg.max_th2_error:
                    # Suppress duplicate-HKL split/impurity claims and apply MAD-based Tukey/Huber IRLS
                    c_valid = c_matched[valid_q]
                    abs_res = np.abs(res)
                    best_per_c: dict[int, tuple[int, float]] = {}
                    for r_k in range(c_valid.size):
                        ck = int(c_valid[r_k])
                        dk = float(abs_res[r_k])
                        prev_b = best_per_c.get(ck)
                        if prev_b is None or dk < prev_b[1]:
                            best_per_c[ck] = (r_k, dk)
                    is_primary = np.zeros(c_valid.size, dtype=bool)
                    for idx_b, _ in best_per_c.values():
                        is_primary[idx_b] = True
                    n_prim = int(np.sum(is_primary))
                    med_abs = (
                        float(np.median(abs_res[is_primary]))
                        if n_prim >= p.size + 2
                        else float(np.median(abs_res))
                    )
                    mad_scale = max(0.005, 1.4826 * med_abs)
                    huber_c = 2.0 * mad_scale
                    w_irls = np.minimum(1.0, huber_c / np.maximum(abs_res, 1e-9))
                    dup_w = np.where(is_primary, 1.0, 0.02)
                    row_w = row_w * dup_w * w_irls

                sin_m = np.clip(0.5 * lam * np.sqrt(q_m), 1e-6, 0.99999)
                cos_m = np.sqrt(np.maximum(1.0 - sin_m * sin_m, 1e-6))
                d2th_dq = (180.0 / math.pi) * (lam / (2.0 * np.sqrt(q_m) * cos_m))
                J_p = M * d2th_dq[:, None]
                if cfg.zero_error_active:
                    J = np.column_stack([J_p, np.ones(J_p.shape[0], dtype=np.float64)])
                else:
                    J = J_p
                Jw = J * row_w[:, None]
                rw = res * row_w

                # Damped SVD lstsq
                try:
                    step, *_ = np.linalg.lstsq(Jw, rw, rcond=1e-7)
                except np.linalg.LinAlgError:
                    return None
                if not np.all(np.isfinite(step)):
                    return None

                dp = step[: p.size]
                dz = float(step[-1]) if cfg.zero_error_active else 0.0
                # Backtracking line step so Gs stays PD
                alpha_ls = 1.0
                accepted = False
                for _ in range(6):
                    p_try = p + alpha_ls * dp
                    z_try = float(np.clip(z0 + alpha_ls * dz, -cfg.max_zero_error, cfg.max_zero_error))
                    ct_try = _cell_from_g_star(_p_to_g_star(p_try, kind))
                    if _cell_in_bounds(ct_try, cfg.min_lp * 0.85, cfg.max_lp * 1.15):
                        p = p_try
                        z0 = z_try
                        accepted = True
                        break
                    alpha_ls *= 0.5
                if not accepted:
                    break

        # Final evaluation at exact cfg.max_th2_error
        Gs = _p_to_g_star(p, kind)
        Gs, ct = _standardize_solution_cell(Gs, sg, kind)
        if not _cell_in_bounds(ct, cfg.min_lp, cfg.max_lp):
            return None
        assert ct is not None
        a, b, c, al, be, ga, vol = ct

        max_obs_corr = min(179.0, float(np.max(obs_th2)) - z0 + cfg.max_th2_error + 0.05)
        if max_obs_corr <= 0.1:
            return None
        d_min_eval = 0.5 * lam / max(math.sin(math.radians(0.5 * max_obs_corr)), 1e-6)
        tab_eval = generate_hkls(sg, UnitCell(a, b, c, al, be, ga), d_min=d_min_eval, merge_friedel=True)
        if len(tab_eval) == 0:
            return None

        H_all = np.column_stack([tab_eval.h, tab_eval.k, tab_eval.l])
        sin_all = np.clip(0.5 * lam / np.maximum(tab_eval.d_spacing, 1e-9), -0.999999, 0.999999)
        th2_all = 2.0 * np.degrees(np.arcsin(sin_all)) + z0

        # Count resolvable Nc up to highest observed line clustered by th2_resolution
        th2_in_rng = np.sort(th2_all[th2_all <= float(np.max(obs_th2)) + cfg.max_th2_error])
        if th2_in_rng.size > 0:
            res_tol = max(1e-4, float(cfg.th2_resolution))
            nc = 1 + int(np.sum(np.diff(th2_in_rng) >= res_tol))
        else:
            nc = len(tab_eval)

        diffs = np.abs(obs_th2[:, None] - th2_all[None, :])
        best_c = np.argmin(diffs, axis=1)
        min_d = diffs[np.arange(n_obs), best_c]
        hit = min_d <= cfg.max_th2_error
        n_idx = int(np.sum(hit))
        if n_idx == 0:
            return None
        # Require all `good` lines indexed if any are marked `good`
        if np.any(cfg.obs_good) and not np.all(hit[cfg.obs_good]):
            return None

        uni = n_obs - n_idx
        if cfg.max_uni_fraction is not None:
            max_uni_allowed = int(cfg.max_uni_fraction * n_obs)
        elif n_obs <= 8:
            max_uni_allowed = 0
        elif n_obs <= 20:
            max_uni_allowed = max(1, int(0.20 * n_obs))
        else:
            max_uni_allowed = max(3, int(0.25 * n_obs))
        if uni > max_uni_allowed:
            return None
        if cfg.max_nc is not None and nc > cfg.max_nc:
            return None
        if nc / max(1, n_obs) > cfg.max_nc_on_no:
            return None

        mean_err = max(float(np.mean(min_d[hit])), 2e-3)
        gof = (float(n_idx) / (float(nc) * mean_err)) * ((float(n_idx) / float(n_obs)) ** 2)
        H_m_out = H_all[best_c[hit]].copy()
        obs_hit_th2 = obs_th2[hit]
        # Detect genuinely unconstrained/singular axes: if all matched reflections can be
        # indexed without using axis `ax` (or plane `(0,1)` in tetragonal/hexagonal), zero that axis in H_m_out.
        if kind in ("tetragonal", "hexagonal"):
            mask_hk = (H_all[:, 0] == 0) & (H_all[:, 1] == 0)
            if np.any(mask_hk):
                d_hk = np.min(np.abs(obs_hit_th2[:, None] - th2_all[mask_hk][None, :]), axis=1)
                if np.all(d_hk <= cfg.max_th2_error):
                    H_m_out[:, 0] = 0
                    H_m_out[:, 1] = 0
            mask_l = H_all[:, 2] == 0
            if np.any(mask_l):
                d_l = np.min(np.abs(obs_hit_th2[:, None] - th2_all[mask_l][None, :]), axis=1)
                if np.all(d_l <= cfg.max_th2_error):
                    H_m_out[:, 2] = 0
        elif kind in ("orthorhombic", "monoclinic_x", "monoclinic_y", "monoclinic_z", "triclinic"):
            for ax in range(3):
                mask_ax0 = H_all[:, ax] == 0
                if np.any(mask_ax0):
                    d_ax0 = np.min(np.abs(obs_hit_th2[:, None] - th2_all[mask_ax0][None, :]), axis=1)
                    if np.all(d_ax0 <= cfg.max_th2_error):
                        H_m_out[:, ax] = 0
        return (Gs, z0, ct, H_m_out, np.flatnonzero(hit), nc, gof)

    @staticmethod
    def _axis_counts_and_singular_cell(
        H_m: np.ndarray,
        ct_r: tuple[float, float, float, float, float, float, float],
        n_p: int,
        kind: str,
    ) -> tuple[tuple[int, ...], tuple[float, float, float, float, float, float, float]]:
        a, b, c, al, be, ga, vol = ct_r
        if n_p == 1:
            axis_counts: tuple[int, ...] = (int(H_m.shape[0]),)
        elif n_p == 2:
            c0 = int(np.sum((np.abs(H_m[:, 0]) + np.abs(H_m[:, 1])) > 0))
            c1 = int(np.sum(np.abs(H_m[:, 2]) > 0))
            axis_counts = (c0, c1)
            if kind in ("tetragonal", "hexagonal"):
                if c0 == 0:
                    a, b, vol = -999.0, -999.0, -999.0
                if c1 == 0:
                    c, vol = -999.0, -999.0
        else:
            c_axes = [int(np.sum(np.abs(H_m[:, ax]) > 0)) for ax in range(3)]
            if n_p == 3:
                axis_counts = tuple(c_axes)
            elif n_p == 4:
                if kind == "monoclinic_x":
                    off_c = int(np.sum((H_m[:, 1] != 0) & (H_m[:, 2] != 0)))
                elif kind == "monoclinic_z":
                    off_c = int(np.sum((H_m[:, 0] != 0) & (H_m[:, 1] != 0)))
                else:
                    off_c = int(np.sum((H_m[:, 0] != 0) & (H_m[:, 2] != 0)))
                axis_counts = (*c_axes, off_c)
            else:
                axis_counts = (
                    *c_axes,
                    int(np.sum((H_m[:, 1] != 0) & (H_m[:, 2] != 0))),
                    int(np.sum((H_m[:, 0] != 0) & (H_m[:, 2] != 0))),
                    int(np.sum((H_m[:, 0] != 0) & (H_m[:, 1] != 0))),
                )
            if c_axes[0] == 0:
                a, vol = -999.0, -999.0
            if c_axes[1] == 0:
                b, vol = -999.0, -999.0
            if c_axes[2] == 0:
                c, vol = -999.0, -999.0
        return axis_counts, (a, b, c, al, be, ga, vol)

    def _search_sg(
        self,
        sg: SpaceGroup,
        cfg: IndexingConfig,
        rng: np.random.Generator,
        *,
        promote_subgroups: bool = True,
        control_token: Any = None,
    ) -> list[tuple[np.ndarray, float, tuple[float, float, float, float, float, float, float], SpaceGroup, int, int, float, tuple[int, ...]]]:
        """Generate and refine candidate lattices for one SpaceGroup."""
        kind = _param_kind_for_sg(sg)
        n_p = {"cubic": 1, "tetragonal": 2, "hexagonal": 2, "rhombohedral": 2, "orthorhombic": 3}.get(
            kind, 4 if kind.startswith("monoclinic") else 6
        )
        obs_q = cfg.obs_q
        obs_th2 = cfg.obs_th2
        n_obs = obs_q.size

        # Build allowed low-order HKL pool
        d_ref_idx = 1.0 / math.sqrt(max(float(obs_q[min(n_obs - 1, 23)]), 1e-12)) if n_obs > 0 else 4.0
        if cfg.max_lp > 50.0:
            max_h_idx = min(9, max(4, int(math.ceil(min(cfg.max_lp, 90.0) / max(d_ref_idx, 2.0)))))
        else:
            max_h_idx = 4 if (n_p >= 4 or cfg.max_lp > 40.0) else 3
        H_pool = _build_low_order_hkl_pool(sg, kind, max_idx=max_h_idx)
        if H_pool.shape[0] < n_p:
            H_pool = _build_low_order_hkl_pool(sg, kind, max_idx=4)
        M_pool = _hkl_design_matrix(H_pool, kind)

        # Quick low-order screening pool (first ~140 allowed HKLs + high-order pure-axis harmonics)
        pure_axis_idx = np.flatnonzero(
            ((H_pool[:, 0] != 0).astype(np.int64) + (H_pool[:, 1] != 0).astype(np.int64) + (H_pool[:, 2] != 0).astype(np.int64))
            == 1
        )
        screen_lim = min(140, H_pool.shape[0])
        if max_h_idx > 4 and pure_axis_idx.size > 0:
            extra_ax = pure_axis_idx[pure_axis_idx >= screen_lim]
            if extra_ax.size > 0:
                screen_idx = np.concatenate([np.arange(screen_lim, dtype=np.int64), extra_ax])
                H_screen = H_pool[screen_idx]
                M_screen = M_pool[screen_idx]
            else:
                H_screen = H_pool[:screen_lim]
                M_screen = M_pool[:screen_lim]
        else:
            H_screen = H_pool[:screen_lim]
            M_screen = M_pool[:screen_lim]

        # Observed Q shifts for initial coarse zero-error robustness + per-z_off reference sets
        n_q_ref = min(24 if n_obs >= 28 else 16, n_obs)
        z_offsets = (0.0,) if not cfg.zero_error_active else (0.0, -0.10, 0.10, -0.20, 0.20, -0.30, 0.30)
        th2_win = max(0.065, 1.35 * cfg.max_th2_error)
        q_obs_shifted: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, float]] = []
        for z_off in z_offsets:
            th2_c = np.clip(obs_th2 - z_off, 0.2, 179.0)
            q_c = (2.0 * np.sin(np.radians(0.5 * th2_c)) / cfg.wavelength) ** 2
            th2_c_ref = th2_c[:n_q_ref]
            q_c_ref = q_c[:n_q_ref]
            q_lo_c = (2.0 * np.sin(np.radians(0.5 * np.maximum(0.2, th2_c_ref - th2_win))) / cfg.wavelength) ** 2
            q_hi_c = (2.0 * np.sin(np.radians(0.5 * np.minimum(179.0, th2_c_ref + th2_win))) / cfg.wavelength) ** 2
            q_tol_c = np.maximum(np.minimum(1.5e-4, 0.03 * np.maximum(q_c_ref, 1e-6)), 0.55 * (q_hi_c - q_lo_c))
            q_c_ref_max = float(np.max(q_c_ref)) * 1.02
            q_obs_shifted.append((z_off, q_c, q_c_ref, q_tol_c, q_c_ref_max))

        q_ref = q_obs_shifted[0][2]
        q_tol = q_obs_shifted[0][3]
        q_ref_max = q_obs_shifted[0][4]
        cap_mult = (
            min(float(cfg.max_nc_on_no), 6.0)
            if cfg.max_lp > 80.0
            else (3.5 if cfg.max_lp > 50.0 else (2.6 if (n_p >= 4 or cfg.max_lp > 40.0) else 1.55))
        )
        max_nin_cap = max(36, int(min(max(cfg.max_nc_on_no, 1.35), cap_mult) * n_q_ref))

        q_min_bound = 1.0 / (cfg.max_lp * cfg.max_lp * 2.5)
        q_max_bound = 4.0 / (cfg.min_lp * cfg.min_lp)

        candidate_seeds: list[tuple[float, np.ndarray, float]] = []  # (coarse_score, p_vec, z0)

        # Bias toward good lines + lowest-angle lines
        good_idx = list(np.flatnonzero(cfg.obs_good))
        low_idx = list(range(min(n_obs, 14 if n_p >= 3 else 8)))
        pool_obs_idx = list(dict.fromkeys(good_idx + low_idx))

        if n_p == 1:
            # Exhaustive cubic scan on lowest lines, scored per z_off against q_c_ref
            M_ev_c = M_pool[: min(140, M_pool.shape[0])]
            for z_off, q_c, q_c_ref, q_tol_c, q_c_ref_max in q_obs_shifted:
                cub_p: list[np.ndarray] = []
                for i_obs in pool_obs_idx[:8]:
                    qv = float(q_c[i_obs])
                    for r in range(min(30, M_screen.shape[0])):
                        s_val = float(M_screen[r, 0])
                        if s_val <= 0:
                            continue
                        A = qv / s_val
                        if q_min_bound <= A <= q_max_bound:
                            cub_p.append(np.array([A], dtype=np.float64))
                if cub_p:
                    P_cub = np.stack(cub_p, axis=0)
                    qp_c = P_cub @ M_ev_c.T
                    hits_c = np.any(
                        np.abs(qp_c[:, None, :] - q_c_ref[None, :, None]) <= q_tol_c[None, :, None],
                        axis=2,
                    )
                    nin_c = np.sum(qp_c <= q_c_ref_max, axis=1)
                    sc_c = np.sum(hits_c, axis=1).astype(np.float64) - 0.10 * np.maximum(0, nin_c - n_q_ref)
                    for idx_c in range(len(cub_p)):
                        if nin_c[idx_c] <= max_nin_cap:
                            candidate_seeds.append((float(sc_c[idx_c]), cub_p[idx_c], z_off))

        elif n_p == 2:
            # Deterministic pairs of low-angle lines & low-order HKLs
            n_h_sub = min(22, M_screen.shape[0])
            n_o_sub = min(7, len(pool_obs_idx))
            pairs_m_list: list[np.ndarray] = []
            pairs_idx_list: list[tuple[int, int]] = []
            for a_i in range(n_o_sub):
                for b_i in range(a_i + 1, n_o_sub):
                    ia, ib = pool_obs_idx[a_i], pool_obs_idx[b_i]
                    for r1 in range(n_h_sub):
                        for r2 in range(n_h_sub):
                            if r1 == r2:
                                continue
                            mat = M_screen[[r1, r2]]
                            if abs(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]) < 0.5:
                                continue
                            pairs_m_list.append(mat)
                            pairs_idx_list.append((ia, ib))
            if pairs_m_list:
                M_b = np.stack(pairs_m_list, axis=0)
                M_b_inv = np.linalg.inv(M_b)
                obs_pairs_arr = np.array(pairs_idx_list, dtype=np.int64)
                for z_off, q_c, q_c_ref, q_tol_c, q_c_ref_max in q_obs_shifted:
                    Q_b = q_c[obs_pairs_arr]
                    sol_b = np.einsum("bij,bj->bi", M_b_inv, Q_b)
                    ok = (sol_b[:, 0] > q_min_bound) & (sol_b[:, 0] < q_max_bound)
                    if kind in ("tetragonal", "hexagonal"):
                        ok &= (sol_b[:, 1] > q_min_bound) & (sol_b[:, 1] < q_max_bound)
                    else:
                        ok &= (-0.98 * sol_b[:, 0] < sol_b[:, 1]) & (sol_b[:, 1] < 1.96 * sol_b[:, 0])
                    idx_ok = np.flatnonzero(ok)
                    if idx_ok.size > 0:
                        p_cand = sol_b[idx_ok]
                        q_pred = p_cand @ M_screen.T  # (N_ok, N_h)
                        hits = np.any(
                            np.abs(q_pred[:, None, :] - q_c_ref[None, :, None]) <= q_tol_c[None, :, None],
                            axis=2,
                        )
                        hits_tight = np.any(
                            np.abs(q_pred[:, None, :] - q_c_ref[None, :, None]) <= (0.25 * q_tol_c)[None, :, None],
                            axis=2,
                        )
                        n_in_rng = np.sum(q_pred <= q_c_ref_max, axis=1)
                        n_pen = 0.005 if cfg.max_lp > 60.0 else 0.03
                        scores = (
                            np.sum(hits, axis=1).astype(np.float64)
                            + 0.25 * np.sum(hits_tight, axis=1).astype(np.float64)
                            - n_pen * np.maximum(0, n_in_rng - n_q_ref)
                        )
                        scores = np.where(n_in_rng <= max_nin_cap, scores, -1e9)
                        top_k = np.argsort(-scores)[:160]
                        for ti in top_k:
                            if scores[ti] > -1e8:
                                orig_i = int(idx_ok[ti])
                                candidate_seeds.append((float(scores[ti]), sol_b[orig_i], z_off))
            # Degenerate 1D (hk0)-only fallback seeds (c unconstrained -> min_lp)
            if kind in ("tetragonal", "hexagonal"):
                q_c_un = 1.0 / (cfg.min_lp * cfg.min_lp)
                for i_obs in pool_obs_idx[:4]:
                    for z_off, q_c, _qcr, _qtc, _qcrm in q_obs_shifted:
                        qv = float(q_c[i_obs])
                        for r in range(min(18, M_screen.shape[0])):
                            if M_screen[r, 1] == 0 and M_screen[r, 0] > 0:
                                a_s = qv / float(M_screen[r, 0])
                                if q_min_bound <= a_s <= q_max_bound:
                                    candidate_seeds.append((0.5, np.array([a_s, q_c_un], dtype=np.float64), z_off))

        else:
            # Batched Monte-Carlo + dynamic allowed-basis Coelho SVD/solve trials for n_p in (3, 4, 6)
            n_trials = (10000 if n_obs > 30 else 6000) if n_p == 3 else (22000 if n_p == 4 else 40000)
            batch_sz = 2000
            n_pool_h = min(22 if n_p == 3 else (28 if n_p == 4 else 32), M_screen.shape[0])
            o_choices = np.asarray(pool_obs_idx[: min(len(pool_obs_idx), 18)], dtype=np.int64)
            eval_lim = min(220, M_pool.shape[0])
            if max_h_idx > 4 and pure_axis_idx.size > 0:
                extra_ax_ev = pure_axis_idx[pure_axis_idx >= eval_lim]
                if extra_ax_ev.size > 0:
                    M_eval = M_pool[np.concatenate([np.arange(eval_lim, dtype=np.int64), extra_ax_ev])]
                else:
                    M_eval = M_pool[:eval_lim]
            else:
                M_eval = M_pool[:eval_lim]

            # 0) Fast vectorized deterministic 3x3 basis solver for orthorhombic (n_p == 3)
            if n_p == 3 and o_choices.size >= 3:
                M_o9 = M_screen[: min(9, M_screen.shape[0]), :3]
                n_mo = M_o9.shape[0]
                orth_mats: list[tuple[float, np.ndarray]] = []
                for i1 in range(n_mo):
                    for i2 in range(i1 + 1, n_mo):
                        for i3 in range(i2 + 1, n_mo):
                            sub3 = M_o9[[i1, i2, i3]]
                            if abs(float(np.linalg.det(sub3))) > 0.25:
                                orth_mats.append((float(np.sum(sub3)), sub3))
                orth_mats.sort(key=lambda item: item[0])
                top_orth_mats = [m for _, m in orth_mats[:48]]

                axes_symmetric = (
                    np.array_equal(np.sort(M_eval[:, 0]), np.sort(M_eval[:, 1]))
                    and np.array_equal(np.sort(M_eval[:, 0]), np.sort(M_eval[:, 2]))
                )
                sym_mats: list[np.ndarray] = []
                asym_mats: list[np.ndarray] = []
                for sub3 in top_orth_mats:
                    diag_v = np.diag(sub3)
                    is_sym_diag = (
                        axes_symmetric
                        and np.allclose(sub3, np.diag(diag_v))
                        and diag_v[0] > 0
                        and abs(diag_v[0] - diag_v[1]) < 1e-9
                        and abs(diag_v[0] - diag_v[2]) < 1e-9
                    )
                    if is_sym_diag:
                        sym_mats.append(sub3)
                    else:
                        asym_mats.append(sub3)

                n_o_sym = min(12, o_choices.size)
                unord_3 = [
                    (int(o_choices[a_i]), int(o_choices[b_i]), int(o_choices[c_i]))
                    for a_i in range(n_o_sym)
                    for b_i in range(a_i + 1, n_o_sym)
                    for c_i in range(b_i + 1, n_o_sym)
                ]
                n_o_asym = min(11, o_choices.size)
                ord_3: list[tuple[int, int, int]] = []
                for a_i in range(n_o_asym):
                    for b_i in range(a_i + 1, n_o_asym):
                        for c_i in range(b_i + 1, n_o_asym):
                            oa, ob, oc = int(o_choices[a_i]), int(o_choices[b_i]), int(o_choices[c_i])
                            ord_3.extend([
                                (oa, ob, oc), (oa, oc, ob),
                                (ob, oa, oc), (ob, oc, oa),
                                (oc, oa, ob), (oc, ob, oa),
                            ])

                q_axis_lo = 1.0 / (cfg.max_lp * cfg.max_lp)
                q_axis_hi = 1.0 / (cfg.min_lp * cfg.min_lp)
                B_sym_inv = np.linalg.inv(np.stack(sym_mats, axis=0)) if (sym_mats and unord_3) else None
                O_sym = np.array(unord_3, dtype=np.int64) if (sym_mats and unord_3) else None
                B_asym_inv = np.linalg.inv(np.stack(asym_mats, axis=0)) if (asym_mats and ord_3) else None
                O_asym = np.array(ord_3, dtype=np.int64) if (asym_mats and ord_3) else None

                for z_off, q_c, q_c_ref, q_tol_c, q_c_ref_max in q_obs_shifted:
                    p3_parts: list[np.ndarray] = []
                    if B_sym_inv is not None and O_sym is not None:
                        p_s = np.einsum("bij,oj->boi", B_sym_inv, q_c[O_sym]).reshape(-1, 3)
                        ok_s = np.all((p_s >= q_axis_lo) & (p_s <= q_axis_hi), axis=1)
                        if np.any(ok_s):
                            p3_parts.append(p_s[ok_s])
                    if B_asym_inv is not None and O_asym is not None:
                        p_a = np.einsum("bij,oj->boi", B_asym_inv, q_c[O_asym]).reshape(-1, 3)
                        ok_a = np.all((p_a >= q_axis_lo) & (p_a <= q_axis_hi), axis=1)
                        if np.any(ok_a):
                            p3_parts.append(p_a[ok_a])
                    if not p3_parts:
                        continue
                    p3_orth_ok = np.vstack(p3_parts) if len(p3_parts) > 1 else p3_parts[0]
                    min_sc_o = max(2.0, 0.35 * q_c_ref.size)
                    for c_start in range(0, p3_orth_ok.shape[0], 4000):
                        p3_ch = p3_orth_ok[c_start : c_start + 4000]
                        q_pred_o = p3_ch @ M_eval.T
                        hits_o = np.any(
                            np.abs(q_pred_o[:, None, :] - q_c_ref[None, :, None]) <= q_tol_c[None, :, None],
                            axis=2,
                        )
                        n_in_o = np.sum(q_pred_o <= q_c_ref_max, axis=1)
                        sc_o = np.sum(hits_o, axis=1).astype(np.float64) - 0.10 * np.maximum(0, n_in_o - n_q_ref)
                        sc_o = np.where(n_in_o <= max_nin_cap, sc_o, -1e9)
                        top_o = np.argsort(-sc_o)[:60]
                        for ti in top_o:
                            if sc_o[ti] >= min_sc_o:
                                candidate_seeds.append((float(sc_o[ti]), p3_ch[ti], z_off))

            # 1) Dynamic allowed-HKL 3+1 monoclinic solver (works for P/C-centered and x/y/z unique axes)
            if n_p == 4 and o_choices.size >= 4:
                z_mask = np.abs(M_screen[:, 3]) < 0.5
                nz_pos_mask = M_screen[:, 3] > 0.5
                M_z_cand = M_screen[z_mask][:, :3]
                if M_z_cand.shape[0] > 14:
                    # Prioritize <=2 pure-axis rows ((100),(010),(001),(200),(020),(002)) + lowest-order mixed zero-offdiag rows ((011),(110),...)
                    pure_ax2 = (np.sum(M_z_cand > 0.5, axis=1) == 1) & (np.max(M_z_cand, axis=1) <= 4.5)
                    M_z = np.vstack([M_z_cand[pure_ax2], M_z_cand[~pure_ax2]])[:14]
                else:
                    M_z = M_z_cand
                M_nz = M_screen[nz_pos_mask][:12]
                if M_nz.shape[0] == 0:
                    M_nz = M_screen[~z_mask][:14]
                use_abs_e = bool(M_nz.shape[0] > 0 and np.all(M_nz[:, 3] > 0.5))
                if M_z.shape[0] >= 3 and M_nz.shape[0] >= 1:
                    n_mz = M_z.shape[0]
                    basis_3x3_scored: list[tuple[float, np.ndarray]] = []
                    for i1 in range(n_mz):
                        for i2 in range(i1 + 1, n_mz):
                            for i3 in range(i2 + 1, n_mz):
                                sub3 = M_z[[i1, i2, i3]]
                                if abs(float(np.linalg.det(sub3))) > 0.25:
                                    basis_3x3_scored.append((float(np.sum(sub3)), sub3))
                    basis_3x3_scored.sort(key=lambda item: item[0])
                    basis_3x3 = [m for _, m in basis_3x3_scored]
                    n_o_m = min(9, o_choices.size)
                    if basis_3x3 and n_o_m >= 4:
                        obs_3: list[tuple[int, int, int]] = []
                        for a_i in range(n_o_m):
                            for b_i in range(a_i + 1, n_o_m):
                                for c_i in range(b_i + 1, n_o_m):
                                    oa, ob, oc = int(o_choices[a_i]), int(o_choices[b_i]), int(o_choices[c_i])
                                    obs_3.extend([
                                        (oa, ob, oc), (oa, oc, ob),
                                        (ob, oa, oc), (ob, oc, oa),
                                        (oc, oa, ob), (oc, ob, oa),
                                    ])
                        B3 = np.stack(basis_3x3[:84], axis=0)  # (Nb, 3, 3)
                        O3 = np.array(obs_3, dtype=np.int64)  # (No3, 3)
                        B3_inv = np.linalg.inv(B3)  # (Nb, 3, 3)
                        M_eval_z = M_eval[np.abs(M_eval[:, 3]) < 0.5][:, :3]
                        q_min_p3 = max(q_min_bound, 0.95 / (cfg.max_lp * cfg.max_lp))
                        for z_off, q_c, q_c_ref, q_tol_c, q_c_ref_max in q_obs_shifted:
                            Q3 = q_c[O3]  # (No3, 3)
                            # Solve B3 @ p3 = Q3 for all (Nb, No3)
                            p3_all = np.einsum("bij,oj->boi", B3_inv, Q3).reshape(-1, 3)
                            ok3 = np.all((p3_all > q_min_p3) & (p3_all < q_max_bound), axis=1)
                            if not np.any(ok3):
                                continue
                            p3_ok = p3_all[ok3]
                            _, uniq_p3_idx = np.unique(np.round(p3_ok, 5), axis=0, return_index=True)
                            p3_ok = p3_ok[np.sort(uniq_p3_idx)]
                            # Match against first 16 shifted observed lines using zero-off-diag HKLs first
                            if M_eval_z.shape[0] > 0:
                                n_z_ref = min(16, q_c_ref.size)
                                q_z_ref = q_c_ref[:n_z_ref]
                                q_z_tol = q_tol_c[:n_z_ref]
                                q_z_max = float(np.max(q_z_ref)) * 1.02
                                qz_pred = p3_ok @ M_eval_z.T
                                z_hits = np.sum(
                                    np.any(np.abs(qz_pred[:, None, :] - q_z_ref[None, :, None]) <= q_z_tol[None, :, None], axis=2),
                                    axis=1,
                                )
                                nin_z = np.sum(qz_pred <= q_z_max, axis=1)
                                z_score = (
                                    z_hits.astype(np.float64)
                                    - 0.15 * np.maximum(0, nin_z - z_hits)
                                    - 0.05 * np.maximum(0, nin_z - n_z_ref)
                                )
                                keep_z = np.argsort(-z_score)[: min(1400, p3_ok.shape[0])]
                                p3_top = p3_ok[keep_z]
                            else:
                                p3_top = p3_ok[:1400]
                            # For each surviving (a*, b*, c*), solve e* directly from M_nz rows and o_choices[:10]
                            q4_cand = q_c[o_choices[: min(10, o_choices.size)]]  # (N4,)
                            base_nz = p3_top @ M_nz[:, :3].T  # (Nt, Nnz)
                            # Broadcast (Nt, Nnz, N4) -> e* = (q4 - base_nz) / M_nz[:, 3]
                            raw_e = (q4_cand[None, None, :] - base_nz[:, :, None]) / M_nz[None, :, 3:4]
                            e_vals = np.abs(raw_e) if use_abs_e else raw_e
                            p3_exp = np.broadcast_to(p3_top[:, None, None, :], (p3_top.shape[0], M_nz.shape[0], q4_cand.size, 3))
                            p4_cand = np.concatenate([p3_exp, e_vals[..., None]], axis=-1).reshape(-1, 4)
                            if kind == "monoclinic_x":
                                pd_ok = (p4_cand[:, 1] * p4_cand[:, 2] - 0.25 * p4_cand[:, 3] ** 2) > 0.2 * p4_cand[:, 1] * p4_cand[:, 2]
                            elif kind == "monoclinic_z":
                                pd_ok = (p4_cand[:, 0] * p4_cand[:, 1] - 0.25 * p4_cand[:, 3] ** 2) > 0.2 * p4_cand[:, 0] * p4_cand[:, 1]
                            else:
                                pd_ok = (p4_cand[:, 0] * p4_cand[:, 2] - 0.25 * p4_cand[:, 3] ** 2) > 0.2 * p4_cand[:, 0] * p4_cand[:, 2]
                            if not np.any(pd_ok):
                                continue
                            p4_ok = p4_cand[pd_ok]
                            M_fast = M_eval[: min(55, M_eval.shape[0])]
                            q_f_ref = q_c_ref[: min(12, q_c_ref.size)]
                            q_f_tol = q_tol_c[: q_f_ref.size]
                            q_f_max = float(np.max(q_f_ref)) * 1.02
                            min_sc_f = max(2.0, 0.30 * q_f_ref.size)
                            fast_parts: list[np.ndarray] = []
                            for c_start in range(0, p4_ok.shape[0], 8000):
                                p4_chunk = p4_ok[c_start : c_start + 8000]
                                q_pred_f = p4_chunk @ M_fast.T
                                hits_f = np.any(
                                    np.abs(q_pred_f[:, None, :] - q_f_ref[None, :, None]) <= q_f_tol[None, :, None],
                                    axis=2,
                                )
                                nin_f = np.sum(q_pred_f <= q_f_max, axis=1)
                                sc_f = np.sum(hits_f, axis=1).astype(np.float64) - 0.10 * np.maximum(0, nin_f - q_f_ref.size)
                                top_f = np.argsort(-sc_f)[:120]
                                keep_f = top_f[sc_f[top_f] >= min_sc_f]
                                if keep_f.size > 0:
                                    fast_parts.append(p4_chunk[keep_f])
                            if not fast_parts:
                                continue
                            p4_fin = np.vstack(fast_parts) if len(fast_parts) > 1 else fast_parts[0]
                            min_sc_m = max(2.0, 0.35 * q_c_ref.size)
                            for c_start in range(0, p4_fin.shape[0], 4000):
                                p4_chunk = p4_fin[c_start : c_start + 4000]
                                q_pred = p4_chunk @ M_eval.T
                                hits = np.any(
                                    np.abs(q_pred[:, None, :] - q_c_ref[None, :, None]) <= q_tol_c[None, :, None],
                                    axis=2,
                                )
                                n_in_rng = np.sum(q_pred <= q_c_ref_max, axis=1)
                                sc = np.sum(hits, axis=1).astype(np.float64) - 0.10 * np.maximum(0, n_in_rng - n_q_ref)
                                sc = np.where(n_in_rng <= max_nin_cap, sc, -1e9)
                                top_m = np.argsort(-sc)[:60]
                                for ti in top_m:
                                    if sc[ti] >= min_sc_m:
                                        candidate_seeds.append((float(sc[ti]), p4_chunk[ti], z_off))

            # 1b) Deterministic 3-zone (Ito/Coelho) parity-reduced triclinic solver
            if n_p == 6 and o_choices.size >= 6:
                n_tri_b = min(9, o_choices.size)
                n_tri_c = min(20, n_obs)
                n_tri_z = min(40, n_obs)
                hk2_probe = np.array(
                    [(1, 1), (1, -1), (2, 1), (2, -1), (1, 2), (1, -2)],
                    dtype=np.float64,
                )
                for z_off, q_c, q_c_ref, q_tol_c, q_c_ref_max in q_obs_shifted[:3]:
                    q_z = q_c[:n_tri_z]
                    q_low_raw = q_c[o_choices[:n_tri_b]]
                    # Detect harmonic pairs (e.g. (002),(003) -> ratio 2.25 or (002),(004) -> ratio 4.0) when (001) is below 2th_min
                    harm_sub: list[float] = []
                    q_chk = q_c[: min(12, n_obs)]
                    for ii in range(min(4, q_chk.size)):
                        qi = float(q_chk[ii])
                        if qi <= 0.0:
                            continue
                        has_h = np.any(
                            (np.abs(q_chk / qi - 2.25) <= 0.03)
                            | (np.abs(q_chk / qi - 4.0) <= 0.04)
                        )
                        if has_h and (qi * 0.25) >= q_min_bound:
                            harm_sub.append(qi * 0.25)
                    q_ab_pool = np.unique(
                        np.concatenate([np.asarray(harm_sub[:2], dtype=np.float64), q_low_raw])
                        if harm_sub
                        else q_low_raw
                    )
                    q_c_pool = np.unique(np.concatenate([q_ab_pool, q_c[:n_tri_c]]))

                    def _top_zone_offs(q1: float, q2: float) -> list[float]:
                        lim = 1.78 * math.sqrt(q1 * q2)
                        raw_o = np.abs(q_z - (q1 + q2))
                        cands_o = [0.0] + [float(v) for v in raw_o if v <= lim]
                        arr_o = np.unique(np.round(np.asarray(cands_o, dtype=np.float64), 6))
                        q_2d = (
                            (hk2_probe[:, 0:1] ** 2) * q1
                            + (hk2_probe[:, 1:2] ** 2) * q2
                            + (hk2_probe[:, 0:1] * hk2_probe[:, 1:2]) * arr_o[None, :]
                        )
                        hits_2d = np.sum(
                            np.any(np.abs(q_2d[:, :, None] - q_z[None, None, :]) <= 4e-4, axis=2),
                            axis=0,
                        )
                        top_idx = np.argsort(-hits_2d)[:4]
                        out_o = [float(arr_o[k]) for k in top_idx]
                        if (q1 < 0.005 or q2 < 0.005) and 0.0 not in out_o:
                            out_o = out_o[:2] + [0.0]
                        return out_o

                    tri_batches: list[list[float]] = []
                    for i1 in range(q_ab_pool.size):
                        qa = float(q_ab_pool[i1])
                        if not (q_min_bound <= qa <= q_max_bound):
                            continue
                        for i2 in range(i1 + 1, q_ab_pool.size):
                            qb = float(q_ab_pool[i2])
                            if not (q_min_bound <= qb <= q_max_bound):
                                continue
                            g_cs = _top_zone_offs(qa, qb)[:3]
                            for qc in q_c_pool:
                                qc_f = float(qc)
                                if qc_f < qb * 0.99 or not (q_min_bound <= qc_f <= q_max_bound):
                                    continue
                                e_cs = _top_zone_offs(qb, qc_f)[:3]
                                f_cs = _top_zone_offs(qa, qc_f)[:3]
                                for ev in e_cs:
                                    for fv in f_cs:
                                        for gv in g_cs:
                                            # (+,+,+) and (-,-,-) cover all 8 sign parities up to axis sign flips
                                            tri_batches.append([qa, qb, qc_f, ev, fv, gv])
                                            tri_batches.append([qa, qb, qc_f, -ev, -fv, -gv])
                    if tri_batches:
                        p6_arr = np.asarray(tri_batches, dtype=np.float64)
                        pd_t = (
                            ((p6_arr[:, 1] * p6_arr[:, 2] - 0.25 * p6_arr[:, 3] ** 2) > 0.08 * p6_arr[:, 1] * p6_arr[:, 2])
                            & ((p6_arr[:, 0] * p6_arr[:, 2] - 0.25 * p6_arr[:, 4] ** 2) > 0.08 * p6_arr[:, 0] * p6_arr[:, 2])
                            & ((p6_arr[:, 0] * p6_arr[:, 1] - 0.25 * p6_arr[:, 5] ** 2) > 0.08 * p6_arr[:, 0] * p6_arr[:, 1])
                        )
                        if np.any(pd_t):
                            p6_ok = p6_arr[pd_t]
                            min_sc_t = max(2.0, 0.35 * q_c_ref.size)
                            for t_start in range(0, p6_ok.shape[0], 3000):
                                p6_chunk = p6_ok[t_start : t_start + 3000]
                                q_pred_t = p6_chunk @ M_eval.T
                                hits_t = np.any(
                                    np.abs(q_pred_t[:, None, :] - q_c_ref[None, :, None]) <= q_tol_c[None, :, None],
                                    axis=2,
                                )
                                hits_t_tight = np.any(
                                    np.abs(q_pred_t[:, None, :] - q_c_ref[None, :, None]) <= (0.25 * q_tol_c)[None, :, None],
                                    axis=2,
                                )
                                n_in_t = np.sum(q_pred_t <= q_c_ref_max, axis=1)
                                sc_t = (
                                    np.sum(hits_t, axis=1).astype(np.float64)
                                    + 0.25 * np.sum(hits_t_tight, axis=1).astype(np.float64)
                                    - 0.10 * np.maximum(0, n_in_t - n_q_ref)
                                )
                                sc_t = np.where(n_in_t <= max_nin_cap, sc_t, -1e9)
                                top_t = np.argsort(-sc_t)[:60]
                                for ti in top_t:
                                    if sc_t[ti] >= min_sc_t:
                                        candidate_seeds.append((float(sc_t[ti]) + 2.0, p6_chunk[ti], z_off))

            # 2) Dynamic allowed-HKL basis + off-diagonal seeds (no hardcoded (100),(010),(001)!)
            if n_p in (4, 6) and o_choices.size >= n_p:
                n_basis_pool = min(10 if n_p == 4 else 8, M_screen.shape[0])
                basis_mats_3: list[np.ndarray] = []
                for i1 in range(n_basis_pool):
                    for i2 in range(i1 + 1, n_basis_pool):
                        for i3 in range(i2 + 1, n_basis_pool):
                            sub = M_screen[[i1, i2, i3], :3]
                            if abs(float(np.linalg.det(sub))) > 0.25:
                                basis_mats_3.append(M_screen[[i1, i2, i3]])
                n_pa = min(8, o_choices.size)
                diag_triples = [
                    (int(o_choices[i1]), int(o_choices[i2]), int(o_choices[i3]))
                    for i1 in range(n_pa)
                    for i2 in range(i1 + 1, n_pa)
                    for i3 in range(i2 + 1, n_pa)
                ]
                if basis_mats_3 and diag_triples:
                    n_extra = 3000 if n_p == 6 else 1500
                    bm_arr = np.stack(basis_mats_3[:24], axis=0)
                    pa_arr = np.array(diag_triples, dtype=np.int64)
                    sel_bm = bm_arr[rng.integers(0, bm_arr.shape[0], size=n_extra)]
                    sel_pa = pa_arr[rng.integers(0, len(pa_arr), size=n_extra)]
                    rem_obs = rng.choice(o_choices, size=(n_extra, n_p - 3), replace=True)
                    M_pa = np.zeros((n_extra, n_p, n_p), dtype=np.float64)
                    M_pa[:, :3, :] = sel_bm
                    off_pool = M_screen[3:n_pool_h] if n_pool_h > 4 else M_screen
                    off_idx = rng.integers(0, off_pool.shape[0], size=(n_extra, n_p - 3))
                    M_pa[:, 3:, :] = off_pool[off_idx]
                    Q_pa = np.column_stack([obs_q[sel_pa], obs_q[rem_obs]])
                    dets = np.linalg.det(M_pa)
                    valid_det = np.abs(dets) > 0.25
                    if np.any(valid_det):
                        sol_pa = np.linalg.solve(M_pa[valid_det], Q_pa[valid_det][..., None])[..., 0]
                        diag_ok = np.all((sol_pa[:, :3] > q_min_bound) & (sol_pa[:, :3] < q_max_bound), axis=1)
                        if np.any(diag_ok):
                            p_ok = sol_pa[diag_ok]
                            q_pred = p_ok @ M_eval.T
                            hits = np.any(np.abs(q_pred[:, None, :] - q_ref[None, :, None]) <= q_tol[None, :, None], axis=2)
                            n_in_rng = np.sum(q_pred <= q_ref_max, axis=1)
                            sc = np.sum(hits, axis=1).astype(np.float64) - 0.10 * np.maximum(0, n_in_rng - n_q_ref)
                            sc = np.where(n_in_rng <= max_nin_cap, sc, -1e9)
                            top_pa = np.argsort(-sc)[:60]
                            for ti in top_pa:
                                if sc[ti] > -1e8:
                                    candidate_seeds.append((float(sc[ti]), p_ok[ti], 0.0))

            # 3) Batched Monte-Carlo Coelho trials
            for b_start in range(0, n_trials, batch_sz):
                if control_token is not None and getattr(control_token, "is_stopped", False):
                    break
                cur_b = min(batch_sz, n_trials - b_start)
                if o_choices.size < n_p:
                    break
                weights = 1.0 / (1.0 + 0.35 * np.arange(o_choices.size))
                weights /= np.sum(weights)
                obs_pick = np.empty((cur_b, n_p), dtype=np.int64)
                for r_i in range(cur_b):
                    obs_pick[r_i] = rng.choice(o_choices, size=n_p, replace=False, p=weights)
                h_pick = np.empty((cur_b, n_p), dtype=np.int64)
                h_weights = 1.0 / (1.0 + 0.2 * np.arange(n_pool_h))
                h_weights /= np.sum(h_weights)
                for r_i in range(cur_b):
                    h_pick[r_i] = rng.choice(n_pool_h, size=n_p, replace=False, p=h_weights)

                M_b = M_screen[h_pick]  # (cur_b, n_p, n_p)
                dets = np.linalg.det(M_b)
                good_det = np.abs(dets) > 0.25
                if not np.any(good_det):
                    continue
                M_b = M_b[good_det]
                obs_pick = obs_pick[good_det]
                z_idx_b = rng.integers(0, len(q_obs_shifted), size=M_b.shape[0])
                Q_b = np.empty((M_b.shape[0], n_p), dtype=np.float64)
                for zi, (_z_off, q_c, _qcr, _qtc, _qcrm) in enumerate(q_obs_shifted):
                    mask_z = z_idx_b == zi
                    if np.any(mask_z):
                        Q_b[mask_z] = q_c[obs_pick[mask_z]]

                sol_b = np.linalg.solve(M_b, Q_b[..., None])[..., 0]
                diag_ok = np.all((sol_b[:, :3] > q_min_bound) & (sol_b[:, :3] < q_max_bound), axis=1)
                if n_p == 4:
                    if kind == "monoclinic_x":
                        diag_ok &= (sol_b[:, 1] * sol_b[:, 2] - 0.25 * sol_b[:, 3] ** 2) > 0.2 * sol_b[:, 1] * sol_b[:, 2]
                    elif kind == "monoclinic_z":
                        diag_ok &= (sol_b[:, 0] * sol_b[:, 1] - 0.25 * sol_b[:, 3] ** 2) > 0.2 * sol_b[:, 0] * sol_b[:, 1]
                    else:
                        diag_ok &= (sol_b[:, 0] * sol_b[:, 2] - 0.25 * sol_b[:, 3] ** 2) > 0.2 * sol_b[:, 0] * sol_b[:, 2]
                elif n_p == 6:
                    diag_ok &= (sol_b[:, 1] * sol_b[:, 2] - 0.25 * sol_b[:, 3] ** 2) > 0.1 * sol_b[:, 1] * sol_b[:, 2]
                    diag_ok &= (sol_b[:, 0] * sol_b[:, 2] - 0.25 * sol_b[:, 4] ** 2) > 0.1 * sol_b[:, 0] * sol_b[:, 2]
                    diag_ok &= (sol_b[:, 0] * sol_b[:, 1] - 0.25 * sol_b[:, 5] ** 2) > 0.1 * sol_b[:, 0] * sol_b[:, 1]

                if not np.any(diag_ok):
                    continue
                p_ok = sol_b[diag_ok]
                z_ok = z_idx_b[diag_ok]

                for zi, (z_off_val, _q_c, q_c_ref, q_tol_c, q_c_ref_max) in enumerate(q_obs_shifted):
                    mask_zi = z_ok == zi
                    if not np.any(mask_zi):
                        continue
                    p_zi = p_ok[mask_zi]
                    q_pred = p_zi @ M_eval.T
                    hits = np.any(
                        np.abs(q_pred[:, None, :] - q_c_ref[None, :, None]) <= q_tol_c[None, :, None],
                        axis=2,
                    )
                    n_in_rng = np.sum(q_pred <= q_c_ref_max, axis=1)
                    scores = np.sum(hits, axis=1).astype(np.float64) - 0.10 * np.maximum(0, n_in_rng - n_q_ref)
                    scores = np.where(n_in_rng <= max_nin_cap, scores, -1e9)
                    top_b = np.argsort(-scores)[:50]
                    min_sc_b = max(2.0, 0.35 * q_c_ref.size)
                    for ti in top_b:
                        if scores[ti] >= min_sc_b:
                            candidate_seeds.append((float(scores[ti]), p_zi[ti], z_off_val))

            # Degenerate 1D/2D fallback seeds for orthorhombic when (h00)-only / (hk0)-only lines occur
            if n_p == 3:
                q_un = 1.0 / (cfg.min_lp * cfg.min_lp)
                for i_obs in pool_obs_idx[:2]:
                    for z_off, q_c, _qcr, _qtc, _qcrm in q_obs_shifted[:1]:
                        qv = float(q_c[i_obs])
                        for h_val in (1, 2):
                            a_s = qv / float(h_val * h_val)
                            if q_min_bound <= a_s <= q_max_bound:
                                candidate_seeds.append((0.5, np.array([a_s, q_un, q_un], dtype=np.float64), z_off))
                                candidate_seeds.append((0.5, np.array([q_un, a_s, q_un], dtype=np.float64), z_off))
                                candidate_seeds.append((0.5, np.array([q_un, q_un, a_s], dtype=np.float64), z_off))

        # Sort and deduplicate seeds before expensive iterative refinement
        candidate_seeds.sort(key=lambda x: -x[0])
        refined: list[tuple[np.ndarray, float, tuple[float, float, float, float, float, float, float], SpaceGroup, int, int, float, tuple[int, ...]]] = []
        seen_seed_cells: list[tuple[float, tuple[float, ...]]] = []
        max_refine = 60 if n_p >= 4 else (120 if (n_p == 2 and cfg.max_lp > 60.0) else (80 if n_p == 2 else (65 if (n_p == 3 and n_obs > 30) else 45)))
        refined_count = 0

        for _sc, p_seed, z0_seed in candidate_seeds:
            if control_token is not None and getattr(control_token, "is_stopped", False):
                break
            if refined_count >= max_refine:
                break
            ct_seed = _cell_from_g_star(_p_to_g_star(p_seed, kind))
            if not _cell_in_bounds(ct_seed, cfg.min_lp * 0.85, cfg.max_lp * 1.15):
                continue
            assert ct_seed is not None
            vol_s = ct_seed[6]
            sorted_abc = tuple(sorted(ct_seed[:3]))
            if any(
                abs(vol_s - v_prev) / max(vol_s, 1.0) < 0.004
                and sum(abs(u - w) for u, w in zip(sorted_abc, abc_prev)) < 0.06
                for v_prev, abc_prev in seen_seed_cells
            ):
                continue
            seen_seed_cells.append((vol_s, sorted_abc))
            refined_count += 1

            res_ref = self._refine_candidate_svd(p_seed, z0_seed, sg, kind, cfg, hkl_pool=H_pool)
            if res_ref is None:
                continue
            Gs_r, z0_r, ct_r, H_m, obs_m, nc_r, gof_r = res_ref
            uni_r = n_obs - obs_m.size
            status = 2 if cfg.zero_error_active else 1
            axis_counts, ct_out = self._axis_counts_and_singular_cell(H_m, ct_r, n_p, kind)
            refined.append((Gs_r, z0_r, ct_out, sg, status, uni_r, gof_r, axis_counts))

        # Index-2 primitive subcell halving step (recovers primitive P-1 / monoclinic / orthorhombic cells from 2x supercells)
        if n_p in (3, 4, 6) and refined:
            refined.sort(key=lambda item: (item[5], item[2][6] < 0.0, -item[6], item[2][6]))
            sub_candidates: list[tuple[np.ndarray, float, tuple[float, float, float, float, float, float, float], SpaceGroup, int, int, float, tuple[int, ...]]] = []
            for Gs_r, z0_r, ct_r, _sg_r, _st_r, _uni_r, _gof_r, _ac_r in refined[:6]:
                if ct_r[6] <= 0.0:
                    continue
                for p_sub in _generate_index2_subcell_p(Gs_r, sg, kind):
                    ct_sub_chk = _cell_from_g_star(_p_to_g_star(p_sub, kind))
                    if not _cell_in_bounds(ct_sub_chk, cfg.min_lp * 0.85, cfg.max_lp * 1.15):
                        continue
                    res_sub_p = self._refine_candidate_svd(p_sub, z0_r, sg, kind, cfg, hkl_pool=H_pool)
                    if res_sub_p is None:
                        continue
                    Gs_sp, z0_sp, ct_sp, H_msp, obs_msp, _nc_sp, gof_sp = res_sub_p
                    uni_sp = n_obs - obs_msp.size
                    st_sp = 2 if cfg.zero_error_active else 1
                    ac_sp, ct_sp_out = self._axis_counts_and_singular_cell(H_msp, ct_sp, n_p, kind)
                    sub_candidates.append((Gs_sp, z0_sp, ct_sp_out, sg, st_sp, uni_sp, gof_sp, ac_sp))
            refined.extend(sub_candidates)

            # Conditional index-2 supercell expansion on top-3 distinct P cells when unindexed tight-residual lines remain
            if sg.centering == "P" and refined:
                refined.sort(key=lambda item: (item[5], item[2][6] < 0.0, -item[6], item[2][6]))
                sup_candidates: list[tuple[np.ndarray, float, tuple[float, float, float, float, float, float, float], SpaceGroup, int, int, float, tuple[int, ...]]] = []
                seen_sup_bases: list[tuple[float, tuple[float, ...]]] = []
                q_max_sup_chk = (2.0 * math.sin(math.radians(min(89.5, 0.5 * (float(np.max(cfg.obs_th2)) + cfg.max_zero_error + 1.0)))) / cfg.wavelength) ** 2
                for Gs_r, z0_r, ct_r, _sg_r, _st_r, _uni_r, _gof_r, _ac_r in refined:
                    if len(seen_sup_bases) >= 3:
                        break
                    if ct_r[6] <= 0.0:
                        continue
                    s_abc_b = tuple(sorted(ct_r[:3]))
                    if any(abs(ct_r[6] - vp) / max(ct_r[6], 1.0) < 0.004 and sum(abs(u - w) for u, w in zip(s_abc_b, ap)) < 0.06 for vp, ap in seen_sup_bases):
                        continue
                    seen_sup_bases.append((ct_r[6], s_abc_b))

                    H_chk, d_chk = self._fast_hkl_candidates(sg, Gs_r, ct_r, q_max_sup_chk * 1.08)
                    if H_chk.shape[0] == 0:
                        continue
                    sin_chk = np.clip(0.5 * cfg.wavelength / np.maximum(d_chk, 1e-9), -0.999999, 0.999999)
                    th2_chk = 2.0 * np.degrees(np.arcsin(sin_chk)) + z0_r
                    min_d_chk = np.min(np.abs(cfg.obs_th2[:, None] - th2_chk[None, :]), axis=1)
                    tight_thr = max(0.012, 4.0 * float(np.median(min_d_chk)))
                    if int(np.sum(min_d_chk > tight_thr)) == 0:
                        continue

                    for p_sup in _generate_index2_supercell_p(Gs_r, sg, kind):
                        ct_sup_chk = _cell_from_g_star(_p_to_g_star(p_sup, kind))
                        if not _cell_in_bounds(ct_sup_chk, cfg.min_lp * 0.85, cfg.max_lp * 1.15):
                            continue
                        res_sup_p = self._refine_candidate_svd(p_sup, z0_r, sg, kind, cfg, hkl_pool=H_pool)
                        if res_sup_p is None:
                            continue
                        Gs_sp, z0_sp, ct_sp, H_msp, obs_msp, _nc_sp, gof_sp = res_sup_p
                        uni_sp = n_obs - obs_msp.size
                        st_sp = 2 if cfg.zero_error_active else 1
                        ac_sp, ct_sp_out = self._axis_counts_and_singular_cell(H_msp, ct_sp, n_p, kind)
                        sup_candidates.append((Gs_sp, z0_sp, ct_sp_out, sg, st_sp, uni_sp, gof_sp, ac_sp))
                refined.extend(sup_candidates)

        # Extinction subgroup promotion on top 5 distinct refined cells
        if promote_subgroups and sg.number in _BRAVAIS_MINIMAL_NUMS and refined:
            refined.sort(key=lambda item: (item[5], item[2][6] < 0.0, -round(item[6] / (1.0 + 0.0015 * max(item[2][6], 0.0)), 4), item[2][6]))
            fam_key = (sg.crystal_system.lower(), sg.centering.upper())
            sub_nums = _UNIQUE_SGS_BY_FAMILY.get(fam_key, ())
            promoted: list[tuple[np.ndarray, float, tuple[float, float, float, float, float, float, float], SpaceGroup, int, int, float, tuple[int, ...]]] = []
            seen_promo: list[tuple[float, tuple[float, ...]]] = []
            for Gs_r, z0_r, ct_r, _sg_r, _st_r, uni_r, gof_r, axis_counts in refined:
                if len(seen_promo) >= 5:
                    break
                if ct_r[6] <= 0.0:
                    continue
                s_abc = tuple(sorted(ct_r[:3]))
                if any(abs(ct_r[6] - v_p) / max(ct_r[6], 1.0) < 0.004 and sum(abs(u - w) for u, w in zip(s_abc, a_p)) < 0.06 for v_p, a_p in seen_promo):
                    continue
                seen_promo.append((ct_r[6], s_abc))
                p_cur = _g_star_to_p(Gs_r, kind)
                nc_r = max(1, int(round(float(n_obs - uni_r) / max(gof_r * 2e-3, 1e-6))))
                # Compute exact nc_r for comparison
                res_base_chk = self._refine_candidate_svd(p_cur, z0_r, sg, kind, cfg, hkl_pool=H_pool)
                if res_base_chk is not None:
                    nc_r = res_base_chk[5]
                for sub_num in sub_nums:
                    if sub_num == sg.number:
                        continue
                    try:
                        sg_sub = SpaceGroup.from_number(sub_num, data_reg=self.data_reg)
                    except ValueError:
                        continue
                    p_sub_list = [p_cur]
                    src_c = sg.centering.upper()
                    dst_c = sg_sub.centering.upper()
                    _orth_ax = {"A": 0, "B": 1, "C": 2}
                    if kind == "orthorhombic" and src_c != dst_c and src_c in _orth_ax and dst_c in _orth_ax:
                        s_ax = _orth_ax[src_c]
                        d_ax = _orth_ax[dst_c]
                        o_src = [i for i in (0, 1, 2) if i != s_ax]
                        o_dst = [i for i in (0, 1, 2) if i != d_ax]
                        p_sub_list = []
                        for p0, p1 in ((o_src[0], o_src[1]), (o_src[1], o_src[0])):
                            perm_i = [0, 0, 0]
                            perm_i[d_ax] = s_ax
                            perm_i[o_dst[0]] = p0
                            perm_i[o_dst[1]] = p1
                            p_sub_list.append(p_cur[perm_i])
                    for p_sub_cand in p_sub_list:
                        res_sub = self._refine_candidate_svd(p_sub_cand, z0_r, sg_sub, kind, cfg)
                        if res_sub is None:
                            continue
                        Gs_s, z0_s, ct_s, H_ms, obs_ms, nc_s, gof_s = res_sub
                        uni_s = n_obs - obs_ms.size
                        if uni_s <= uni_r and nc_s < nc_r and gof_s >= gof_r * 0.98:
                            st_sub = 3 if cfg.zero_error_active else 4
                            ac_s, ct_s_out = self._axis_counts_and_singular_cell(H_ms, ct_s, n_p, kind)
                            promoted.append((Gs_s, z0_s, ct_s_out, sg_sub, st_sub, uni_s, gof_s, ac_s))
            refined.extend(promoted)

        return refined

    def _build_reflection_table(
        self,
        sg: SpaceGroup,
        cell_tuple: tuple[float, float, float, float, float, float, float],
        z0: float,
        cfg: IndexingConfig,
    ) -> tuple[dict[str, Any], ...]:
        """Build detailed reflection table rows (`h,k,l,dc,do,do-dc,2Thc,2Tho,2Tho-2Thc`) for `.ndx`/`.det`."""
        a, b, c, al, be, ga, _vol = cell_tuple
        if a <= 0 or b <= 0 or c <= 0 or cfg.obs_th2.size == 0:
            return ()
        lam = cfg.wavelength
        max_obs_corr = min(179.0, float(np.max(cfg.obs_th2)) - z0)
        d_min = 0.5 * lam / max(math.sin(math.radians(0.5 * max_obs_corr)), 1e-6)
        try:
            tab = generate_hkls(sg, UnitCell(a, b, c, al, be, ga), d_min=d_min * 0.98, merge_friedel=True)
        except Exception:
            return ()

        sin_c = np.clip(0.5 * lam / np.maximum(tab.d_spacing, 1e-9), -0.999999, 0.999999)
        th2_c = 2.0 * np.degrees(np.arcsin(sin_c)) + z0

        # Match each observed line to nearest calculated reflection within max_th2_error
        obs_matched: dict[int, int] = {}
        uni_obs: list[int] = []
        for oi in range(cfg.obs_th2.size):
            diffs = np.abs(th2_c - cfg.obs_th2[oi])
            ci = int(np.argmin(diffs))
            if diffs[ci] <= cfg.max_th2_error:
                obs_matched[ci] = oi
            else:
                uni_obs.append(oi)

        rows: list[tuple[float, dict[str, Any]]] = []
        for ci in range(len(tab)):
            tc = float(th2_c[ci])
            dc = float(tab.d_spacing[ci])
            oi = obs_matched.get(ci)
            row: dict[str, Any] = {
                "h": int(tab.h[ci]),
                "k": int(tab.k[ci]),
                "l": int(tab.l[ci]),
                "dc": dc,
                "th2c": tc,
                "do": float(cfg.obs_d[oi]) if oi is not None else None,
                "th2o": float(cfg.obs_th2[oi]) if oi is not None else None,
                "is_uni": False,
            }
            rows.append((tc, row))

        for oi in uni_obs:
            to = float(cfg.obs_th2[oi])
            rows.append(
                (
                    to,
                    {
                        "h": None,
                        "k": None,
                        "l": None,
                        "dc": None,
                        "th2c": None,
                        "do": float(cfg.obs_d[oi]),
                        "th2o": to,
                        "is_uni": True,
                    },
                )
            )
        rows.sort(key=lambda x: x[0])
        return tuple(r for _, r in rows)

    @staticmethod
    def _format_solution_row(sol: IndexingSolution, has_zero: bool) -> str:
        counts_str = "  ".join(str(c) for c in sol.axis_counts) if sol.axis_counts else (
            f"{sol.nc or 0}  {sol.no or 0}"
        )
        if has_zero:
            z_val = 0.0 if sol.zero is None else sol.zero
            return (
                f"{sol.rank:4d}) {sol.space_group:<9s}{sol.status:2d}{sol.uni:4d}"
                f"{sol.volume:12.3f}{sol.gof:9.2f}{z_val:9.4f}"
                f"{sol.a:11.4f}{sol.b:11.4f}{sol.c:11.4f}"
                f"{sol.al:11.3f}{sol.be:11.3f}{sol.ga:11.3f} ' ===  {counts_str}"
            )
        return (
            f"{sol.rank:4d}) {sol.space_group:<9s}{sol.status:2d}{sol.uni:4d}"
            f"{sol.volume:12.3f}{sol.gof:9.2f}"
            f"{sol.a:11.4f}{sol.b:11.4f}{sol.c:11.4f}"
            f"{sol.al:11.3f}{sol.be:11.3f}{sol.ga:11.3f} ' ===  {counts_str}"
        )

    @classmethod
    def _format_reflection_table_block(cls, sol: IndexingSolution, has_zero: bool) -> list[str]:
        lines = [
            "=" * 70,
            cls._format_solution_row(sol, has_zero),
            "",
            "   h   k   l       dc       do    do-dc     2Thc     2Tho   2Tho-2Thc",
        ]
        for r in sol.reflection_rows:
            if r.get("is_uni"):
                lines.append(
                    f"                  UNI{r['do']:9.3f}                  {r['th2o']:9.3f}"
                )
            elif r.get("do") is not None:
                do_dc = r["do"] - r["dc"]
                t_diff = r["th2o"] - r["th2c"]
                lines.append(
                    f"{r['h']:4d}{r['k']:4d}{r['l']:4d}"
                    f"{r['dc']:9.3f}{r['do']:9.3f}{do_dc:9.3f}"
                    f"{r['th2c']:9.3f}{r['th2o']:9.3f}{t_diff:10.3f}"
                )
            else:
                lines.append(f"{r['h']:4d}{r['k']:4d}{r['l']:4d}{r['dc']:9.3f}")
        return lines

    def format_ndx(self, result: IndexingResult) -> str:
        """Format solutions and top reflection tables in TOPAS `.ndx` syntax."""
        lines = [
            "' Indexing method - Alan Coelho (2003), J. Appl. Cryst. 36, 86-95",
            f"' Time: {result.elapsed_seconds:.6g} seconds",
            "",
        ]
        if result.has_zero_error:
            lines.append("     'Sg     Status UNI      Vol       Gof     Zero      Lps...")
            lines.append("")
            lines.append("Indexing_Solutions_With_Zero_Error_2 {")
        else:
            lines.append("     'Sg     Status UNI      Vol       Gof     Lps...")
            lines.append("")
            lines.append("Indexing_Solutions_2 {")

        for sol in result.solutions:
            lines.append("  " + self._format_solution_row(sol, result.has_zero_error))
        lines.append("}")

        detailed = [s for s in result.solutions[:20] if s.reflection_rows]
        if detailed:
            lines.append("/*")
            for sol in detailed:
                lines.extend(self._format_reflection_table_block(sol, result.has_zero_error))
            lines.append("*/")
        return "\n".join(lines) + "\n"

    def format_det(self, result: IndexingResult) -> str:
        """Format detailed reflection comparison tables in TOPAS `.det` syntax."""
        lines = ["", "/*"]
        for sol in result.solutions:
            lines.extend(self._format_reflection_table_block(sol, result.has_zero_error))
        lines.append("*/")
        return "\n".join(lines) + "\n"

    def run(
        self,
        doc: InpDocument,
        *,
        base_dir: Path | None = None,
        config: SolverConfig | None = None,
        write_files: bool = False,
        out_dir: Path | None = None,
        control_token: Any = None,
        on_iteration: Any = None,
    ) -> IndexingResult:
        t0 = time.perf_counter()
        validate_indexing_inp(doc, data_reg=self.data_reg)
        cfg = self.parse_config(doc, config=config)

        # Case 1: `.det` reprocessing mode (`Indexing_Solutions*` block present)
        if cfg.input_solutions:
            has_zero = cfg.zero_error_active or any("ndx_ze" in row for row in cfg.input_solutions)
            sols: list[IndexingSolution] = []
            for idx, row in enumerate(cfg.input_solutions):
                sg_raw = str(row.get("ndx_sg", "P1"))
                sg = SpaceGroup.from_symbol(sg_raw, data_reg=self.data_reg)
                a = float(row.get("ndx_alp", -999.0))
                b = float(row.get("ndx_blp", -999.0))
                c = float(row.get("ndx_clp", -999.0))
                al = float(row.get("ndx_allp", 90.0))
                be = float(row.get("ndx_belp", 90.0))
                ga = float(row.get("ndx_galp", 90.0))
                vol = float(row.get("ndx_vol", -999.0))
                ze = float(row["ndx_ze"]) if "ndx_ze" in row else (0.0 if has_zero else None)
                refl_rows = (
                    self._build_reflection_table(sg, (a, b, c, al, be, ga, vol), ze or 0.0, cfg)
                    if (a > 0 and b > 0 and c > 0)
                    else ()
                )
                sols.append(
                    IndexingSolution(
                        rank=int(row.get("rank", idx)),
                        space_group=_format_sg_symbol(sg),
                        status=int(round(float(row.get("ndx_status", 1)))),
                        uni=int(round(float(row.get("ndx_uni", 0)))),
                        volume=vol,
                        gof=float(row.get("ndx_gof", 0.0)),
                        zero=ze,
                        a=a,
                        b=b,
                        c=c,
                        al=al,
                        be=be,
                        ga=ga,
                        nc=sum(1 for r in refl_rows if not r.get("is_uni")),
                        no=int(cfg.obs_th2.size),
                        reflection_rows=refl_rows,
                    )
                )
            res = IndexingResult(
                solutions=sols,
                elapsed_seconds=time.perf_counter() - t0,
                has_zero_error=has_zero,
                wavelength=cfg.wavelength,
                n_observed=int(cfg.obs_th2.size),
            )
            res.det_text = self.format_det(res)
            if write_files:
                target_dir = out_dir or base_dir or Path(".")
                stem = Path(doc.source_name).stem if (doc.source_name and not doc.source_name.startswith("<")) else "indexing"
                det_path = target_dir / f"{stem}.det"
                det_path.write_text(res.det_text, encoding="utf-8")
                res.det_path = det_path
            return res

        # Case 2: Standard Coelho powder indexing
        if cfg.obs_th2.size < 2:
            raise IndexingError(
                f"Powder indexing requires at least 2 observed reflection lines, got {cfg.obs_th2.size}."
            )

        sg_tokens = cfg.try_space_groups or ("196", "197", "195", "146", "143", "79", "75", "22", "23", "21", "16", "5", "3", "2")
        trial_sgs: list[SpaceGroup] = []
        seen_sg_ids: set[str] = set()
        for tok in sg_tokens:
            sg_obj = SpaceGroup.from_symbol(tok, data_reg=self.data_reg)
            sid = sg_obj.setting_id or sg_obj.hm_symbol
            if sid not in seen_sg_ids:
                seen_sg_ids.add(sid)
                trial_sgs.append(sg_obj)

        rng = np.random.default_rng(cfg.seed)
        raw_hits: list[
            tuple[np.ndarray, float, tuple[float, float, float, float, float, float, float], SpaceGroup, int, int, float, tuple[int, ...]]
        ] = []

        # Group trial SGs by Bravais family to avoid repeating identical cell searches across 30+ extinction SGs
        families: dict[tuple[str, str, str], list[SpaceGroup]] = {}
        for sg_obj in trial_sgs:
            fkey = (sg_obj.crystal_system.lower(), sg_obj.centering.upper(), str(sg_obj.rhombohedral_hexagonal or ""))
            families.setdefault(fkey, []).append(sg_obj)

        stopped = False
        for fam_idx, fam_sgs in enumerate(families.values()):
            if control_token is not None and getattr(control_token, "is_stopped", False):
                stopped = True
                break
            if len(fam_sgs) == 1:
                raw_hits.extend(
                    self._search_sg(
                        fam_sgs[0],
                        cfg,
                        rng,
                        promote_subgroups=True,
                        control_token=control_token,
                    )
                )
            else:
                # Choose symmorphic/least-extinct SG in family for cell discovery
                base_sg = next((s for s in fam_sgs if s.number in _BRAVAIS_MINIMAL_NUMS), fam_sgs[-1])
                fam_hits = self._search_sg(
                    base_sg,
                    cfg,
                    rng,
                    promote_subgroups=False,
                    control_token=control_token,
                )
                fam_hits.sort(key=lambda item: (item[2][6] < 0.0, -round(item[6] / (1.0 + 0.0005 * max(item[2][6], 0.0)), 4), item[5], item[2][6]))
                # Deduplicate top 12 distinct cells for cross-evaluation across all SGs in family
                top_cells: list[tuple[np.ndarray, float, tuple[float, float, float, float, float, float, float], tuple[int, ...]]] = []
                for item in fam_hits:
                    Gs_c, z0_c, ct_c, _s_c, _st, _u, _g, ac_c = item
                    if any(
                        abs(ct_c[6] - p_ct[6]) / max(abs(ct_c[6]), 1.0) < 0.002
                        and sum(abs(u - w) for u, w in zip(sorted(ct_c[:3]), sorted(p_ct[:3]))) < 0.04
                        for _, _, p_ct, _ in top_cells
                    ):
                        continue
                    top_cells.append((Gs_c, z0_c, ct_c, ac_c))
                    if len(top_cells) >= 12:
                        break
                base_id = base_sg.setting_id or base_sg.hm_symbol
                if base_id in {s.setting_id or s.hm_symbol for s in fam_sgs}:
                    raw_hits.extend(fam_hits)
                kind = _param_kind_for_sg(base_sg)
                n_p_fam = {"cubic": 1, "tetragonal": 2, "hexagonal": 2, "rhombohedral": 2, "orthorhombic": 3}.get(
                    kind, 4 if kind.startswith("monoclinic") else 6
                )
                for sg_sub in fam_sgs:
                    if control_token is not None and getattr(control_token, "is_stopped", False):
                        stopped = True
                        break
                    if (sg_sub.setting_id or sg_sub.hm_symbol) == base_id and base_id in {s.setting_id or s.hm_symbol for s in fam_sgs}:
                        continue
                    src_c = base_sg.centering.upper()
                    dst_c = sg_sub.centering.upper()
                    _orth_ax = {"A": 0, "B": 1, "C": 2}
                    for Gs_c, z0_c, _ct_c, _ac_c in top_cells:
                        if control_token is not None and getattr(control_token, "is_stopped", False):
                            stopped = True
                            break
                        p_base = _g_star_to_p(Gs_c, kind)
                        p_sub_list = [p_base]
                        if kind == "orthorhombic" and src_c != dst_c and src_c in _orth_ax and dst_c in _orth_ax:
                            s_ax = _orth_ax[src_c]
                            d_ax = _orth_ax[dst_c]
                            o_src = [i for i in (0, 1, 2) if i != s_ax]
                            o_dst = [i for i in (0, 1, 2) if i != d_ax]
                            p_sub_list = []
                            for p0, p1 in ((o_src[0], o_src[1]), (o_src[1], o_src[0])):
                                perm_i = [0, 0, 0]
                                perm_i[d_ax] = s_ax
                                perm_i[o_dst[0]] = p0
                                perm_i[o_dst[1]] = p1
                                p_sub_list.append(p_base[perm_i])
                        for p_sub_cand in p_sub_list:
                            res_sub = self._refine_candidate_svd(p_sub_cand, z0_c, sg_sub, kind, cfg)
                            if res_sub is None:
                                continue
                            Gs_s, z0_s, ct_s, H_ms, obs_ms, _nc_s, gof_s = res_sub
                            uni_s = cfg.obs_th2.size - obs_ms.size
                            st_sub = 2 if cfg.zero_error_active else 1
                            ac_s, ct_s_out = self._axis_counts_and_singular_cell(H_ms, ct_s, n_p_fam, kind)
                            raw_hits.append((Gs_s, z0_s, ct_s_out, sg_sub, st_sub, uni_s, gof_s, ac_s))
                    if stopped:
                        break
            if control_token is not None and getattr(control_token, "is_stopped", False):
                stopped = True
                break
            if on_iteration is not None:
                best_gof_now = max((float(item[6]) for item in raw_hits), default=0.0)
                if on_iteration({"cycle": 1, "iter": fam_idx + 1, "gof": best_gof_now}) is False:
                    stopped = True
                    break

        # Deduplicate solutions by (sg_symbol, volume, sorted_abc, status), preferring full-3D & highest GoF (consistent with Coelho 2003)
        raw_hits.sort(
            key=lambda item: (
                item[2][6] < 0.0,
                -round(
                    (item[6] * (1.0 + 0.008 * math.log(max(len(item[3].ops), 1))))
                    / (1.0 + 0.0005 * max(item[2][6], 0.0)),
                    4,
                ),
                item[5],
                item[2][6],
            )
        )
        deduped: list[
            tuple[np.ndarray, float, tuple[float, float, float, float, float, float, float], SpaceGroup, int, int, float, tuple[int, ...]]
        ] = []
        seen_keys: list[tuple[str, float, tuple[float, float, float]]] = []
        for item in raw_hits:
            _gs, _z0, ct, sg_obj, _st, _uni, _gof, _ac = item
            s_sym = _format_sg_symbol(sg_obj)
            s_abc = (round(ct[0], 3), round(ct[1], 3), round(ct[2], 3))
            vol = ct[6]
            is_dup = any(
                k_sym == s_sym
                and abs(k_vol - vol) / max(abs(vol), 1.0) < 0.002
                and sum(abs(u - w) for u, w in zip(k_abc, s_abc)) < 0.03
                for k_sym, k_vol, k_abc in seen_keys
            )
            if is_dup:
                continue
            seen_keys.append((s_sym, vol, s_abc))
            deduped.append(item)
            if len(deduped) >= cfg.max_solutions:
                break

        sols_out: list[IndexingSolution] = []
        for rank, (_gs, z0, ct, sg_obj, status, uni, gof, axis_counts) in enumerate(deduped):
            a, b, c, al, be, ga, vol = ct
            refl_rows = self._build_reflection_table(sg_obj, ct, z0, cfg) if rank < 20 else ()
            if a > 0 and b > 0 and c > 0 and cfg.obs_th2.size > 0:
                th2_c_rows = sorted(float(r["th2c"]) for r in refl_rows if not r.get("is_uni") and r.get("th2c") is not None and float(r["th2c"]) <= float(np.max(cfg.obs_th2)) + cfg.max_th2_error)
                if th2_c_rows:
                    res_tol = max(1e-4, float(cfg.th2_resolution))
                    nc_val = 1 + sum(1 for ii in range(1, len(th2_c_rows)) if (th2_c_rows[ii] - th2_c_rows[ii - 1]) >= res_tol)
                else:
                    nc_val = max(1, int(cfg.obs_th2.size))
            else:
                nc_val = max(1, int(cfg.obs_th2.size))
            sols_out.append(
                IndexingSolution(
                    rank=rank,
                    space_group=_format_sg_symbol(sg_obj),
                    status=status,
                    uni=uni,
                    volume=vol,
                    gof=gof,
                    zero=z0 if cfg.zero_error_active else None,
                    a=a,
                    b=b,
                    c=c,
                    al=al,
                    be=be,
                    ga=ga,
                    nc=nc_val,
                    no=int(cfg.obs_th2.size),
                    axis_counts=axis_counts,
                    reflection_rows=refl_rows,
                )
            )

        result = IndexingResult(
            solutions=sols_out,
            elapsed_seconds=time.perf_counter() - t0,
            has_zero_error=cfg.zero_error_active,
            wavelength=cfg.wavelength,
            n_observed=int(cfg.obs_th2.size),
        )
        result.ndx_text = self.format_ndx(result)

        if write_files:
            target_dir = out_dir or base_dir or Path(".")
            if cfg.file_name_for_best_solutions:
                ndx_path = Path(cfg.file_name_for_best_solutions)
                if not ndx_path.is_absolute():
                    ndx_path = target_dir / ndx_path
            else:
                stem = Path(doc.source_name).stem if (doc.source_name and not doc.source_name.startswith("<")) else "indexing"
                ndx_path = target_dir / f"{stem}.ndx"
            ndx_path.parent.mkdir(parents=True, exist_ok=True)
            ndx_path.write_text(result.ndx_text, encoding="utf-8")
            result.ndx_path = ndx_path

        return result


# ---------------------------------------------------------------------------
# `lp_search` Engine
# ---------------------------------------------------------------------------


class LpSearchEngine:
    """Global-to-local unit-cell search inside `hkl_Is` (`lp_search`) before Pawley/Le Bail."""

    def __init__(self, data_reg: DataRegistry | None = None) -> None:
        self.data_reg = data_reg or get_default_registry()

    def _extract_search_bounds(
        self,
        doc: InpDocument,
        hkl_node: HklIsNode,
        sg: SpaceGroup,
    ) -> tuple[list[tuple[str, ParamDef, float, float]], tuple[float, float]]:
        free_params = sg.lattice_constraints().free_params
        bounds: list[tuple[str, ParamDef, float, float]] = []
        id_values = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
        ctx = build_scoped_eval_context(doc, id_values, scope_node=hkl_node)

        for pname in free_params:
            pdef = hkl_node.node_params.get(pname)
            if pdef is None or pdef.expr is not None or not pdef.is_refined:
                continue
            min_attr = pdef.attrs.get("min")
            max_attr = pdef.attrs.get("max")
            if min_attr is None or max_attr is None:
                raise IndexingError(
                    f"lp_search requires finite 'min' and 'max' bounds on free lattice parameter {pname!r}."
                )
            ctx.reserved["Val"] = float(pdef.initial_value)
            lo = float(min_attr.expr.eval_float(ctx))
            hi = float(max_attr.expr.eval_float(ctx))
            is_angle = pname in ("al", "be", "ga")
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise IndexingError(f"lp_search invalid bounds for {pname!r}: min={lo}, max={hi}.")
            if not is_angle and lo <= 0.0:
                raise IndexingError(f"lp_search minimum for cell axis {pname!r} must be > 0, got {lo}.")
            if is_angle and (lo <= 10.0 or hi >= 170.0):
                raise IndexingError(f"lp_search angle bounds for {pname!r} must be in (10, 170), got [{lo}, {hi}].")
            bounds.append((pname, pdef, lo, hi))

        if not bounds:
            raise IndexingError("lp_search requires at least one refined lattice parameter with min/max bounds.")

        vol_lo = 0.0
        vol_hi = math.inf
        vdef = hkl_node.node_params.get("volume")
        if vdef is not None:
            ctx.reserved["Val"] = float(vdef.initial_value)
            if "min" in vdef.attrs:
                vol_lo = float(vdef.attrs["min"].expr.eval_float(ctx))
            if "max" in vdef.attrs:
                vol_hi = float(vdef.attrs["max"].expr.eval_float(ctx))
            if vol_lo < 0.0 or vol_hi <= 0.0 or vol_lo > vol_hi:
                raise IndexingError(f"lp_search invalid volume bounds: min={vol_lo}, max={vol_hi}.")

        return bounds, (vol_lo, vol_hi)

    @staticmethod
    def _cell_params_from_vector(
        sg: SpaceGroup,
        hkl_node: HklIsNode,
        doc: InpDocument,
        free_names: Sequence[str],
        vals: Sequence[float],
    ) -> dict[str, float]:
        lc = sg.lattice_constraints()
        base: dict[str, float | None] = {k: None for k in ("a", "b", "c", "al", "be", "ga")}
        expr_pdefs: dict[str, ParamDef] = {}
        for k in ("a", "b", "c", "al", "be", "ga"):
            p = hkl_node.node_params.get(k)
            if isinstance(p, ParamDef):
                if p.expr is None:
                    base[k] = float(p.initial_value)
                else:
                    expr_pdefs[k] = p
        for name, v in zip(free_names, vals):
            base[name] = float(v)
        if base["a"] is None and "a" not in expr_pdefs:
            base["a"] = 10.0

        if expr_pdefs:
            id_values = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None}
            for _pass in range(len(expr_pdefs) + 1):
                name_overrides: dict[str, float] = {}
                for k, v in base.items():
                    if v is not None:
                        name_overrides[k] = float(v)
                        pk = hkl_node.node_params.get(k)
                        if isinstance(pk, ParamDef):
                            id_values[pk.id] = float(v)
                progressed = False
                for k, pdef in list(expr_pdefs.items()):
                    if pdef.expr is None:
                        continue
                    try:
                        ctx = build_scoped_eval_context(
                            doc,
                            id_values,
                            name_overrides=name_overrides,
                            scope_node=pdef.owner_node or hkl_node,
                        )
                        val_ev = float(pdef.expr.eval_float(ctx))
                        if math.isfinite(val_ev):
                            base[k] = val_ev
                            progressed = True
                    except Exception:
                        continue
                if not progressed:
                    break

        for k in ("b", "c"):
            if base[k] is None and k not in lc.tied_lengths:
                base[k] = 10.0
        return sg.apply_lattice_defaults(base, use_system_angles=True)  # type: ignore[arg-type]

    @staticmethod
    def _batch_volumes(cells: np.ndarray) -> np.ndarray:
        """Compute cell volumes for `(N, 6)` array `(a, b, c, al, be, ga)`."""
        a, b, c = cells[:, 0], cells[:, 1], cells[:, 2]
        al = np.radians(cells[:, 3])
        be = np.radians(cells[:, 4])
        ga = np.radians(cells[:, 5])
        ca, cb, cg = np.cos(al), np.cos(be), np.cos(ga)
        det = np.maximum(0.0, 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg)
        return a * b * c * np.sqrt(det)

    @staticmethod
    def _batch_g_star_rows(cells: np.ndarray) -> np.ndarray:
        """Return `(N, 6)` rows `[G00, G11, G22, 2*G12, 2*G02, 2*G01]` for `(N, 6)` cells."""
        a, b, c = cells[:, 0], cells[:, 1], cells[:, 2]
        al = np.radians(cells[:, 3])
        be = np.radians(cells[:, 4])
        ga = np.radians(cells[:, 5])
        ca, cb, cg = np.cos(al), np.cos(be), np.cos(ga)
        sa, sb, sg = np.sin(al), np.sin(be), np.sin(ga)
        det = np.maximum(1e-12, 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg)
        v = a * b * c * np.sqrt(det)
        v2 = v * v
        g00 = (b * c * sa) ** 2 / v2
        g11 = (a * c * sb) ** 2 / v2
        g22 = (a * b * sg) ** 2 / v2
        g12 = (a * a * b * c * (cb * cg - ca)) / v2
        g02 = (a * b * b * c * (ca * cg - cb)) / v2
        g01 = (a * b * c * c * (ca * cb - cg)) / v2
        return np.column_stack([g00, g11, g22, 2.0 * g12, 2.0 * g02, 2.0 * g01])

    @staticmethod
    def _resolve_zero_error_pdef(doc: InpDocument, xdd_node: AstNode) -> ParamDef | None:
        for key in ("th2_offset", "zero_error"):
            cand = xdd_node.node_params.get(key)
            if not isinstance(cand, ParamDef):
                continue
            if cand.expr is None:
                return cand
            if isinstance(cand.expr, VarNode):
                vname = cand.expr.name
                for p in reversed(doc.params.all_params):
                    if p.name == vname and p.expr is None:
                        return p
        return None

    def search_phase(
        self,
        doc: InpDocument,
        hkl_node: HklIsNode,
        xdd_node: AstNode,
        *,
        base_dir: Path | None = None,
        config: SolverConfig | None = None,
        zoomed_range: tuple[float, float] | None = None,
        control_token: Any = None,
    ) -> LpSearchResult:
        from crystra.solver.pawley_lebail import safe_build_xdd_context
        from crystra.solver.rietveld import RietveldModel
        from crystra.solver.lsq_lm import run_lm

        cfg = config or SolverConfig.from_inp(doc)
        sg_sym = str(hkl_node.space_group or hkl_node.attrs.get("space_group") or "").strip()
        if not sg_sym:
            raise IndexingError("lp_search requires space_group on hkl_Is phase.")
        sg = SpaceGroup.from_symbol(sg_sym, data_reg=self.data_reg)
        bounds, (vol_lo, vol_hi) = self._extract_search_bounds(doc, hkl_node, sg)

        xdd_ctx = safe_build_xdd_context(doc, xdd_node, base_dir=base_dir, data_reg=self.data_reg)
        x_raw = np.asarray(xdd_ctx.x_grid, dtype=np.float64)
        y_raw = np.asarray(xdd_ctx.y_obs, dtype=np.float64)
        fmask = np.ones(x_raw.shape, dtype=bool)
        if getattr(xdd_ctx, "window", None) is not None and getattr(xdd_ctx.window, "fit_mask", None) is not None:
            wmask = np.asarray(xdd_ctx.window.fit_mask, dtype=bool)
            if wmask.shape == x_raw.shape:
                fmask &= wmask
        if zoomed_range is not None:
            zlo, zhi = float(zoomed_range[0]), float(zoomed_range[1])
            fmask &= (x_raw >= zlo) & (x_raw <= zhi)
        inc_idx = np.flatnonzero(fmask)
        if inc_idx.size < 5:
            raise IndexingError("lp_search requires at least 5 diffraction data points.")
        i0, i1 = int(inc_idx[0]), int(inc_idx[-1])
        x_obs = x_raw[i0 : i1 + 1]
        y_clean = y_raw[i0 : i1 + 1].copy()
        f_span = fmask[i0 : i1 + 1]
        if not np.all(f_span):
            y_clean[~f_span] = np.interp(x_obs[~f_span], x_obs[f_span], y_clean[f_span])
        lam = float(xdd_ctx.lam_a)

        # Baseline-agnostic smoothed peak envelope (zeroed inside excluded gaps)
        win = max(9, min(max(9, x_obs.size // 12), 121))
        if win % 2 == 0:
            win += 1
        win = min(win, x_obs.size if x_obs.size % 2 == 1 else x_obs.size - 1)
        bkg_est = percentile_filter(y_clean, percentile=15, size=max(3, win), mode="nearest")
        bkg_est = gaussian_filter1d(bkg_est, sigma=max(1.0, win / 5.0), mode="nearest")
        y_net = np.maximum(0.0, y_clean - bkg_est)
        y_max = max(float(np.max(y_net)), 1e-12)
        dx_med = max(float(np.median(np.diff(x_obs))), 1e-4)
        env = gaussian_filter1d(y_net / y_max, sigma=max(1.5, 0.14 / dx_med), mode="nearest")
        if not np.all(f_span):
            env[~f_span] = 0.0
        env /= max(float(np.max(env)), 1e-12)

        obs_peaks_all = PeakSearchEngine().search_peaks(x_obs, y_clean, wavelength=lam, max_peaks=80)
        obs_peaks = [
            p for p in obs_peaks_all
            if f_span[int(np.argmin(np.abs(x_obs - p.two_theta)))]
        ]
        obs_peaks_low = sorted(obs_peaks, key=lambda p: p.two_theta)[:36]
        obs_pk_th2 = np.array([p.two_theta for p in obs_peaks_low], dtype=np.float64)
        obs_pk_int = np.array([p.intensity for p in obs_peaks_low], dtype=np.float64)
        if obs_pk_int.size > 0:
            obs_pk_w = obs_pk_int / max(float(np.sum(obs_pk_int)), 1e-12)
        else:
            obs_pk_w = np.zeros(0, dtype=np.float64)

        # Sample candidate cells within [lo, hi]^d and [vol_lo, vol_hi]
        dim = len(bounds)
        free_names = [b[0] for b in bounds]
        lo_arr = np.array([b[2] for b in bounds], dtype=np.float64)
        hi_arr = np.array([b[3] for b in bounds], dtype=np.float64)
        run_idx_attr = getattr(doc, "_run_idx", None)
        run_idx_val = int(run_idx_attr or 0)
        seed_val = int(cfg.seed) if cfg.seed is not None else (12345 + run_idx_val)
        rng = np.random.default_rng(seed_val)

        ze_pdef = self._resolve_zero_error_pdef(doc, xdd_node)
        orig_ze_val = float(ze_pdef.initial_value) if (isinstance(ze_pdef, ParamDef) and ze_pdef.expr is None) else None
        ze_refined = isinstance(ze_pdef, ParamDef) and ze_pdef.expr is None and ze_pdef.is_refined

        other_phases = [
            c for c in xdd_node.children
            if c is not hkl_node and getattr(c, "node_type", None) in ("str", "hkl_Is", "d_Is", "xo_Is")
        ]

        valid_vecs: list[np.ndarray] = []
        seed_entries: list[tuple[int, float, float | None]] = []
        # Include starting vector if inside bounds
        init_vec = np.array([float(b[1].initial_value) for b in bounds], dtype=np.float64)
        init_clipped = np.clip(init_vec, lo_arr, hi_arr)
        valid_vecs.append(init_clipped)

        # Fast peak-indexing seeds when >= 4 prominent peaks are detected
        if obs_pk_th2.size >= 4:
            try:
                th2_use = np.sort(obs_pk_th2)[:24]
                if not ze_refined and orig_ze_val is not None and abs(orig_ze_val) > 1e-6:
                    th2_use = np.clip(th2_use - orig_ze_val, 0.2, 179.0)
                d_use = lam / (2.0 * np.maximum(np.sin(np.radians(0.5 * th2_use)), 1e-8))
                q_use = 1.0 / np.maximum(d_use * d_use, 1e-12)
                idx_cfg = IndexingConfig(
                    wavelength=lam,
                    zero_error_active=ze_refined,
                    max_zero_error=0.60,
                    min_lp=max(1.5, float(np.min(lo_arr)) * 0.9),
                    max_lp=max(5.0, float(np.max(hi_arr)) * 1.05),
                    max_nc_on_no=18.0,
                    max_solutions=16,
                    max_th2_error=0.16,
                    seed=seed_val,
                    obs_q=q_use,
                    obs_th2=th2_use,
                    obs_d=d_use,
                    obs_i=np.ones_like(q_use) * 100.0,
                    obs_good=np.zeros(q_use.size, dtype=bool),
                    max_uni_fraction=0.45 if other_phases else 0.25,
                )
                idx_hits = IndexingEngine(self.data_reg)._search_sg(sg, idx_cfg, rng, promote_subgroups=False)
                idx_hits.sort(key=lambda item: (item[5], item[2][6] < 0.0, -item[6], item[2][6]))
                cs_low = sg.crystal_system.lower()
                for _gs, z0_hit, ct_hit, _s_h, _st, _u, _g, _ac in idx_hits[:12]:
                    a_h, b_h, c_h, al_h, be_h, ga_h, v_h = ct_hit
                    if v_h <= 0.0:
                        continue
                    perm_dicts = [{"a": a_h, "b": b_h, "c": c_h, "al": al_h, "be": be_h, "ga": ga_h}]
                    if cs_low == "orthorhombic":
                        for pa, pb, pc in (
                            (a_h, c_h, b_h), (b_h, a_h, c_h),
                            (b_h, c_h, a_h), (c_h, a_h, b_h), (c_h, b_h, a_h),
                        ):
                            perm_dicts.append({"a": pa, "b": pb, "c": pc, "al": al_h, "be": be_h, "ga": ga_h})
                    elif cs_low == "monoclinic":
                        perm_dicts.append({"a": c_h, "b": b_h, "c": a_h, "al": al_h, "be": be_h, "ga": ga_h})
                    for cdict in perm_dicts:
                        cand_v = np.array([cdict[fn] for fn in free_names], dtype=np.float64)
                        if np.all((cand_v >= lo_arr * 0.98) & (cand_v <= hi_arr * 1.02)):
                            cand_c = np.clip(cand_v, lo_arr, hi_arr)
                            cp_c = self._cell_params_from_vector(sg, hkl_node, doc, free_names, cand_c)
                            try:
                                vol_c = UnitCell(**cp_c).volume
                            except ValueError:
                                continue
                            if vol_lo * 0.95 <= vol_c <= vol_hi * 1.05:
                                seed_idx = len(valid_vecs)
                                valid_vecs.append(cand_c)
                                z_cand = float(z0_hit) if ze_refined else orig_ze_val
                                seed_entries.append((seed_idx, vol_c, z_cand))
                                # Also seed local jittered perturbations around the indexing hit
                                for delta_s in (-0.08, 0.08):
                                    pert = np.clip(cand_c * (1.0 + delta_s * 0.25), lo_arr, hi_arr)
                                    valid_vecs.append(pert)
            except (IndexingError, ValueError, np.linalg.LinAlgError):
                pass

        n_runs_factor = (
            1
            if run_idx_attr is not None
            else (min(5, max(1, int(cfg.num_runs))) if cfg.num_runs is not None else 1)
        )
        n_target = min(6000, max(1000, 1200 * dim * n_runs_factor))
        if cfg.iters <= 5:
            n_target = min(n_target, 500)

        lc = sg.lattice_constraints()
        expr_pdefs = {
            k: hkl_node.node_params[k]
            for k in ("a", "b", "c", "al", "be", "ga")
            if isinstance(hkl_node.node_params.get(k), ParamDef) and hkl_node.node_params[k].expr is not None
        }
        expr_id_vals = {p.id: float(p.initial_value) for p in doc.params.all_params if p.expr is None} if expr_pdefs else {}
        expr_name_ovr: dict[str, float] = {}
        expr_ctxs = (
            {
                k: build_scoped_eval_context(
                    doc, expr_id_vals, name_overrides=expr_name_ovr, scope_node=pdef.owner_node or hkl_node
                )
                for k, pdef in expr_pdefs.items()
            }
            if expr_pdefs
            else {}
        )
        key_order = ("a", "b", "c", "al", "be", "ga")
        key_to_col = {k: idx_k for idx_k, k in enumerate(key_order)}

        try:
            from scipy.stats import qmc as _scipy_qmc  # type: ignore[import-untyped]
            sobol_eng = _scipy_qmc.Sobol(d=dim, scramble=True, seed=seed_val)
        except Exception:
            sobol_eng = None

        tmpl = self._cell_params_from_vector(sg, hkl_node, doc, free_names, lo_arr)
        for batch_iter in range(12):
            if control_token is not None and getattr(control_token, "is_stopped", False):
                break
            batch_n = max(1024, 2 * n_target)
            if sobol_eng is not None and batch_iter < 4:
                m_pow = max(10, int(math.ceil(math.log2(max(batch_n, 2)))))
                u = sobol_eng.random_base2(m=min(m_pow, 13))
            else:
                u = rng.random((batch_n, dim))
            raw_v = lo_arr[None, :] + u * (hi_arr - lo_arr)[None, :]
            cells_b = np.empty((raw_v.shape[0], 6), dtype=np.float64)
            for idx_k, k in enumerate(key_order):
                cells_b[:, idx_k] = tmpl[k]
            for j, fn in enumerate(free_names):
                cells_b[:, key_to_col[fn]] = raw_v[:, j]
            for k_dep, k_src in lc.tied_lengths.items():
                if k_dep not in free_names and k_dep not in expr_pdefs:
                    cells_b[:, key_to_col[k_dep]] = cells_b[:, key_to_col[k_src]]
            for k_dep, k_src in lc.tied_angles.items():
                if k_dep not in free_names and k_dep not in expr_pdefs:
                    cells_b[:, key_to_col[k_dep]] = cells_b[:, key_to_col[k_src]]
            if expr_pdefs:
                for row_i in range(raw_v.shape[0]):
                    for idx_k, k in enumerate(key_order):
                        val_k = float(cells_b[row_i, idx_k])
                        expr_name_ovr[k] = val_k
                        pk = hkl_node.node_params.get(k)
                        if isinstance(pk, ParamDef):
                            expr_id_vals[pk.id] = val_k
                    for k_e, pdef_e in expr_pdefs.items():
                        if pdef_e.expr is not None:
                            try:
                                v_e = float(pdef_e.expr.eval_float(expr_ctxs[k_e]))
                                if math.isfinite(v_e) and v_e > 0.0:
                                    cells_b[row_i, key_to_col[k_e]] = v_e
                                    expr_name_ovr[k_e] = v_e
                            except (ExprEvalError, ZeroDivisionError, ValueError):
                                pass
            vols = self._batch_volumes(cells_b)
            ok = (vols > 1.0) & (vols >= vol_lo) & (vols <= vol_hi)
            if np.any(ok):
                for row in raw_v[ok]:
                    valid_vecs.append(row)
                    if len(valid_vecs) >= n_target + 1:
                        break
            if len(valid_vecs) >= n_target + 1:
                break

        vecs_arr = np.stack(valid_vecs, axis=0)
        m_cands = vecs_arr.shape[0]
        cells_all = np.empty((m_cands, 6), dtype=np.float64)
        for ci in range(m_cands):
            if control_token is not None and getattr(control_token, "is_stopped", False):
                break
            cp = self._cell_params_from_vector(sg, hkl_node, doc, free_names, vecs_arr[ci])
            cells_all[ci] = [cp["a"], cp["b"], cp["c"], cp["al"], cp["be"], cp["ga"]]
        vols_all = self._batch_volumes(cells_all)

        # Build allowed HKL pool up to x_max for fast vectorized Bragg-hit screening
        x_lo, x_hi = float(np.min(x_obs[f_span])), float(np.max(x_obs[f_span]))
        d_min_x = 0.5 * lam / max(math.sin(math.radians(0.5 * min(175.0, x_hi + 0.8))), 1e-6)
        max_cell_axis = float(np.max(cells_all[:, :3]))
        h_lim = min(14, max(2, int(math.ceil(max_cell_axis / max(d_min_x, 0.5)))))
        ra = np.arange(-h_lim, h_lim + 1, dtype=np.int64)
        hh, kk, ll = np.meshgrid(ra, ra, ra, indexing="ij")
        H_raw = np.column_stack([hh.ravel(), kk.ravel(), ll.ravel()])
        hemi = (H_raw[:, 0] > 0) | ((H_raw[:, 0] == 0) & (H_raw[:, 1] > 0)) | ((H_raw[:, 0] == 0) & (H_raw[:, 1] == 0) & (H_raw[:, 2] > 0))
        H_raw = H_raw[hemi]
        H_pool = H_raw[_allowed_hkl_mask(H_raw, sg)]
        if H_pool.shape[0] > 1500:
            H_pool = H_pool[np.argsort(np.sum(H_pool * H_pool, axis=1))[:1500]]

        M_pool = np.column_stack([
            H_pool[:, 0] ** 2,
            H_pool[:, 1] ** 2,
            H_pool[:, 2] ** 2,
            H_pool[:, 1] * H_pool[:, 2],
            H_pool[:, 0] * H_pool[:, 2],
            H_pool[:, 0] * H_pool[:, 1],
        ]).astype(np.float64)

        Gs_rows = self._batch_g_star_rows(cells_all)  # (M, 6)
        Q_all = Gs_rows @ M_pool.T  # (M, N_h)
        q_lo = (2.0 * math.sin(math.radians(0.5 * max(0.5, x_lo - 0.8))) / lam) ** 2
        q_hi = (2.0 * math.sin(math.radians(0.5 * min(175.0, x_hi + 0.8))) / lam) ** 2

        # Allow Zero_Error offset during coarse screening
        if ze_refined:
            dz_cands: tuple[float, ...] = (0.0, -0.22, 0.22)
            if orig_ze_val is not None and abs(orig_ze_val) > 0.05:
                dz_cands = (*dz_cands, orig_ze_val)
        else:
            dz_cands = (orig_ze_val if orig_ze_val is not None else 0.0,)

        scores = np.full(m_cands, -1e9, dtype=np.float64)
        best_dz_arr = np.full(m_cands, dz_cands[0], dtype=np.float64)
        sig_pk = 0.40 if not ze_refined else 0.45
        for ci in range(m_cands):
            if control_token is not None and getattr(control_token, "is_stopped", False):
                break
            q_row = Q_all[ci]
            in_win = (q_row >= q_lo) & (q_row <= q_hi)
            if not np.any(in_win):
                continue
            th2_base = 2.0 * np.degrees(np.arcsin(np.clip(0.5 * lam * np.sqrt(q_row[in_win]), 0.0, 0.999999)))
            best_sc_ci = -1e9
            best_dz_ci = dz_cands[0]
            for dz in dz_cands:
                th2_c = th2_base + dz
                env_vals = np.interp(th2_c, x_obs, env, left=0.0, right=0.0)
                n_calc = th2_c.size
                if obs_pk_th2.size > 0:
                    dists = np.min(np.abs(obs_pk_th2[:, None] - th2_c[None, :]), axis=1)
                    pk_cov = float(np.sum(obs_pk_w * np.exp(-0.5 * (dists / sig_pk) ** 2)))
                else:
                    pk_cov = 0.0
                env_score = float(np.sum(env_vals)) / math.sqrt(max(float(n_calc), 1.0))
                sc_ci = pk_cov * 5.0 + 0.35 * env_score - 0.005 * max(0, n_calc - obs_pk_th2.size)
                if sc_ci > best_sc_ci:
                    best_sc_ci = sc_ci
                    best_dz_ci = dz
            scores[ci] = best_sc_ci
            best_dz_arr[ci] = best_dz_ci

        # Build top_cands: rank indexing seeds by evaluated coarse Bragg score (handles expr_pdefs ties),
        # guarantee up to 6 distinct indexing seeds first, then fill up to 14 distinct QMC basins
        if seed_entries:
            seed_entries.sort(key=lambda item: -float(scores[item[0]]))
        top_cands: list[tuple[np.ndarray, float, float | None]] = []
        for s_idx, cand_vol, cand_z0 in seed_entries:
            cand_v = vecs_arr[s_idx]
            if any(float(np.linalg.norm(cand_v - prev_v)) < 0.12 for prev_v, _, _ in top_cands):
                continue
            top_cands.append((cand_v, cand_vol, cand_z0))
            if len(top_cands) >= 6:
                break

        order = np.argsort(-scores)
        for idx_c in order:
            if scores[idx_c] < -1e8:
                break
            vec = vecs_arr[idx_c]
            if any(float(np.linalg.norm(vec - prev_v)) < 0.18 for prev_v, _, _ in top_cands):
                continue
            dz_pick = float(best_dz_arr[idx_c]) if ze_refined else orig_ze_val
            top_cands.append((vec, float(vols_all[idx_c]), dz_pick))
            if len(top_cands) >= 14:
                break

        if not top_cands:
            top_cands = [(vecs_arr[0], float(vols_all[0]), orig_ze_val)]

        # Fine verification: 1) fast Le Bail R_wp ranking across all top_cands, 2) alternating Le Bail + LM on top 4 basins
        orig_ze = orig_ze_val
        orig_lb = hkl_node.node_params.get("lebail")

        best_vec = top_cands[0][0].copy()
        best_rwp = math.inf
        best_vol = top_cands[0][1]
        best_ze = orig_ze
        tested = 0

        saved_vals = {p.id: p.initial_value for p in doc.params.all_params}
        try:
            hkl_node.node_params["lebail"] = ParamDef(
                id=-999,
                name="lebail",
                keyword="lebail",
                owner_node=hkl_node,
                scope_node=hkl_node,
                initial_value=1.0,
                is_refined=False,
            )
            fast_cfg = replace(
                cfg,
                iters=15,
                do_errors=False,
                continue_after_convergence=False,
                c_matrix_normalized=False,
                c_matrix=False,
                a_matrix=False,
                a_matrix_normalized=False,
                out_a_matrix_path=None,
                bootstrap_errors=None,
                temperature=None,
                temperature_schedule=[],
            )
            lebail_ranked: list[tuple[float, np.ndarray, float, float | None]] = []
            for cand_vec, cand_vol, cand_z0 in top_cands:
                if control_token is not None and getattr(control_token, "is_stopped", False):
                    break
                tested += 1
                for p in doc.params.all_params:
                    if p.id in saved_vals:
                        p.initial_value = saved_vals[p.id]
                for (_, pdef, _lo, _hi), val in zip(bounds, cand_vec):
                    pdef.initial_value = float(val)
                if ze_refined and ze_pdef is not None and cand_z0 is not None:
                    ze_pdef.initial_value = float(cand_z0)
                try:
                    model = RietveldModel.from_inp(
                        doc,
                        base_dir=base_dir,
                        config=fast_cfg,
                        zoomed_range=zoomed_range,
                        data_reg=self.data_reg,
                    )
                    prob = model.build_optimization_problem()
                    theta = prob.initial_theta()
                    # Two fast Le Bail passes with zero Jacobians for reliable R_wp ranking
                    model.eval_residuals(theta)
                    model.perform_lebail_step(
                        theta,
                        max_sweeps=1,
                        max_ratio=0.0,
                        subtract_bkg=True,
                        monotone_guard=False,
                    )
                    model.eval_residuals(theta)
                    model.perform_lebail_step(
                        theta,
                        max_sweeps=1,
                        max_ratio=0.0,
                        subtract_bkg=True,
                        monotone_guard=False,
                    )
                    res_init = model.eval_residuals(theta)
                    w_init = model.eval_weights_for_theta(None)
                    y_obs_all = model.eval_yobs()
                    if y_obs_all.size > 0 and float(np.max(np.abs(y_obs_all))) > 0.0:
                        stats_init = compute_fit_stats(y_obs_all, res_init, w_init, prob.n_params)
                        rwp_cand = float(stats_init.r_wp)
                    else:
                        rwp_cand = float("inf")
                    if math.isfinite(rwp_cand):
                        lebail_ranked.append((rwp_cand, cand_vec.copy(), cand_vol, cand_z0))
                        if rwp_cand < best_rwp and (vol_lo <= cand_vol <= vol_hi):
                            best_rwp = rwp_cand
                            best_vec = cand_vec.copy()
                            best_vol = cand_vol
                            if ze_refined and cand_z0 is not None:
                                best_ze = float(cand_z0)
                except (SolverConfigError, ValueError, ZeroDivisionError, np.linalg.LinAlgError):
                    continue

            lebail_ranked.sort(key=lambda item: item[0])
            run_lm_refine = not (other_phases and lebail_ranked and lebail_ranked[0][0] > 200.0)
            for _r0, cand_vec, cand_vol, cand_z0 in (lebail_ranked[:4] if run_lm_refine else ()):
                for p in doc.params.all_params:
                    if p.id in saved_vals:
                        p.initial_value = saved_vals[p.id]
                for (_, pdef, _lo, _hi), val in zip(bounds, cand_vec):
                    pdef.initial_value = float(val)
                if ze_refined and ze_pdef is not None and cand_z0 is not None:
                    ze_pdef.initial_value = float(cand_z0)
                try:
                    model = RietveldModel.from_inp(
                        doc,
                        base_dir=base_dir,
                        config=fast_cfg,
                        zoomed_range=zoomed_range,
                        data_reg=self.data_reg,
                    )
                    prob = model.build_optimization_problem()
                    theta = prob.initial_theta()
                    # Alternating Le Bail + LM steps for joint cell / zero / profile fit
                    res_lm2 = None
                    for _ in range(2):
                        model.eval_residuals(theta)
                        model.perform_lebail_step(
                            theta,
                            max_sweeps=1,
                            max_ratio=0.0,
                            subtract_bkg=True,
                            monotone_guard=False,
                        )
                        res_lm2 = run_lm(prob, replace(fast_cfg, iters=5), initial_theta=theta, compute_errors=False)
                        theta = res_lm2.theta.copy()
                    assert res_lm2 is not None
                    # Re-project Le Bail intensities at updated theta before computing final R_wp
                    model.eval_residuals(theta)
                    model.perform_lebail_step(
                        theta,
                        max_sweeps=1,
                        max_ratio=0.0,
                        subtract_bkg=True,
                        monotone_guard=False,
                    )
                    res_fin = model.eval_residuals(theta)
                    w_fin = model.eval_weights_for_theta(None)
                    y_obs_fin = model.eval_yobs()
                    if y_obs_fin.size > 0 and float(np.max(np.abs(y_obs_fin))) > 0.0:
                        rwp = float(compute_fit_stats(y_obs_fin, res_fin, w_fin, prob.n_params).r_wp)
                    else:
                        rwp = float(res_lm2.r_wp)
                    if math.isfinite(rwp) and rwp < best_rwp:
                        refined_vec = cand_vec.copy()
                        for j, (_pn, pdef, lo_v, hi_v) in enumerate(bounds):
                            pr = res_lm2.params.get(pdef.id) or res_lm2.params.get(pdef.name)
                            if pr is not None and math.isfinite(pr.value):
                                refined_vec[j] = float(np.clip(pr.value, lo_v, hi_v))
                        cp_ref = self._cell_params_from_vector(sg, hkl_node, doc, free_names, refined_vec)
                        try:
                            v_ref = UnitCell(**cp_ref).volume
                        except ValueError:
                            continue
                        if vol_lo <= v_ref <= vol_hi:
                            best_rwp = rwp
                            best_vec = refined_vec
                            best_vol = v_ref
                            if ze_pdef is not None:
                                pz = res_lm2.params.get(ze_pdef.id) or res_lm2.params.get(ze_pdef.name)
                                if pz is not None and math.isfinite(pz.value):
                                    best_ze = float(pz.value)
                except (SolverConfigError, ValueError, ZeroDivisionError, np.linalg.LinAlgError):
                    continue
        finally:
            if orig_lb is None:
                hkl_node.node_params.pop("lebail", None)
            else:
                hkl_node.node_params["lebail"] = orig_lb
            for p in doc.params.all_params:
                if p.id in saved_vals:
                    p.initial_value = saved_vals[p.id]

        best_cell = self._cell_params_from_vector(sg, hkl_node, doc, free_names, best_vec)
        return LpSearchResult(
            best_cell=best_cell,
            best_volume=best_vol,
            best_r_wp=best_rwp,
            best_zero_error=best_ze,
            candidates_tested=tested,
        )

    def apply_to_document(
        self,
        doc: InpDocument,
        *,
        base_dir: Path | None = None,
        config: SolverConfig | None = None,
        zoomed_range: tuple[float, float] | None = None,
        control_token: Any = None,
    ) -> list[LpSearchResult]:
        validate_lp_search(doc, data_reg=self.data_reg)
        cfg = config or SolverConfig.from_inp(doc)
        if cfg.iters == 0 or (cfg.num_runs is not None and cfg.num_runs == 0):
            return []

        results: list[LpSearchResult] = []
        xdds = list(doc.xdds)
        for xnode in xdds:
            for ch in xnode.children:
                if not isinstance(ch, HklIsNode):
                    continue
                raw_lp = ch.node_params.get("lp_search", ch.attrs.get("lp_search"))
                if raw_lp is None:
                    continue
                lp_val = 1.0 if raw_lp is True else (_eval_scalar(raw_lp, doc, ch) or 0.0)
                if lp_val <= 0.0:
                    continue
                res = self.search_phase(
                    doc,
                    ch,
                    xnode,
                    base_dir=base_dir,
                    config=cfg,
                    zoomed_range=zoomed_range,
                    control_token=control_token,
                )
                results.append(res)
                # Write best discovered lattice & zero-error initial values into AST before RietveldModel.from_inp()
                sg_sym = str(ch.space_group or ch.attrs.get("space_group") or "").strip()
                sg = SpaceGroup.from_symbol(sg_sym, data_reg=self.data_reg)
                for pname in sg.lattice_constraints().free_params:
                    pdef = ch.node_params.get(pname)
                    if isinstance(pdef, ParamDef) and pdef.expr is None and pdef.is_refined:
                        if pname in res.best_cell:
                            pdef.initial_value = float(res.best_cell[pname])
                if res.best_zero_error is not None:
                    ze_pdef = self._resolve_zero_error_pdef(doc, xnode)
                    if isinstance(ze_pdef, ParamDef) and ze_pdef.expr is None and ze_pdef.is_refined:
                        ze_pdef.initial_value = float(res.best_zero_error)
        return results


# ---------------------------------------------------------------------------
# Validation & Session Handler
# ---------------------------------------------------------------------------


def validate_lp_search(
    doc: InpDocument,
    *,
    data_reg: DataRegistry | None = None,
) -> None:
    """Validate `lp_search` bounds on `HklIsNode`s and reject `lp_search` inside `DIsNode`."""
    reg = data_reg or get_default_registry()
    lp_engine = LpSearchEngine(reg)
    for node in doc.root.iter_subtree():
        if isinstance(node, DIsNode):
            raw_lp = node.node_params.get("lp_search", node.attrs.get("lp_search"))
            if raw_lp is not None and raw_lp is not False:
                lp_v = 1.0 if raw_lp is True else (_eval_scalar(raw_lp, doc, node) or 0.0)
                if lp_v > 0.0:
                    raise IndexingError("lp_search is only valid inside hkl_Is phases, not d_Is.")
            continue
        if not isinstance(node, HklIsNode):
            continue
        raw_lp = node.node_params.get("lp_search", node.attrs.get("lp_search"))
        if raw_lp is None or raw_lp is False:
            continue
        lp_v = 1.0 if raw_lp is True else (_eval_scalar(raw_lp, doc, node) or 0.0)
        if lp_v <= 0.0:
            continue
        sg_sym = str(node.space_group or node.attrs.get("space_group") or "").strip()
        if not sg_sym:
            raise IndexingError("lp_search inside hkl_Is requires space_group.")
        try:
            sg = SpaceGroup.from_symbol(sg_sym, data_reg=reg)
        except ValueError as exc:
            raise IndexingError(f"Invalid space_group {sg_sym!r} for lp_search.") from exc
        lp_engine._extract_search_bounds(doc, node, sg)


def validate_indexing_inp(
    doc: InpDocument,
    *,
    data_reg: DataRegistry | None = None,
) -> None:
    """Validate indexing parameters, peak lines, space-group lists, and `lp_search` bounds."""
    reg = data_reg or get_default_registry()
    idx_nodes = _indexing_nodes(doc)
    has_idx = bool(idx_nodes)
    if has_idx:
        cfg = IndexingEngine(reg).parse_config(doc)
        if not math.isfinite(cfg.wavelength) or cfg.wavelength <= 0.0:
            raise IndexingError(f"Indexing index_lam must be > 0, got {cfg.wavelength!r}.")
        if not math.isfinite(cfg.min_lp) or cfg.min_lp <= 0.0:
            raise IndexingError(f"Indexing index_min_lp must be > 0, got {cfg.min_lp!r}.")
        if not math.isfinite(cfg.max_lp) or cfg.max_lp <= 0.0:
            raise IndexingError(f"Indexing index_max_lp must be > 0, got {cfg.max_lp!r}.")
        if cfg.min_lp > cfg.max_lp:
            raise IndexingError(f"Indexing index_min_lp ({cfg.min_lp}) > index_max_lp ({cfg.max_lp}).")
        if not math.isfinite(cfg.max_th2_error) or cfg.max_th2_error <= 0.0:
            raise IndexingError(f"Indexing index_max_th2_error must be > 0, got {cfg.max_th2_error!r}.")
        if not math.isfinite(cfg.max_zero_error) or cfg.max_zero_error <= 0.0:
            raise IndexingError(f"Indexing index_max_zero_error must be > 0, got {cfg.max_zero_error!r}.")
        if not math.isfinite(cfg.max_nc_on_no) or cfg.max_nc_on_no <= 0.0:
            raise IndexingError(f"Indexing index_max_Nc_on_No must be > 0, got {cfg.max_nc_on_no!r}.")
        if cfg.max_nc is not None and cfg.max_nc <= 0:
            raise IndexingError(f"Indexing index_max_Nc must be > 0, got {cfg.max_nc!r}.")
        if cfg.max_solutions < 1:
            raise IndexingError(f"Indexing index_max_number_of_solutions must be >= 1, got {cfg.max_solutions!r}.")

        for n in idx_nodes:
            for row in n.attrs.get("index_d", []) or []:
                if isinstance(row, Mapping) and "index_d" in row:
                    dv = float(row["index_d"])
                    if not math.isfinite(dv) or dv <= 0.0:
                        raise IndexingError(f"Indexing index_d must be > 0, got {dv!r}.")
            for row in n.attrs.get("index_th2", []) or []:
                if isinstance(row, Mapping) and "index_th2" in row:
                    tv = float(row["index_th2"])
                    if not math.isfinite(tv) or tv <= 0.0 or tv >= 180.0:
                        raise IndexingError(f"Indexing index_th2 must be in (0, 180), got {tv!r}.")
            for row in n.attrs.get("index_peaks", []) or []:
                if isinstance(row, Mapping):
                    if "index_d" in row:
                        dv = float(row["index_d"])
                        if not math.isfinite(dv) or dv <= 0.0:
                            raise IndexingError(f"Indexing index_d must be > 0, got {dv!r}.")
                    if "index_th2" in row:
                        tv = float(row["index_th2"])
                        if not math.isfinite(tv) or tv <= 0.0 or tv >= 180.0:
                            raise IndexingError(f"Indexing index_th2 must be in (0, 180), got {tv!r}.")
            x0_items = n.attrs.get("index_x0_list") or ([n.attrs["index_x0"]] if "index_x0" in n.attrs else [])
            for x0_raw in x0_items:
                qv = _eval_scalar(x0_raw, doc, n, {"index_lam": cfg.wavelength})
                if qv is not None and (not math.isfinite(qv) or qv <= 0.0):
                    raise IndexingError(f"Indexing index_x0 must be > 0, got {qv!r}.")

            # Validate try_space_groups if explicitly declared
            has_sg_decl = "try_space_groups" in n.attrs or "try_space_groups_list" in n.attrs
            if has_sg_decl:
                sg_entries = n.attrs.get("try_space_groups_list") or [n.attrs.get("try_space_groups", "")]
                tokens: list[str] = []
                for entry in sg_entries:
                    tokens.extend(str(entry).split())
                if not tokens:
                    raise IndexingError("Indexing try_space_groups cannot be empty.")
                for tok in tokens:
                    try:
                        SpaceGroup.from_symbol(tok, data_reg=reg)
                    except ValueError as exc:
                        raise IndexingError(f"Invalid space group {tok!r} in try_space_groups.") from exc

        if not cfg.input_solutions and cfg.obs_th2.size < 2:
            raise IndexingError(
                f"Powder indexing requires at least 2 reflection lines, got {cfg.obs_th2.size}."
            )

    # Validate lp_search bounds on all HklIsNodes and reject lp_search inside DIsNode
    validate_lp_search(doc, data_reg=reg)


def handle_indexing(session_ctx: SessionContext) -> RefinementResult:
    """Registered mode handler for standalone powder indexing & `.det` evaluation."""
    idx_warnings: list[str] = []
    doc = session_ctx.doc
    cfg_s = session_ctx.config
    if (
        cfg_s.temperature_schedule
        or cfg_s.temperature is not None
        or cfg_s.auto_t
        or cfg_s.continue_after_convergence
    ):
        emit_feature_warning(
            idx_warnings,
            "Simulated annealing / continue_after_convergence directives are unsupported in Indexing and were ignored.",
        )
    if any(isinstance(n, RigidNode) for n in doc.root.iter_subtree()):
        emit_feature_warning(
            idx_warnings,
            "Rigid body (rigid) directives are unsupported in Indexing and were ignored.",
        )
    if any(isinstance(n, RestraintNode) for n in doc.root.iter_subtree()):
        emit_feature_warning(
            idx_warnings,
            "Restraints / AI_Anti_Bump / Grs directives are unsupported in Indexing and were ignored.",
        )
    if cfg_s.do_errors or cfg_s.bootstrap_errors:
        emit_feature_warning(
            idx_warnings,
            "Error estimation (do_errors/bootstrap_errors) is unsupported in Indexing and was ignored.",
        )

    def _on_idx_iter(entry: dict[str, Any]) -> Any:
        if session_ctx.on_iteration_snapshot is None:
            return None
        snap = IterationSnapshot(
            cycle=int(entry.get("cycle", 1)),
            iter=int(entry.get("iter", 1)),
            chi2=0.0,
            r_wp=0.0,
            r_p=0.0,
            r_exp=0.0,
            gof=float(entry.get("gof", 0.0)),
            marquardt_lambda=0.0,
            step_norm=0.0,
            accepted=True,
            temperature=None,
            theta=np.zeros(0, dtype=np.float64),
            params={},
        )
        return session_ctx.on_iteration_snapshot(snap)

    engine = IndexingEngine(session_ctx.data_reg)
    res = engine.run(
        session_ctx.doc,
        base_dir=session_ctx.base_dir,
        config=session_ctx.config,
        write_files=False,
        control_token=session_ctx.control_token,
        on_iteration=_on_idx_iter,
    )
    top_gof = res.solutions[0].gof if res.solutions else 0.0
    params_out: dict[int | str, ParamResult] = {}
    for p in session_ctx.doc.params.all_params:
        params_out[p.id] = ParamResult(
            name=p.name,
            value=float(p.initial_value),
            esd=None,
            refined=False,
            param_id=p.id,
        )
    was_stopped = bool(session_ctx.control_token is not None and getattr(session_ctx.control_token, "is_stopped", False))
    all_msgs = list(idx_warnings)
    for m in res.messages:
        if m not in all_msgs:
            all_msgs.append(m)
    return RefinementResult(
        converged=bool(res.solutions) and not was_stopped,
        stop_reason=("cancelled" if was_stopped else ("indexing_complete" if res.solutions else "no_solutions")),
        iters_run=1,
        cycles_run=1,
        gof=float(top_gof),
        params=params_out,
        indexing_solutions=list(res.solutions),
        messages=all_msgs,
        mode="indexing",
        extra_state={"indexing_result": res},
    )


register_mode("indexing", handle_indexing)


__all__ = [
    "DetectedPeak",
    "IndexingConfig",
    "IndexingEngine",
    "IndexingError",
    "IndexingResult",
    "IndexingSolution",
    "LpSearchEngine",
    "LpSearchResult",
    "PeakSearchEngine",
    "handle_indexing",
    "has_lp_search",
    "validate_indexing_inp",
]
